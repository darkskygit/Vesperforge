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
                                 int sign_stride, float limit, bool direct_x = false) {
    const int rows = routes.experts.shape(0);
    if (rows == 0) {
        return {mx::zeros({0, tr.k}, mx::float16),
                mx::zeros({0, tr.k / trellis::rotation_group(tr.rot_in)}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate", {"x", "signs", "rows", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string(moe_header) + trellis::signs_header + activation_header);
    static const auto scalar_2048_kernel = vf::metal_kernel(
        "trellis_moe_rotate_scalar2048", {"x", "signs", "rows", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string("#define VF_TRELLIS_ROT2048_SCALAR\n") + moe_header + trellis::signs_header +
            activation_header);
    static const auto scalar_8192_kernel = vf::metal_kernel(
        "trellis_moe_rotate_scalar8192", {"x", "signs", "rows", "experts", "order", "limit"},
        {"xh", "xsum"}, trellis::rotate_source,
        std::string("#define VF_TRELLIS_ROT8192_SCALAR\n") + moe_header + trellis::signs_header +
            activation_header);
    const bool gpu_active = mx::default_device() == mx::Device::gpu;
    const bool use_vec2048 = tr.rot_in == 2048 && gpu_active && trellis::rotate_2048_vec_enabled();
    const bool use_vec8192 = tr.rot_in == 8192 && gpu_active && trellis::rotate_8192_vec_enabled();
    if (use_vec2048) {
        trellis::rotate_2048_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (use_vec8192) {
        trellis::rotate_8192_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const auto& kfn = (tr.rot_in == 2048 && !use_vec2048)
                          ? scalar_2048_kernel
                          : ((tr.rot_in == 8192 && !use_vec8192) ? scalar_8192_kernel : kernel);
    return kfn(
        {x, tr.isign, Array(rows), routes.experts, routes.order, Array(limit)},
        {{rows, tr.k}, {rows, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        trellis::rotate_grid(rows, tr.k, tr.rot_in, use_vec2048, use_vec8192),
        trellis::rotate_tgroup(tr.rot_in, use_vec2048, use_vec8192),
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"ORDERED_X", ordered_x},
         {"DN", dn}, {"DIRECT_X", direct_x}, {"TOPK", routes.topk}, {"SIGN_STRIDE", sign_stride}},
        std::nullopt, false, mx::Device::gpu);
}

inline std::vector<Array> rotate_shared_prefill(const TrellisLinearEntry& tr, const Array& x) {
    const int rows = x.shape(0);
    if (rows == 0) {
        return {mx::zeros({0, tr.k}, mx::float16),
                mx::zeros({0, tr.k / trellis::rotation_group(tr.rot_in)}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate_shared", {"x", "signs", "rows"}, {"xh", "xsum"},
        trellis::rotate_source, trellis::signs_header);
    static const auto scalar_2048_kernel = vf::metal_kernel(
        "trellis_moe_rotate_shared_scalar2048", {"x", "signs", "rows"}, {"xh", "xsum"},
        trellis::rotate_source,
        std::string("#define VF_TRELLIS_ROT2048_SCALAR\n") + trellis::signs_header);
    static const auto scalar_8192_kernel = vf::metal_kernel(
        "trellis_moe_rotate_shared_scalar8192", {"x", "signs", "rows"}, {"xh", "xsum"},
        trellis::rotate_source,
        std::string("#define VF_TRELLIS_ROT8192_SCALAR\n") + trellis::signs_header);
    const bool gpu_active = mx::default_device() == mx::Device::gpu;
    const bool use_vec2048 = tr.rot_in == 2048 && gpu_active && trellis::rotate_2048_vec_enabled();
    const bool use_vec8192 = tr.rot_in == 8192 && gpu_active && trellis::rotate_8192_vec_enabled();
    if (use_vec2048) {
        trellis::rotate_2048_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    if (use_vec8192) {
        trellis::rotate_8192_vec_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const auto& kfn = (tr.rot_in == 2048 && !use_vec2048)
                          ? scalar_2048_kernel
                          : ((tr.rot_in == 8192 && !use_vec8192) ? scalar_8192_kernel : kernel);
    return kfn(
        {x, tr.isign, Array(rows)},
        {{rows, tr.k}, {rows, tr.k / trellis::rotation_group(tr.rot_in)}}, {mx::float16, mx::float32},
        trellis::rotate_grid(rows, tr.k, tr.rot_in, use_vec2048, use_vec8192),
        trellis::rotate_tgroup(tr.rot_in, use_vec2048, use_vec8192),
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
inline thread_local uint64_t prefill_int8_calls = 0;
inline thread_local uint64_t prefill_int8_paired_gu_calls = 0;
inline thread_local uint64_t prefill_int8_gu_only_calls = 0;
inline thread_local uint64_t exact_prefill_calls = 0;
inline thread_local uint64_t folded_calls = 0;
inline thread_local uint64_t fused_sort_bucket_calls = 0;
inline thread_local bool prefill_int8_active = false;

// Set VESPERFORGE_TRELLIS_FUSED_SORT=0 to fall back to separate sort_routes and scan_bucket_tiles.
inline bool fused_sort_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_FUSED_SORT");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_MOE_PREFILL_INT8=0 to fall back to the FP16xU8 NAX prefill kernel.
inline bool prefill_int8_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_MOE_PAIRED_GU=0 to fall back to unpaired gate/up INT8 NAX prefill.
inline bool prefill_int8_paired_gu_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_MOE_PAIRED_GU");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_TRELLIS_MOE_INT8_DN=0 to keep gate/up on INT8 NAX while running down_proj on FP16xU8 NAX.
inline bool prefill_int8_dn_enabled() {
    const char* env = std::getenv("VESPERFORGE_TRELLIS_MOE_INT8_DN");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

struct PrefillInt8Scope {
    bool previous;
    explicit PrefillInt8Scope(bool enabled) noexcept : previous(prefill_int8_active) {
        prefill_int8_active = enabled;
    }
    PrefillInt8Scope(const PrefillInt8Scope&) = delete;
    PrefillInt8Scope& operator=(const PrefillInt8Scope&) = delete;
    ~PrefillInt8Scope() noexcept {
        prefill_int8_active = previous;
    }
};

// Set VESPERFORGE_DSV41_FOLD_MOE=0 to select the separate routed and shared decode path.
inline bool fold_moe_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_FOLD_MOE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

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

// Widest batch that splits K in decode_union, with or without the compact route table.
// Wider batches keep one part and the fused epilogue.
inline constexpr int union_split_max_rows = 16;

// Widest batch that folds shared T6 experts with routed union projections.
inline constexpr int folded_max_rows = decode_rows;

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

struct SortedBucketTiles {
    Array sorted_experts;
    Array order;
    BucketTiles tiles;
};

// Single-TG 256-thread stable counting sort fused with {64, 32} bucket tile generation.
// Uses 8 independent SIMD-group contiguous partitions (TG SRAM = 8,292 B <= 16 KiB) with
// 4 threadgroup barriers total and zero atomics in the histogram/scatter loops.
// Preserves exact lexicographic (expert, route_index) order for 0-ULP downstream NAX reduction.
inline SortedBucketTiles sort_and_bucket_tiles(const Array& flat_ids, int num_experts,
                                               bool two_level, bool trusted_bounds = false) {
    auto fallback = [&](bool oob_safe) -> SortedBucketTiles {
        if (oob_safe) {
            auto order = mx::astype(mx::argsort(flat_ids), mx::uint32);
            auto sorted_experts = mx::astype(mx::take(flat_ids, order, 0), mx::uint32);
            auto tiles = scan_bucket_tiles(sorted_experts, num_experts, two_level);
            return {std::move(sorted_experts), std::move(order), std::move(tiles)};
        }
        auto [sorted_experts, order] = sort_routes(flat_ids, num_experts);
        auto tiles = scan_bucket_tiles(sorted_experts, num_experts, two_level);
        return {std::move(sorted_experts), std::move(order), std::move(tiles)};
    };

    if (flat_ids.ndim() != 1 ||
        (flat_ids.dtype() != mx::uint32 && flat_ids.dtype() != mx::int32)) {
        return fallback(false);
    }
    const int total_routes = flat_ids.shape(0);
    if (!fused_sort_enabled() || mx::default_device() != mx::Device::gpu ||
        total_routes <= 0 || total_routes > 65535 ||
        num_experts <= 0 || num_experts > 512) {
        return fallback(false);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_trellis_moe_sort_and_bucket_tiles",
        {"idx", "params"},
        {"sorted_ids", "order", "tiles", "meta", "bad_flag"},
        R"metal(
        const uint n_routes = params[0];
        const uint num_experts = params[1];
        const uint cap0 = params[2];
        const uint cap1 = params[3];

        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        threadgroup ushort sg_hist[8][512];
        threadgroup uint simd_tot[3][8];
        threadgroup atomic_uint bad_tg;

        if (lid == 0u) {
            atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
        }
        for (uint ex = lid; ex < num_experts; ex += 256u) {
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                sg_hist[s][ex] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint raw_chunk = (n_routes + 7u) / 8u;
        const uint chunk = (raw_chunk + 31u) & ~31u;
        const uint part_begin = min(sg * chunk, n_routes);
        const uint part_end = min(part_begin + chunk, n_routes);

        for (uint base = part_begin; base < part_end; base += 32u) {
            const uint i = base + lane;
            const bool valid = (i < part_end);
            const uint e = valid ? uint(idx[i]) : 0xFFFFFFFFu;
            const bool in_bounds = valid && (e < num_experts);
            if (valid && !in_bounds) {
                atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
            }
            const uint key = in_bounds ? e : 0xFFFFFFFFu;
            uint intra_rank = 0u;
            uint intra_total = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                const uint other = simd_shuffle(key, ushort(l));
                const uint eq = uint(other == key);
                intra_total += eq;
                intra_rank += (l < lane) ? eq : 0u;
            }
            if (in_bounds && intra_rank == 0u) {
                sg_hist[sg][e] = ushort(uint(sg_hist[sg][e]) + intra_total);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint is_bad = atomic_load_explicit(&bad_tg, memory_order_relaxed);
        if (lid == 0u) {
            bad_flag[0] = is_bad;
        }
        if (is_bad != 0u) {
            if (lid == 0u) {
                meta[0] = 0u;
                meta[1] = 0u;
                meta[2] = 0u;
                meta[3] = cap0;
            }
            return;
        }

        const uint e0 = lid * 2u;
        const uint e1 = e0 + 1u;

        uint c0 = 0u;
        if (e0 < num_experts) {
            for (uint s = 0u; s < 8u; ++s) {
                c0 += uint(sg_hist[s][e0]);
            }
        }
        uint c1 = 0u;
        if (e1 < num_experts) {
            for (uint s = 0u; s < 8u; ++s) {
                c1 += uint(sg_hist[s][e1]);
            }
        }

        const uint n0_0 = (TWO_LEVEL && c0 > 32u) ? (c0 - 32u + 63u) / 64u : 0u;
        const uint n1_0 = (c0 - min(c0, n0_0 * 64u) + 31u) / 32u;
        const uint n0_1 = (TWO_LEVEL && c1 > 32u) ? (c1 - 32u + 63u) / 64u : 0u;
        const uint n1_1 = (c1 - min(c1, n0_1 * 64u) + 31u) / 32u;

        const uint pair_c = c0 + c1;
        const uint pair_n0 = n0_0 + n0_1;
        const uint pair_n1 = n1_0 + n1_1;

        uint pref_c = simd_prefix_exclusive_sum(pair_c);
        uint pref_n0 = simd_prefix_exclusive_sum(pair_n0);
        uint pref_n1 = simd_prefix_exclusive_sum(pair_n1);

        if (lane == 31u) {
            simd_tot[0][sg] = pref_c + pair_c;
            simd_tot[1][sg] = pref_n0 + pair_n0;
            simd_tot[2][sg] = pref_n1 + pair_n1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < sg; ++s) {
            pref_c += simd_tot[0][s];
            pref_n0 += simd_tot[1][s];
            pref_n1 += simd_tot[2][s];
        }

        if (lid == 0u) {
            uint tot_n0 = 0u;
            uint tot_n1 = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                tot_n0 += simd_tot[1][s];
                tot_n1 += simd_tot[2][s];
            }
            meta[0] = min(tot_n0, cap0);
            meta[1] = min(tot_n1, cap1);
            meta[2] = 0u;
            meta[3] = cap0;
        }

        if (e0 < num_experts) {
            const uint start0 = pref_c;
            uint acc = start0;
            for (uint s = 0u; s < 8u; ++s) {
                const uint v = uint(sg_hist[s][e0]);
                sg_hist[s][e0] = ushort(acc);
                acc += v;
            }
            uint consumed = 0u;
            for (uint j = 0u; j < n0_0; ++j) {
                const uint rows = min(64u, c0 - consumed);
                if (pref_n0 + j < cap0) {
                    *((device uint4*)tiles + pref_n0 + j) = uint4(start0 + consumed, e0, rows, 0u);
                }
                consumed += rows;
            }
            for (uint j = 0u; j < n1_0; ++j) {
                const uint rows = min(32u, c0 - consumed);
                if (pref_n1 + j < cap1) {
                    *((device uint4*)tiles + cap0 + pref_n1 + j) = uint4(start0 + consumed, e0, rows, 0u);
                }
                consumed += rows;
            }
        }

        if (e1 < num_experts) {
            const uint start1 = pref_c + c0;
            uint acc = start1;
            for (uint s = 0u; s < 8u; ++s) {
                const uint v = uint(sg_hist[s][e1]);
                sg_hist[s][e1] = ushort(acc);
                acc += v;
            }
            const uint off_n0_1 = pref_n0 + n0_0;
            const uint off_n1_1 = pref_n1 + n1_0;
            uint consumed = 0u;
            for (uint j = 0u; j < n0_1; ++j) {
                const uint rows = min(64u, c1 - consumed);
                if (off_n0_1 + j < cap0) {
                    *((device uint4*)tiles + off_n0_1 + j) = uint4(start1 + consumed, e1, rows, 0u);
                }
                consumed += rows;
            }
            for (uint j = 0u; j < n1_1; ++j) {
                const uint rows = min(32u, c1 - consumed);
                if (off_n1_1 + j < cap1) {
                    *((device uint4*)tiles + cap0 + off_n1_1 + j) = uint4(start1 + consumed, e1, rows, 0u);
                }
                consumed += rows;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = part_begin; base < part_end; base += 32u) {
            const uint i = base + lane;
            const bool valid = (i < part_end);
            const uint e = valid ? uint(idx[i]) : 0xFFFFFFFFu;
            uint intra_rank = 0u;
            uint intra_total = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                const uint other = simd_shuffle(e, ushort(l));
                const uint eq = uint(other == e);
                intra_total += eq;
                intra_rank += (l < lane) ? eq : 0u;
            }
            uint base_pos = 0u;
            if (valid) {
                base_pos = uint(sg_hist[sg][e]);
                const uint pos = base_pos + intra_rank;
                sorted_ids[pos] = e;
                order[pos] = i;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (valid && intra_rank == 0u) {
                sg_hist[sg][e] = ushort(base_pos + intra_total);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        "", true);

    const int cap64 = two_level ? total_routes / 33 : 0;
    const int cap32 = two_level ? std::min(num_experts, total_routes)
                                : (total_routes + 31) / 32 + std::min(num_experts, total_routes);
    const uint32_t params_buf[] = {
        static_cast<uint32_t>(total_routes),
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(cap64),
        static_cast<uint32_t>(cap32),
    };
    Array params(params_buf, {4}, mx::uint32);
    auto out = kernel(
        {flat_ids, params},
        {{total_routes}, {total_routes}, {(cap64 + cap32) * 4}, {4}, {1}},
        {mx::uint32, mx::uint32, mx::uint32, mx::uint32, mx::uint32},
        {256, 1, 1}, {256, 1, 1},
        {{"TWO_LEVEL", two_level}}, std::nullopt, false, mx::Device::gpu);
    if (!trusted_bounds) {
        Array bad_out = out[4];
        mx::eval(bad_out);
        if (bad_out.item<uint32_t>() != 0u) {
            return fallback(true);
        }
    }
    ++fused_sort_bucket_calls;
    return {
        std::move(out[0]),
        std::move(out[1]),
        BucketTiles{std::move(out[2]), std::move(out[3]), {cap64, cap32}},
    };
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
    auto routed = sort_and_bucket_tiles(
        flat_ids, bank.num_experts, total_routes > 256, /*trusted_bounds=*/true);
    const Routes routes{std::move(routed.sorted_experts), std::move(routed.order), std::move(flat_weights), topk};
    const auto& tiles = routed.tiles;
    const auto xh = bank.shared_gu_isign
        ? rotate_shared_prefill(bank.gu, x_in)
        : rotate(bank.gu, x_in, routes, false, true, bank.hidden / 32, limit);
    const auto gu = prefill_tiles_nax(bank.gu, xh, routes, tiles, bank.shared_gu_isign, false);
    const auto activated = rotate(bank.dn, gu, routes, true, true, bank.inter / 32, limit);
    return prefill_tiles_nax(bank.dn, activated, routes, tiles, false, true);
}

inline constexpr auto rotate_quant_g128_header = R"metal(
inline void trellis_fwht128_reg(thread float* u, uint lane) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma unroll
    for (int h = 1; h < 4; h <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if ((r & h) == 0) {
                const float a = u[r], b = u[r + h];
                u[r] = a + b;
                u[r + h] = a - b;
            }
        }
    }
    #pragma unroll
    for (uint dl = 1u; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float peer = simd_shuffle_xor(u[r], dl);
            u[r] = up ? (peer - u[r]) : (u[r] + peer);
        }
    }
}

inline void trellis_quant_g128_simd(float4 y4, uint lane,
                                    device int8_t* out_q,
                                    device float* out_s,
                                    device float* out_sum) {
    #pragma clang fp reassociate(off) contract(off)
    const bool lbad = !isfinite(y4.x) || !isfinite(y4.y) || !isfinite(y4.z) || !isfinite(y4.w);
    const float lmax = fmax(fmax(fabs(y4.x), fabs(y4.y)), fmax(fabs(y4.z), fabs(y4.w)));
    const float lsum = (y4.x + y4.y) + (y4.z + y4.w);
    const float absmax = simd_max(lmax);
    const float sum128 = simd_sum(lsum);
    const bool any_bad = simd_any(lbad) || !isfinite(absmax) || !isfinite(sum128);
    if (any_bad) {
        *(device uint*)(out_q + lane * 4u) = 0u;
        if (lane == 0u) {
            const float bad_val = isfinite(sum128) ? NAN : sum128;
            *out_s = bad_val;
            *out_sum = bad_val;
        }
        return;
    }
    const bool nonzero = (absmax > 1e-30f);
    const float scale = nonzero ? (absmax * (1.0f / 127.0f)) : 0.0f;
    const float inv_scale = nonzero ? (127.0f / absmax) : 0.0f;
    const int8_t q0 = int8_t(clamp(rint(y4.x * inv_scale), -127.0f, 127.0f));
    const int8_t q1 = int8_t(clamp(rint(y4.y * inv_scale), -127.0f, 127.0f));
    const int8_t q2 = int8_t(clamp(rint(y4.z * inv_scale), -127.0f, 127.0f));
    const int8_t q3 = int8_t(clamp(rint(y4.w * inv_scale), -127.0f, 127.0f));
    const uint packed = uint(uchar(q0)) | (uint(uchar(q1)) << 8) |
                        (uint(uchar(q2)) << 16) | (uint(uchar(q3)) << 24);
    *(device uint*)(out_q + lane * 4u) = packed;
    const int lqsum = int(q0) + int(q1) + int(q2) + int(q3);
    const float qsum128 = float(simd_sum(lqsum)) * scale;
    if (lane == 0u) {
        *out_s = scale;
        *out_sum = qsum128;
    }
}
)metal";

inline constexpr auto rotate_quant_g128_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int NG = K / 128;
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    if constexpr (ROT == 128) {
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * size_t(threadgroups_per_grid.x) +
                              size_t(threadgroup_position_in_grid.x);
        const size_t blk = tg_idx * 8u + size_t(sg);
        constexpr size_t NB = size_t(K / 128);
        if (blk >= size_t(rows) * NB) return;
        const size_t m = blk / NB;
        const size_t b = blk % NB;
        const size_t first = b * 128u;
        const size_t source = (SHARED_X || DN || DIRECT_X) ? m : size_t(order[m]) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + first;
        const auto mask = SHARED_X ? signs : (signs + size_t(experts[m]) * size_t(SIGN_STRIDE));
        const size_t base = size_t(lane) * 4u;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base));
        vec<X, 4> u4 = vec<X, 4>(0);
        if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + size_t(K) + base));
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_fwht128_reg(u, lane);
        trellis_quant_g128_simd(
            float4(u[0], u[1], u[2], u[3]), lane,
            xq + m * size_t(K) + first,
            ascale + m * size_t(NG) + b,
            gsum + m * size_t(NG) + b);
    } else if constexpr (ROT == 256) {
        alignas(16) threadgroup float tmp[4 * 256];
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * size_t(threadgroups_per_grid.x) +
                              size_t(threadgroup_position_in_grid.x);
        const uint blk_in_tg = sg >> 1;
        const uint sub_sg = sg & 1u;
        const size_t blk = tg_idx * 4u + size_t(blk_in_tg);
        constexpr size_t NB = size_t(K / 256);
        const bool active = blk < size_t(rows) * NB;
        size_t m = 0u, b = 0u, first = 0u;
        float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            m = blk / NB;
            b = blk % NB;
            first = b * 256u;
            const size_t source = (SHARED_X || DN || DIRECT_X) ? m : size_t(order[m]) / size_t(TOPK);
            const device X* in = x + source * size_t(DN ? 2 * K : K) + first;
            const auto mask = SHARED_X ? signs : (signs + size_t(experts[m]) * size_t(SIGN_STRIDE));
            const size_t base = size_t(sub_sg) * 128u + size_t(lane) * 4u;
            const uint s_word = mask[(first + base) >> 5];
            const uint bit0 = uint((first + base) & 31u);
            const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base));
            vec<X, 4> u4 = vec<X, 4>(0);
            if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + size_t(K) + base));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
                u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
            }
            trellis_fwht128_reg(u, lane);
        }
        threadgroup float* blk_tmp = tmp + blk_in_tg * 256u;
        *(threadgroup float4*)(blk_tmp + sub_sg * 128u + lane * 4u) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            const float4 o0 = *(const threadgroup float4*)(blk_tmp + lane * 4u);
            const float4 o1 = *(const threadgroup float4*)(blk_tmp + 128u + lane * 4u);
            const float4 y4 = (sub_sg != 0u) ? (o0 - o1) : (o0 + o1);
            trellis_quant_g128_simd(
                y4, lane,
                xq + m * size_t(K) + first + size_t(sub_sg) * 128u,
                ascale + m * size_t(NG) + b * 2u + size_t(sub_sg),
                gsum + m * size_t(NG) + b * 2u + size_t(sub_sg));
        }
    } else if constexpr (ROT == 512) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 512u;
        const size_t source = (SHARED_X || DN || DIRECT_X) ? m : size_t(order[m]) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + first;
        const auto mask = SHARED_X ? signs : (signs + size_t(experts[m]) * size_t(SIGN_STRIDE));
        const size_t base = size_t(tid) * 4u;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base));
        vec<X, 4> u4 = vec<X, 4>(0);
        if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + size_t(K) + base));
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_fwht128_reg(u, lane);
        alignas(16) threadgroup float tmp[512];
        *(threadgroup float4*)(tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 o0 = *(const threadgroup float4*)(tmp + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(tmp + 128u + lane * 4u);
        const float4 o2 = *(const threadgroup float4*)(tmp + 256u + lane * 4u);
        const float4 o3 = *(const threadgroup float4*)(tmp + 384u + lane * 4u);
        const float4 t0 = (sg & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 t1 = (sg & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 y4 = (sg & 2u) ? (t0 - t1) : (t0 + t1);
        trellis_quant_g128_simd(
            y4, lane,
            xq + m * size_t(K) + first + size_t(sg) * 128u,
            ascale + m * size_t(NG) + b * 4u + size_t(sg),
            gsum + m * size_t(NG) + b * 4u + size_t(sg));
    } else if constexpr (ROT == 1024) {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * 1024u;
        const size_t source = (SHARED_X || DN || DIRECT_X) ? m : size_t(order[m]) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + first;
        const auto mask = SHARED_X ? signs : (signs + size_t(experts[m]) * size_t(SIGN_STRIDE));
        const size_t base = size_t(tid) * 4u;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31u);
        const vec<X, 4> g4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base));
        vec<X, 4> u4 = vec<X, 4>(0);
        if constexpr (DN) u4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + size_t(K) + base));
        float u[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = DN ? trellis_swiglu(float(g4[c]), float(u4[c]), limit) : float(g4[c]);
            u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
        }
        trellis_fwht128_reg(u, lane);
        alignas(16) threadgroup float tmp[1024];
        *(threadgroup float4*)(tmp + base) = float4(u[0], u[1], u[2], u[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 o0 = *(const threadgroup float4*)(tmp + 0u * 128u + lane * 4u);
        const float4 o1 = *(const threadgroup float4*)(tmp + 1u * 128u + lane * 4u);
        const float4 o2 = *(const threadgroup float4*)(tmp + 2u * 128u + lane * 4u);
        const float4 o3 = *(const threadgroup float4*)(tmp + 3u * 128u + lane * 4u);
        const float4 o4 = *(const threadgroup float4*)(tmp + 4u * 128u + lane * 4u);
        const float4 o5 = *(const threadgroup float4*)(tmp + 5u * 128u + lane * 4u);
        const float4 o6 = *(const threadgroup float4*)(tmp + 6u * 128u + lane * 4u);
        const float4 o7 = *(const threadgroup float4*)(tmp + 7u * 128u + lane * 4u);
        const float4 a0 = (sg & 1u) ? (o0 - o1) : (o0 + o1);
        const float4 a1 = (sg & 1u) ? (o2 - o3) : (o2 + o3);
        const float4 a2 = (sg & 1u) ? (o4 - o5) : (o4 + o5);
        const float4 a3 = (sg & 1u) ? (o6 - o7) : (o6 + o7);
        const float4 b0 = (sg & 2u) ? (a0 - a1) : (a0 + a1);
        const float4 b1 = (sg & 2u) ? (a2 - a3) : (a2 + a3);
        const float4 y4 = (sg & 4u) ? (b0 - b1) : (b0 + b1);
        trellis_quant_g128_simd(
            y4, lane,
            xq + m * size_t(K) + first + size_t(sg) * 128u,
            ascale + m * size_t(NG) + b * 8u + size_t(sg),
            gsum + m * size_t(NG) + b * 8u + size_t(sg));
    } else {
        const size_t m = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                         size_t(threadgroup_position_in_grid.y);
        if (m >= size_t(rows)) return;
        const size_t b = size_t(threadgroup_position_in_grid.x);
        const size_t first = b * size_t(ROT);
        const size_t source = (SHARED_X || DN || DIRECT_X) ? m : size_t(order[m]) / size_t(TOPK);
        const device X* in = x + source * size_t(DN ? 2 * K : K) + first;
        const auto mask = SHARED_X ? signs : (signs + size_t(experts[m]) * size_t(SIGN_STRIDE));
        alignas(16) threadgroup float tmp[ROT];
        for (int i = tid; i < ROT; i += 256) {
            const float val = DN ? trellis_swiglu(float(in[i]), float(in[size_t(K) + size_t(i)]), limit) : float(in[i]);
            tmp[i] = with_sign(val, mask, int(first) + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 1; h < ROT; h <<= 1) {
            for (int p = tid; p < ROT / 2; p += 256) {
                const int i = (p / h) * (2 * h) + (p % h);
                const float a = tmp[i], b2 = tmp[i + h];
                tmp[i] = a + b2;
                tmp[i + h] = a - b2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        constexpr int G_PER_ROT = ROT / 128;
        for (int g_loc = int(sg); g_loc < G_PER_ROT; g_loc += 8) {
            const float4 y4 = *(const threadgroup float4*)(tmp + g_loc * 128 + int(lane) * 4);
            trellis_quant_g128_simd(
                y4, lane,
                xq + m * size_t(K) + first + size_t(g_loc) * 128u,
                ascale + m * size_t(NG) + b * size_t(G_PER_ROT) + size_t(g_loc),
                gsum + m * size_t(NG) + b * size_t(G_PER_ROT) + size_t(g_loc));
        }
    }
)metal";

inline constexpr auto prefill_int8_nax_header = R"metal(
template <int K, int W, int STEP, int FINE, int PAD_K, bool GROUPED = false>
inline void trellis_prefill_load_b_tile_i8(const device uint* w, int col, int k, int tid,
                                           threadgroup int8_t* b) {
    const int kc_tile = tid & 7;
    const int group = (tid >> 3) & 3;
    const int nr_tile = tid >> 5;
    const device uint4* wrow = (const device uint4*)w +
                               size_t(col / 16 + nr_tile) * size_t(K / 16) * size_t(W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE, GROUPED>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        threadgroup uint* dst = (threadgroup uint*)(b + (n_local_base + rl) * PAD_K + k_local_base);
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            dst[kq] = as_type<uint>(decode_quad<STEP, FINE>(words, rl * 4 + kq)) ^ 0x80808080u;
        }
    }
}
)metal";

// INT8xINT8 G128 NAX prefill kernel for BM in {64, 32} (8 simdgroups, 24.0 KB TG SRAM at BM=64).
inline constexpr auto prefill_int8_nax_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK_A = 64;
    constexpr int BK_B = 128;
    constexpr int PAD_K_A = BK_A + 16;
    constexpr int PAD_K_B = BK_B + 16;
    constexpr int NG = K / 128;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
    constexpr int BUCKET = BM == 64 ? 0 : 1;
    constexpr float centre_off = as_type<float>(uint(CENTRE_OFF_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const size_t tile_id = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                           size_t(threadgroup_position_in_grid.y);
    if (tile_id >= size_t(meta[BUCKET])) return;
    const device uint* tile_info = tiles + (size_t(meta[2 + BUCKET]) + tile_id) * 4u;
    const int tile_begin = int(tile_info[0]);
    const int expert = int(tile_info[1]);
    const int len = int(tile_info[2]);

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int col = int(threadgroup_position_in_grid.x) * BN;

    union alignas(16) PrefillInt8Smem {
        struct {
            int8_t a[BM * PAD_K_A];
            int8_t b[BN * PAD_K_B];
        } ab;
        float c[32 * BN];
    };
    static_assert(sizeof(PrefillInt8Smem) + BM * (2 * sizeof(float) + 2 * sizeof(uint)) <= 32512);
    threadgroup PrefillInt8Smem smem;
    threadgroup float row_scale[BM];
    threadgroup float row_gsum[BM];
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
    using InputA = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(PAD_K_A, BM), Strides{1, PAD_K_A});
    InputB tb(smem.ab.b, Extents(PAD_K_B, BN), Strides{1, PAD_K_B});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<64, SM>(0, 0));
    using SliceB = decltype(tb.template slice<64, SN>(0, 0));
    auto total = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = 0.0f;

    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * size_t(K / 16) * size_t(W));
    const int k_vec = tid & 3;
    const int mr = tid >> 2;

    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
        if (tid < BM) {
            float sc = 0.0f;
            float gs = 0.0f;
            if (tid < len) {
                const uint xrow = SHARED_X ? row_xidx[tid] : uint(tile_begin + tid);
                const size_t gidx = size_t(xrow) * size_t(NG) + size_t(g);
                sc = ascale[gidx];
                gs = gsum[gidx];
            }
            row_scale[tid] = sc;
            row_gsum[tid] = gs;
        }
        const int k = g * BK_B;
        trellis_prefill_load_b_tile_i8<K, W, STEP, FINE, PAD_K_B, GROUPED>(bank, col, k, tid, smem.ab.b);

        #pragma unroll
        for (int sub = 0; sub < BK_B; sub += BK_A) {
            if (mr < BM) {
                uint4 val = uint4(0u);
                if (mr < len) {
                    const uint xrow = SHARED_X ? row_xidx[mr] : uint(tile_begin + mr);
                    val = *(const device uint4*)(xq + size_t(xrow) * size_t(K) + size_t(k + sub + k_vec * 16));
                }
                *(threadgroup uint4*)(smem.ab.a + mr * PAD_K_A + k_vec * 16) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_m * SM < len) {
                auto a0 = ta.template slice<64, SM>(0, sg_m * SM);
                auto b0 = tb.template slice<64, SN>(sub, sg_n * SN);
                op.run(a0, b0, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_m * SM < len) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
                total[i] = total[i] + (float(acc[i]) * row_scale[m_loc] + centre_off * row_gsum[m_loc]);
            }
        }
        if (g + 1 < NG) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const auto expert_rs = rs + size_t(expert) * size_t(N);
    const auto expert_osign = osign + size_t(expert) * size_t(N / 32);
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
            trellis_store_bf16_quad((device bfloat*)y + size_t(orig) * size_t(N) + size_t(col + rb), zz);
        } else {
            const int slot = tile_begin + tile_r;
            *(device float4*)((device float*)y + size_t(slot) * size_t(N) + size_t(col + rb)) =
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
                const int mr_out = sg + 8 * r;
                emit_row(mr_out, phase * SM + mr_out);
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
            const int mr_out = sg + 8 * r;
            emit_row(mr_out, mr_out);
        }
    }
)metal";

// Paired gate+up+SwiGLU INT8xINT8 G128 NAX prefill kernel (BM_TILE=32, 8 simdgroups, 23.0 KB TG SRAM).
inline constexpr auto prefill_int8_nax_paired_gu_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BM_TILE = 32;
    constexpr int BN = 128;
    constexpr int BK_A = 128;
    constexpr int BK_B = 128;
    constexpr int PAD_K_A = BK_A + 16;
    constexpr int PAD_K_B = BK_B + 16;
    constexpr int NG = K / 128;
    constexpr int INTER = N / 2;
    constexpr int SM = 16;
    constexpr int SN = 32;
    constexpr int BUCKET = BM == 64 ? 0 : 1;
    constexpr float centre_off = as_type<float>(uint(CENTRE_OFF_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const size_t tile_id = size_t(threadgroup_position_in_grid.z) * size_t(threadgroups_per_grid.y) +
                           size_t(threadgroup_position_in_grid.y);
    if (tile_id >= size_t(meta[BUCKET])) return;
    const device uint* tile_info = tiles + (size_t(meta[2 + BUCKET]) + tile_id) * 4u;
    const int tile_begin = int(tile_info[0]);
    const int expert = int(tile_info[1]);
    const int len = int(tile_info[2]);

    const int gx = int(threadgroup_position_in_grid.x);
    const int n_blk = (BUCKET == 0) ? (gx >> 1) : gx;
    const int sub_m = (BUCKET == 0) ? (gx & 1) : 0;
    const int tile_begin_eff = tile_begin + sub_m * BM_TILE;
    const int len_eff = min(BM_TILE, max(0, len - sub_m * BM_TILE));
    if (len_eff <= 0) return;

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int col_g = n_blk * BN;
    const int col_u = col_g + INTER;

    union alignas(16) PrefillInt8PairedSmem {
        struct {
            int8_t a[BM_TILE * PAD_K_A];
            int8_t b[BN * PAD_K_B];
        } ab;
        float c[BM_TILE * BN];
    };
    static_assert(sizeof(PrefillInt8PairedSmem) + BM_TILE * (2 * sizeof(float) + 2 * sizeof(uint)) <= 32512);
    threadgroup PrefillInt8PairedSmem smem;
    threadgroup float row_scale[BM_TILE];
    threadgroup float row_gsum[BM_TILE];
    threadgroup uint row_xidx[BM_TILE];

    if constexpr (SHARED_X) {
        if (tid < BM_TILE) {
            uint xrow = 0u;
            if (tid < len_eff) {
                xrow = order[tile_begin_eff + tid] / uint(TOPK);
            }
            row_xidx[tid] = xrow;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup int8_t, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    InputA ta(smem.ab.a, Extents(PAD_K_A, BM_TILE), Strides{1, PAD_K_A});
    InputB tb(smem.ab.b, Extents(PAD_K_B, BN), Strides{1, PAD_K_B});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SM, SN, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<64, SM>(0, 0));
    using SliceB = decltype(tb.template slice<64, SN>(0, 0));
    auto total_g = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto total_u = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, int32_t>();
    #pragma unroll
    for (uint16_t i = 0; i < total_g.get_capacity(); ++i) {
        total_g[i] = 0.0f;
        total_u[i] = 0.0f;
    }

    const device uint* bank = w + size_t(expert) * (size_t(N / 16) * size_t(K / 16) * size_t(W));
    const int a_kvec = tid & 7;
    const int a_mr = tid >> 3;

    for (int g = 0; g < NG; ++g) {
        if (tid < BM_TILE) {
            float sc = 0.0f;
            float gs = 0.0f;
            if (tid < len_eff) {
                const uint xrow = SHARED_X ? row_xidx[tid] : uint(tile_begin_eff + tid);
                const size_t gidx = size_t(xrow) * size_t(NG) + size_t(g);
                sc = ascale[gidx];
                gs = gsum[gidx];
            }
            row_scale[tid] = sc;
            row_gsum[tid] = gs;
        }
        const int k = g * BK_B;
        {
            uint4 val = uint4(0u);
            if (a_mr < len_eff) {
                const uint xrow = SHARED_X ? row_xidx[a_mr] : uint(tile_begin_eff + a_mr);
                val = *(const device uint4*)(xq + size_t(xrow) * size_t(K) + size_t(k + a_kvec * 16));
            }
            *(threadgroup uint4*)(smem.ab.a + a_mr * PAD_K_A + a_kvec * 16) = val;
        }
        trellis_prefill_load_b_tile_i8<K, W, STEP, FINE, PAD_K_B, GROUPED>(bank, col_g, k, tid, smem.ab.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_m * SM < len_eff) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
            auto a0 = ta.template slice<64, SM>(0, sg_m * SM);
            auto b0 = tb.template slice<64, SN>(0, sg_n * SN);
            op.run(a0, b0, acc);
            auto a1 = ta.template slice<64, SM>(64, sg_m * SM);
            auto b1 = tb.template slice<64, SN>(64, sg_n * SN);
            op.run(a1, b1, acc);
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
                total_g[i] = total_g[i] + (float(acc[i]) * row_scale[m_loc] + centre_off * row_gsum[m_loc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        trellis_prefill_load_b_tile_i8<K, W, STEP, FINE, PAD_K_B, GROUPED>(bank, col_u, k, tid, smem.ab.b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_m * SM < len_eff) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
            auto a0 = ta.template slice<64, SM>(0, sg_m * SM);
            auto b0 = tb.template slice<64, SN>(0, sg_n * SN);
            op.run(a0, b0, acc);
            auto a1 = ta.template slice<64, SM>(64, sg_m * SM);
            auto b1 = tb.template slice<64, SN>(64, sg_n * SN);
            op.run(a1, b1, acc);
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const int m_loc = sg_m * SM + int(acc.get_multidimensional_index(i)[1]);
                total_u[i] = total_u[i] + (float(acc[i]) * row_scale[m_loc] + centre_off * row_gsum[m_loc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const auto expert_rs = rs + size_t(expert) * size_t(N);
    const auto expert_osign = osign + size_t(expert) * size_t(N / 32);
    const int rb = 4 * int(lane);

    Output out(smem.c, Extents(BN, BM_TILE), Strides{1, BN});
    if (sg_m * SM < len_eff) {
        total_g.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_save[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int mr_out = sg + 8 * r;
        if (mr_out < len_eff) {
            trellis_exact_fwht128_row(
                smem.c + mr_out * BN, expert_rs, rs_scale, expert_osign, col_g, lane, g_save[r]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_m * SM < len_eff) {
        total_u.store(out.template slice<SN, SM>(sg_n * SN, sg_m * SM));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float swiglu_lim = limit;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int mr_out = sg + 8 * r;
        if (mr_out < len_eff) {
            float uu[4];
            trellis_exact_fwht128_row(
                smem.c + mr_out * BN, expert_rs, rs_scale, expert_osign, col_u, lane, uu);
            float act4[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                act4[q] = trellis_swiglu(g_save[r][q], uu[q], swiglu_lim);
            }
            const int slot = tile_begin_eff + mr_out;
            *(device float4*)((device float*)y + size_t(slot) * size_t(INTER) + size_t(col_g + rb)) =
                float4(act4[0], act4[1], act4[2], act4[3]);
        }
    }
)metal";

inline bool valid_rot_int8(int rot) {
    return rot == 128 || rot == 256 || rot == 512 || rot == 1024 || rot == 2048 || rot == 4096;
}

inline std::vector<Array> rotate_quant_g128(const TrellisLinearEntry& tr, const Array& x,
                                            const Routes& routes, bool shared_x, bool dn,
                                            int sign_stride, float limit, bool direct_x = false) {
    const int rows = shared_x ? x.shape(0) : routes.experts.shape(0);
    if (rows == 0) {
        return {mx::zeros({0, tr.k}, mx::int8),
                mx::zeros({0, tr.k / 128}, mx::float32),
                mx::zeros({0, tr.k / 128}, mx::float32)};
    }
    static const auto kernel = vf::metal_kernel(
        "trellis_moe_rotate_quant_g128",
        {"x", "signs", "rows", "experts", "order", "limit"},
        {"xq", "ascale", "gsum"},
        rotate_quant_g128_source,
        std::string(trellis::signs_header) + activation_header + rotate_quant_g128_header);
    std::tuple<int, int, int> grid;
    std::tuple<int, int, int> tgroup;
    if (tr.rot_in == 128 || tr.rot_in == 256) {
        const size_t per_tg = tr.rot_in == 128 ? 8u : 4u;
        const size_t total_blocks = size_t(rows) * size_t(tr.k / tr.rot_in);
        const size_t total_tgs = (total_blocks + per_tg - 1u) / per_tg;
        constexpr size_t max_x_tgs = 32768u;
        const int gx_tgs = total_tgs > max_x_tgs ? int(max_x_tgs) : int(total_tgs);
        const int gy_tgs = total_tgs > max_x_tgs ? int((total_tgs + max_x_tgs - 1u) / max_x_tgs) : 1;
        grid = {256 * gx_tgs, gy_tgs, 1};
        tgroup = {256, 1, 1};
    } else {
        const int tg = tr.rot_in == 512 ? 128 : 256;
        constexpr int max_y = 32768;
        const int gy = std::min(rows, max_y);
        const int gz = (rows + gy - 1) / gy;
        grid = {tg * (tr.k / tr.rot_in), gy, gz};
        tgroup = {tg, 1, 1};
    }
    return kernel(
        {x, tr.isign, Array(rows), routes.experts, routes.order, Array(limit)},
        {{rows, tr.k}, {rows, tr.k / 128}, {rows, tr.k / 128}},
        {mx::int8, mx::float32, mx::float32},
        grid, tgroup,
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in},
         {"SHARED_X", shared_x}, {"DN", dn}, {"DIRECT_X", direct_x}, {"TOPK", routes.topk},
         {"SIGN_STRIDE", sign_stride}},
        std::nullopt, false, mx::Device::gpu);
}

class PrefillInt8NaxPrimitive : public mx::Primitive {
public:
    PrefillInt8NaxPrimitive(mx::Stream stream, int n, int k, TrellisCode code, int rot_in, int topk,
                            bool shared_x, bool dn, bool grouped, int routes, std::array<int, 2> max_tiles,
                            bool paired_gu = false, float limit = 0.0f)
        : Primitive(stream), n_(n), k_(k), code_(code), rot_in_(rot_in), topk_(topk),
          shared_x_(shared_x), dn_(dn), grouped_(grouped), routes_(routes), max_tiles_(max_tiles),
          paired_gu_(paired_gu && !dn && (n % 256 == 0)), limit_(limit) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("trellis moe INT8 NAX prefill requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d);
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        for (int b = 0; b < 2; ++b) {
            if (max_tiles_[b] == 0) continue;
            constexpr int threads = trellis::nax_threads;
            auto* pso = d.get_kernel("trellis_moe_prefill_int8_nax_bm" + std::to_string(bucket_rows[b]), lib);
            if (pso->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(threads)) {
                throw std::runtime_error("trellis_moe_prefill_int8_nax: pipeline maxTotalThreadsPerThreadgroup is below 256");
            }
            encoder.set_compute_pipeline_state(pso);
            for (int i = 0; i < static_cast<int>(inputs.size()); ++i) encoder.set_input_array(inputs[i], i);
            encoder.set_output_array(outputs[0], static_cast<int>(inputs.size()));
            if (paired_gu_) {
                encoder.set_bytes(limit_, static_cast<int>(inputs.size()) + 1);
            }
            constexpr int max_y_tiles = 32768;
            const int y_tiles = std::min(max_tiles_[b], max_y_tiles);
            const int z_tiles = (max_tiles_[b] + y_tiles - 1) / y_tiles;
            const int x_tgs = paired_gu_ ? ((n_ / 256) * (b == 0 ? 2 : 1)) : (n_ / 128);
            encoder.dispatch_threadgroups(MTL::Size(x_tgs, y_tiles, z_tiles), MTL::Size(threads, 1, 1));
        }
    }

    DEFINE_NAME(TrellisMoePrefillInt8Nax)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>&) override {
        return {{routes_, paired_gu_ ? (n_ / 2) : n_}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const PrefillInt8NaxPrimitive&>(other);
        return n_ == rhs.n_ && k_ == rhs.k_ && code_ == rhs.code_ && rot_in_ == rhs.rot_in_ &&
               topk_ == rhs.topk_ && shared_x_ == rhs.shared_x_ && dn_ == rhs.dn_ &&
               grouped_ == rhs.grouped_ && routes_ == rhs.routes_ && max_tiles_ == rhs.max_tiles_ &&
               paired_gu_ == rhs.paired_gu_ &&
               (!paired_gu_ || std::bit_cast<uint32_t>(limit_) == std::bit_cast<uint32_t>(rhs.limit_));
    }

private:
    MTL::Library* library(mx::metal::Device& device) const {
        const int w = static_cast<int>(code_);
        const std::string name = std::string("vf_trellis_moe_prefill_int8_nax_") +
                                 (paired_gu_ ? "p" : (dn_ ? "d" : "g")) +
                                 (shared_x_ ? "s" : "r") + "_n" + std::to_string(n_) +
                                 "_k" + std::to_string(k_) + "_w" + std::to_string(w) +
                                 "_r" + std::to_string(rot_in_) + "_t" + std::to_string(topk_) +
                                 (grouped_ ? "_grouped" : "");
        return device.get_library(name, [&] {
            const auto spec = trellis::parameters(code_);
            const float centre_off = 128.0f - spec.centre;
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
            if (paired_gu_) src += activation_header;
            src += prefill_int8_nax_header;
            src += "constexpr constant int N = " + std::to_string(n_) + ";\n"
                   "constexpr constant int K = " + std::to_string(k_) + ";\n"
                   "constexpr constant int W = " + std::to_string(w) + ";\n"
                   "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                   "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                   "constexpr constant int TOPK = " + std::to_string(topk_) + ";\n"
                   "constexpr constant bool SHARED_X = " + (shared_x_ ? "true" : "false") + ";\n"
                   "constexpr constant bool DN = " + (dn_ ? "true" : "false") + ";\n"
                   "constexpr constant bool GROUPED = " + (grouped_ ? "true" : "false") + ";\n"
                   "constexpr constant int CENTRE_OFF_BITS = " +
                   std::to_string(std::bit_cast<int>(centre_off)) + ";\n"
                   "constexpr constant int RS_SCALE_BITS = " +
                   std::to_string(std::bit_cast<int>(rs_scale)) + ";\n";
            for (const int bm : bucket_rows) {
                src += "[[kernel]] void trellis_moe_prefill_int8_nax_bm" + std::to_string(bm) + R"metal((
    const device uint* w [[buffer(0)]],
    const device int8_t* xq [[buffer(1)]],
    const device float* ascale [[buffer(2)]],
    const device float* gsum [[buffer(3)]],
    const device float* rs [[buffer(4)]],
    const device uint* osign [[buffer(5)]],
    const device uint* tiles [[buffer(6)]],
    const device uint* meta [[buffer(7)]],
    const device uint* order [[buffer(8)]],
    const device float* route_w [[buffer(9)]],
    device uchar* y [[buffer(10)]],)metal";
                if (paired_gu_) {
                    src += "\n    constant float& limit [[buffer(11)]],";
                }
                src += R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = )metal" + std::to_string(bm) + ";\n";
                src += "{\n";
                src += paired_gu_ ? prefill_int8_nax_paired_gu_source : prefill_int8_nax_source;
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
    bool paired_gu_;
    float limit_;
};

inline bool prefill_int8_supported(const TrellisExpertBank& bank,
                                   bool dn_int8 = prefill_int8_dn_enabled()) {
    const bool dn_rot_ok = dn_int8
        ? (bank.dn.k % 128 == 0 && valid_rot_int8(bank.dn.rot_in))
        : (bank.dn.rot_in >= 128 &&
           bank.dn.rot_in <= 8192 &&
           (bank.dn.rot_in & (bank.dn.rot_in - 1)) == 0);
    return mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available() &&
           trellis::prefill_tile_aligned(bank.gu) &&
           trellis::prefill_tile_aligned(bank.dn) &&
           bank.gu.k % 128 == 0 &&
           valid_rot_int8(bank.gu.rot_in) &&
           bank.gu.k % bank.gu.rot_in == 0 &&
           dn_rot_ok &&
           bank.dn.k % bank.dn.rot_in == 0;
}

inline Array prefill_tiles_int8_nax(const TrellisLinearEntry& tr, const std::vector<Array>& quantized,
                                    const Routes& routes, const BucketTiles& tiles,
                                    bool shared_x, bool dn, bool paired_gu = false, float limit = 0.0f) {
    const int total_routes = routes.experts.shape(0);
    const bool use_paired = paired_gu && !dn && (tr.n % 256 == 0);
    const int out_n = use_paired ? (tr.n / 2) : tr.n;
    return Array(
        {total_routes, out_n}, dn ? mx::bfloat16 : mx::float32,
        std::make_shared<PrefillInt8NaxPrimitive>(
            mx::to_stream(mx::Device::gpu), tr.n, tr.k, tr.code, tr.rot_in, routes.topk, shared_x, dn,
            tr.grouped_words, total_routes, std::array<int, 2>{tiles.max_tiles[0], tiles.max_tiles[1]},
            use_paired, limit),
        {tr.words, quantized[0], quantized[1], quantized[2], tr.rscale, tr.osign, tiles.tiles,
         tiles.meta, routes.order, routes.weights});
}

inline Array trellis_moe_prefill_int8_nax(const TrellisExpertBank& bank, const Array& x,
                                          const Array& ids, const Array& weights, float limit) {
    const int rows = x.shape(0);
    if (rows == 0) return mx::zeros({0, bank.hidden}, mx::bfloat16);
    const bool use_dn_int8 = prefill_int8_dn_enabled();
    if (!prefill_int8_enabled() || !prefill_int8_supported(bank, use_dn_int8)) {
        if (mx::default_device() == mx::Device::gpu &&
            mx::metal::is_nax_available() &&
            trellis::prefill_tile_aligned(bank.gu) &&
            trellis::prefill_tile_aligned(bank.dn)) {
            return trellis_moe_prefill_nax(bank, x, ids, weights, limit);
        }
        return trellis_moe_decode(bank, x, ids, weights, limit);
    }
    auto x_in = mx::contiguous(x);
    auto flat_ids = mx::contiguous(mx::reshape(ids, {-1}));
    auto flat_weights = mx::contiguous(mx::astype(mx::reshape(weights, {-1}), mx::float32));
    const int topk = ids.shape(1);
    const int total_routes = flat_ids.shape(0);
    if (total_routes == 0) return mx::zeros({0, bank.hidden}, mx::bfloat16);
    auto routed = sort_and_bucket_tiles(
        flat_ids, bank.num_experts, total_routes > 256, /*trusted_bounds=*/true);
    const Routes routes{std::move(routed.sorted_experts), std::move(routed.order), std::move(flat_weights), topk};
    const auto& tiles = routed.tiles;
    const auto xq_gu = rotate_quant_g128(
        bank.gu, x_in, routes, bank.shared_gu_isign, false, bank.hidden / 32, limit);
    const bool use_paired = prefill_int8_paired_gu_enabled() &&
                            bank.gu.n == 2 * bank.inter &&
                            (bank.gu.n % 256 == 0);
    auto out = [&]() -> Array {
        if (use_dn_int8) {
            std::vector<Array> xq_dn;
            if (use_paired) {
                const auto act = prefill_tiles_int8_nax(
                    bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false, /*paired_gu=*/true, limit);
                xq_dn = rotate_quant_g128(
                    bank.dn, act, routes, false, false, bank.inter / 32, 0.0f, /*direct_x=*/true);
                ++prefill_int8_paired_gu_calls;
            } else {
                const auto gu = prefill_tiles_int8_nax(bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false);
                xq_dn = rotate_quant_g128(
                    bank.dn, gu, routes, false, true, bank.inter / 32, limit);
            }
            return prefill_tiles_int8_nax(bank.dn, xq_dn, routes, tiles, false, true);
        }
        std::vector<Array> activated;
        if (use_paired) {
            const auto act = prefill_tiles_int8_nax(
                bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false, /*paired_gu=*/true, limit);
            activated = rotate(
                bank.dn, act, routes, /*dn=*/false, /*ordered_x=*/true, bank.inter / 32, 0.0f, /*direct_x=*/true);
            ++prefill_int8_paired_gu_calls;
        } else {
            const auto gu = prefill_tiles_int8_nax(bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false);
            activated = rotate(
                bank.dn, gu, routes, /*dn=*/true, /*ordered_x=*/true, bank.inter / 32, limit, /*direct_x=*/false);
        }
        auto y = prefill_tiles_nax(bank.dn, activated, routes, tiles, false, true);
        ++prefill_int8_gu_only_calls;
        return y;
    }();
    ++prefill_int8_calls;
    return out;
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
        const bool use_int8 = prefill_int8_active && prefill_int8_enabled() && prefill_int8_supported(bank);
        auto out = use_int8
            ? trellis_moe_prefill_int8_nax(bank, x, ids, weights, limit)
            : trellis_moe_prefill_nax(bank, x, ids, weights, limit);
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

struct FoldedHcInput {
    const Array* residual = nullptr;
    const Array* post = nullptr;
    const Array* comb = nullptr;
};

struct FoldedSpec {
    int hidden;
    int inter_routed;
    int inter_shared;
    int num_experts;
    int topk;
    TrellisCode gu_code;
    TrellisCode dn_code;
    int rot_gu;
    int rot_dn;
    int rot_sh13;
    int rot_sh2;
    int parts_gu;
    int parts_dn;
    bool grouped_gu;
    bool grouped_dn;
    bool shared_gu_isign;
    bool same_sh13_isign;
    bool hc_enabled;
    bool unified_wave24;

    bool operator==(const FoldedSpec&) const = default;
};

// Folds the shared T6 projections, the routed MoE union projections, the routed and
// shared FP32 reduction, and the optional four-stream residual update into a five-wave
// Metal pipeline on one command encoder. Concurrent waves split into modular Metal
// libraries keyed by their individual projection parameters, and route_mode runs as a
// uniform scalar so single-row prefill or decode warms multi-row verification too.
class TrellisFoldedMoEPrimitive : public mx::Primitive {
public:
    TrellisFoldedMoEPrimitive(mx::Stream stream, FoldedSpec spec, int rows, int route_mode, float swiglu_limit)
        : Primitive(stream), spec_(spec), rows_(rows), route_mode_(route_mode), swiglu_limit_(swiglu_limit) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("trellis folded MoE decode requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* core_lib = build_core_library(d, spec_);
        MTL::Library* unified_lib = nullptr;
        MTL::Library* t6_lib = nullptr;
        MTL::Library* gu_lib = nullptr;
        MTL::Library* dn_lib = nullptr;
        if (spec_.unified_wave24) {
            unified_lib = build_unified_library(d, spec_);
        } else {
            t6_lib = build_t6_library(d, spec_);
            gu_lib = build_routed_part_library(
                d, false, 2 * spec_.inter_routed, spec_.hidden, spec_.topk,
                spec_.gu_code, spec_.rot_gu, spec_.parts_gu, spec_.grouped_gu, spec_.shared_gu_isign);
            dn_lib = build_routed_part_library(
                d, true, spec_.hidden, spec_.inter_routed, spec_.topk,
                spec_.dn_code, spec_.rot_dn, spec_.parts_dn, spec_.grouped_dn, false);
        }

        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

        auto alloc_temp = [&](mx::Shape shape, mx::Dtype dtype) {
            Array arr(std::move(shape), dtype, nullptr, {});
            arr.set_data(mx::allocator::malloc(arr.nbytes()));
            encoder.add_temporary(arr);
            return arr;
        };

        const int H = spec_.hidden;
        const int IR = spec_.inter_routed;
        const int IS = spec_.inter_shared;
        const int total_routes = rows_ * spec_.topk;
        const int xg_gu = trellis::rotation_group(spec_.rot_gu);
        const int xg_dn = trellis::rotation_group(spec_.rot_dn);
        const int xg_sh13 = trellis::rotation_group(spec_.rot_sh13);
        const int xg_sh2 = trellis::rotation_group(spec_.rot_sh2);
        const int s_gu = H / xg_gu;
        const int s_dn = IR / xg_dn;
        const int s_sh13 = H / xg_sh13;
        const int s_sh2 = IS / xg_sh2;
        const int gu_slots = (spec_.parts_gu == 1) ? 1 : s_gu;
        const int dn_slots = (spec_.parts_dn == 1) ? 1 : s_dn;
        const int gu_x_rows = spec_.shared_gu_isign ? rows_ : total_routes;
        const int u_cap = (route_mode_ == 0)
            ? total_routes
            : std::min(total_routes, spec_.num_experts);

        Array xh_gu = alloc_temp({gu_x_rows, H}, mx::float16);
        Array xs_gu = alloc_temp({gu_x_rows, s_gu}, mx::float32);
        Array xh_sh1 = alloc_temp({rows_, H}, mx::float16);
        Array xs_sh1 = alloc_temp({rows_, s_sh13}, mx::float32);
        Array xh_sh3(0.0f);
        Array xs_sh3(0.0f);
        if (!spec_.same_sh13_isign) {
            xh_sh3 = alloc_temp({rows_, H}, mx::float16);
            xs_sh3 = alloc_temp({rows_, s_sh13}, mx::float32);
        }
        Array table(0.0f);
        Array route_hits(0.0f);
        if (route_mode_ == 1) {
            table = alloc_temp({total_routes, dsv41::moe_fused::kMaxTableStride}, mx::uint32);
        } else if (route_mode_ == 2) {
            table = alloc_temp({u_cap, 3}, mx::uint32);
            route_hits = alloc_temp({std::max(total_routes, 8)}, mx::uint32);
        }
        const Array& route_table_in = (route_mode_ == 0) ? inputs[1] : table;
        const Array& route_hits_in = (route_mode_ == 0)
            ? inputs[1]
            : ((route_mode_ == 1) ? table : route_hits);

        Array gu_partial = alloc_temp({total_routes * gu_slots, 2 * IR}, mx::float32);
        Array partial_sh13 = alloc_temp({2 * s_sh13, rows_, IS}, mx::float32);
        Array xh_dn = alloc_temp({total_routes, IR}, mx::float16);
        Array xs_dn = alloc_temp({total_routes, s_dn}, mx::float32);
        Array xh_sh2 = alloc_temp({rows_, IS}, mx::float16);
        Array xs_sh2 = alloc_temp({rows_, s_sh2}, mx::float32);
        Array dn_partial = (spec_.parts_dn == 1)
            ? alloc_temp({total_routes, H}, mx::bfloat16)
            : alloc_temp({total_routes * dn_slots, H}, mx::float32);
        Array partial_sh2 = alloc_temp({s_sh2, rows_, H}, mx::float32);

        auto check_pso = [](MTL::ComputePipelineState* pso, size_t req_threads, const char* label) {
            if (pso->maxTotalThreadsPerThreadgroup() < req_threads) {
                throw std::runtime_error(
                    std::string(label) + ": pipeline maxTotalThreadsPerThreadgroup is too small");
            }
        };

        {
            auto* pso = d.get_kernel("trellis_fold_wave1_prep", core_lib);
            check_pso(pso, 256, "trellis_fold_wave1_prep");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[0], idx++);
            encoder.set_input_array(inputs[1], idx++);
            encoder.set_input_array(inputs[5], idx++);
            encoder.set_input_array(inputs[13], idx++);
            encoder.set_input_array(inputs[17], idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(route_mode_, idx++);
            encoder.set_output_array(xh_gu, idx++);
            encoder.set_output_array(xs_gu, idx++);
            encoder.set_output_array(xh_sh1, idx++);
            encoder.set_output_array(xs_sh1, idx++);
            if (!spec_.same_sh13_isign) {
                encoder.set_output_array(xh_sh3, idx++);
                encoder.set_output_array(xs_sh3, idx++);
            }
            if (route_mode_ == 0) {
                encoder.set_input_array(inputs[1], idx++);
                encoder.set_input_array(inputs[1], idx++);
            } else if (route_mode_ == 1) {
                encoder.set_output_array(table, idx++);
                encoder.set_output_array(table, idx++);
            } else {
                encoder.set_output_array(table, idx++);
                encoder.set_output_array(route_hits, idx++);
            }

            const int n_union_tgs = (route_mode_ == 0) ? 0 : 1;
            const int gu_blocks = gu_x_rows * (H / spec_.rot_gu);
            const int n_gu_tgs = (spec_.rot_gu >= 512) ? ((gu_blocks + 1) / 2) : ((gu_blocks + 7) / 8);
            const int sh_rows = spec_.same_sh13_isign ? rows_ : (2 * rows_);
            const int sh_blocks = sh_rows * (H / spec_.rot_sh13);
            const int n_sh_tgs = (spec_.rot_sh13 >= 512) ? ((sh_blocks + 1) / 2) : ((sh_blocks + 7) / 8);
            encoder.dispatch_threadgroups(MTL::Size(n_union_tgs + n_gu_tgs + n_sh_tgs, 1, 1),
                                          MTL::Size(256, 1, 1));
        }

        const int t6_up_tgs = 2 * (IS / 64) * s_sh13;
        const int t3_up_nx = (2 * IR) / 128;
        if (spec_.unified_wave24) {
            auto* pso = d.get_kernel("trellis_fold_wave2_unified", unified_lib);
            check_pso(pso, 128, "trellis_fold_wave2_unified");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[11], idx++);
            encoder.set_input_array(inputs[15], idx++);
            encoder.set_input_array(xh_sh1, idx++);
            encoder.set_input_array(xs_sh1, idx++);
            if (!spec_.same_sh13_isign) {
                encoder.set_input_array(xh_sh3, idx++);
                encoder.set_input_array(xs_sh3, idx++);
            }
            encoder.set_input_array(inputs[3], idx++);
            encoder.set_input_array(xh_gu, idx++);
            encoder.set_input_array(xs_gu, idx++);
            encoder.set_input_array(inputs[4], idx++);
            encoder.set_input_array(inputs[6], idx++);
            encoder.set_input_array(route_table_in, idx++);
            encoder.set_input_array(route_hits_in, idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(u_cap, idx++);
            encoder.set_bytes(route_mode_, idx++);
            encoder.set_output_array(partial_sh13, idx++);
            encoder.set_output_array(gu_partial, idx++);
            const int total_tgs = t6_up_tgs + t3_up_nx * u_cap * spec_.parts_gu;
            encoder.dispatch_threadgroups(MTL::Size(total_tgs, 1, 1), MTL::Size(128, 1, 1));
        } else {
            auto concurrent = encoder.start_concurrent();
            {
                auto* pso_t3 = d.get_kernel("trellis_fold_wave2_t3", gu_lib);
                check_pso(pso_t3, 128, "trellis_fold_wave2_t3");
                encoder.set_compute_pipeline_state(pso_t3);
                int idx = 0;
                encoder.set_input_array(inputs[3], idx++);
                encoder.set_input_array(xh_gu, idx++);
                encoder.set_input_array(xs_gu, idx++);
                encoder.set_input_array(inputs[4], idx++);
                encoder.set_input_array(inputs[6], idx++);
                encoder.set_input_array(route_table_in, idx++);
                encoder.set_input_array(route_hits_in, idx++);
                encoder.set_bytes(route_mode_, idx++);
                encoder.set_output_array(gu_partial, idx++);
                encoder.dispatch_threadgroups(MTL::Size(t3_up_nx, spec_.parts_gu, u_cap),
                                              MTL::Size(128, 1, 1));
            }
            {
                auto* pso_t6 = d.get_kernel("trellis_fold_wave2_t6", t6_lib);
                check_pso(pso_t6, 128, "trellis_fold_wave2_t6");
                encoder.set_compute_pipeline_state(pso_t6);
                int idx = 0;
                encoder.set_input_array(inputs[11], idx++);
                encoder.set_input_array(inputs[15], idx++);
                encoder.set_input_array(xh_sh1, idx++);
                encoder.set_input_array(xs_sh1, idx++);
                if (!spec_.same_sh13_isign) {
                    encoder.set_input_array(xh_sh3, idx++);
                    encoder.set_input_array(xs_sh3, idx++);
                }
                encoder.set_bytes(rows_, idx++);
                encoder.set_output_array(partial_sh13, idx++);
                encoder.dispatch_threadgroups(MTL::Size(t6_up_tgs, 1, 1), MTL::Size(128, 1, 1));
            }
        }

        {
            auto* pso = d.get_kernel("trellis_fold_wave3_mid", core_lib);
            check_pso(pso, 256, "trellis_fold_wave3_mid");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(gu_partial, idx++);
            encoder.set_input_array(inputs[4], idx++);
            encoder.set_input_array(inputs[6], idx++);
            encoder.set_input_array(inputs[9], idx++);
            encoder.set_input_array(inputs[1], idx++);
            encoder.set_input_array(partial_sh13, idx++);
            encoder.set_input_array(inputs[12], idx++);
            encoder.set_input_array(inputs[14], idx++);
            encoder.set_input_array(inputs[16], idx++);
            encoder.set_input_array(inputs[18], idx++);
            encoder.set_input_array(inputs[21], idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(swiglu_limit_, idx++);
            encoder.set_output_array(xh_dn, idx++);
            encoder.set_output_array(xs_dn, idx++);
            encoder.set_output_array(xh_sh2, idx++);
            encoder.set_output_array(xs_sh2, idx++);

            const int dn_blocks = total_routes * (IR / spec_.rot_dn);
            const int per_tg_dn = 512 / spec_.rot_dn;
            const int n_routed_tgs = (dn_blocks + per_tg_dn - 1) / per_tg_dn;
            const int sh2_blocks = rows_ * (IS / spec_.rot_sh2);
            const int per_tg_sh2 = 512 / spec_.rot_sh2;
            const int n_shared_tgs = (sh2_blocks + per_tg_sh2 - 1) / per_tg_sh2;
            encoder.dispatch_threadgroups(MTL::Size(n_routed_tgs + n_shared_tgs, 1, 1),
                                          MTL::Size(256, 1, 1));
        }

        const int t6_dn_tgs = (H / 64) * s_sh2;
        const int t3_dn_nx = H / 128;
        if (spec_.unified_wave24) {
            auto* pso = d.get_kernel("trellis_fold_wave4_unified", unified_lib);
            check_pso(pso, 128, "trellis_fold_wave4_unified");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[19], idx++);
            encoder.set_input_array(xh_sh2, idx++);
            encoder.set_input_array(xs_sh2, idx++);
            encoder.set_input_array(inputs[7], idx++);
            encoder.set_input_array(xh_dn, idx++);
            encoder.set_input_array(xs_dn, idx++);
            encoder.set_input_array(inputs[8], idx++);
            encoder.set_input_array(inputs[10], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(route_table_in, idx++);
            encoder.set_input_array(route_hits_in, idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(u_cap, idx++);
            encoder.set_bytes(route_mode_, idx++);
            encoder.set_output_array(partial_sh2, idx++);
            encoder.set_output_array(dn_partial, idx++);
            const int total_tgs = t6_dn_tgs + t3_dn_nx * u_cap * spec_.parts_dn;
            encoder.dispatch_threadgroups(MTL::Size(total_tgs, 1, 1), MTL::Size(128, 1, 1));
        } else {
            auto concurrent = encoder.start_concurrent();
            {
                auto* pso_t3 = d.get_kernel("trellis_fold_wave4_t3", dn_lib);
                check_pso(pso_t3, 128, "trellis_fold_wave4_t3");
                encoder.set_compute_pipeline_state(pso_t3);
                int idx = 0;
                encoder.set_input_array(inputs[7], idx++);
                encoder.set_input_array(xh_dn, idx++);
                encoder.set_input_array(xs_dn, idx++);
                encoder.set_input_array(inputs[8], idx++);
                encoder.set_input_array(inputs[10], idx++);
                encoder.set_input_array(inputs[2], idx++);
                encoder.set_input_array(route_table_in, idx++);
                encoder.set_input_array(route_hits_in, idx++);
                encoder.set_bytes(route_mode_, idx++);
                encoder.set_output_array(dn_partial, idx++);
                encoder.dispatch_threadgroups(MTL::Size(t3_dn_nx, spec_.parts_dn, u_cap),
                                              MTL::Size(128, 1, 1));
            }
            {
                auto* pso_t6 = d.get_kernel("trellis_fold_wave4_t6", t6_lib);
                check_pso(pso_t6, 128, "trellis_fold_wave4_t6");
                encoder.set_compute_pipeline_state(pso_t6);
                int idx = 0;
                encoder.set_input_array(inputs[19], idx++);
                encoder.set_input_array(xh_sh2, idx++);
                encoder.set_input_array(xs_sh2, idx++);
                encoder.set_bytes(rows_, idx++);
                encoder.set_output_array(partial_sh2, idx++);
                encoder.dispatch_threadgroups(MTL::Size(t6_dn_tgs, 1, 1), MTL::Size(128, 1, 1));
            }
        }

        {
            const size_t wave5_threads = (spec_.parts_dn == 1) ? 128u : 256u;
            auto* pso = d.get_kernel("trellis_fold_wave5_epilogue", core_lib);
            check_pso(pso, wave5_threads, "trellis_fold_wave5_epilogue");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(dn_partial, idx++);
            encoder.set_input_array(inputs[8], idx++);
            encoder.set_input_array(inputs[10], idx++);
            encoder.set_input_array(inputs[1], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(partial_sh2, idx++);
            encoder.set_input_array(inputs[20], idx++);
            encoder.set_input_array(inputs[22], idx++);
            encoder.set_bytes(rows_, idx++);
            if (spec_.hc_enabled) {
                encoder.set_input_array(inputs[23], idx++);
                encoder.set_input_array(inputs[24], idx++);
                encoder.set_input_array(inputs[25], idx++);
            }
            encoder.set_output_array(outputs[0], idx++);
            encoder.dispatch_threadgroups(MTL::Size(H / 128, rows_, 1),
                                          MTL::Size(wave5_threads, 1, 1));
        }
    }

    DEFINE_NAME(TrellisFoldedMoE)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>&) override {
        if (spec_.hc_enabled) {
            return {{rows_, 4, spec_.hidden}};
        }
        return {{rows_, spec_.hidden}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const TrellisFoldedMoEPrimitive&>(other);
        return spec_ == rhs.spec_ && rows_ == rhs.rows_ && route_mode_ == rhs.route_mode_ &&
               std::bit_cast<uint32_t>(swiglu_limit_) == std::bit_cast<uint32_t>(rhs.swiglu_limit_);
    }

private:
    static inline constexpr auto fold_fwht128_helper_metal = R"metal(
inline uint4 trellis_load_half8_bits(const device half* p) { return *(const device uint4*)p; }

inline void trellis_store_bf16_quad(device bfloat* dst, const thread float* zz) {
    device uint* o = (device uint*)dst;
    o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
    o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
}

template <typename Scale, typename Signs>
inline void trellis_exact_fwht128_row(const threadgroup float* smem_row,
                                      Scale rs, float rs_scale,
                                      Signs osign, int col, uint lane,
                                      thread float* zz) {
    #pragma clang fp reassociate(off) contract(off)
    const int rb = 4 * int(lane);
    const int col_n = col + rb;
    const float4 v = *(const threadgroup float4*)(smem_row + rb);
    zz[0] = v.x * (float(rs[col_n]) * rs_scale);
    zz[1] = v.y * (float(rs[col_n + 1]) * rs_scale);
    zz[2] = v.z * (float(rs[col_n + 2]) * rs_scale);
    zz[3] = v.w * (float(rs[col_n + 3]) * rs_scale);
    fwht128_simd(zz, lane);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        zz[q] = with_sign(zz[q], osign, col_n + q);
    }
}
)metal";

    static inline constexpr auto fold_t6_body_metal = R"metal(
template <int N_DIM, int K_DIM, int XG_DIM, int NUM_PASS>
inline void fold_t6_partial_body(
    const device uint* w_a,
    const device uint* w_b,
    const device half* xh_a,
    const device float* xs_a,
    const device half* xh_b,
    const device float* xs_b,
    int rows,
    int tg_linear,
    uint lane,
    uint sg_u,
    device float* partial,
    threadgroup uint4* stage) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr float centre = as_type<float>(uint(CENTRE_T6_BITS));
    constexpr int S = K_DIM / XG_DIM;
    const int pass = (NUM_PASS > 1) ? (tg_linear / ((N_DIM / 64) * S)) : 0;
    const int tile = (tg_linear / S) % (N_DIM / 64) * 4 + int(sg_u);
    const int seg = tg_linear % S;
    const int k0 = seg * XG_DIM;
    const int dg = int(lane >> 3), dt = int(lane & 7u);
    const device uint4* wrow = (const device uint4*)(pass ? w_b : w_a) + tile * ((K_DIM / 16) * 12);
    const device half* xh = pass ? xh_b : xh_a;
    const device float* xs = pass ? xs_b : xs_a;
    const bool has_hi = rows > 16;
    const int rows_lo = min(16, rows);
    const int rows_hi = has_hi ? (rows - 16) : 0;
    threadgroup uchar* b_sg = (threadgroup uchar*)(stage + 128 * int(sg_u));
    auto words = trellis_load_nax_row_group<K_DIM, 48, 8, 4>(wrow, k0 / 16 + dt, dg, lane);
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    using InputA = metal::tensor<device half, Extents, metal::tensor_inline>;
    InputB tb(b_sg, Extents(128, 16), Strides{1, 128});
    InputA ta0((device half*)xh, Extents(K_DIM, rows_lo), Strides{1, K_DIM});
    InputA ta1((device half*)(xh + (has_hi ? size_t(16) * K_DIM : size_t(0))),
               Extents(K_DIM, has_hi ? rows_hi : 1), Strides{1, K_DIM});
    using SliceA = decltype(ta0.template slice<128, metal::dynamic_extent>(0, 0));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto c0 = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    auto c1 = op.template get_destination_cooperative_tensor<SliceA, InputB, float>();
    #pragma unroll
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    if (has_hi) {
        #pragma unroll
        for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;
    }
    for (int s = 0; s < XG_DIM / 128; ++s) {
        const int kb = s * 128;
        #pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            uint4 v;
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                v[q] = as_type<uint>(decode_quad<8, 4>(words, rl * 4 + q));
            *(threadgroup uint4*)(b_sg + (dg * 4 + rl) * 128 + dt * 16) = v;
        }
        if (kb + 128 < XG_DIM) {
            words = trellis_load_nax_row_group<K_DIM, 48, 8, 4>(wrow, (k0 + kb) / 16 + 8 + dt, dg, lane);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a0 = ta0.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
        op.run(a0, tb, c0);
        if (has_hi) {
            auto a1 = ta1.template slice<128, metal::dynamic_extent>(k0 + kb, 0);
            op.run(a1, tb, c1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        auto ij = c0.get_multidimensional_index(i);
        const int m = int(ij[1]);
        if (m < rows_lo) {
            const float v = (c0[i] * 64.0f) - (centre * xs[m * S + seg]);
            partial[((pass * S + seg) * rows + m) * N_DIM + tile * 16 + int(ij[0])] = v;
        }
    }
    if (has_hi) {
        #pragma unroll
        for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
            auto ij = c1.get_multidimensional_index(i);
            const int m = int(ij[1]);
            if (m < rows_hi) {
                const int row = 16 + m;
                const float v = (c1[i] * 64.0f) - (centre * xs[row * S + seg]);
                partial[((pass * S + seg) * rows + row) * N_DIM + tile * 16 + int(ij[0])] = v;
            }
        }
    }
}
)metal";

    static inline constexpr auto fold_routed_body_metal = R"metal(
struct FoldedUnionSmem {
    union {
        struct {
            uchar b[128 * 64];
            half a[16 * 64];
        };
        float epilogue[16 * 128];
    };
    float row_xsum[16];
    uint row_hits[16];
};

template <int N_DIM, int K_DIM, int XG_DIM, int W_CODE, int STEP_CODE, int FINE_CODE,
          int PARTS_DIM, int CENTRE_BITS_C, int RS_BITS_C, bool GROUPED_CODE, bool SHARED_X_C, bool IS_DN>
inline void fold_t3_union_partial_body(
    const device uint* w,
    const device half* xh,
    const device float* xsum,
    const device float* rs,
    const device uint* osign,
    const device float* route_w,
    const device uint* table,
    const device uint* route_hits,
    int route_mode,
    int tg_x,
    uint u,
    int part,
    int tid,
    uint lane,
    int sg,
    device void* y_out,
    threadgroup FoldedUnionSmem& smem) {
    #pragma clang fp reassociate(off) contract(off)
    static_assert(PARTS_DIM >= 1);
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int SN = 32;
    constexpr int S = K_DIM / XG_DIM;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS_C));
    constexpr float rs_scale = as_type<float>(uint(RS_BITS_C));
    (void)rs;
    (void)osign;
    (void)route_w;

    const int split_lo = (part * S) / PARTS_DIM;
    const int split_hi = ((part + 1) * S) / PARTS_DIM;
    const int k_end = split_hi * XG_DIM;
    uint count = 0u;
    uint expert = 0u;
    size_t hits_base = 0u;
    if (route_mode == 0) {
        count = 1u;
        expert = route_hits[u];
        hits_base = size_t(u);
    } else if (route_mode == 2) {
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
        if (route_mode == 0) return uint(hits_base);
        if (route_mode == 2) return route_hits[hits_base + h];
        return table[hits_base + h];
    };

    const int col = tg_x * BN;
    const device uint* bank = w + size_t(expert) * (size_t(N_DIM / 16) * (K_DIM / 16) * W_CODE);
    const device float* expert_rs = rs + size_t(expert) * N_DIM;
    const device uint* expert_osign = osign + size_t(expert) * (N_DIM / 32);
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)bank + size_t(col / 16 + nr_tile) * (K_DIM / 16) * (W_CODE / 4);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    const int rb = 4 * int(lane);
    const int a_kvec = tid & 7;
    const int a_m = tid >> 3;

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputA ta(smem.a, Extents(BK, BM), Strides{1, BK});
    InputB tb(smem.b, Extents(BK, BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, BM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto make_pair0 = [&]() {
        if constexpr (PARTS_DIM == 1) {
            return op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
        } else {
            return 0;
        }
    };
    auto pair0 = make_pair0();
    (void)pair0;

    for (uint h0 = 0u; h0 < count; h0 += uint(BM)) {
        if (h0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n_hits = int(min(count - h0, uint(BM)));
        if (tid < BM) {
            smem.row_hits[tid] = (tid < n_hits) ? get_hit(h0 + uint(tid)) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_hit = (a_m < n_hits) ? smem.row_hits[a_m] : 0u;
        const uint a_xrow = SHARED_X_C ? (a_hit / uint(TOPK)) : a_hit;
        const device half* a_row_ptr = xh + size_t(a_xrow) * K_DIM + a_kvec * 8;
        const uint xs_hit = (tid < n_hits) ? smem.row_hits[tid] : 0u;
        const uint xs_xrow = SHARED_X_C ? (xs_hit / uint(TOPK)) : xs_hit;

        if constexpr (PARTS_DIM == 1) {
            #pragma unroll
            for (uint16_t i = 0; i < pair0.get_capacity(); ++i) pair0[i] = 0.0f;
        }

        auto words = trellis_load_union_words<K_DIM, W_CODE, STEP_CODE, FINE_CODE, GROUPED_CODE>(
            wrow, split_lo * (XG_DIM / 16) + kc_tile, lane);
        for (int split = split_lo; split < split_hi; ++split) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            if (tid < BM) {
                smem.row_xsum[tid] = (tid < n_hits) ? xsum[size_t(xs_xrow) * S + split] : 0.0f;
            }
            const int first = split * XG_DIM;
            for (int k = first; k < first + XG_DIM; k += BK) {
                #pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    threadgroup uchar4* dst =
                        (threadgroup uchar4*)(smem.b + (n_local_base + rl) * BK + k_local_base);
                    #pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        dst[kq] = decode_quad<STEP_CODE, FINE_CODE>(words, rl * 4 + kq);
                    }
                }
                const int next_k = k + BK;
                if (next_k < k_end) {
                    words = trellis_load_union_words<K_DIM, W_CODE, STEP_CODE, FINE_CODE, GROUPED_CODE>(
                        wrow, next_k / 16 + kc_tile, lane);
                }
                uint4 aval = uint4(0u);
                if (a_m < n_hits) {
                    aval = trellis_load_half8_bits(a_row_ptr + k);
                }
                *(threadgroup uint4*)(smem.a + a_m * BK + a_kvec * 8) = aval;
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
                    const float partial_s = (acc[i] * 64.0f) - (centre * smem.row_xsum[m_loc]);
                    if constexpr (PARTS_DIM == 1) {
                        pair0[i] = pair0[i] + partial_s;
                    } else {
                        ((device float*)y_out)[(size_t(smem.row_hits[m_loc]) * size_t(S) + size_t(split)) * N_DIM + col + sg * SN + int(idx[0])] =
                            partial_s;
                    }
                }
            }
            if (split + 1 < split_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (PARTS_DIM == 1) {
            using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
            Output out_t(smem.epilogue, Extents(BN, BM), Strides{1, BN});
            pair0.store(out_t.template slice<SN, BM>(sg * SN, 0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = sg; r < n_hits; r += 4) {
                float zz[4];
                trellis_exact_fwht128_row(
                    smem.epilogue + r * BN, expert_rs, rs_scale, expert_osign, col, lane, zz);
                const uint hit = smem.row_hits[r];
                if constexpr (IS_DN) {
                    const float rw = route_w[hit];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) zz[q] *= rw;
                    trellis_store_bf16_quad((device bfloat*)y_out + size_t(hit) * N_DIM + col + rb, zz);
                } else {
                    *(device float4*)((device float*)y_out + size_t(hit) * N_DIM + col + rb) =
                        float4(zz[0], zz[1], zz[2], zz[3]);
                }
            }
        }
    }
}
)metal";

    // Waves 1, 3 and 5 use pure scalar and SIMD Metal with no MPP headers and no dependence
    // on routed Trellis code widths, so one cached library serves all mixed-code layers and
    // all narrow batch sizes.
    static MTL::Library* build_core_library(mx::metal::Device& device, const FoldedSpec& s) {
        const std::string name =
            "vf_trellis_fold_core_h" + std::to_string(s.hidden) +
            "_ir" + std::to_string(s.inter_routed) +
            "_is" + std::to_string(s.inter_shared) +
            "_e" + std::to_string(s.num_experts) +
            "_k" + std::to_string(s.topk) +
            "_r" + std::to_string(s.rot_gu) + "_" + std::to_string(s.rot_dn) +
            "_" + std::to_string(s.rot_sh13) + "_" + std::to_string(s.rot_sh2) +
            "_p" + std::to_string(s.parts_gu) + "_" + std::to_string(s.parts_dn) +
            (s.shared_gu_isign ? "_sgu1" : "_sgu0") +
            (s.same_sh13_isign ? "_ssh1" : "_ssh0") +
            (s.hc_enabled ? "_hc1" : "_hc0");

        return device.get_library(name, [&] {
            const int xg_gu = trellis::rotation_group(s.rot_gu);
            const int xg_dn = trellis::rotation_group(s.rot_dn);
            const int xg_sh13 = trellis::rotation_group(s.rot_sh13);
            const int xg_sh2 = trellis::rotation_group(s.rot_sh2);
            const int s_gu = s.hidden / xg_gu;
            const int s_dn = s.inter_routed / xg_dn;
            const int gu_slots = (s.parts_gu == 1) ? 1 : s_gu;
            const int dn_slots = (s.parts_dn == 1) ? 1 : s_dn;
            const int hist_cap = (s.num_experts <= dsv41::moe_fused::kCompactMaxExperts)
                ? dsv41::moe_fused::compact_expert_cap(s.num_experts)
                : 1;

            std::string src =
                "#include <metal_stdlib>\n"
                "using namespace metal;\n";
            src += trellis::signs_header;
            src += trellis::nax_rows_header;
            src += trellis::nax_swiglu_header;
            src += activation_header;
            src += fold_fwht128_helper_metal;

            src += "constexpr constant int H = " + std::to_string(s.hidden) + ";\n";
            src += "constexpr constant int IR = " + std::to_string(s.inter_routed) + ";\n";
            src += "constexpr constant int N_GU = " + std::to_string(2 * s.inter_routed) + ";\n";
            src += "constexpr constant int IS = " + std::to_string(s.inter_shared) + ";\n";
            src += "constexpr constant int EXPERTS = " + std::to_string(s.num_experts) + ";\n";
            src += "constexpr constant int HIST_CAP = " + std::to_string(hist_cap) + ";\n";
            src += "constexpr constant int TOPK = " + std::to_string(s.topk) + ";\n";
            src += "constexpr constant int TABLE_STRIDE = " + std::to_string(dsv41::moe_fused::kMaxTableStride) + ";\n";
            src += "constexpr constant bool SHARED_GU_ISIGN = " + std::string(s.shared_gu_isign ? "true" : "false") + ";\n";
            src += "#define SAME_SH13_ISIGN_M " + std::string(s.same_sh13_isign ? "1" : "0") + "\n";
            src += "#define HC_ENABLED_M " + std::string(s.hc_enabled ? "1" : "0") + "\n";
            src += "#define PARTS_DN_M " + std::to_string(s.parts_dn) + "\n";

            src += "constexpr constant int ROT_GU = " + std::to_string(s.rot_gu) + ";\n";
            src += "constexpr constant int PARTS_GU = " + std::to_string(s.parts_gu) + ";\n";
            src += "constexpr constant int GU_SLOTS = " + std::to_string(gu_slots) + ";\n";
            src += "constexpr constant int RS_GU_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_gu))) + ";\n";

            src += "constexpr constant int ROT_DN = " + std::to_string(s.rot_dn) + ";\n";
            src += "constexpr constant int DN_SLOTS = " + std::to_string(dn_slots) + ";\n";
            src += "constexpr constant int RS_DN_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_dn))) + ";\n";

            src += "constexpr constant int ROT_SH13 = " + std::to_string(s.rot_sh13) + ";\n";
            src += "constexpr constant int XG_SH13 = " + std::to_string(xg_sh13) + ";\n";
            src += "constexpr constant int S_SH13 = " + std::to_string(s.hidden / xg_sh13) + ";\n";
            src += "constexpr constant int NORM_SH13_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_sh13))) + ";\n";

            src += "constexpr constant int ROT_SH2 = " + std::to_string(s.rot_sh2) + ";\n";
            src += "constexpr constant int S_SH2 = " + std::to_string(s.inter_shared / xg_sh2) + ";\n";
            src += "constexpr constant int NORM_SH2_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_sh2))) + ";\n";

            src += R"metal(
template <int K_DIM, int ROT_DIM>
inline void fold_rotate_bf16_256(
    const device bfloat* x_base,
    const device uint* sidx,
    const device uint* signs_base,
    bool per_route_x,
    int total_rows,
    int local_tg,
    uint tid,
    uint lane,
    uint sg,
    device half* xh_out,
    device float* xs_out,
    threadgroup float* smem_rot) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr int XG_DIM = ROT_DIM < 512 ? ROT_DIM : 512;
    constexpr int NB = K_DIM / ROT_DIM;
    const int total_blocks = total_rows * NB;
    if constexpr (ROT_DIM <= 256) {
        constexpr int VPL = ROT_DIM / 32;
        const int blk = local_tg * 8 + int(sg);
        if (blk >= total_blocks) return;
        const int m = blk / NB;
        const int b = blk % NB;
        const int first = b * ROT_DIM;
        const int src_row = per_route_x ? (m / TOPK) : m;
        const device bfloat* in = x_base + size_t(src_row) * K_DIM + first;
        const device uint* mask = per_route_x
            ? (signs_base + size_t(sidx[m]) * (K_DIM / 32))
            : signs_base;
        const int base = int(lane) * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            const vec<bfloat, 4> g4 = *(const device vec<bfloat, 4>*)(in + base + r);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float val = float(g4[c]);
                u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if (lane == 0u) xs_out[size_t(m) * NB + b] = float(ROT_DIM) * u[0];
        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r], b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        device half* out = xh_out + size_t(m) * K_DIM + first;
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(device half4*)(out + base + r) = half4(
                half(u[r] / 64.0f), half(u[r + 1] / 64.0f),
                half(u[r + 2] / 64.0f), half(u[r + 3] / 64.0f));
        }
    } else {
        static_assert(ROT_DIM == 512 || ROT_DIM == 1024);
        constexpr int VPL = ROT_DIM / 128;
        constexpr int Q = ROT_DIM / 4;
        const int half_id = int(tid >> 7);
        const int sub_tid = int(tid & 127u);
        const int blk = local_tg * 2 + half_id;
        const bool active = (blk < total_blocks);
        int m = 0, b = 0, first = 0;
        const int base = sub_tid * VPL;
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; ++r) u[r] = 0.0f;

        if (active) {
            m = blk / NB;
            b = blk % NB;
            first = b * ROT_DIM;
            const int src_row = per_route_x ? (m / TOPK) : m;
            const device bfloat* in = x_base + size_t(src_row) * K_DIM + first;
            const device uint* mask = per_route_x
                ? (signs_base + size_t(sidx[m]) * (K_DIM / 32))
                : signs_base;
            const uint s_word = mask[(first + base) >> 5];
            const uint bit0 = uint((first + base) & 31);
            #pragma unroll
            for (int r = 0; r < VPL; r += 4) {
                const vec<bfloat, 4> g4 = *(const device vec<bfloat, 4>*)(in + base + r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float val = float(g4[c]);
                    u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
                }
            }
            device float* sums = xs_out + size_t(m) * (K_DIM / XG_DIM) + first / XG_DIM;
            if constexpr (ROT_DIM == 512) {
                if (sub_tid == 0) sums[0] = 512.0f * u[0];
            } else {
                if (sub_tid < 2) {
                    const float x0 = with_sign(float(in[0]), mask, first);
                    const float x1 = with_sign(float(in[512]), mask, first + 512);
                    sums[sub_tid] = 512.0f * (sub_tid == 0 ? (x0 + x1) : (x0 - x1));
                }
            }
            #pragma unroll
            for (int h = 1; h < VPL; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b2 = u[r + h];
                        u[r] = a + b2;
                        u[r + h] = a - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1u; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float peer = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? (peer - u[r]) : (u[r] + peer);
                }
            }
        }
        threadgroup float* half_tmp = smem_rot + half_id * ROT_DIM;
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(half_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            device half* out = xh_out + size_t(m) * K_DIM + first;
            for (int i = sub_tid; i < Q; i += 128) {
                const float o0 = half_tmp[i];
                const float o1 = half_tmp[i + Q];
                const float o2 = half_tmp[i + 2 * Q];
                const float o3 = half_tmp[i + 3 * Q];
                const float t0 = o0 + o1, t1 = o0 - o1;
                const float t2 = o2 + o3, t3 = o2 - o3;
                out[i]         = half((t0 + t2) / 64.0f);
                out[i + Q]     = half((t1 + t3) / 64.0f);
                out[i + 2 * Q] = half((t0 - t2) / 64.0f);
                out[i + 3 * Q] = half((t1 - t3) / 64.0f);
            }
        }
    }
}

[[kernel]] void trellis_fold_wave1_prep(
    const device bfloat* x [[buffer(0)]],
    const device uint* sidx [[buffer(1)]],
    const device uint* gu_isign [[buffer(2)]],
    const device uint* sh1_isign [[buffer(3)]],
    const device uint* sh3_isign [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    constant int& route_mode [[buffer(6)]],
    device half* xh_gu [[buffer(7)]],
    device float* xs_gu [[buffer(8)]],
    device half* xh_sh1 [[buffer(9)]],
    device float* xs_sh1 [[buffer(10)]]
)metal";
            int b_idx = 11;
            if (!s.same_sh13_isign) {
                src += ",\n    device half* xh_sh3 [[buffer(" + std::to_string(b_idx++) + ")]]";
                src += ",\n    device float* xs_sh3 [[buffer(" + std::to_string(b_idx++) + ")]]";
            }
            src += ",\n    device uint* table [[buffer(" + std::to_string(b_idx++) + ")]]";
            src += ",\n    device uint* route_hits [[buffer(" + std::to_string(b_idx++) + ")]]";
            src += R"metal(,
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    (void)sh3_isign;
    constexpr int MAX_ROT = (ROT_GU > ROT_SH13 ? ROT_GU : ROT_SH13);
    constexpr int ROT_SMEM = (MAX_ROT >= 512 ? 2 * MAX_ROT : 1);
    union Wave1Smem {
        float rot[ROT_SMEM];
        struct {
            uint ids[256];
            uint counts[8];
        } small_u;
        struct {
            uint sg_hits[8];
            uint sg_acts[8];
        } compact_u;
    };
    alignas(16) threadgroup Wave1Smem smem;
    threadgroup atomic_uint tg_hist[HIST_CAP];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = int(threadgroup_position_in_grid.x);

    const int n_union_tgs = (route_mode == 0) ? 0 : 1;
    const int gu_rows = SHARED_GU_ISIGN ? rows : (rows * TOPK);
    const int gu_blocks = gu_rows * (H / ROT_GU);
    const int n_gu_tgs = (ROT_GU >= 512) ? ((gu_blocks + 1) / 2) : ((gu_blocks + 7) / 8);

    if (route_mode == 1 && tg == 0) {
        const uint routes = uint(rows * TOPK);
        if (tid < routes) smem.small_u.ids[tid] = sidx[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool first = tid < routes;
        const uint expert = first ? smem.small_u.ids[tid] : 0u;
        for (uint i = 0u; i < tid && first; ++i) first = smem.small_u.ids[i] != expert;
        const uint local_rank = simd_prefix_exclusive_sum(uint(first));
        const uint cnt = simd_sum(uint(first));
        if (lane == 0u) smem.small_u.counts[sg] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rank = local_rank;
        for (uint i = 0u; i < sg; ++i) rank += smem.small_u.counts[i];
        if (first) {
            device uint* entry = table + rank * uint(TABLE_STRIDE);
            entry[1] = expert;
            uint hits = 0u;
            for (uint i = tid; i < routes; ++i) {
                if (smem.small_u.ids[i] == expert) entry[2u + hits++] = i;
            }
            entry[0] = hits;
        }
        uint total = 0u;
        for (uint i = 0u; i < 8u; ++i) total += smem.small_u.counts[i];
        if (tid >= total && tid < routes) table[tid * uint(TABLE_STRIDE)] = 0u;
        return;
    }
    if (route_mode == 2 && tg == 0) {
        if constexpr (EXPERTS <= 4096) {
            constexpr uint T = 256u;
            const uint routes = uint(rows * TOPK);
            const uint experts = uint(EXPERTS);
            const uint max_active = min(routes, experts);
            for (uint e = tid; e < experts; e += T) {
                atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = tid; r < routes; r += T) {
                const uint e = sidx[r];
                if (e < experts) atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint running_hits = 0u;
            uint running_active = 0u;
            for (uint base = 0u; base < experts; base += T) {
                const uint e = base + tid;
                const uint c = (e < experts) ? atomic_load_explicit(&tg_hist[e], memory_order_relaxed) : 0u;
                const uint act = (c > 0u) ? 1u : 0u;
                const uint hit_local = simd_prefix_exclusive_sum(c);
                const uint act_local = simd_prefix_exclusive_sum(act);
                const uint hit_sg_sum = simd_sum(c);
                const uint act_sg_sum = simd_sum(act);
                if (lane == 0u) {
                    smem.compact_u.sg_hits[sg] = hit_sg_sum;
                    smem.compact_u.sg_acts[sg] = act_sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint sg_hit_prefix = 0u, sg_act_prefix = 0u, chunk_hits = 0u, chunk_acts = 0u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (i < sg) {
                        sg_hit_prefix += smem.compact_u.sg_hits[i];
                        sg_act_prefix += smem.compact_u.sg_acts[i];
                    }
                    chunk_hits += smem.compact_u.sg_hits[i];
                    chunk_acts += smem.compact_u.sg_acts[i];
                }
                if (e < experts && c > 0u) {
                    const uint hit_off = running_hits + sg_hit_prefix + hit_local;
                    const uint act_rank = running_active + sg_act_prefix + act_local;
                    atomic_store_explicit(&tg_hist[e], hit_off, memory_order_relaxed);
                    table[act_rank * 3u + 0u] = c;
                    table[act_rank * 3u + 1u] = e;
                    table[act_rank * 3u + 2u] = hit_off;
                }
                running_hits += chunk_hits;
                running_active += chunk_acts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint slot = running_active + tid; slot < max_active; slot += T) {
                table[slot * 3u] = 0u;
            }
            for (uint r = tid; r < routes; r += T) {
                const uint e = sidx[r];
                if (e < experts) {
                    const uint pos = atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
                    route_hits[pos] = r;
                }
            }
        }
        return;
    }

    if (tg < n_union_tgs + n_gu_tgs) {
        fold_rotate_bf16_256<H, ROT_GU>(
            x, sidx, gu_isign, !SHARED_GU_ISIGN, gu_rows,
            tg - n_union_tgs, tid, lane, sg, xh_gu, xs_gu, smem.rot);
        return;
    }

    const int sh_local_tg = tg - (n_union_tgs + n_gu_tgs);
#if SAME_SH13_ISIGN_M
    fold_rotate_bf16_256<H, ROT_SH13>(
        x, sidx, sh1_isign, false, rows,
        sh_local_tg, tid, lane, sg, xh_sh1, xs_sh1, smem.rot);
#else
    constexpr int NB_SH = H / ROT_SH13;
    const int blocks_per_pass = rows * NB_SH;
    if constexpr (ROT_SH13 <= 256) {
        const int blk = sh_local_tg * 8 + int(sg);
        if (blk >= 2 * blocks_per_pass) return;
        const bool second = (blk >= blocks_per_pass);
        const int rem = second ? (blk - blocks_per_pass) : blk;
        const int m = rem / NB_SH;
        const int b = rem % NB_SH;
        fold_rotate_bf16_256<H, ROT_SH13>(
            x + size_t(m) * H, sidx, second ? sh3_isign : sh1_isign, false, 1,
            b / 8, (tid & 31u) + uint((b % 8) * 32), lane, uint(b % 8),
            (second ? xh_sh3 : xh_sh1) + size_t(m) * H,
            (second ? xs_sh3 : xs_sh1) + size_t(m) * NB_SH, smem.rot);
    } else {
        const int half_id = int(tid >> 7);
        const int sub_tid = int(tid & 127u);
        const int blk = sh_local_tg * 2 + half_id;
        const bool active = (blk < 2 * blocks_per_pass);
        const bool second = (blk >= blocks_per_pass);
        const int rem = second ? (blk - blocks_per_pass) : blk;
        constexpr int VPL = ROT_SH13 / 128;
        constexpr int Q = ROT_SH13 / 4;
        int m = 0, b = 0, first = 0;
        const int base = sub_tid * VPL;
        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; ++r) u[r] = 0.0f;
        if (active) {
            m = rem / NB_SH;
            b = rem % NB_SH;
            first = b * ROT_SH13;
            const device bfloat* in = x + size_t(m) * H + first;
            const device uint* mask = second ? sh3_isign : sh1_isign;
            const uint s_word = mask[(first + base) >> 5];
            const uint bit0 = uint((first + base) & 31);
            #pragma unroll
            for (int r = 0; r < VPL; r += 4) {
                const vec<bfloat, 4> g4 = *(const device vec<bfloat, 4>*)(in + base + r);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float val = float(g4[c]);
                    u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
                }
            }
            device float* sums = (second ? xs_sh3 : xs_sh1) + size_t(m) * (H / XG_SH13) + first / XG_SH13;
            if constexpr (ROT_SH13 == 512) {
                if (sub_tid == 0) sums[0] = 512.0f * u[0];
            } else {
                if (sub_tid < 2) {
                    const float x0 = with_sign(float(in[0]), mask, first);
                    const float x1 = with_sign(float(in[512]), mask, first + 512);
                    sums[sub_tid] = 512.0f * (sub_tid == 0 ? (x0 + x1) : (x0 - x1));
                }
            }
            #pragma unroll
            for (int h = 1; h < VPL; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b2 = u[r + h];
                        u[r] = a + b2;
                        u[r + h] = a - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1u; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float peer = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? (peer - u[r]) : (u[r] + peer);
                }
            }
        }
        threadgroup float* half_tmp = smem.rot + half_id * ROT_SH13;
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(threadgroup float4*)(half_tmp + base + r) = float4(u[r], u[r + 1], u[r + 2], u[r + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            device half* out = (second ? xh_sh3 : xh_sh1) + size_t(m) * H + first;
            for (int i = sub_tid; i < Q; i += 128) {
                const float o0 = half_tmp[i];
                const float o1 = half_tmp[i + Q];
                const float o2 = half_tmp[i + 2 * Q];
                const float o3 = half_tmp[i + 3 * Q];
                const float t0 = o0 + o1, t1 = o0 - o1;
                const float t2 = o2 + o3, t3 = o2 - o3;
                out[i]         = half((t0 + t2) / 64.0f);
                out[i + Q]     = half((t1 + t3) / 64.0f);
                out[i + 2 * Q] = half((t0 - t2) / 64.0f);
                out[i + 3 * Q] = half((t1 - t3) / 64.0f);
            }
        }
    }
#endif
}

[[kernel]] void trellis_fold_wave3_mid(
    const device float* gu_partial [[buffer(0)]],
    const device float* gu_rs [[buffer(1)]],
    const device uint* gu_osign [[buffer(2)]],
    const device uint* dn_isign [[buffer(3)]],
    const device uint* flat_ids [[buffer(4)]],
    const device float* partial_sh13 [[buffer(5)]],
    const device float* sh1_rs [[buffer(6)]],
    const device uint* sh1_osign [[buffer(7)]],
    const device float* sh3_rs [[buffer(8)]],
    const device uint* sh3_osign [[buffer(9)]],
    const device uint* sh2_isign [[buffer(10)]],
    constant int& rows [[buffer(11)]],
    constant float& limit [[buffer(12)]],
    device half* xh_dn [[buffer(13)]],
    device float* xs_dn [[buffer(14)]],
    device half* xh_sh2 [[buffer(15)]],
    device float* xs_sh2 [[buffer(16)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    static_assert(ROT_DN == 128 || ROT_DN == 256 || ROT_DN == 512);
    static_assert(ROT_SH2 == 128 || ROT_SH2 == 256 || ROT_SH2 == 512);
    constexpr float gu_rs_scale = as_type<float>(uint(RS_GU_BITS));
    constexpr float sh13_norm = as_type<float>(uint(NORM_SH13_BITS));
    constexpr int NB_DN = IR / ROT_DN;
    constexpr int NB_SH2 = IS / ROT_SH2;
    constexpr int PER_TG_DN = 512 / ROT_DN;
    constexpr int PER_TG_SH2 = 512 / ROT_SH2;

    alignas(16) threadgroup float gate_smem[512];
    alignas(16) threadgroup float rot_tmp[512];
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int proj_half = sg >> 2;
    const int half_sg = sg & 3;
    const int half_tid = half_sg * 32 + int(lane);
    const int tg = int(threadgroup_position_in_grid.x);

    const int total_routes = rows * TOPK;
    const int dn_blocks = total_routes * NB_DN;
    const int n_routed_tgs = (dn_blocks + PER_TG_DN - 1) / PER_TG_DN;
    const int sh_blocks = rows * NB_SH2;
    const int n_shared_tgs = (sh_blocks + PER_TG_SH2 - 1) / PER_TG_SH2;
    const bool do_routed = (PARTS_GU == 1) ? (tg >= n_shared_tgs) : (tg < n_routed_tgs);
    const int routed_local_tg = (PARTS_GU == 1) ? (tg - n_shared_tgs) : tg;

    if (do_routed) {
        constexpr int SGS_PER_BLK = ROT_DN / 128;
        const int sub_blk_id = half_sg / SGS_PER_BLK;
        const int sub_sg = half_sg % SGS_PER_BLK;
        const int sub_tid = sub_sg * 32 + int(lane);
        const int blk = routed_local_tg * PER_TG_DN + sub_blk_id;
        const bool active = (blk < dn_blocks);

        float zp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint hit = 0u;
        uint expert = 0u;
        int b = 0, first = 0, col_g = 0;
        if (active) {
            hit = uint(blk / NB_DN);
            b = blk % NB_DN;
            first = b * ROT_DN;
            expert = flat_ids[hit];
            const int base = sub_tid * 4;
            col_g = first + base;
            const int col_proj = (proj_half == 0) ? col_g : (IR + col_g);

            if constexpr (PARTS_GU == 1) {
                (void)gu_rs;
                (void)gu_osign;
                const float4 p4 = *(const device float4*)(gu_partial + size_t(hit) * size_t(N_GU) + col_proj);
                zp[0] = p4.x; zp[1] = p4.y; zp[2] = p4.z; zp[3] = p4.w;
            } else {
                const device float* pg = gu_partial + size_t(hit) * size_t(GU_SLOTS) * size_t(N_GU) + col_proj;
                float4 acc_p = float4(0.0f);
                for (int s = 0; s < GU_SLOTS; ++s) {
                    acc_p = acc_p + *(const device float4*)(pg + size_t(s) * N_GU);
                }
                const device float* e_rs = gu_rs + size_t(expert) * N_GU;
                const device uint* e_osign = gu_osign + size_t(expert) * (N_GU / 32);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    zp[q] = acc_p[q] * (e_rs[col_proj + q] * gu_rs_scale);
                }
                fwht128_simd(zp, lane);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    zp[q] = with_sign(zp[q], e_osign, col_proj + q);
                }
            }
            if (proj_half == 0) {
                *(threadgroup float4*)(gate_smem + half_tid * 4) = float4(zp[0], zp[1], zp[2], zp[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (proj_half == 1 && active) {
            const float4 g4 = *(const threadgroup float4*)(gate_smem + half_tid * 4);
            const device uint* d_mask = dn_isign + size_t(expert) * (IR / 32);
            const uint s_word = d_mask[col_g >> 5];
            const uint bit0 = uint(col_g & 31);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float val = trellis_swiglu(g4[c], zp[c], limit);
                u[c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(c))) & 1u) << 31));
            }
            if (sub_tid == 0) {
                xs_dn[size_t(hit) * NB_DN + b] = float(ROT_DN) * u[0];
            }
            #pragma unroll
            for (int h = 1; h < 4; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if ((r & h) == 0) {
                        const float a2 = u[r], b2 = u[r + h];
                        u[r] = a2 + b2;
                        u[r + h] = a2 - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1u; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float peer = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? (peer - u[r]) : (u[r] + peer);
                }
            }
        }

        if constexpr (ROT_DN == 128) {
            if (proj_half == 1 && active) {
                device half* out = xh_dn + size_t(hit) * IR + first + int(lane) * 4;
                *(device half4*)out = half4(
                    half(u[0] / 64.0f), half(u[1] / 64.0f),
                    half(u[2] / 64.0f), half(u[3] / 64.0f));
            }
        } else if constexpr (ROT_DN == 256) {
            threadgroup float* half_tmp = rot_tmp + sub_blk_id * 256;
            if (proj_half == 1) {
                *(threadgroup float4*)(half_tmp + sub_tid * 4) = float4(u[0], u[1], u[2], u[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                device half* out = xh_dn + size_t(hit) * IR + first;
                const int j = proj_half * 64 + sub_tid;
                const float o0 = half_tmp[j], o1 = half_tmp[j + 128];
                out[j]       = half((o0 + o1) / 64.0f);
                out[j + 128] = half((o0 - o1) / 64.0f);
            }
        } else {
            if (proj_half == 1) {
                *(threadgroup float4*)(rot_tmp + half_tid * 4) = float4(u[0], u[1], u[2], u[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (proj_half == 1 && active) {
                device half* out = xh_dn + size_t(hit) * IR + first;
                const float o0 = rot_tmp[half_tid], o1 = rot_tmp[half_tid + 128];
                const float o2 = rot_tmp[half_tid + 256], o3 = rot_tmp[half_tid + 384];
                const float t0 = o0 + o1, t1 = o0 - o1;
                const float t2 = o2 + o3, t3 = o2 - o3;
                out[half_tid]       = half((t0 + t2) / 64.0f);
                out[half_tid + 128] = half((t1 + t3) / 64.0f);
                out[half_tid + 256] = half((t0 - t2) / 64.0f);
                out[half_tid + 384] = half((t1 - t3) / 64.0f);
            }
        }
        return;
    }

    constexpr int SGS_PER_SH = ROT_SH2 / 128;
    const int local_tg = (PARTS_GU == 1) ? tg : (tg - n_routed_tgs);
    const int sub_blk_id = half_sg / SGS_PER_SH;
    const int sub_sg = half_sg % SGS_PER_SH;
    const int sub_tid = sub_sg * 32 + int(lane);
    const int blk = local_tg * PER_TG_SH2 + sub_blk_id;
    const bool active = (blk < sh_blocks);

    float vp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int m = 0, b = 0, first = 0, n_col = 0;
    if (active) {
        m = blk / NB_SH2;
        b = blk % NB_SH2;
        first = b * ROT_SH2;
        n_col = first + sub_tid * 4;
        const size_t pass_off = (proj_half == 0) ? 0u : size_t(S_SH13);
        const device float* sh_rs = (proj_half == 0) ? sh1_rs : sh3_rs;
        const device uint* sh_osign = (proj_half == 0) ? sh1_osign : sh3_osign;
        float4 acc_sh = float4(0.0f);
        for (int g = 0; g < S_SH13; ++g) {
            acc_sh = acc_sh + *(const device float4*)(partial_sh13 + ((pass_off + size_t(g)) * rows + m) * IS + n_col);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vp[i] = acc_sh[i] * (sh_rs[n_col + i] * sh13_norm);
        }
        fwht128_simd(vp, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vp[i] = with_sign(vp[i], sh_osign, n_col + i);
        }
        if (proj_half == 0) {
            *(threadgroup float4*)(gate_smem + half_tid * 4) = float4(vp[0], vp[1], vp[2], vp[3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (proj_half == 1 && active) {
        const float4 g4 = *(const threadgroup float4*)(gate_smem + half_tid * 4);
        const uint s_word = sh2_isign[n_col >> 5];
        const uint bit0 = uint(n_col & 31);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float act_val = float(trellis_swiglu_bf16_elem(g4[i], vp[i], limit));
            u[i] = as_type<float>(as_type<uint>(act_val) ^ (((s_word >> (bit0 + uint(i))) & 1u) << 31));
        }
        if (sub_tid == 0) {
            xs_sh2[size_t(m) * NB_SH2 + b] = float(ROT_SH2) * u[0];
        }
        #pragma unroll
        for (int h = 1; h < 4; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if ((r & h) == 0) {
                    const float a2 = u[r], b2 = u[r + h];
                    u[r] = a2 + b2;
                    u[r + h] = a2 - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
    }

    if constexpr (ROT_SH2 == 128) {
        if (proj_half == 1 && active) {
            device half* out = xh_sh2 + size_t(m) * IS + first + int(lane) * 4;
            *(device half4*)out = half4(
                half(u[0] / 64.0f), half(u[1] / 64.0f),
                half(u[2] / 64.0f), half(u[3] / 64.0f));
        }
    } else if constexpr (ROT_SH2 == 256) {
        threadgroup float* half_tmp = rot_tmp + sub_blk_id * 256;
        if (proj_half == 1) {
            *(threadgroup float4*)(half_tmp + sub_tid * 4) = float4(u[0], u[1], u[2], u[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            device half* out = xh_sh2 + size_t(m) * IS + first;
            const int j = proj_half * 64 + sub_tid;
            const float o0 = half_tmp[j], o1 = half_tmp[j + 128];
            out[j]       = half((o0 + o1) / 64.0f);
            out[j + 128] = half((o0 - o1) / 64.0f);
        }
    } else {
        if (proj_half == 1) {
            *(threadgroup float4*)(rot_tmp + half_tid * 4) = float4(u[0], u[1], u[2], u[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (proj_half == 1 && active) {
            device half* out = xh_sh2 + size_t(m) * IS + first;
            const float o0 = rot_tmp[half_tid], o1 = rot_tmp[half_tid + 128];
            const float o2 = rot_tmp[half_tid + 256], o3 = rot_tmp[half_tid + 384];
            const float t0 = o0 + o1, t1 = o0 - o1;
            const float t2 = o2 + o3, t3 = o2 - o3;
            out[half_tid]       = half((t0 + t2) / 64.0f);
            out[half_tid + 128] = half((t1 + t3) / 64.0f);
            out[half_tid + 256] = half((t0 - t2) / 64.0f);
            out[half_tid + 384] = half((t1 - t3) / 64.0f);
        }
    }
}
)metal";

            const std::string ep_dn_t = (s.parts_dn == 1) ? "const device bfloat*" : "const device float*";
            src += "[[kernel]] void trellis_fold_wave5_epilogue(\n    " + ep_dn_t + " dn_partial [[buffer(0)]],\n";
            src += R"metal(
    const device float* dn_rs [[buffer(1)]],
    const device uint* dn_osign [[buffer(2)]],
    const device uint* flat_ids [[buffer(3)]],
    const device float* route_w [[buffer(4)]],
    const device float* partial_sh2 [[buffer(5)]],
    const device float* sh2_rs [[buffer(6)]],
    const device uint* sh2_osign [[buffer(7)]],
    constant int& rows [[buffer(8)]],
)metal";
            int idx5 = 9;
            if (s.hc_enabled) {
                src += "    const device bfloat* residual [[buffer(" + std::to_string(idx5++) + ")]],\n";
                src += "    const device float* post [[buffer(" + std::to_string(idx5++) + ")]],\n";
                src += "    const device float* comb [[buffer(" + std::to_string(idx5++) + ")]],\n";
            }
            src += "    device bfloat* out [[buffer(" + std::to_string(idx5++) + ")]],\n";
            src += R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr float dn_rs_scale = as_type<float>(uint(RS_DN_BITS));
    constexpr float sh2_norm = as_type<float>(uint(NORM_SH2_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int col = int(threadgroup_position_in_grid.x) * 128;
    const uint t = threadgroup_position_in_grid.y;
    const int rb = 4 * int(lane);
    const uint d = uint(col + tid);

#if PARTS_DN_M == 1
    (void)dn_rs_scale;
    (void)dn_rs;
    (void)dn_osign;
    (void)flat_ids;
    (void)route_w;
    alignas(16) threadgroup float sh_row[128];
    float sh_acc = 0.0f;
    for (int g = 0; g < S_SH2; ++g) {
        sh_acc = sh_acc + partial_sh2[(size_t(g) * uint(rows) + t) * size_t(H) + d];
    }
    sh_row[tid] = sh_acc;
    float sum = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        sum = sum + float(dn_partial[size_t(t * uint(TOPK) + uint(k)) * size_t(H) + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v[4];
        trellis_exact_fwht128_row(sh_row, sh2_rs, sh2_norm, sh2_osign, col, lane, v);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            sh_row[rb + q] = float(as_type<bfloat>(ushort(f2bf(v[q]))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = sum + sh_row[tid];
#if !HC_ENABLED_M
    out[size_t(t) * H + d] = bfloat(sum);
#else
    const float x = float(bfloat(sum));
    const device bfloat* r = residual + size_t(t) * 4u * size_t(H) + d;
    device bfloat* dest = out + size_t(t) * 4u * size_t(H) + d;
    const float r0 = float(r[0]);
    const float r1 = float(r[H]);
    const float r2 = float(r[2 * H]);
    const float r3 = float(r[3 * H]);
    for (uint k = 0u; k < 4u; ++k) {
        const size_t c = size_t(t) * 16u + k;
        float acc = 0.0f;
        acc += comb[c] * r0;
        acc += comb[c + 4u] * r1;
        acc += comb[c + 8u] * r2;
        acc += comb[c + 12u] * r3;
        dest[k * size_t(H)] = bfloat(post[size_t(t) * 4u + k] * x + acc);
    }
#endif
#else
    (void)tid;
    (void)d;
    const int col_n = col + rb;
    constexpr bool SPLIT_SH2 = (TOPK <= 6 && S_SH2 > 1);
    constexpr int S_SH2_LO = SPLIT_SH2 ? ((S_SH2 + 1) / 2) : S_SH2;
    constexpr int S_SH2_HI = SPLIT_SH2 ? (S_SH2 - S_SH2_LO) : 1;
    alignas(16) threadgroup float terms[TOPK + 1][128];
    alignas(16) threadgroup float sh2_hi[S_SH2_HI][128];
#if HC_ENABLED_M
    alignas(16) threadgroup float r_smem[4][128];
#endif

    float4 acc_sh7 = float4(0.0f);
    if constexpr (SPLIT_SH2) {
        if (sg < TOPK) {
            const uint hit = t * uint(TOPK) + uint(sg);
            const uint expert = flat_ids[hit];
            const device float* p = dn_partial + size_t(hit) * size_t(DN_SLOTS) * size_t(H) + col_n;
            float4 acc = float4(0.0f);
            for (int s = 0; s < DN_SLOTS; ++s) {
                acc = acc + *(const device float4*)(p + size_t(s) * H);
            }
            const device float* e_rs = dn_rs + size_t(expert) * H;
            const device uint* e_osign = dn_osign + size_t(expert) * (H / 32);
            float zz[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                zz[q] = acc[q] * (e_rs[col_n + q] * dn_rs_scale);
            }
            fwht128_simd(zz, lane);
            const float rw = route_w[hit];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float sv = with_sign(zz[q], e_osign, col_n + q);
                terms[sg][rb + q] = float(as_type<bfloat>(ushort(f2bf(sv * rw))));
            }
        } else if (sg == 6) {
            for (int g = S_SH2_LO; g < S_SH2; ++g) {
                *(threadgroup float4*)(&sh2_hi[g - S_SH2_LO][rb]) =
                    *(const device float4*)(partial_sh2 + (size_t(g) * uint(rows) + t) * size_t(H) + col_n);
            }
        } else if (sg == 7) {
            for (int g = 0; g < S_SH2_LO; ++g) {
                acc_sh7 = acc_sh7 + *(const device float4*)(partial_sh2 + (size_t(g) * uint(rows) + t) * size_t(H) + col_n);
            }
        }
    } else {
        if (sg < 7) {
            for (int k = sg; k < TOPK; k += 7) {
                const uint hit = t * uint(TOPK) + uint(k);
                const uint expert = flat_ids[hit];
                const device float* p = dn_partial + size_t(hit) * size_t(DN_SLOTS) * size_t(H) + col_n;
                float4 acc = float4(0.0f);
                for (int s = 0; s < DN_SLOTS; ++s) {
                    acc = acc + *(const device float4*)(p + size_t(s) * H);
                }
                const device float* e_rs = dn_rs + size_t(expert) * H;
                const device uint* e_osign = dn_osign + size_t(expert) * (H / 32);
                float zz[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    zz[q] = acc[q] * (e_rs[col_n + q] * dn_rs_scale);
                }
                fwht128_simd(zz, lane);
                const float rw = route_w[hit];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float sv = with_sign(zz[q], e_osign, col_n + q);
                    terms[k][rb + q] = float(as_type<bfloat>(ushort(f2bf(sv * rw))));
                }
            }
        } else {
            for (int g = 0; g < S_SH2; ++g) {
                acc_sh7 = acc_sh7 + *(const device float4*)(partial_sh2 + (size_t(g) * uint(rows) + t) * size_t(H) + col_n);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 routed_sum4 = float4(0.0f);
    if (sg == 7) {
        if constexpr (SPLIT_SH2) {
            for (int g = 0; g < S_SH2 - S_SH2_LO; ++g) {
                acc_sh7 = acc_sh7 + *(const threadgroup float4*)(&sh2_hi[g][rb]);
            }
        }
        float v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            v[q] = acc_sh7[q] * (sh2_rs[col_n + q] * sh2_norm);
        }
        fwht128_simd(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float sv = with_sign(v[q], sh2_osign, col_n + q);
            terms[TOPK][rb + q] = float(as_type<bfloat>(ushort(f2bf(sv))));
        }
    } else if (sg < 4) {
        for (int k = 0; k < TOPK; ++k) {
            routed_sum4 = routed_sum4 + *(const threadgroup float4*)(&terms[k][rb]);
        }
#if HC_ENABLED_M
        const auto r4 = *(const device packed_bfloat4*)(residual + (size_t(t) * 4u + uint(sg)) * size_t(H) + col_n);
        *(threadgroup float4*)(&r_smem[sg][rb]) = float4(r4);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if !HC_ENABLED_M
    if (sg == 0) {
        const float4 sum4 = routed_sum4 + *(const threadgroup float4*)(&terms[TOPK][rb]);
        *(device packed_bfloat4*)(out + size_t(t) * size_t(H) + col_n) = packed_bfloat4(bfloat4(sum4));
    }
#else
    if (sg < 4) {
        const uint k = uint(sg);
        const float4 sum4 = routed_sum4 + *(const threadgroup float4*)(&terms[TOPK][rb]);
        const float4 x4 = float4(bfloat4(sum4));
        const float4 r0 = *(const threadgroup float4*)(&r_smem[0][rb]);
        const float4 r1 = *(const threadgroup float4*)(&r_smem[1][rb]);
        const float4 r2 = *(const threadgroup float4*)(&r_smem[2][rb]);
        const float4 r3 = *(const threadgroup float4*)(&r_smem[3][rb]);
        const size_t c = size_t(t) * 16u + k;
        float4 acc = float4(0.0f);
        acc = acc + comb[c] * r0;
        acc = acc + comb[c + 4u] * r1;
        acc = acc + comb[c + 8u] * r2;
        acc = acc + comb[c + 12u] * r3;
        *(device packed_bfloat4*)(out + (size_t(t) * 4u + k) * size_t(H) + col_n) =
            packed_bfloat4(bfloat4(post[size_t(t) * 4u + k] * x4 + acc));
    }
#endif
#endif
}
)metal";
            return src;
        });
    }

    // Concurrent shared T6 projections depend only on shared dimensions and rotations, so one
    // cached library serves all routed Trellis code combinations across the trunk.
    static MTL::Library* build_t6_library(mx::metal::Device& device, const FoldedSpec& s) {
        const int xg_sh13 = trellis::rotation_group(s.rot_sh13);
        const int xg_sh2 = trellis::rotation_group(s.rot_sh2);
        const std::string name =
            "vf_trellis_fold_t6_h" + std::to_string(s.hidden) +
            "_is" + std::to_string(s.inter_shared) +
            "_xg" + std::to_string(xg_sh13) + "_" + std::to_string(xg_sh2) +
            (s.same_sh13_isign ? "_ssh1" : "_ssh0");

        return device.get_library(name, [&] {
            const auto t6_p = trellis::parameters(TrellisCode::T6);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n";
            src += trellis::codes_header;
            src += trellis::nax_rows_header;
            src += "constexpr constant int H = " + std::to_string(s.hidden) + ";\n";
            src += "constexpr constant int IS = " + std::to_string(s.inter_shared) + ";\n";
            src += "constexpr constant int XG_SH13 = " + std::to_string(xg_sh13) + ";\n";
            src += "constexpr constant int XG_SH2 = " + std::to_string(xg_sh2) + ";\n";
            src += "constexpr constant int CENTRE_T6_BITS = " + std::to_string(std::bit_cast<int>(t6_p.centre)) + ";\n";
            src += fold_t6_body_metal;

            src += R"metal(
[[kernel]] void trellis_fold_wave2_t6(
    const device uint* sh1_w [[buffer(0)]],
    const device uint* sh3_w [[buffer(1)]],
    const device half* xh_sh1 [[buffer(2)]],
    const device float* xs_sh1 [[buffer(3)]],
)metal";
            int idx2 = 4;
            if (!s.same_sh13_isign) {
                src += "    const device half* xh_sh3 [[buffer(" + std::to_string(idx2++) + ")]],\n";
                src += "    const device float* xs_sh3 [[buffer(" + std::to_string(idx2++) + ")]],\n";
            }
            src += "    constant int& rows [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    device float* partial_sh13 [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += R"metal(
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4 stage[4 * 128];
    const device half* xh_b = )metal" + std::string(s.same_sh13_isign ? "xh_sh1" : "xh_sh3") + R"metal(;
    const device float* xs_b = )metal" + std::string(s.same_sh13_isign ? "xs_sh1" : "xs_sh3") + R"metal(;
    fold_t6_partial_body<IS, H, XG_SH13, 2>(
        sh1_w, sh3_w, xh_sh1, xs_sh1, xh_b, xs_b, rows, int(threadgroup_position_in_grid.x),
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, partial_sh13, stage);
}

[[kernel]] void trellis_fold_wave4_t6(
    const device uint* sh2_w [[buffer(0)]],
    const device half* xh_sh2 [[buffer(1)]],
    const device float* xs_sh2 [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    device float* partial_sh2 [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4 stage[4 * 128];
    fold_t6_partial_body<H, IS, XG_SH2, 1>(
        sh2_w, sh2_w, xh_sh2, xs_sh2, xh_sh2, xs_sh2, rows, int(threadgroup_position_in_grid.x),
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup, partial_sh2, stage);
}
)metal";
            return src;
        });
    }

    // Concurrent routed gate/up and down projections compile per individual projection code
    // rather than per (gu_code, dn_code) pair.
    static MTL::Library* build_routed_part_library(mx::metal::Device& device,
                                                   bool is_dn,
                                                   int n_dim,
                                                   int k_dim,
                                                   int topk,
                                                   TrellisCode code,
                                                   int rot,
                                                   int parts,
                                                   bool grouped,
                                                   bool shared_x) {
        const std::string name =
            std::string("vf_trellis_fold_routed_") + (is_dn ? "dn" : "gu") +
            "_n" + std::to_string(n_dim) +
            "_k" + std::to_string(k_dim) +
            "_tk" + std::to_string(topk) +
            "_c" + std::to_string(static_cast<int>(code)) +
            "_r" + std::to_string(rot) +
            "_p" + std::to_string(parts) +
            (grouped ? "_g1" : "_g0") +
            (shared_x ? "_sx1" : "_sx0");

        return device.get_library(name, [&] {
            const auto p = trellis::parameters(code);
            const int xg = trellis::rotation_group(rot);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n";
            src += trellis::signs_header;
            src += trellis::codes_header;
            src += trellis::nax_rows_header;
            src += decode_union_words;
            src += fold_fwht128_helper_metal;
            src += "constexpr constant int N_P = " + std::to_string(n_dim) + ";\n";
            src += "constexpr constant int K_P = " + std::to_string(k_dim) + ";\n";
            src += "constexpr constant int XG_P = " + std::to_string(xg) + ";\n";
            src += "constexpr constant int TOPK = " + std::to_string(topk) + ";\n";
            src += "constexpr constant int TABLE_STRIDE = " + std::to_string(dsv41::moe_fused::kMaxTableStride) + ";\n";
            src += "constexpr constant int W_P = " + std::to_string(static_cast<int>(code)) + ";\n";
            src += "constexpr constant int STEP_P = " + std::to_string(p.step) + ";\n";
            src += "constexpr constant int FINE_P = " + std::to_string(p.fine) + ";\n";
            src += "constexpr constant int PARTS_P = " + std::to_string(parts) + ";\n";
            src += "constexpr constant int CENTRE_P_BITS = " + std::to_string(std::bit_cast<int>(p.centre)) + ";\n";
            src += "constexpr constant int RS_P_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(rot))) + ";\n";
            src += "constexpr constant bool GROUPED_P = " + std::string(grouped ? "true" : "false") + ";\n";
            src += "constexpr constant bool SHARED_X_P = " + std::string(shared_x ? "true" : "false") + ";\n";
            src += fold_routed_body_metal;

            if (!is_dn) {
                src += R"metal(
[[kernel]] void trellis_fold_wave2_t3(
    const device uint* gu_w [[buffer(0)]],
    const device half* xh_gu [[buffer(1)]],
    const device float* xs_gu [[buffer(2)]],
    const device float* gu_rs [[buffer(3)]],
    const device uint* gu_osign [[buffer(4)]],
    const device uint* table [[buffer(5)]],
    const device uint* route_hits [[buffer(6)]],
    constant int& route_mode [[buffer(7)]],
    device float* gu_partial [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup FoldedUnionSmem smem;
    fold_t3_union_partial_body<N_P, K_P, XG_P, W_P, STEP_P, FINE_P, PARTS_P,
                               CENTRE_P_BITS, RS_P_BITS, GROUPED_P, SHARED_X_P, false>(
        gu_w, xh_gu, xs_gu, gu_rs, gu_osign, nullptr, table, route_hits, route_mode,
        int(threadgroup_position_in_grid.x), threadgroup_position_in_grid.z,
        int(threadgroup_position_in_grid.y), int(thread_position_in_threadgroup.x),
        thread_index_in_simdgroup, int(simdgroup_index_in_threadgroup), gu_partial, smem);
}
)metal";
            } else {
                const std::string dn_out_t = (parts == 1) ? "device bfloat*" : "device float*";
                src +=
                    "[[kernel]] void trellis_fold_wave4_t3(\n"
                    "    const device uint* dn_w [[buffer(0)]],\n"
                    "    const device half* xh_dn [[buffer(1)]],\n"
                    "    const device float* xs_dn [[buffer(2)]],\n"
                    "    const device float* dn_rs [[buffer(3)]],\n"
                    "    const device uint* dn_osign [[buffer(4)]],\n"
                    "    const device float* route_w [[buffer(5)]],\n"
                    "    const device uint* table [[buffer(6)]],\n"
                    "    const device uint* route_hits [[buffer(7)]],\n"
                    "    constant int& route_mode [[buffer(8)]],\n"
                    "    " + dn_out_t + " dn_partial [[buffer(9)]],\n" + R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup FoldedUnionSmem smem;
    fold_t3_union_partial_body<N_P, K_P, XG_P, W_P, STEP_P, FINE_P, PARTS_P,
                               CENTRE_P_BITS, RS_P_BITS, GROUPED_P, false, true>(
        dn_w, xh_dn, xs_dn, dn_rs, dn_osign, route_w, table, route_hits, route_mode,
        int(threadgroup_position_in_grid.x), threadgroup_position_in_grid.z,
        int(threadgroup_position_in_grid.y), int(thread_position_in_threadgroup.x),
        thread_index_in_simdgroup, int(simdgroup_index_in_threadgroup), dn_partial, smem);
}
)metal";
            }
            return src;
        });
    }

    static MTL::Library* build_unified_library(mx::metal::Device& device, const FoldedSpec& s) {
        const std::string name =
            "vf_trellis_fold_unified_h" + std::to_string(s.hidden) +
            "_ir" + std::to_string(s.inter_routed) +
            "_is" + std::to_string(s.inter_shared) +
            "_k" + std::to_string(s.topk) +
            "_c" + std::to_string(static_cast<int>(s.gu_code)) + "_" + std::to_string(static_cast<int>(s.dn_code)) +
            "_r" + std::to_string(s.rot_gu) + "_" + std::to_string(s.rot_dn) +
            "_" + std::to_string(s.rot_sh13) + "_" + std::to_string(s.rot_sh2) +
            "_p" + std::to_string(s.parts_gu) + "_" + std::to_string(s.parts_dn) +
            (s.grouped_gu ? "_gg1" : "_gg0") +
            (s.grouped_dn ? "_gd1" : "_gd0") +
            (s.shared_gu_isign ? "_sgu1" : "_sgu0") +
            (s.same_sh13_isign ? "_ssh1" : "_ssh0");

        return device.get_library(name, [&] {
            const auto gu_p = trellis::parameters(s.gu_code);
            const auto dn_p = trellis::parameters(s.dn_code);
            const auto t6_p = trellis::parameters(TrellisCode::T6);
            const int xg_gu = trellis::rotation_group(s.rot_gu);
            const int xg_dn = trellis::rotation_group(s.rot_dn);
            const int xg_sh13 = trellis::rotation_group(s.rot_sh13);
            const int xg_sh2 = trellis::rotation_group(s.rot_sh2);

            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n";
            src += trellis::signs_header;
            src += trellis::codes_header;
            src += trellis::nax_rows_header;
            src += decode_union_words;
            src += fold_fwht128_helper_metal;

            src += "constexpr constant int H = " + std::to_string(s.hidden) + ";\n";
            src += "constexpr constant int IR = " + std::to_string(s.inter_routed) + ";\n";
            src += "constexpr constant int N_GU = " + std::to_string(2 * s.inter_routed) + ";\n";
            src += "constexpr constant int IS = " + std::to_string(s.inter_shared) + ";\n";
            src += "constexpr constant int TOPK = " + std::to_string(s.topk) + ";\n";
            src += "constexpr constant int TABLE_STRIDE = " + std::to_string(dsv41::moe_fused::kMaxTableStride) + ";\n";
            src += "constexpr constant bool GROUPED_GU = " + std::string(s.grouped_gu ? "true" : "false") + ";\n";
            src += "constexpr constant bool GROUPED_DN = " + std::string(s.grouped_dn ? "true" : "false") + ";\n";
            src += "constexpr constant bool SHARED_GU_ISIGN = " + std::string(s.shared_gu_isign ? "true" : "false") + ";\n";

            src += "constexpr constant int W_GU = " + std::to_string(static_cast<int>(s.gu_code)) + ";\n";
            src += "constexpr constant int STEP_GU = " + std::to_string(gu_p.step) + ";\n";
            src += "constexpr constant int FINE_GU = " + std::to_string(gu_p.fine) + ";\n";
            src += "constexpr constant int XG_GU = " + std::to_string(xg_gu) + ";\n";
            src += "constexpr constant int PARTS_GU = " + std::to_string(s.parts_gu) + ";\n";
            src += "constexpr constant int CENTRE_GU_BITS = " + std::to_string(std::bit_cast<int>(gu_p.centre)) + ";\n";
            src += "constexpr constant int RS_GU_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_gu))) + ";\n";

            src += "constexpr constant int W_DN = " + std::to_string(static_cast<int>(s.dn_code)) + ";\n";
            src += "constexpr constant int STEP_DN = " + std::to_string(dn_p.step) + ";\n";
            src += "constexpr constant int FINE_DN = " + std::to_string(dn_p.fine) + ";\n";
            src += "constexpr constant int XG_DN = " + std::to_string(xg_dn) + ";\n";
            src += "constexpr constant int PARTS_DN = " + std::to_string(s.parts_dn) + ";\n";
            src += "constexpr constant int CENTRE_DN_BITS = " + std::to_string(std::bit_cast<int>(dn_p.centre)) + ";\n";
            src += "constexpr constant int RS_DN_BITS = " + std::to_string(std::bit_cast<int>(trellis::rscale_normalizer(s.rot_dn))) + ";\n";

            src += "constexpr constant int XG_SH13 = " + std::to_string(xg_sh13) + ";\n";
            src += "constexpr constant int XG_SH2 = " + std::to_string(xg_sh2) + ";\n";
            src += "constexpr constant int CENTRE_T6_BITS = " + std::to_string(std::bit_cast<int>(t6_p.centre)) + ";\n";
            src += fold_t6_body_metal;
            src += fold_routed_body_metal;

            src += R"metal(
[[kernel]] void trellis_fold_wave2_unified(
    const device uint* sh1_w [[buffer(0)]],
    const device uint* sh3_w [[buffer(1)]],
    const device half* xh_sh1 [[buffer(2)]],
    const device float* xs_sh1 [[buffer(3)]],
)metal";
            int idx2 = 4;
            if (!s.same_sh13_isign) {
                src += "    const device half* xh_sh3 [[buffer(" + std::to_string(idx2++) + ")]],\n";
                src += "    const device float* xs_sh3 [[buffer(" + std::to_string(idx2++) + ")]],\n";
            }
            src += "    const device uint* gu_w [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device half* xh_gu [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device float* xs_gu [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device float* gu_rs [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device uint* gu_osign [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device uint* table [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    const device uint* route_hits [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    constant int& rows [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    constant int& u_cap [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    constant int& route_mode [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    device float* partial_sh13 [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += "    device float* gu_partial [[buffer(" + std::to_string(idx2++) + ")]],\n";
            src += R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    union alignas(16) SharedWave2Smem {
        uint4 t6_stage[4 * 128];
        FoldedUnionSmem t3;
    };
    threadgroup SharedWave2Smem smem;
    constexpr int NX = N_GU / 128;
    const int tg = int(threadgroup_position_in_grid.x);
    const int t3_tgs = NX * u_cap * PARTS_GU;
    if (tg < t3_tgs) {
        const uint u = uint(tg / (NX * PARTS_GU));
        const int rem_u = tg - int(u) * (NX * PARTS_GU);
        const int part = rem_u / NX;
        const int tg_x = rem_u % NX;
        fold_t3_union_partial_body<N_GU, H, XG_GU, W_GU, STEP_GU, FINE_GU, PARTS_GU,
                                   CENTRE_GU_BITS, RS_GU_BITS, GROUPED_GU, SHARED_GU_ISIGN, false>(
            gu_w, xh_gu, xs_gu, gu_rs, gu_osign, nullptr, table, route_hits, route_mode, tg_x, u, part,
            int(thread_position_in_threadgroup.x), thread_index_in_simdgroup,
            int(simdgroup_index_in_threadgroup), gu_partial, smem.t3);
    } else {
        const device half* xh_b = )metal" + std::string(s.same_sh13_isign ? "xh_sh1" : "xh_sh3") + R"metal(;
        const device float* xs_b = )metal" + std::string(s.same_sh13_isign ? "xs_sh1" : "xs_sh3") + R"metal(;
        fold_t6_partial_body<IS, H, XG_SH13, 2>(
            sh1_w, sh3_w, xh_sh1, xs_sh1, xh_b, xs_b, rows, tg - t3_tgs,
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup, partial_sh13, smem.t6_stage);
    }
}
)metal";

            const std::string dn_out_t = (s.parts_dn == 1) ? "device bfloat*" : "device float*";
            src +=
                "[[kernel]] void trellis_fold_wave4_unified(\n"
                "    const device uint* sh2_w [[buffer(0)]],\n"
                "    const device half* xh_sh2 [[buffer(1)]],\n"
                "    const device float* xs_sh2 [[buffer(2)]],\n"
                "    const device uint* dn_w [[buffer(3)]],\n"
                "    const device half* xh_dn [[buffer(4)]],\n"
                "    const device float* xs_dn [[buffer(5)]],\n"
                "    const device float* dn_rs [[buffer(6)]],\n"
                "    const device uint* dn_osign [[buffer(7)]],\n"
                "    const device float* route_w [[buffer(8)]],\n"
                "    const device uint* table [[buffer(9)]],\n"
                "    const device uint* route_hits [[buffer(10)]],\n"
                "    constant int& rows [[buffer(11)]],\n"
                "    constant int& u_cap [[buffer(12)]],\n"
                "    constant int& route_mode [[buffer(13)]],\n"
                "    device float* partial_sh2 [[buffer(14)]],\n"
                "    " + dn_out_t + " dn_partial [[buffer(15)]],\n" + R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    union alignas(16) SharedWave4Smem {
        uint4 t6_stage[4 * 128];
        FoldedUnionSmem t3;
    };
    threadgroup SharedWave4Smem smem;
    constexpr int NX = H / 128;
    const int tg = int(threadgroup_position_in_grid.x);
    const int t3_tgs = NX * u_cap * PARTS_DN;
    if (tg < t3_tgs) {
        const uint u = uint(tg / (NX * PARTS_DN));
        const int rem_u = tg - int(u) * (NX * PARTS_DN);
        const int part = rem_u / NX;
        const int tg_x = rem_u % NX;
        fold_t3_union_partial_body<H, IR, XG_DN, W_DN, STEP_DN, FINE_DN, PARTS_DN,
                                   CENTRE_DN_BITS, RS_DN_BITS, GROUPED_DN, false, true>(
            dn_w, xh_dn, xs_dn, dn_rs, dn_osign, route_w, table, route_hits, route_mode, tg_x, u, part,
            int(thread_position_in_threadgroup.x), thread_index_in_simdgroup,
            int(simdgroup_index_in_threadgroup), dn_partial, smem.t3);
    } else {
        fold_t6_partial_body<H, IS, XG_SH2, 1>(
            sh2_w, sh2_w, xh_sh2, xs_sh2, xh_sh2, xs_sh2, rows, tg - t3_tgs,
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup, partial_sh2, smem.t6_stage);
    }
}
)metal";
            return src;
        });
    }

    FoldedSpec spec_;
    int rows_;
    int route_mode_;
    float swiglu_limit_;
};

inline bool valid_rot_up(int rot) {
    return rot == 128 || rot == 256 || rot == 512 || rot == 1024;
}

inline bool valid_rot_down(int rot) {
    return rot == 128 || rot == 256 || rot == 512;
}

inline bool can_fold_shared_t6(const TrellisExpertBank& bank,
                               const TrellisLinearEntry& sh_w1,
                               const TrellisLinearEntry& sh_w3,
                               const TrellisLinearEntry& sh_w2,
                               int rows,
                               int topk) {
    if (!fold_moe_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        !mx::metal::is_nax_available() ||
        rows < 1 || rows > folded_max_rows ||
        (rows > union_split_max_rows && !decode_union_compact(rows, rows * topk, bank.num_experts)) ||
        topk < 1 || topk > 16 ||
        bank.num_experts < 1 ||
        bank.hidden <= 0 || bank.inter <= 0 ||
        !trellis::prefill_tile_aligned(bank.gu) ||
        !trellis::prefill_tile_aligned(bank.dn) ||
        !valid_rot_up(bank.rot_gu) ||
        !valid_rot_down(bank.rot_dn) ||
        bank.hidden % bank.rot_gu != 0 ||
        bank.inter % bank.rot_dn != 0 ||
        bank.gu.n != 2 * bank.inter || bank.gu.k != bank.hidden ||
        bank.dn.n != bank.hidden || bank.dn.k != bank.inter) {
        return false;
    }
    if (sh_w1.code != TrellisCode::T6 || sh_w3.code != TrellisCode::T6 || sh_w2.code != TrellisCode::T6 ||
        sh_w1.grouped_words || sh_w3.grouped_words || sh_w2.grouped_words ||
        sh_w1.k != bank.hidden || sh_w3.k != bank.hidden ||
        sh_w1.n != sh_w3.n || sh_w1.n <= 0 || sh_w1.n % 128 != 0 ||
        sh_w2.k != sh_w1.n || sh_w2.n != bank.hidden ||
        sh_w1.rot_in != sh_w3.rot_in ||
        !valid_rot_up(sh_w1.rot_in) ||
        !valid_rot_down(sh_w2.rot_in) ||
        bank.hidden % sh_w1.rot_in != 0 ||
        sh_w2.k % sh_w2.rot_in != 0) {
        return false;
    }
    return true;
}

struct FoldedSplitPlan {
    int parts_gu;
    int parts_dn;
    bool unified_wave24;

    bool operator==(const FoldedSplitPlan&) const = default;
};

// Set VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS to control the row cutoff for split-K folded MoE.
// The default cutoff is 16 rows above 32 GPU cores and 8 rows otherwise.
// Rows above the cutoff run single-part unified waves.
inline int fold_split_max_rows(int gpu_cores = vf::device_gpu_cores()) {
    if (const char* env = std::getenv("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS"); env && *env) {
        char* end = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (*end == '\0' && value >= 0 && value <= folded_max_rows) {
            return static_cast<int>(value);
        }
    }
    return (gpu_cores > 32) ? union_split_max_rows : 8;
}

inline FoldedSplitPlan folded_split_plan(const TrellisExpertBank& bank,
                                         int rows,
                                         int gpu_cores = vf::device_gpu_cores()) {
    const bool use_high_split = rows <= fold_split_max_rows(gpu_cores);
    return {
        use_high_split ? decode_union_parts(bank.gu, rows) : 1,
        use_high_split ? decode_union_parts(bank.dn, rows) : 1,
        !use_high_split,
    };
}

inline std::optional<Array> try_forward_folded_t6(const TrellisExpertBank& bank,
                                                  const TrellisLinearEntry& sh_w1,
                                                  const TrellisLinearEntry& sh_w3,
                                                  const TrellisLinearEntry& sh_w2,
                                                  const Array& x,
                                                  const Array& ids,
                                                  const Array& weights,
                                                  float swiglu_limit,
                                                  const FoldedHcInput* hc = nullptr,
                                                  int gpu_cores = vf::device_gpu_cores()) {
    if (x.ndim() != 2 || ids.ndim() != 2 || weights.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || ids.dtype() != mx::uint32 || weights.dtype() != mx::float32) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    const int topk = ids.shape(1);
    if (x.shape(1) != bank.hidden || ids.shape(0) != rows ||
        weights.shape(0) != rows || weights.shape(1) != topk ||
        !can_fold_shared_t6(bank, sh_w1, sh_w3, sh_w2, rows, topk)) {
        return std::nullopt;
    }
    const bool hc_enabled = hc != nullptr && hc->residual != nullptr && hc->post != nullptr && hc->comb != nullptr;
    if (hc != nullptr && !hc_enabled) {
        return std::nullopt;
    }
    if (hc_enabled) {
        if (hc->residual->dtype() != mx::bfloat16 ||
            hc->post->dtype() != mx::float32 ||
            hc->comb->dtype() != mx::float32 ||
            hc->residual->shape() != mx::Shape{rows, 4, bank.hidden} ||
            hc->post->shape() != mx::Shape{rows, 4} ||
            hc->comb->shape() != mx::Shape{rows, 4, 4}) {
            return std::nullopt;
        }
    }

    const int total_routes = rows * topk;
    const bool single_row = (rows == 1);
    const bool use_compact = decode_union_compact(rows, total_routes, bank.num_experts);
    const int route_mode = single_row ? 0 : (use_compact ? 2 : 1);
    const bool same_sh13 = trellis::same_input_signs(sh_w1, sh_w3);
    const auto split = folded_split_plan(bank, rows, gpu_cores);

    const FoldedSpec spec{
        bank.hidden,
        bank.inter,
        sh_w1.n,
        bank.num_experts,
        topk,
        bank.gu.code,
        bank.dn.code,
        bank.rot_gu,
        bank.rot_dn,
        sh_w1.rot_in,
        sh_w2.rot_in,
        split.parts_gu,
        split.parts_dn,
        bank.gu.grouped_words,
        bank.dn.grouped_words,
        bank.shared_gu_isign,
        same_sh13,
        hc_enabled,
        split.unified_wave24,
    };

    std::vector<Array> inputs = {
        mx::contiguous(x),
        mx::contiguous(mx::reshape(ids, {-1})),
        mx::contiguous(mx::reshape(weights, {-1})),
        bank.gu.words, bank.gu.rscale, bank.gu.isign, bank.gu.osign,
        bank.dn.words, bank.dn.rscale, bank.dn.isign, bank.dn.osign,
        sh_w1.words, sh_w1.rscale, sh_w1.isign, sh_w1.osign,
        sh_w3.words, sh_w3.rscale, sh_w3.isign, sh_w3.osign,
        sh_w2.words, sh_w2.rscale, sh_w2.isign, sh_w2.osign,
    };
    if (hc_enabled) {
        inputs.push_back(mx::contiguous(*hc->residual));
        inputs.push_back(mx::contiguous(*hc->post));
        inputs.push_back(mx::contiguous(*hc->comb));
    }

    ++folded_calls;
    const mx::Shape out_shape = hc_enabled ? mx::Shape{rows, 4, bank.hidden} : mx::Shape{rows, bank.hidden};
    return Array(out_shape, mx::bfloat16,
                 std::make_shared<TrellisFoldedMoEPrimitive>(
                     mx::to_stream(mx::Device::gpu), spec, rows, route_mode, swiglu_limit),
                 std::move(inputs));
}

} // namespace vf::trellis_moe
