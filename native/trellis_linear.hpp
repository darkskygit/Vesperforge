#pragma once

// The projection follows FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0
// Tile addressing and the decode and prefill conventions follow oMLX (Apache-2.0).
// codes.py: bf407591b5aaa5bdf6ca29cc621332d5b18d3fd1093b4bb540a13dea5fdf52fc
// gemv.py: 9a8de41a4ef56eab292900e3794e4a703b3280ba22d21ec4fa05c14b007b194a
// gemm.py: 837e319e85875f55503e2dafa2c3cc2078e1af8a612fcb2f7d0cb4e26b689087

#include "metal_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vf {

// The numeric values are the number of U32 words in a 16 x 16 tile.
enum class TrellisCode : uint32_t {
    T2 = 16, T2p5 = 20, T3 = 24, T3p5 = 28, T4 = 32, T5 = 40, T6 = 48,
};

struct TrellisLinearEntry {
    TrellisCode code;
    int n;
    int k;
    int rot_in;
    mlx::core::array words;
    mlx::core::array rscale;
    mlx::core::array isign;
    mlx::core::array osign;
    mlx::core::array signs_concat;
};

namespace trellis {
namespace mx = mlx::core;
using mx::array;

inline constexpr int prefill_rows = 16;
// Fit a full verification batch in one weight pass and bound the per-thread accumulators.
inline constexpr int decode_tile_rows = 24;
inline constexpr int threads = 128;

inline int rotation_group(int rot) {
    return std::min(rot, 512);
}

inline float rscale_normalizer(int rot_in, bool prefill) {
    // Prefill normalizes the input before casting to half. Decode defers that factor.
    return static_cast<float>(1.0 / std::sqrt(prefill ? 128.0 : double(rot_in) * 128.0));
}

inline constexpr auto signs_header = R"metal(
template <typename Signs>
inline float with_sign(float v, Signs signs, int i) {
    return as_type<float>(as_type<uint>(v) ^ (((signs[i / 32] >> (i % 32)) & 1u) << 31));
}
)metal";

inline constexpr auto rotate_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int XG = ROT < 512 ? ROT : 512;
    constexpr int GROUPS = ROT / XG;
    const int tid = int(thread_position_in_threadgroup.x);
    const int m = int(threadgroup_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.x) * ROT;
    device half* out = xh + size_t(m) * K + first;
    device float* sums = xsum + size_t(m) * (K / XG) + first / XG;

    // The prefill matrix instructions read every row of the tile.
    if (m >= rows) {
        for (int i = tid; i < ROT; i += 128) out[i] = half(0);
        if (tid < GROUPS) sums[tid] = 0.0f;
        return;
    }

    #ifdef VF_TRELLIS_MOE
    const int source = DN ? m : (PREFILL ? int(order[m]) : m) / TOPK;
    const device X* in = x + size_t(source) * (DN ? 2 * K : K) + first;
    const auto mask = signs + size_t(experts[m]) * SIGN_STRIDE;
    auto read = [&](int i) {
        if constexpr (DN) return trellis_swiglu(float(in[i]), float(in[K + i]), limit);
        return float(in[i]);
    };
    #else
    const device X* in = x + size_t(m) * K + first;
    const auto mask = signs;
    auto read = [&](int i) { return float(in[i]); };
    #endif
    threadgroup float values[ROT];
    for (int i = tid; i < ROT; i += 128) values[i] = with_sign(read(i), mask, first + i);
    if constexpr (!PREFILL) {
        // Summing a split of the FWHT before rounding keeps only the first
        // column of its inner transform. Apply the remaining butterflies to it.
        if (tid < GROUPS) {
            float v[GROUPS];
            for (int i = 0; i < GROUPS; ++i) v[i] = with_sign(read(i * XG), mask, first + i * XG);
            for (int h = 1; h < GROUPS; h *= 2) {
                for (int j = 0; j < GROUPS; j += 2 * h) {
                    for (int i = j; i < j + h; ++i) {
                        const float a = v[i], b = v[i + h];
                        v[i] = a + b;
                        v[i + h] = a - b;
                    }
                }
            }
            sums[tid] = float(XG) * v[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = 1; h < ROT; h *= 2) {
        for (int p = tid; p < ROT / 2; p += 128) {
            const int i = (p / h) * (2 * h) + p % h;
            const float a = values[i], b = values[i + h];
            values[i] = a + b;
            values[i + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if constexpr (PREFILL) {
        const int lane = int(thread_index_in_simdgroup);
        for (int g = int(simdgroup_index_in_threadgroup); g < GROUPS; g += 4) {
            float sum = 0.0f;
            for (int i = lane; i < XG; i += 32) {
                const int j = g * XG + i;
                const half v = half(values[j] * norm);
                out[j] = v;
                sum += float(v);
            }
            sum = simd_sum(sum);
            if (lane == 0) sums[g] = sum;
        }
    } else {
        for (int i = tid; i < ROT; i += 128) out[i] = half(values[i] / 64.0f);
    }
)metal";

inline constexpr auto codes_header = R"metal(
template <int W, int STEP, int FINE>
struct Tile {
    const device uint* base;
    int stride;

    inline uint packet_word(int g, int w) const {
        constexpr int GW = W / 4;
        const int ordered = w < 4 ? 4 * g + w : 16 + g * (GW - 4) + w - 4;
        return base[(ordered / 4 * stride) * 4 + ordered % 4];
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
        constexpr uint syav[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
        constexpr uint k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
        constexpr uint k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
        constexpr uint nibble = 0x0f0f0f0f;
        const int end = (q + 1) * STEP;
        const int hi = (end / 32 + 2 * STEP - 1) % (2 * STEP);
        const int shift = end % 32;
        uint state = coarse(hi);
        if (shift != 0) state = (state << shift) | (coarse((hi + 1) % (2 * STEP)) >> (32 - shift));
        const int phase = q % 4;
        if constexpr (FINE == 0) {
            const uint r = state * syav[phase];
            return as_type<uchar4>(r + (r & 0x87878787u) * 17u);
        } else {
            if constexpr (STEP == 6) state &= 0x00ffffffu;
            const uint a = state * k0[phase];
            uint c = (a & nibble) + ((a >> 4) & nibble);
            if constexpr (STEP != 6) c += (state * k1[phase]) & nibble;
            if constexpr (FINE == 2) {
                return as_type<uchar4>(c + 4u * ((fine(q / 4) >> (2 * phase)) & 0x03030303));
            } else if constexpr (FINE == 3) {
                const int start = 3 * (q / 8);
                const int t = q % 8;
                uint f;
                if (t < 6) {
                    f = (fine(start + t / 2) >> (3 * (t % 2))) & 0x07070707u;
                } else if (t == 6) {
                    f = ((fine(start) >> 6) & 0x03030303u) |
                        ((fine(start + 1) >> 4) & 0x04040404u);
                } else {
                    f = ((fine(start + 1) >> 7) & 0x01010101u) |
                        ((fine(start + 2) >> 5) & 0x06060606u);
                }
                return as_type<uchar4>(4u * c + 7u * f);
            } else {
                return as_type<uchar4>(4u * c + 3u * ((fine(q / 2) >> (4 * (q % 2))) & nibble));
            }
        }
    }
};

template <int K, int W, int STEP, int FINE>
inline Tile<W, STEP, FINE> open_tile(const device uint* w, int r, int c) {
    constexpr int KT = K / 16;
    constexpr int REM = KT % 32;
    const int g = c / 32;
    const int stride = REM != 0 && g == KT / 32 ? REM : 32;
    const size_t packet = (size_t(r) * KT + g * 32) * W + (c % 32) * 4;
    return {w + packet, stride};
}
)metal";

inline constexpr auto decode_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int S = K / XG;
    const int n = int(thread_position_in_grid.x);
    const int first_row = int(threadgroup_position_in_grid.y) * MT;
    const int split = int(threadgroup_position_in_grid.z);
    float acc[MT] = {};
    const int first = split * XG;
    #ifdef VF_TRELLIS_MOE
    const device uint* bank = w + size_t(experts[first_row]) * (size_t(N / 16) * (K / 16) * W);
    #else
    const device uint* bank = w;
    #endif
    for (int c = first; c < first + XG; c += 16) {
        const auto tile = open_tile<K, W, STEP, FINE>(bank, n / 16, c / 16);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uchar4 bytes = tile.quad((n % 16) * 4 + q);
            const float4 b = float4(as_type<half4>(ushort4(bytes)));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (first_row + m < rows) {
                    const device half* p = xh + size_t(first_row + m) * K + c + 4 * q;
                    acc[m] = fma(float(p[0]), b[0], acc[m]);
                    acc[m] = fma(float(p[1]), b[1], acc[m]);
                    acc[m] = fma(float(p[2]), b[2], acc[m]);
                    acc[m] = fma(float(p[3]), b[3], acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int row = first_row + m;
        if (row < rows) {
            const float offset = centre * xsum[size_t(row) * S + split];
            partial[(size_t(row) * S + split) * N + n] = acc[m] * (64.0f * 16777216.0f) - offset;
        }
    }
)metal";

inline constexpr auto gemm_source = R"metal(
    constexpr int BM = 16, BN = 64, BK = 32, SN = 16;
    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    #ifdef VF_TRELLIS_MOE
    const int tile_id = int(threadgroup_position_in_grid.y);
    if (uint(tile_id) >= count[0]) return;
    const device uint* tile_info = tiles + tile_id * 4;
    const int row = int(tile_info[0]), len = int(tile_info[2]);
    const device uint* bank = w + size_t(tile_info[1]) * (size_t(N / 16) * (K / 16) * W);
    #else
    const int row = int(threadgroup_position_in_grid.y) * BM;
    const int len = min(BM, rows - row);
    const device uint* bank = w;
    #endif
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int split = int(threadgroup_position_in_grid.z);
    threadgroup half a[BM * BK];
    threadgroup half b[BN * BK];
    threadgroup float result[BM * BN];

    #ifdef VF_TRELLIS_NAX
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using Input = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    Input ta(a, Extents(BK, BM), Strides{1, BK});
    Input tb(b, Extents(BK, BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using Slice = decltype(ta.template slice<BK, BM>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<Slice, Slice, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    #else
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    #endif

    const int first = split * (K / S);
    for (int k = first; k < first + K / S; k += BK) {
        for (int i = tid; i < BM * BK; i += 128) {
            #ifdef VF_TRELLIS_MOE
            // Incomplete expert tiles read the explicitly zeroed sentinel row.
            const int m = i / BK < len ? row + i / BK : rows;
            #else
            const int m = row + i / BK;
            #endif
            a[i] = xh[size_t(m) * K + k + i % BK];
        }
        for (int i = tid; i < BN * BK / 4; i += 128) {
            const int n = col + i / (BK / 4);
            const int c = k + (i % (BK / 4)) * 4;
            const auto tile = open_tile<K, W, STEP, FINE>(bank, n / 16, c / 16);
            const half4 v = half4(tile.quad((n % 16) * 4 + (c % 16) / 4));
            for (int j = 0; j < 4; ++j) b[4 * i + j] = half(256.0h + v[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #ifdef VF_TRELLIS_NAX
        auto at = ta.template slice<BK, BM>(0, 0);
        auto bt = tb.template slice<BK, SN>(0, sg * SN);
        op.run(at, bt, acc);
        #else
        for (int p = 0; p < BK; p += 8) {
            simdgroup_half8x8 ma[2], mb[2];
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(ma[i], a + i * 8 * BK + p, BK);
                simdgroup_load(mb[i], b + (sg * SN + i * 8) * BK + p, BK, ulong2(0, 0), true);
            }
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
        }
        #endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #ifdef VF_TRELLIS_NAX
    Output out(result, Extents(BN, BM), Strides{1, BN});
    acc.store(out.template slice<SN, BM>(sg * SN, 0));
    #else
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], result + i * 8 * BN + sg * SN + j * 8, BN);
    }
    #endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < BM * BN; i += 128) {
        const int m = row + i / BN;
        if (i / BN < len) partial[(size_t(m) * S + split) * N + col + i % BN] = result[i];
    }
)metal";

inline constexpr auto finish_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const int tid = int(thread_position_in_threadgroup.x);
    const int base = int(threadgroup_position_in_grid.x) * 128;
    const int m = int(threadgroup_position_in_grid.y);
    const int n = base + tid;
    const int lane = int(thread_index_in_simdgroup);
    threadgroup float vals[128];
    threadgroup float offset;
    if constexpr (PREFILL) {
        if (tid == 0) {
            float sum = 0.0f;
            for (int i = 0; i < XGROUPS; ++i) sum += xsum[size_t(m) * XGROUPS + i];
            offset = (centre + 256.0f) * sum;
        }
    }
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) sum += partial[(size_t(m) * S + s) * N + n];
    if constexpr (PREFILL) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum -= offset;
    }
    #ifdef VF_TRELLIS_MOE
    const uint expert = experts[m];
    const auto mask = signs + size_t(expert) * (N / 32);
    const float normalized_scale = float(scale[size_t(expert) * N + n]) * rs_scale;
    #else
    const auto mask = signs + K / 32;
    const float normalized_scale = float(scale[n]) * rs_scale;
    #endif
    float v = sum * normalized_scale;
    for (uint bit = 1; bit < 32; bit *= 2) {
        const float p = simd_shuffle_xor(v, bit);
        v = (uint(lane) & bit) ? p - v : v + p;
    }
    vals[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = 32; h < 128; h *= 2) {
        if (tid < 64) {
            const int i = (tid / h) * (2 * h) + tid % h;
            const float a = vals[i], b = vals[i + h];
            vals[i] = a + b;
            vals[i + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #ifdef VF_TRELLIS_MOE
    const float result = with_sign(vals[tid], mask, n);
    if constexpr (DN) {
        const int route = PREFILL ? int(order[m]) : m;
        y[size_t(route) * N + n] = Y(result * route_w[route]);
    } else {
        y[size_t(m) * N + n] = Y(result);
    }
    #else
    y[size_t(m) * N + n] = bfloat(with_sign(vals[tid], mask, n));
    #endif
)metal";

struct CodeParameters {
    int step;
    int fine;
    float centre;
};

inline CodeParameters parameters(TrellisCode code) {
    constexpr float syav_centre = 32347.0f / 256.0f;
    switch (code) {
        case TrellisCode::T2:   return {8, 0, syav_centre};
        case TrellisCode::T2p5: return {10, 0, syav_centre};
        case TrellisCode::T3:   return {12, 0, syav_centre};
        case TrellisCode::T3p5: return {6, 2, 21.0f};
        case TrellisCode::T4:   return {8, 2, 28.5f};
        case TrellisCode::T5:   return {8, 3, 114.5f};
        case TrellisCode::T6:   return {8, 4, 112.5f};
    }
    throw std::invalid_argument("unknown trellis code");
}

inline std::vector<array> rotate(const TrellisLinearEntry& tr, const array& x,
                                 int padded_rows, bool prefill) {
    static const auto kernel = vf::metal_kernel(
        "trellis_rotate", {"x", "signs", "rows", "norm"}, {"xh", "xsum"}, rotate_source, signs_header);
    return kernel(
        {x, tr.signs_concat, array(x.shape(0)), array(static_cast<float>(1 / std::sqrt(double(tr.rot_in))))},
        {{padded_rows, tr.k}, {padded_rows, tr.k / rotation_group(tr.rot_in)}},
        {mx::float16, mx::float32}, {threads * (tr.k / tr.rot_in), padded_rows, 1}, {threads, 1, 1},
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"PREFILL", prefill}},
        std::nullopt, false, mx::Device::gpu);
}

inline array finish(const TrellisLinearEntry& tr, const array& partial,
                    const array& sums, float centre, bool prefill) {
    static const auto kernel = vf::metal_kernel(
        "trellis_finish", {"partial", "xsum", "scale", "signs", "centre", "rs_scale"},
        {"y"}, finish_source, signs_header);
    const int rows = partial.shape(0);
    return kernel({partial, sums, tr.rscale, tr.signs_concat, array(centre),
                   array(rscale_normalizer(tr.rot_in, prefill))},
                  {{rows, tr.n}}, {mx::bfloat16}, {tr.n, rows, 1}, {threads, 1, 1},
                  {{"N", tr.n}, {"K", tr.k}, {"S", partial.shape(1)}, {"XGROUPS", sums.shape(1)},
                   {"PREFILL", prefill}}, std::nullopt, false, mx::Device::gpu)[0];
}

inline array dense_decode(const TrellisLinearEntry& tr, const array& x) {
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_decode", {"w", "xh", "xsum", "rows", "centre"}, {"partial"},
        decode_source, codes_header);
    const int rows = x.shape(0);
    const int passes = (rows + decode_tile_rows - 1) / decode_tile_rows;
    const int mt = (rows + passes - 1) / passes;
    const int xg = rotation_group(tr.rot_in);
    const int splits = tr.k / xg;
    const auto spec = parameters(tr.code);
    const auto rotated = rotate(tr, x, rows, false);
    const auto partial = kernel(
        {tr.words, rotated[0], rotated[1], array(rows), array(spec.centre)},
        {{rows, splits, tr.n}}, {mx::float32}, {tr.n, passes, splits}, {threads, 1, 1},
        {{"K", tr.k}, {"N", tr.n}, {"XG", xg}, {"MT", mt}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}}, std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial, rotated[1], spec.centre, false);
}

inline array prefill_tiles(const TrellisLinearEntry& tr, const std::vector<array>& rotated,
                           int rows, bool nax) {
    static const auto simd_kernel = vf::metal_kernel(
        "trellis_gemm_simd", {"w", "xh", "rows"}, {"partial"}, gemm_source,
        std::string("#include <metal_simdgroup_matrix>\n") + codes_header);
    const auto& kernel = [&]() -> const auto& {
        if (!nax) return simd_kernel;
        static const auto nax_kernel = vf::metal_kernel(
            "trellis_gemm_nax", {"w", "xh", "rows"}, {"partial"}, gemm_source,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                        "#define VF_TRELLIS_NAX\n") + codes_header);
        return nax_kernel;
    }();
    constexpr int bn = 64;
    const int tiles = rotated[0].shape(0) / prefill_rows;
    const int splits = size_t(tiles) * (tr.n / bn) < 128 ? 4 : 1;
    const auto spec = parameters(tr.code);
    const auto partial = kernel(
        {tr.words, rotated[0], array(rows)}, {{rows, splits, tr.n}}, {mx::float32},
        {threads * (tr.n / bn), tiles, splits}, {threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"S", splits}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}}, std::nullopt, false, mx::Device::gpu)[0];
    return finish(tr, partial, rotated[1], spec.centre, true);
}

inline array dense_prefill(const TrellisLinearEntry& tr, const array& x, bool nax) {
    const int rows = x.shape(0);
    const int padded = (rows + prefill_rows - 1) / prefill_rows * prefill_rows;
    return prefill_tiles(tr, rotate(tr, x, padded, true), rows, nax);
}

inline array project_linear(const TrellisLinearEntry& tr, const array& x,
                            bool exact_lanes, bool verify_nax = false) {
    if (x.ndim() == 0 || x.shape(-1) != tr.k || tr.words.ndim() != 2) {
        throw std::invalid_argument("invalid dense trellis projection shape");
    }
    auto shape = x.shape();
    shape.back() = tr.n;
    const int rows = static_cast<int>(x.size() / tr.k);
    if (rows == 0) return mx::zeros(shape, x.dtype());
    const auto flat = mx::reshape(mx::astype(x, mx::bfloat16, mx::Device::gpu), {rows, tr.k}, mx::Device::gpu);
    auto out = [&] {
        if (rows >= 5 && (!exact_lanes || verify_nax)) {
            return dense_prefill(tr, flat, mx::metal::is_nax_available());
        }
        constexpr int chunk = decode_tile_rows;
        if (rows <= chunk) return dense_decode(tr, flat);
        std::vector<array> chunks;
        chunks.reserve((rows + chunk - 1) / chunk);
        for (int start = 0; start < rows; start += chunk) {
            chunks.push_back(dense_decode(tr, mx::slice(flat, {start, 0},
                                                       {std::min(start + chunk, rows), tr.k}, mx::Device::gpu)));
        }
        return mx::concatenate(chunks, 0, mx::Device::gpu);
    }();
    return mx::reshape(mx::astype(out, x.dtype(), mx::Device::gpu), std::move(shape), mx::Device::gpu);
}

} // namespace trellis
} // namespace vf
