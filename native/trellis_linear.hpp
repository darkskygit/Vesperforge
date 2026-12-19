#pragma once

// The projection follows FITQ FORMAT.md section 6 (Morrowmake, CC BY 4.0).
// SHA-256: 19607407e89c23f81713239608d48541d9a7e518cd27aed026bf7bdd011ec8a0
// Tile addressing and the decode and prefill conventions follow oMLX (Apache-2.0).
// codes.py: bf407591b5aaa5bdf6ca29cc621332d5b18d3fd1093b4bb540a13dea5fdf52fc
// gemv.py: 9a8de41a4ef56eab292900e3794e4a703b3280ba22d21ec4fa05c14b007b194a
// NAX row kernels adapt oMLX #6574 at d8c48494de3badf4d949cd89399e78819dc1545a
// (Apache-2.0, copyright oMLX contributors).
// nax_rows.py: a66903705033a289c7098ed5dc8a177c134dc84b1b28203d015a2c080e9e282d
// gemm.py: 837e319e85875f55503e2dafa2c3cc2078e1af8a612fcb2f7d0cb4e26b689087

#include "metal_kernel.hpp"

#include <algorithm>
#include <bit>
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
    const int source = DN ? m : (ORDERED_X ? int(order[m]) : m) / TOPK;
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
    if constexpr (!PREFILL_SUM) {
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
    if constexpr (PREFILL_SUM) {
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
template <int STEP, int FINE, typename Words>
inline uchar4 decode_quad(Words words, int q);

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
        return decode_quad<STEP, FINE>(*this, q);
    }
};

template <int STEP, int FINE, typename Words>
inline uchar4 decode_quad(Words words, int q) {
    constexpr uint syav[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
    constexpr uint k0[] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
    constexpr uint k1[] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};
    constexpr uint nibble = 0x0f0f0f0f;
    const int end = (q + 1) * STEP;
    const int hi = (end / 32 + 2 * STEP - 1) % (2 * STEP);
    const int shift = end % 32;
    uint state = words.coarse(hi);
    if (shift != 0) state = (state << shift) | (words.coarse((hi + 1) % (2 * STEP)) >> (32 - shift));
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
            return as_type<uchar4>(c + 4u * ((words.fine(q / 4) >> (2 * phase)) & 0x03030303));
        } else if constexpr (FINE == 3) {
            const int start = 3 * (q / 8);
            const int t = q % 8;
            uint f;
            if (t < 6) {
                f = (words.fine(start + t / 2) >> (3 * (t % 2))) & 0x07070707u;
            } else if (t == 6) {
                f = ((words.fine(start) >> 6) & 0x03030303u) |
                    ((words.fine(start + 1) >> 4) & 0x04040404u);
            } else {
                f = ((words.fine(start + 1) >> 7) & 0x01010101u) |
                    ((words.fine(start + 2) >> 5) & 0x06060606u);
            }
            return as_type<uchar4>(4u * c + 7u * f);
        } else {
            return as_type<uchar4>(4u * c + 3u * ((words.fine(q / 2) >> (4 * (q % 2))) & nibble));
        }
    }
}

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
                                 int padded_rows, bool prefill_sum) {
    static const auto kernel = vf::metal_kernel(
        "trellis_rotate", {"x", "signs", "rows", "norm"}, {"xh", "xsum"}, rotate_source, signs_header);
    return kernel(
        {x, tr.signs_concat, array(x.shape(0)), array(static_cast<float>(1 / std::sqrt(double(tr.rot_in))))},
        {{padded_rows, tr.k}, {padded_rows, tr.k / rotation_group(tr.rot_in)}},
        {mx::float16, mx::float32}, {threads * (tr.k / tr.rot_in), padded_rows, 1}, {threads, 1, 1},
        {{"X", x.dtype()}, {"K", tr.k}, {"ROT", tr.rot_in}, {"PREFILL_SUM", prefill_sum}},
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

inline constexpr auto nax_rotate_header = R"metal(
template <int K, int KR, int ROT, int XHS>
inline void trellis_rotate_rows(const device bfloat* x, const device uint* signs, int k0, int rows,
                                threadgroup float* xs, threadgroup half* xh, threadgroup float* xsum_t,
                                uint tid, uint lane, uint sg) {
    constexpr int T = 256;
    if constexpr (ROT < 512 || ROT < KR) {
        constexpr int VPL = ROT / 32;
        constexpr int NBK = KR / ROT;
        for (int t = int(sg); t < rows * NBK; t += T / 32) {
            const int mt = t / NBK;
            const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
            const int j = (t % NBK) * ROT + int(lane) * VPL;
            const int j0 = k0 + j;
            const uint sbits = signs[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float v = as_type<float>(uint(xm[j0 + r]) << 16);
                u[r] = ((sbits >> r) & 1u) ? -v : v;
            }
            if (lane == 0u) xs[t] = float(ROT) * u[0];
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
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[mt * XHS + j + r] = half(u[r] * (1.0f / 64.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(rows)) {
            float t = 0.0f;
            for (int b = 0; b < NBK; ++b) t += xs[tid * NBK + b];
            xsum_t[tid] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        constexpr int PPT = KR / T, NSB = ROT / KR, M8 = KR / 8;
        constexpr int MPT = (M8 + T - 1) / T;
        const int rbase = (k0 / ROT) * ROT;
        const int kh = (k0 - rbase) / KR;
        for (int mt = 0; mt < rows; ++mt) {
            const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
            {
                float u[PPT];
                const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
                #pragma unroll
                for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
                #pragma unroll
                for (int sb = 0; sb < NSB; ++sb) {
                    const int j0 = rbase + sb * KR + jl;
                    const uint sbits = signs[j0 >> 5] >> (j0 & 31);
                    const uint nb = popcount(uint(kh & sb)) & 1u;
                    const device uint* xp = (const device uint*)(xm + j0);
                    #pragma unroll
                    for (int r2 = 0; r2 < PPT / 2; ++r2) {
                        const uint p = xp[r2];
                        const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                        u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                        u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
                    }
                }
                if (tid == 0) xsum_t[mt] = float(KR) * u[0];
                #pragma unroll
                for (int h = 1; h < PPT; h <<= 1) {
                    #pragma unroll
                    for (int r = 0; r < PPT; ++r) {
                        if ((r & h) == 0) {
                            const float a = u[r], b = u[r + h];
                            u[r] = a + b;
                            u[r + h] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (uint dl = 1; dl < 32u; dl <<= 1) {
                    const bool up = (lane & dl) != 0u;
                    #pragma unroll
                    for (int r = 0; r < PPT; ++r) {
                        const float yv = simd_shuffle_xor(u[r], dl);
                        u[r] = up ? yv - u[r] : u[r] + yv;
                    }
                }
                #pragma unroll
                for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int mi = 0; mi < MPT; ++mi) {
                const int m = int(tid) + mi * T;
                if (m < M8) {
                    float o[8];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + m];
                    #pragma unroll
                    for (int h = 1; h < 8; h <<= 1) {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            if ((g & h) == 0) {
                                const float a = o[g], b = o[g + h];
                                o[g] = a + b;
                                o[g + h] = a - b;
                            }
                        }
                    }
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) xh[mt * XHS + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
)metal";

inline constexpr auto nax_rotate_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int T = 256;
    threadgroup float xs[KR];
    threadgroup half xh[XHS];
    threadgroup float xsum_t[1];
    const uint tid = thread_position_in_threadgroup.x;
    const int tg = int(threadgroup_position_in_grid.x);
    const int split = tg % NSPLIT, row = tg / NSPLIT;
    const int k0 = split * KR;
    trellis_rotate_rows<K, KR, ROT, XHS>(x + size_t(row) * K, signs, k0, 1, xs, xh, xsum_t, tid,
                                         thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
    for (int j = int(tid); j < KR; j += T) xd[size_t(row) * K + k0 + j] = xh[j];
    if (tid == 0) xsd[row * NSPLIT + split] = xsum_t[0];
)metal";

inline constexpr auto nax_rows_header = R"metal(
// A lane holds one four-row group of the tile and the previous group's
// last word. The codebook decoder uses the same word windows as Tile.
template <int W, int STEP, int FINE>
struct TrellisRowGroup {
    uint4 first;
    uint previous;
    uint tail[W > 16 ? W / 4 - 4 : 1];

    inline uint coarse(int i) const {
        if (i == 2 * STEP - 1) return previous;
        if constexpr (FINE == 0) return i < 4 ? first[i] : tail[i - 4];
        return tail[2 * FINE - 4 + i];
    }

    inline uint fine(int i) const {
        return i < 4 ? first[i] : tail[i - 4];
    }
};

template <int K, int W, int STEP, int FINE>
inline TrellisRowGroup<W, STEP, FINE> trellis_load_row_group(const device uint4* row, int col, int group) {
    constexpr int NB = W / 4 - 4, REM = (K / 16) % 32;
    const int stride = REM > 0 && col / 32 == K / 512 ? REM : 32;
    const device uint4* tile = row + (col / 32) * (W / 4 * 32) + col % 32;
    TrellisRowGroup<W, STEP, FINE> words;
    words.first = tile[group * stride];
    if constexpr (NB > 0) {
        const int prev = ((group + 3) & 3) * NB + NB - 1;
        words.previous = tile[(4 + prev / 4) * stride][prev % 4];
        #pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int j = group * NB + i;
            words.tail[i] = tile[(4 + j / 4) * stride][j % 4];
        }
    } else {
        words.previous = tile[((group + 3) & 3) * stride].w;
    }
    return words;
}

inline uint f2bf(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void fwht128_simd(thread float* z, uint lane) {
    #pragma clang fp reassociate(off) contract(off)
    float a, b;
    a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
    a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
    a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = simd_shuffle_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}

inline half4 load_half4(const threadgroup half* p) { return *(const threadgroup half4*)p; }
inline half4 load_half4(const device half* p) { return *(const device half4*)p; }
)metal";

inline constexpr auto nax_rows_setup = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int W4 = W / 4;
    constexpr int STEPS = KR / 128;
    constexpr int NCT = N / 16;
    constexpr float norm = as_type<float>(uint(NORM_BITS));
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[M_CAP];
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = tg / NSPLIT, split = tg % NSPLIT;
    const int k0 = split * KR;
    threadgroup uint4* st = stage + sg * 128;
    threadgroup uint2* st2 = (threadgroup uint2*)st;
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const int wsw = (dg & 1) << 2;
    const device uint4* wrow = (const device uint4*)w + size_t(blk * 8 + int(sg)) * (K / 16) * W4;
    // Coordinates of this lane in the two 8-row halves of the MPP tile.
    const int qid = int(lane) >> 2;
    const int fm = (qid & 4) | ((int(lane) >> 1) & 3);
    const int fn = ((qid & 2) | (int(lane) & 1)) * 4;
    const int rbase_s = (fm >> 1) * 8, rlow = (4 * (fm & 1)) | (fn >> 2), rsw = ((fm >> 1) & 1) << 2;

    auto words = trellis_load_row_group<K, W, STEP, FINE>(wrow, k0 / 16 + dt, dg);
)metal";

inline constexpr auto nax_rows_source = R"metal(
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma unroll
    for (int i = 0; i < 8; ++i) ct_c[i] = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int kb = s * 128;
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            #pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                const uint d0 = as_type<uint>(decode_quad<STEP, FINE>(words, 8 * pair + kq));
                const uint d1 = as_type<uint>(decode_quad<STEP, FINE>(words, 8 * pair + 4 + kq));
                const int index = (dt >> 1) * 32 + dg * 8 + ((4 * pair + kq) ^ (wsw | (dt >> 1)));
                st2[2 * index + (dt & 1)] = uint2(d0, d1);
            }
        }
        if (s + 1 < STEPS) words = trellis_load_row_group<K, W, STEP, FINE>(wrow, (k0 + kb) / 16 + 8 + dt, dg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const half4 a0 = load_half4(xa0 + kb + 32 * j + 16 * h);
                const half4 a1 = load_half4(xa1 + kb + 32 * j + 16 * h);
                ct_a[8 * h] = a0.x; ct_a[8 * h + 1] = a0.z; ct_a[8 * h + 2] = a0.y; ct_a[8 * h + 3] = a0.w;
                ct_a[8 * h + 4] = a1.x; ct_a[8 * h + 5] = a1.z; ct_a[8 * h + 6] = a1.y; ct_a[8 * h + 7] = a1.w;
            }
            const uint4 wq = st[j * 32 + rbase_s + (rlow ^ (rsw | j))];
            const uint wv[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const half2 l = as_type<half2>(wv[f] & 0x00FF00FFu);
                const half2 hh = as_type<half2>((wv[f] >> 8u) & 0x00FF00FFu);
                ct_b[4 * f] = l.x; ct_b[4 * f + 1] = l.y; ct_b[4 * f + 2] = hh.x; ct_b[4 * f + 3] = hh.y;
            }
            op.run(ct_a, ct_b, ct_c);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* zs = (threadgroup float*)stage;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = fm + 8 * (i >> 2), rho = fn + (i & 3);
        if (m < rows) zs[m * 128 + 16 * int(sg) + (rho < 8 ? 2 * rho : 2 * rho - 15)] = ct_c[i] * (64.0f * 16777216.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) >= rows) return;
    constexpr int MS = (M_CAP + 7) / 8;
    const int rb = 4 * int(lane);
    float z[MS][4];
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        const float xr = centre * xsum_t[m];
        const float4 v = *(threadgroup float4*)(zs + m * 128 + rb);
        z[r][0] = v.x - xr; z[r][1] = v.y - xr; z[r][2] = v.z - xr; z[r][3] = v.w - xr;
    }
    if (NSPLIT > 1) {
        device coherent(device) float4* slc = (device coherent(device) float4*)(scratch + NCT) + size_t(blk) * NSPLIT * rows * 32 + lane;
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= rows) break;
            slc[(size_t(split) * rows + m) * 32] = float4(z[r][0], z[r][1], z[r][2], z[r][3]);
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint old = 0u;
        if (lane == 0u) old = atomic_fetch_add_explicit((device atomic_uint*)scratch + blk * 8 + int(sg), 1u, memory_order_relaxed);
        old = simd_broadcast(old, 0);
        if (old != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= rows) break;
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < NSPLIT; ++s2) acc += slc[(size_t(s2) * rows + m) * 32];
            z[r][0] = acc.x; z[r][1] = acc.y; z[r][2] = acc.z; z[r][3] = acc.w;
        }
    }
    const int row0 = blk * 128 + rb;
    const uint sbo = (signs[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= rows) break;
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[r][q] * (float(rs[row0 + q]) * norm);
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
        device uint* o = (device uint*)(y + size_t(m) * N + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
    }
)metal";

inline constexpr auto nax_fused_source = R"metal(
    threadgroup half xh[M_CAP * XHS];
    trellis_rotate_rows<K, KR, ROT, XHS>(x, signs, k0, rows, (threadgroup float*)stage, xh, xsum_t, tid, lane, sg);
    const threadgroup half* xa0 = xh + min(fm, rows - 1) * XHS + fn;
    const threadgroup half* xa1 = xh + min(fm + 8, rows - 1) * XHS + fn;
)metal";

inline constexpr auto nax_device_source = R"metal(
    if (tid < uint(rows)) xsum_t[tid] = xsd[tid * NSPLIT + split];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device half* xa0 = xd + size_t(min(fm, rows - 1)) * K + k0 + fn;
    const device half* xa1 = xd + size_t(min(fm + 8, rows - 1)) * K + k0 + fn;
)metal";

inline thread_local uint64_t nax_rows_calls = 0;
inline constexpr int nax_tile_rows = 16;
inline constexpr int nax_threads = 256;
inline constexpr int nax_tg_bytes = 32512;

inline int nax_split_k(const TrellisLinearEntry& tr) {
    if (tr.rot_in >= 2048) return 2048;
    if (tr.k % 1024 == 0 && tr.rot_in <= 1024) return 1024;
    return tr.k;
}

inline int nax_row_bucket(int rows) {
    if (rows <= 1) return 1;
    if (rows <= 3) return 3;
    if (rows <= 6) return 6;
    return nax_tile_rows;
}

inline bool nax_fuses_rotation(int rows, int kr) {
    constexpr int stage_bytes = 8 * 128 * 16;
    return stage_bytes + nax_row_bucket(rows) * (2 * (kr + 8) + 4) <= nax_tg_bytes;
}

inline std::vector<array> nax_rotate(const TrellisLinearEntry& tr, const array& x, int kr) {
    static const auto kernel = vf::metal_kernel(
        "trellis_nax_rotate", {"x", "signs"}, {"xd", "xsd"}, nax_rotate_source, nax_rotate_header);
    const int rows = x.shape(0), splits = tr.k / kr;
    return kernel(
        {x, tr.signs_concat}, {{rows, tr.k}, {rows * splits}}, {mx::float16, mx::float32},
        {rows * splits * nax_threads, 1, 1}, {nax_threads, 1, 1},
        {{"K", tr.k}, {"KR", kr}, {"ROT", tr.rot_in}, {"XHS", kr + 8}, {"NSPLIT", splits}},
        std::nullopt, false, mx::Device::gpu);
}

inline int nax_scratch_size(int n, int rows, int splits) {
    // Each block has eight counters followed by its per-row split sums.
    return splits == 1 ? 1 : n / 16 + n * rows * splits;
}

inline std::vector<array> nax_rows_tile(const TrellisLinearEntry& tr, const array& x, int kr,
                                        const std::vector<array>& rotated) {
    if (!mx::metal::is_nax_available()) {
        return {dense_decode(tr, x)};
    }
    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        codes_header + nax_rows_header;
    static const auto fused = vf::metal_kernel(
        "trellis_nax_rows_fused", {"w", "x", "signs", "rs", "rows"}, {"y", "scratch"},
        std::string(nax_rows_setup) + nax_fused_source + nax_rows_source, header + nax_rotate_header);
    static const auto device = vf::metal_kernel(
        "trellis_nax_rows_device", {"w", "xd", "xsd", "signs", "rs", "rows"}, {"y", "scratch"},
        std::string(nax_rows_setup) + nax_device_source + nax_rows_source, header);

    const int rows = x.shape(0), m_cap = nax_row_bucket(rows), splits = tr.k / kr;
    const int blocks = tr.n / 128;
    const auto spec = parameters(tr.code);
    const auto norm = rscale_normalizer(tr.rot_in, false);
    const auto& kernel = rotated.empty() ? fused : device;
    const std::vector<array> inputs = rotated.empty()
        ? std::vector<array>{tr.words, x, tr.signs_concat, tr.rscale, array(rows)}
        : std::vector<array>{tr.words, rotated[0], rotated[1], tr.signs_concat, tr.rscale, array(rows)};
    return kernel(
        inputs, {{rows, tr.n}, {nax_scratch_size(tr.n, rows, splits)}}, {mx::bfloat16, mx::float32},
        {blocks * splits * nax_threads, 1, 1}, {nax_threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"W", static_cast<int>(tr.code)}, {"STEP", spec.step}, {"FINE", spec.fine},
         {"KR", kr}, {"ROT", tr.rot_in}, {"XHS", kr + 8}, {"NSPLIT", splits}, {"M_CAP", m_cap},
         {"NORM_BITS", std::bit_cast<int>(norm)}, {"CENTRE_BITS", std::bit_cast<int>(spec.centre)}},
        splits > 1 ? std::optional(0.0f) : std::nullopt, false, mx::Device::gpu);
}

inline array nax_rows(const TrellisLinearEntry& tr, const array& x) {
    if (!mx::metal::is_nax_available()) return dense_decode(tr, x);
    ++nax_rows_calls;
    const int rows = x.shape(0), kr = nax_split_k(tr);
    const auto project = [&](const array& tile) {
        const auto rotated = nax_fuses_rotation(tile.shape(0), kr)
            ? std::vector<array>{} : nax_rotate(tr, tile, kr);
        return nax_rows_tile(tr, tile, kr, rotated)[0];
    };
    if (rows <= nax_tile_rows) return project(x);
    std::vector<array> chunks;
    chunks.reserve((rows + nax_tile_rows - 1) / nax_tile_rows);
    for (int start = 0; start < rows; start += nax_tile_rows) {
        chunks.push_back(project(mx::slice(x, {start, 0}, {std::min(start + nax_tile_rows, rows), tr.k},
                                           mx::Device::gpu)));
    }
    return mx::concatenate(chunks, 0, mx::Device::gpu);
}

inline constexpr auto exact_prefill_header = R"metal(
inline uint4 trellis_exact_load_half8(const device half* p) { return *(const device uint4*)p; }
inline uint4 trellis_exact_load_half8(const constant half* p) { return *(const constant uint4*)p; }

template <int K, int W, int STEP, int FINE>
inline void trellis_exact_load_b_tile(const device uint* bank, int col, int k, int tid,
                                      threadgroup uchar4 (*b_tg)[4][129]) {
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)bank + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        const int n_col = n_local_base + rl;
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            b_tg[kq][kc_tile][n_col] = decode_quad<STEP, FINE>(words, rl * 4 + kq);
        }
    }
}

template <int BM, int K, typename Xh>
inline void trellis_exact_load_xh_tile(Xh xh, int row, int len, int c, int tid,
                                       threadgroup half (*xh_tg)[64]) {
    if constexpr (BM == 32) {
        const int a_tid = tid - 128;
        const int k_vec = a_tid & 7;
        const int m_base = a_tid >> 3;
        #pragma unroll
        for (int mr = m_base; mr < 32; mr += 16) {
            const uint4 val = (mr < len)
                ? trellis_exact_load_half8(xh + size_t(row + mr) * K + c + k_vec * 8)
                : uint4(0u);
            *(threadgroup uint4*)(xh_tg[mr] + k_vec * 8) = val;
        }
    } else {
        const int k_vec = tid & 7;
        const int mr = tid >> 3;
        const uint4 val = (mr < len)
            ? trellis_exact_load_half8(xh + size_t(row + mr) * K + c + k_vec * 8)
            : uint4(0u);
        *(threadgroup uint4*)(xh_tg[mr] + k_vec * 8) = val;
    }
}

template <int M_ACT>
inline void trellis_exact_fma_tile(const threadgroup uchar4 (*b_tg)[4][129],
                                   const threadgroup half (*xh_tg)[64],
                                   int m_off, int n0, int n1,
                                   thread float (*acc)[2]) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma unroll
    for (int kc_tile = 0; kc_tile < 4; ++kc_tile) {
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const float4 b0 = float4(as_type<half4>(ushort4(b_tg[kq][kc_tile][n0])));
            const float4 b1 = float4(as_type<half4>(ushort4(b_tg[kq][kc_tile][n1])));
            const int k_off = kc_tile * 16 + kq * 4;
            #pragma unroll
            for (int r = 0; r < M_ACT; ++r) {
                const half4 xv = *(const threadgroup half4*)(xh_tg[m_off + r] + k_off);
                acc[r][0] = fma(float(xv[0]), b0[0], acc[r][0]);
                acc[r][0] = fma(float(xv[1]), b0[1], acc[r][0]);
                acc[r][0] = fma(float(xv[2]), b0[2], acc[r][0]);
                acc[r][0] = fma(float(xv[3]), b0[3], acc[r][0]);
                acc[r][1] = fma(float(xv[0]), b1[0], acc[r][1]);
                acc[r][1] = fma(float(xv[1]), b1[1], acc[r][1]);
                acc[r][1] = fma(float(xv[2]), b1[2], acc[r][1]);
                acc[r][1] = fma(float(xv[3]), b1[3], acc[r][1]);
            }
        }
    }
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

inline constexpr auto exact_prefill_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int S = K / XG;
    constexpr int SG_M = BM / 8;
    constexpr int NUM_SG = BM == 32 ? 8 : 4;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = tid >> 6;
    const int col_pair = tid & 63;
    const int m_off = sg_m * 8;
    const int n0 = 2 * col_pair;
    const int n1 = n0 + 1;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int row = int(threadgroup_position_in_grid.y) * BM;
    const int len = min(BM, rows - row);
    const int m_act = min(8, max(0, len - m_off));

    union alignas(16) ExactPrefillSmem {
        struct {
            uchar4 b[4][4][129];
            half xh[BM][64];
        } tile;
        float epilogue[8][128];
    };
    threadgroup ExactPrefillSmem smem;

    float total[8][2];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        total[r][0] = 0.0f;
        total[r][1] = 0.0f;
    }

    for (int split = 0; split < S; ++split) {
        float acc[8][2];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
        }
        const int first = split * XG;
        for (int c = first; c < first + XG; c += BK) {
            if constexpr (BM == 32) {
                if (tid < 128) {
                    trellis_exact_load_b_tile<K, W, STEP, FINE>(w, col, c, tid, smem.tile.b);
                } else {
                    trellis_exact_load_xh_tile<BM, K>(xh, row, len, c, tid, smem.tile.xh);
                }
            } else {
                trellis_exact_load_b_tile<K, W, STEP, FINE>(w, col, c, tid, smem.tile.b);
                trellis_exact_load_xh_tile<BM, K>(xh, row, len, c, tid, smem.tile.xh);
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
                    const float offset = centre * xsum[size_t(row + m_off + r) * S + split];
                    total[r][0] += acc[r][0] * (64.0f * 16777216.0f) - offset;
                    total[r][1] += acc[r][1] * (64.0f * 16777216.0f) - offset;
                }
            }
        }
    }

    const auto osign = signs + K / 32;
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
                trellis_exact_fwht128_row(smem.epilogue[r], rs, rs_scale, osign, col, lane, zz);
                device bfloat* dst = y + size_t(row + m_base_g + r) * N + col + rb;
                dst[0] = bfloat(zz[0]);
                dst[1] = bfloat(zz[1]);
                dst[2] = bfloat(zz[2]);
                dst[3] = bfloat(zz[3]);
            }
        }
        if (g + 1 < SG_M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
)metal";

inline thread_local uint64_t exact_prefill_calls = 0;
inline thread_local uint64_t nax_prefill_calls = 0;

inline array dense_prefill_exact(const TrellisLinearEntry& tr, const array& x) {
    static const std::string header =
        std::string(signs_header) + codes_header + nax_rows_header + exact_prefill_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_exact", {"w", "xh", "xsum", "rs", "signs", "rows"}, {"y"},
        exact_prefill_source, header);
    const int rows = x.shape(0);
    const int xg = rotation_group(tr.rot_in);
    const auto spec = parameters(tr.code);
    const float rs_scale = rscale_normalizer(tr.rot_in, false);
    const auto rotated = rotate(tr, x, rows, false);
    constexpr int bn = 128;
    const int n_tiles = tr.n / bn;
    const int bm = size_t((rows + 31) / 32) * size_t(n_tiles) < 64 ? 16 : 32;
    const int m_tiles = (rows + bm - 1) / bm;
    const int tgroup = bm == 32 ? 256 : 128;
    ++exact_prefill_calls;
    return kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {tgroup * n_tiles, m_tiles, 1}, {tgroup, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"XG", xg}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline constexpr auto nax_prefill_header = R"metal(
inline uint4 trellis_load_half8_bits(const device half* p) { return *(const device uint4*)p; }
inline uint4 trellis_load_half8_bits(const constant half* p) { return *(const constant uint4*)p; }

template <int K, int W, int STEP, int FINE, int PAD_K>
inline void trellis_prefill_load_b_tile(const device uint* w, int col, int k, int tid,
                                        threadgroup half* b) {
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)w + size_t(col / 16 + nr_tile) * (K / 16) * (W / 4);
    const auto words = trellis_load_row_group<K, W, STEP, FINE>(wrow, k / 16 + kc_tile, group);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    #pragma unroll
    for (int rl = 0; rl < 4; ++rl) {
        threadgroup half4* dst = (threadgroup half4*)(b + (n_local_base + rl) * PAD_K + k_local_base);
        #pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
            const uchar4 v = decode_quad<STEP, FINE>(words, rl * 4 + kq);
            dst[kq] = half4(v);
        }
    }
}

template <typename Scale, typename Signs>
inline void trellis_prefill_fwht128_row(const threadgroup float* smem_row, float offset,
                                        Scale rs, float rs_scale,
                                        Signs osign, int col, uint lane,
                                        thread float* zz) {
    const int rb = 4 * int(lane);
    const int col_n = col + rb;
    const float4 v = *(const threadgroup float4*)(smem_row + rb);
    zz[0] = (v.x * 64.0f - offset) * (float(rs[col_n]) * rs_scale);
    zz[1] = (v.y * 64.0f - offset) * (float(rs[col_n + 1]) * rs_scale);
    zz[2] = (v.z * 64.0f - offset) * (float(rs[col_n + 2]) * rs_scale);
    zz[3] = (v.w * 64.0f - offset) * (float(rs[col_n + 3]) * rs_scale);
    fwht128_simd(zz, lane);
    const uint sbo = (osign[col_n >> 5] >> (col_n & 31)) & 15u;
    #pragma unroll
    for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
}

inline void trellis_store_bf16_quad(device bfloat* dst, const thread float* zz) {
    device uint* o = (device uint*)dst;
    o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
    o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
}
)metal";

inline constexpr auto nax_prefill_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int PAD_K = BK + 8;
    constexpr int SM = BM / 2;
    constexpr int SN = 32;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS));
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));

    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int row = int(threadgroup_position_in_grid.y) * BM;

    union alignas(16) PrefillSmem {
        struct {
            half a[BM * PAD_K];
            half b[BN * PAD_K];
        } ab;
        float c[32 * BN];
    };
    threadgroup PrefillSmem smem;
    threadgroup float row_xsum[BM];

    if (tid < BM) {
        const int m_global = row + tid;
        float s = 0.0f;
        if (m_global < rows) {
            for (int g = 0; g < XGROUPS; ++g) s += xsum[size_t(m_global) * XGROUPS + g];
        }
        row_xsum[tid] = s;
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

    const int a_tid = tid - 128;
    const int k_vec = a_tid & 7;
    const int m_base = a_tid >> 3;

    for (int k = 0; k < K; k += BK) {
        if (tid < 128) {
            trellis_prefill_load_b_tile<K, W, STEP, FINE, PAD_K>(w, col, k, tid, smem.ab.b);
        } else {
            #pragma unroll
            for (int mr = m_base; mr < BM; mr += 16) {
                const int m_global = row + mr;
                const uint4 val = (m_global < rows)
                    ? trellis_load_half8_bits(xh + size_t(m_global) * K + k + k_vec * 8)
                    : uint4(0u);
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

    const auto osign = signs + K / 32;
    const int rb = 4 * int(lane);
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
                const int m_global = row + phase * SM + mr;
                if (m_global < rows) {
                    float zz[4];
                    trellis_prefill_fwht128_row(
                        smem.c + mr * BN, centre * row_xsum[phase * SM + mr],
                        rs, rs_scale, osign, col, lane, zz);
                    trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
                }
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
            const int m_global = row + mr;
            if (m_global < rows) {
                float zz[4];
                trellis_prefill_fwht128_row(
                    smem.c + mr * BN, centre * row_xsum[mr],
                    rs, rs_scale, osign, col, lane, zz);
                trellis_store_bf16_quad(y + size_t(m_global) * N + col + rb, zz);
            }
        }
    }
)metal";

inline bool nax_prefill_supported(const TrellisLinearEntry& tr) {
    return tr.n % 128 == 0 && tr.k % 64 == 0;
}

inline array dense_prefill_nax(const TrellisLinearEntry& tr, const std::vector<array>& rotated, int rows) {
    static const std::string header = std::string(
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
        codes_header + nax_rows_header + nax_prefill_header;
    static const auto kernel = vf::metal_kernel(
        "trellis_dense_prefill_nax", {"w", "xh", "xsum", "rs", "signs", "rows"}, {"y"},
        nax_prefill_source, header);
    const int bm = rows <= 32 ? 32 : 64;
    constexpr int bn = 128;
    const int m_tiles = (rows + bm - 1) / bm;
    const int n_tiles = tr.n / bn;
    const auto spec = parameters(tr.code);
    const float rs_scale = rscale_normalizer(tr.rot_in, false);
    ++nax_prefill_calls;
    return kernel(
        {tr.words, rotated[0], rotated[1], tr.rscale, tr.signs_concat, array(rows)},
        {{rows, tr.n}}, {mx::bfloat16}, {nax_threads * n_tiles, m_tiles, 1}, {nax_threads, 1, 1},
        {{"N", tr.n}, {"K", tr.k}, {"BM", bm}, {"W", static_cast<int>(tr.code)},
         {"STEP", spec.step}, {"FINE", spec.fine}, {"XGROUPS", rotated[1].shape(1)},
         {"CENTRE_BITS", std::bit_cast<int>(spec.centre)},
         {"RS_SCALE_BITS", std::bit_cast<int>(rs_scale)}},
        std::nullopt, false, mx::Device::gpu)[0];
}

inline array prefill_tiles(const TrellisLinearEntry& tr, const std::vector<array>& rotated,
                           int rows, bool nax) {
    if (nax && nax_prefill_supported(tr)) {
        return dense_prefill_nax(tr, rotated, rows);
    }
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
    if (nax) ++nax_prefill_calls;
    return finish(tr, partial, rotated[1], spec.centre, true);
}

inline array dense_prefill(const TrellisLinearEntry& tr, const array& x, bool nax) {
    const int rows = x.shape(0);
    const bool use_nax = nax && nax_prefill_supported(tr);
    const int padded = use_nax
        ? rows
        : (rows + prefill_rows - 1) / prefill_rows * prefill_rows;
    return prefill_tiles(tr, rotate(tr, x, padded, !use_nax), rows, nax);
}

inline bool nax_rows_supported(const TrellisLinearEntry& tr) {
    if (tr.rot_in < 128 || tr.rot_in > 4096 || tr.n % 128 != 0) return false;
    const int kr = nax_split_k(tr);
    const int splits = tr.k / kr;
    // A single split skips the global counters and partial sum traffic.
    const int min_threadgroups = splits == 1 ? 40 : 80;
    return kr <= 4096 && size_t(tr.n / 128) * splits >= size_t(min_threadgroups);
}

inline array project_linear(const TrellisLinearEntry& tr, const array& x,
                            bool exact_lanes, bool nax_decode = false) {
    if (x.ndim() == 0 || x.shape(-1) != tr.k || tr.words.ndim() != 2) {
        throw std::invalid_argument("invalid dense trellis projection shape");
    }
    auto shape = x.shape();
    shape.back() = tr.n;
    const int rows = static_cast<int>(x.size() / tr.k);
    if (rows == 0) return mx::zeros(shape, x.dtype());
    const auto flat = mx::reshape(mx::astype(x, mx::bfloat16, mx::Device::gpu), {rows, tr.k}, mx::Device::gpu);
    auto out = [&] {
        if (nax_decode && nax_rows_supported(tr) && mx::default_device() == mx::Device::gpu &&
            mx::metal::is_nax_available()) {
            return nax_rows(tr, flat);
        }
        if (rows >= 5 && !exact_lanes && !nax_decode) {
            return dense_prefill(tr, flat, mx::metal::is_nax_available());
        }
        constexpr int chunk = decode_tile_rows;
        if (rows <= chunk) return dense_decode(tr, flat);
        if (nax_prefill_supported(tr) && mx::default_device() == mx::Device::gpu) {
            return dense_prefill_exact(tr, flat);
        }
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
