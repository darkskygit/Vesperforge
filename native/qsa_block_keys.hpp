#pragma once

// Fused QSA decode scoring over the BF16 index bank. One pass reads each bank row once
// and forms the four index-head dots exactly as MLX's FP32 product of the decode graph,
// `matmul(astype(q, f32), transpose(astype(bank, f32)))`, computes them: with TF32 enabled
// on a NAX GPU (MLX's default there) through one relaxed-precision MPP matmul2d per
// 16-row tile accumulating all of K from zero (MLX's thin NAX GEMM with one K group),
// otherwise with the 8x8 FP32 SIMD-group tiling of MLX's Steel GEMM (sixteen 8-dim tiles
// accumulated in order from zero). The epilogue reduces the heads in the same order
// as the decode selector (`max(v, 0)`
// added head by head onto zero, then an IEEE divide) and stores one ordered uint32 key per
// block instead of four FP32 head scores, so decode neither keeps an FP32 mirror of the
// bank nor writes or re-reads a head-score sheet. A one-time probe on a private stream
// compares the fused dots with the MLX product at several widths before the route is used.

#include "text_weights.hpp"
#include "vendor/omlx_qsa/decode_select_source.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace vf::qsa_block_keys {

inline constexpr int max_lanes = 4;
inline constexpr int index_heads = 4;
inline constexpr int index_dim = 128;
inline constexpr int threads = 1024;
inline constexpr int token_slots = 2048 + 3;

inline bool enabled() {
    static const bool requested = [] {
        const auto* flag = std::getenv("VESPERFORGE_QSA_FUSED_KEYS");
        return !flag || std::string_view(flag) != "0";
    }();
    return requested && mx::default_device() == mx::Device::gpu;
}

inline const Array& divisor() {
    static const Array value({std::sqrt(128.0f)});
    return value;
}

inline constexpr auto score_source = R"metal(
    #pragma clang fp contract(off)
    constexpr int D = 128;
    constexpr int PAD = D + 8;
    constexpr uint THREADS = SG * 32;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint bank_lane = threadgroup_position_in_grid.y;
    const int first = int(threadgroup_position_in_grid.x) * P;
    const device B* bank = bank_lane == 0 ? bank0 : bank_lane == 1 ? bank1
        : bank_lane == 2 ? bank2 : bank3;
    const int bank_rows = int(bank_lane == 0 ? bank0_shape[0] : bank_lane == 1 ? bank1_shape[0]
        : bank_lane == 2 ? bank2_shape[0] : bank3_shape[0]);
    const int outw = int(counts[0]);
    int limit = 0;
    for (int r = 0; r < RPL; ++r) {
        limit = max(limit, int(counts[1 + bank_lane * RPL + r]));
    }
    limit = min(limit, bank_rows);
    if (first >= limit) {
        return;
    }

    // Stage P bank rows with 16-byte loads; PAD keeps rows 16-byte aligned.
    threadgroup uint4 tile_storage[P * PAD / 8];
    threadgroup B* tile = reinterpret_cast<threadgroup B*>(tile_storage);
    for (uint i = tid; i < uint(P * (D / 8)); i += THREADS) {
        const int row = int(i / (D / 8));
        const int part = int(i % (D / 8));
        const int pool = first + row;
        uint4 value = uint4(0);
        if (pool < limit) {
            value = reinterpret_cast<const device uint4*>(bank + size_t(pool) * D)[part];
        }
        tile_storage[row * (PAD / 8) + part] = value;
    }

    // A = the lane's query rows (fragment row = row * 4 + head; rows past RPL * 4 are 0).
    const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
    const uint query_row0 = bank_lane * RPL * 4;
    simdgroup_matrix<float, 8, 8> queries[16];
    for (int t = 0; t < 16; ++t) {
        float2 values(0.0f);
        if (fragment_row < uint(RPL * 4)) {
            const device T* input = query + size_t(query_row0 + fragment_row) * D + t * 8 + fragment_col;
            values = float2(float(input[0]), float(input[1]));
        }
        reinterpret_cast<thread float2&>(queries[t].thread_elements()) = values;
    }
    threadgroup float dots[SG][8][9];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float div = divisor[0];
    for (int chunk = int(sg); chunk < P / 8; chunk += SG) {
        if (first + chunk * 8 >= limit) {
            break;
        }
        simdgroup_matrix<float, 8, 8> acc(0.0f);
        for (int t = 0; t < 16; ++t) {
            const threadgroup B* key = tile + (chunk * 8 + int(fragment_col)) * PAD + t * 8 + fragment_row;
            const float2 values = float2(float(key[0]), float(key[PAD]));
            simdgroup_matrix<float, 8, 8> k;
            reinterpret_cast<thread float2&>(k.thread_elements()) = values;
            simdgroup_multiply_accumulate(acc, queries[t], k, acc);
        }
        const float2 values = reinterpret_cast<thread float2&>(acc.thread_elements());
        if (MODE == 1) {
            // FP32 head scores [rows * 4, 1, outw], as the MLX product lays them out.
            const uint r = fragment_row / 4;
            if (r < uint(RPL)) {
                const int count = int(counts[1 + bank_lane * RPL + r]);
                for (int c = 0; c < 2; ++c) {
                    const int block = first + chunk * 8 + int(fragment_col) + c;
                    if (block < count) {
                        out[size_t(query_row0 + fragment_row) * outw + block] = values[c];
                    }
                }
            }
        } else {
            dots[sg][fragment_row][fragment_col] = values[0];
            dots[sg][fragment_row][fragment_col + 1] = values[1];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < uint(RPL * 8)) {
                const uint r = lane / 8;
                const uint col = lane % 8;
                const int block = first + chunk * 8 + int(col);
                const uint row = bank_lane * RPL + r;
                if (block < int(counts[1 + row])) {
                    float total = 0.0f;
                    for (uint h = 0; h < 4; ++h) {
                        const float v = dots[sg][r * 4 + h][col];
                        total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
                    }
                    out[size_t(row) * outw + block] = qsa_order_key(metal::precise::divide(total, div));
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
)metal";

// NAX variant: each SIMD-group scores TSN blocks of its lane's rows with one matmul2d
// (16 x TSN x 128, relaxed precision: MLX's TF32 setting) from a zero accumulator.
inline constexpr auto nax_score_source = R"metal(
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr int D = 128;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint bank_lane = threadgroup_position_in_grid.y;
    const device B* bank = bank_lane == 0 ? bank0 : bank_lane == 1 ? bank1
        : bank_lane == 2 ? bank2 : bank3;
    const int bank_rows = int(bank_lane == 0 ? bank0_shape[0] : bank_lane == 1 ? bank1_shape[0]
        : bank_lane == 2 ? bank2_shape[0] : bank3_shape[0]);
    const int outw = int(counts[0]);
    int limit = 0;
    for (int r = 0; r < RPL; ++r) {
        limit = max(limit, int(counts[1 + bank_lane * RPL + r]));
    }
    limit = min(limit, bank_rows);
    const int n_off = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * TSN;
    if (n_off >= limit) {
        return;
    }
    const int cols = min(TSN, limit - n_off);
    const int query_row0 = int(bank_lane) * RPL * 4;
    metal::tensor<device T, extents_t, metal::tensor_inline> qa(
        (device T*)query + size_t(query_row0) * D, extents_t(D, RPL * 4), strides_t{1, D});
    metal::tensor<device B, extents_t, metal::tensor_inline> kb(
        (device B*)bank + size_t(n_off) * D, extents_t(D, cols), strides_t{1, D});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, TSN, D, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using a_t = decltype(qa.template slice<D, 16>(0, 0));
    using b_t = decltype(kb.template slice<D, TSN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++) {
        acc[i] = 0.0f;
    }
    op.run(qa, kb, acc);
    if (MODE == 1) {
        // FP32 head scores [rows * 4, 1, outw], as the MLX product lays them out.
        metal::tensor<device float, extents_t, metal::tensor_inline> scores(
            (device float*)out + size_t(query_row0) * outw + n_off, extents_t(cols, RPL * 4),
            strides_t{1, outw});
        acc.store(scores);
    } else {
        threadgroup float dots[SG][16 * TSN];
        metal::tensor<threadgroup float, extents_t, metal::tensor_inline> tile(
            dots[sg], extents_t(TSN, 16), strides_t{1, TSN});
        acc.store(tile);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float div = divisor[0];
        for (int i = int(lane); i < RPL * TSN; i += 32) {
            const int r = i / TSN;
            const int col = i % TSN;
            const int row = int(bank_lane) * RPL + r;
            const int block = n_off + col;
            if (col < cols && block < int(counts[1 + row])) {
                float total = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    const float v = dots[sg][(r * 4 + h) * TSN + col];
                    total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
                }
                ((device uint*)out)[size_t(row) * outw + block] =
                    qsa_order_key(metal::precise::divide(total, div));
            }
        }
    }
)metal";

inline constexpr int score_simdgroups = 4;
inline constexpr int score_pools = 64;
inline constexpr int nax_simdgroups = 4;
inline constexpr int nax_tile = 32;

// The product the decode graph runs: MLX's TF32 NAX GEMM unless TF32 is off or no NAX.
enum class Variant { simdgroup, nax };

inline Variant current_variant() {
    static const bool nax = mx::metal::is_nax_available();
    return nax && mx::config::get("MLX_ENABLE_TF32", 1) != 0 ? Variant::nax : Variant::simdgroup;
}

// queries: [lanes * rpl, 4, 128] (BF16 or FP32); banks: one BF16 [>= blocks, 128] bank per
// lane; counts: visible blocks of each row. mode 0 returns uint32 keys [rows, width], mode 1
// FP32 head scores [rows * 4, 1, width]; columns at or past a row's count are unspecified.
inline Array launch(const Array& queries, std::span<const Array> banks, std::span<const int> counts,
                    int rpl, int mode, mx::StreamOrDevice stream = {}, int pools = 0, int simdgroups = 0,
                    std::optional<Variant> forced = std::nullopt) {
    static const auto simdgroup_kernel = mx::fast::metal_kernel(
        "vf_qsa_block_keys", {"query", "bank0", "bank1", "bank2", "bank3", "counts", "divisor"}, {"out"},
        score_source, std::string("#include <metal_simdgroup_matrix>\n") + omlx_qsa::decode_select_header,
        true);
    static const auto nax_kernel = mx::fast::metal_kernel(
        "vf_qsa_block_keys_nax", {"query", "bank0", "bank1", "bank2", "bank3", "counts", "divisor"}, {"out"},
        nax_score_source,
        std::string("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
            omlx_qsa::decode_select_header,
        true);
    const auto variant = forced.value_or(current_variant());
    const bool nax = variant == Variant::nax;
    if (pools <= 0) {
        pools = nax ? nax_tile : score_pools;
    }
    if (simdgroups <= 0) {
        simdgroups = nax ? nax_simdgroups : score_simdgroups;
    }
    const int lanes = static_cast<int>(banks.size());
    const int rows = static_cast<int>(counts.size());
    if (lanes < 1 || lanes > max_lanes || rows != lanes * rpl || queries.shape(0) != rows) {
        throw std::invalid_argument("QSA block keys: inconsistent lanes and rows");
    }
    int width = 0;
    for (const int c : counts) {
        width = std::max(width, c);
    }
    std::vector<int32_t> meta(1 + rows);
    meta[0] = width;
    for (int r = 0; r < rows; ++r) {
        meta[1 + r] = counts[r];
    }
    std::vector<Array> inputs{queries};
    for (int n = 0; n < max_lanes; ++n) {
        inputs.push_back(banks[n < lanes ? n : 0]);
    }
    inputs.push_back(Array(meta.data(), {1 + rows}, mx::int32));
    inputs.push_back(divisor());
    const mx::Shape shape = mode == 0 ? mx::Shape{rows, width} : mx::Shape{rows * 4, 1, width};
    const auto dtype = mode == 0 ? mx::uint32 : mx::float32;
    if (nax) {
        // pools = TSN blocks per SIMD-group.
        const int per_group = pools * simdgroups;
        const int groups = (width + per_group - 1) / per_group;
        return nax_kernel(inputs, {shape}, {dtype}, {groups * simdgroups * 32, lanes, 1},
                          {simdgroups * 32, 1, 1},
                          {{"T", queries.dtype()}, {"B", banks[0].dtype()}, {"RPL", rpl}, {"MODE", mode},
                           {"TSN", pools}, {"SG", simdgroups}},
                          std::nullopt, false, stream)[0];
    }
    const int groups = (width + pools - 1) / pools;
    return simdgroup_kernel(inputs, {shape}, {dtype}, {groups * simdgroups * 32, lanes, 1},
                            {simdgroups * 32, 1, 1},
                            {{"T", queries.dtype()}, {"B", banks[0].dtype()}, {"RPL", rpl}, {"MODE", mode},
                             {"P", pools}, {"SG", simdgroups}},
                            std::nullopt, false, stream)[0];
}

inline void replace_once(std::string& text, std::string_view from, std::string_view to) {
    const auto at = text.find(from);
    if (at == std::string::npos || text.find(from, at + 1) != std::string::npos) {
        throw std::logic_error("unexpected QSA selector source near: " + std::string(from));
    }
    text.replace(at, from.size(), to);
}

// The two-row selector body reading precomputed keys: row `row` of the grid selects among
// the first counts[1 + 2 * row] keys of `block_keys` row `row`, writing counts[0] token ids.
inline const std::string& select_source() {
    static const std::string source = [] {
        std::string text(omlx_qsa::decode_select_pair_source);
        replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                     "const uint stride = uint(block_keys_shape[1]);");
        replace_once(text, "const uint n = uint(counts[row]);",
                     "const uint n = uint(counts[1 + 2 * row]);");
        replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                     "const device uint* hs = block_keys + size_t(row) * stride;");
        replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                     "device int* out = tokens + size_t(row) * uint(counts[0]);");
        replace_once(text, "const uint tail = uint(counts[2 + row]);",
                     "const uint tail = uint(counts[2 + 2 * row]);");
        replace_once(text, "const float div = divisor[0];", "");
        replace_once(text, "keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;",
                     "keys[j] = e < n ? hs[e] : 0u;");
        replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div))", "hs[(j) * TG + tid])");
        return text;
    }();
    return source;
}

inline int blocks_per_thread(int blocks) {
    return static_cast<int>(std::bit_ceil(static_cast<unsigned>((blocks + threads - 1) / threads)));
}

// Token ids [rows, slots] of uint32 keys [rows, width]: row r ranks its first blocks[r] keys.
inline Array select(const Array& keys, std::span<const int> blocks, std::span<const int> tails, int per,
                    int keep, int slots, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_qsa_select_keys", {"block_keys", "counts"}, {"tokens"}, select_source(),
        omlx_qsa::decode_select_header, true);
    const int rows = static_cast<int>(blocks.size());
    std::vector<int32_t> meta(1 + 2 * rows);
    meta[0] = slots;
    for (int r = 0; r < rows; ++r) {
        meta[1 + 2 * r] = blocks[r];
        meta[2 + 2 * r] = tails[r];
    }
    return kernel({keys, Array(meta.data(), {1 + 2 * rows}, mx::int32)}, {{rows, slots}}, {mx::int32},
                  {threads, rows, 1}, {threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", per}, {"KEEP", keep}},
                  std::nullopt, false, stream)[0];
}

// Prefill rows over an FP32 block-score sheet [1, M, N] (head-summed ReLU / sqrt(128) with
// the pooled-causal mask): row m ranks its first (offset + m + 1) / 4 visible blocks by
// float order (+0 and -0 equal, NaN highest) and writes the 512 winning block ids in
// increasing order; exact cutoff ties keep their highest-index members.
inline constexpr auto prefill_key_header = R"metal(
inline uint qsa_prefill_key(float score) {
    if (metal::isnan(score)) {
        return 0xFFFFFFFFu;
    }
    const uint bits = as_type<uint>(score);
    return score == 0.0f ? 0x80000000u : ((bits & 0x80000000u) ? ~bits : (bits | 0x80000000u));
}
)metal";

inline const std::string& prefill_select_source() {
    static const std::string source = [] {
        std::string text(omlx_qsa::decode_select_pair_source);
        replace_once(text, "const uint row = threadgroup_position_in_grid.y;",
                     "const uint row = threadgroup_position_in_grid.y;\n"
                     "    const uint row_offset = uint(bounds[0]) + row;");
        replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                     "const uint stride = uint(scores_shape[scores_ndim - 1]);");
        replace_once(text, "const uint n = uint(counts[row]);", "const uint n = min(stride, (row_offset + 1) / 4);");
        replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                     "const device float* hs = scores + size_t(row) * stride;");
        replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                     "device int* out = blocks + size_t(row) * K;");
        replace_once(text, "const uint tail = uint(counts[2 + row]);", "const uint tail = 0;");
        replace_once(text, "const float div = divisor[0];", "");
        replace_once(text, "keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;",
                     "keys[j] = e < n ? qsa_prefill_key(hs[e]) : 0u;");
        replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div))",
                     "qsa_prefill_key(hs[(j) * TG + tid]))");
        return text;
    }();
    return source;
}

// Ascending int32 block ids [M, 512] of the FP32 score sheet [1, M, N] whose first row
// sits at position `offset`; every row must see more than 512 blocks.
inline Array prefill_select(const Array& scores, int offset, int keep, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_qsa_prefill_select", {"scores", "bounds"}, {"blocks"}, prefill_select_source(),
        std::string(omlx_qsa::decode_select_header) + prefill_key_header, true);
    const int rows = scores.shape(1);
    const int width = scores.shape(2);
    const int32_t bound[] = {offset};
    return kernel({scores, Array(bound, {1}, mx::int32)}, {{rows, 512}}, {mx::int32}, {threads, rows, 1},
                  {threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 1}, {"PER", blocks_per_thread(width)}, {"KEEP", keep}},
                  std::nullopt, false, stream)[0];
}

// Prefill scores [1, M, N] in the reference Steel GEMM's FP32 accumulation order.
// Transpose each BF16/FP16 bank tile once into threadgroup memory and reuse it for
// all four heads. Each SIMD group computes independent 8x8 output fragments.
inline constexpr auto prefill_score_source = R"metal(
    #pragma clang fp contract(off)
    constexpr int D = 128;
    constexpr int BN = 64;
    constexpr int STEP = 16;
    constexpr int RM = BM / STEP;
    constexpr int RN = BN / STEP;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int M = int(queries_shape[2]);
    const int N = int(bank_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const int fr = int(((lane >> 2) & 4) + ((lane >> 1) & 3));
    const int fc = int((((lane >> 2) & 2) | (lane & 1)) * 2);
    const int sm = int(sg / 2) * 8 + fr;
    const int sn = int(sg % 2) * 8 + fc;

    threadgroup T bank_tile[D][BN];
    for (int i = int(tid); i < BN * D; i += 128) {
        const int col = i / D;
        bank_tile[i % D][col] = col0 + col < N ? bank[size_t(col0 + col) * D + i % D] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 total[RM][RN] = {};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        simdgroup_matrix<float, 8, 8> dots[RM][RN];
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            #pragma unroll
            for (int c = 0; c < RN; ++c) {
                dots[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (int k = 0; k < D; k += 8) {
            simdgroup_matrix<T, 8, 8> qa[RM], kb[RN];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int m = row0 + r * STEP + sm;
                const device T* q = queries + (size_t(h) * M + min(m, M - 1)) * D + k + fc;
                reinterpret_cast<thread vec<T, 2>&>(qa[r].thread_elements()) =
                    *reinterpret_cast<const device vec<T, 2>*>(q);
            }
            #pragma unroll
            for (int c = 0; c < RN; ++c) {
                const threadgroup T* v = &bank_tile[k + fr][c * STEP + sn];
                reinterpret_cast<thread vec<T, 2>&>(kb[c].thread_elements()) =
                    *reinterpret_cast<const threadgroup vec<T, 2>*>(v);
            }
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                #pragma unroll
                for (int c = 0; c < RN; ++c) {
                    simdgroup_multiply_accumulate(dots[r][c], qa[r], kb[c], dots[r][c]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            #pragma unroll
            for (int c = 0; c < RN; ++c) {
                const float2 dot = reinterpret_cast<thread float2&>(dots[r][c].thread_elements());
                total[r][c] += max(dot, float2(0.0f));
            }
        }
    }

    const float div = divisor[0];
    const int offset = bounds[0];
    const float masked = as_type<float>(0xFF7FFFFFu);
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int m = row0 + r * STEP + sm;
        if (m >= M) continue;
        const int complete = (offset + m + 1) / 4;
        #pragma unroll
        for (int c = 0; c < RN; ++c) {
            const int n0 = col0 + c * STEP + sn;
            for (int j = 0; j < 2; ++j) {
                const int n = n0 + j;
                if (n < N) {
                    out[size_t(m) * N + n] = n < complete ? metal::precise::divide(total[r][c][j], div)
                                                           : masked;
                }
            }
        }
    }
)metal";

inline Array prefill_scores(const Array& queries, const Array& bank, int offset,
                            mx::StreamOrDevice stream = {}) {
    constexpr int row_tile = 64;
    static const auto kernel = mx::fast::metal_kernel(
        "vf_qsa_prefill_scores", {"queries", "bank", "divisor", "bounds"}, {"out"}, prefill_score_source,
        "#include <metal_simdgroup_matrix>\n", true);
    const int rows = queries.shape(2);
    const int blocks = bank.shape(0);
    const int32_t bound[] = {offset};
    return kernel({queries, bank, divisor(), Array(bound, {1}, mx::int32)}, {{1, rows, blocks}}, {mx::float32},
                  {((blocks + 63) / 64) * 128, (rows + row_tile - 1) / row_tile, 1}, {128, 1, 1},
                  {{"T", queries.dtype()}, {"BM", row_tile}}, std::nullopt, false, stream)[0];
}

inline mx::Stream probe_stream() {
    static thread_local std::map<mx::Device, mx::Stream> streams;
    const auto device = mx::default_device();
    auto it = streams.find(device);
    if (it == streams.end()) {
        it = streams.emplace(device, mx::new_stream(device)).first;
    }
    return it->second;
}

inline int keep_override() {
    static const int value = [] {
        const auto* setting = std::getenv("VESPERFORGE_QSA_KEY_SELECT_KEEP");
        return setting ? std::atoi(setting) : -1;
    }();
    return value;
}

// Keys held in registers per thread. A key past them is one coalesced uint32 load.
inline std::vector<int> keep_candidates(int per) {
    const int forced = keep_override();
    if (forced >= 0) {
        return {std::min(forced, per)};
    }
    if (per <= 32) {
        return {per};
    }
    return {32, 16, 0};
}

// First register budget whose selector launches 1,024 threads and ranks an all-equal probe
// exactly on rows of different lengths and tails, or -1.
inline int qualified_keep(int per) {
    using Key = std::tuple<mx::Device, int>;
    static thread_local std::map<Key, int> qualified;
    auto [entry, fresh] = qualified.try_emplace({mx::default_device(), per}, -1);
    if (!fresh) {
        return entry->second;
    }
    const auto stream = probe_stream();
    const int probe_blocks = std::max(518, (per / 2) * threads + 4);
    const std::array<int, 4> blocks{probe_blocks - 3, probe_blocks, probe_blocks - 1, probe_blocks - 2};
    const std::array<int, 4> tails{1, 3, 0, 2};
    for (const int keep : keep_candidates(per)) {
        try {
            auto keys = mx::zeros({4, probe_blocks}, mx::uint32, stream);
            auto probe = select(keys, blocks, tails, per, keep, token_slots, stream);
            mx::eval(probe);
            const auto* ids = probe.data<int32_t>();
            bool exact = true;
            for (int r = 0; r < 4; ++r) {
                const int first = (blocks[r] - 512) * 4;
                for (int i = 0; i < 2048 + tails[r]; ++i) {
                    exact &= ids[r * token_slots + i] == first + i;
                }
            }
            if (exact) {
                entry->second = keep;
                break;
            }
        } catch (const std::exception&) {
        }
    }
    return entry->second;
}

// Reference head scores of one query row against a bank prefix (the decode graph).
inline Array reference_head_scores(const Array& query, const Array& bank, mx::StreamOrDevice stream = {}) {
    return mx::matmul(mx::astype(mx::transpose(query, {1, 0, 2}, stream), mx::float32, stream),
                      mx::transpose(mx::astype(bank, mx::float32, stream), stream), stream);
}

// The fused dots equal the MLX FP32 product bit for bit at small and large widths, one and
// two rows per lane and two banks, on random BF16 queries and keys.
inline bool qualified() {
    static thread_local std::map<std::tuple<mx::Device, Variant>, bool> result;
    const auto device = mx::default_device();
    auto [entry, fresh] = result.try_emplace({device, current_variant()}, false);
    if (!fresh) {
        return entry->second;
    }
    if (!enabled()) {
        return false;
    }
    try {
        const auto stream = probe_stream();
        uint64_t seed = 0x51a;
        auto full = mx::astype(mx::random::normal({262147 + 7, index_dim}, mx::float32, 0.0f, 1.0f,
                                                  mx::random::key(seed++), stream),
                               mx::bfloat16, stream);
        std::vector<Array> checks;
        for (const int blocks : {600, 4097, 32769, 65543, 262147}) {
            auto bank = mx::slice(full, {0, 0}, {blocks, index_dim}, stream);
            auto other = mx::slice(full, {7, 0}, {blocks + 7, index_dim}, stream);
            auto queries = mx::astype(mx::random::normal({4, 4, index_dim}, mx::float32, 0.0f, 1.0f,
                                                         mx::random::key(seed++), stream),
                                      mx::bfloat16, stream);
            const int other_blocks = other.shape(0);
            // Two lanes of two rows each; the first row of each lane sees one block less.
            const std::array<Array, 2> banks{bank, other};
            const std::array<int, 4> counts{blocks - 1, blocks, other_blocks - 1, other_blocks};
            auto scores = launch(queries, banks, counts, 2, 1, stream);
            for (int r = 0; r < 4; ++r) {
                const auto& lane_bank = banks[r / 2];
                auto row_q = mx::slice(queries, {r, 0, 0}, {r + 1, 4, index_dim}, stream);
                auto expected = reference_head_scores(
                    row_q, mx::slice(lane_bank, {0, 0}, {counts[r], index_dim}, stream), stream);
                auto got = mx::slice(scores, {4 * r, 0, 0}, {4 * r + 4, 1, counts[r]}, stream);
                checks.push_back(mx::array_equal(mx::view(expected, mx::uint32, stream),
                                                 mx::view(got, mx::uint32, stream), false, stream));
            }
            // One row per lane: the key epilogue equals the selector's own reduction.
            auto one = mx::slice(queries, {0, 0, 0}, {1, 4, index_dim}, stream);
            const std::array<Array, 1> single{bank};
            const std::array<int, 1> count{blocks};
            auto keys = launch(one, single, count, 1, 0, stream);
            auto head = reference_head_scores(one, bank, stream);
            auto sums = mx::divide(mx::sum(mx::maximum(head, Array(0.0f), stream), 0, false, stream),
                                   divisor(), stream);
            checks.push_back(mx::array_equal(mx::view(mx::reshape(sums, {1, blocks}, stream), mx::uint32, stream),
                                             keys, false, stream));
        }
        mx::eval(checks);
        bool same = true;
        for (const auto& ok : checks) {
            same &= ok.item<bool>();
        }
        entry->second = same;
    } catch (const std::exception&) {
        entry->second = false;
    }
    return entry->second;
}

inline bool usable(const Array& queries, const Array& bank) {
    return enabled() && bank.ndim() == 2 && bank.shape(1) == index_dim && bank.dtype() == mx::bfloat16 &&
           queries.ndim() == 3 && queries.shape(1) == index_heads && queries.shape(2) == index_dim &&
           (queries.dtype() == mx::bfloat16 || queries.dtype() == mx::float32) && qualified();
}

struct Selected {
    std::vector<Array> rows;
    Array packed;
};

// Token lists of `rows` decode rows: lane n holds rows [n * rpl, (n + 1) * rpl) of
// `queries` and reads banks[n]; row r ranks its first blocks[r] blocks and appends tails[r]
// tokens. Each row equals the head-score selector on its own `reference_head_scores` bit for
// bit. nullopt when a row is out of the selector's range or the route does not qualify.
inline std::optional<Selected> tokens(const Array& queries, std::span<const Array> banks,
                                      std::span<const int> blocks, std::span<const int> tails, int rpl) {
    const int rows = static_cast<int>(blocks.size());
    const int lanes = static_cast<int>(banks.size());
    if (lanes < 1 || lanes > max_lanes || (rpl != 1 && rpl != 2) ||
        rows != lanes * rpl || tails.size() != blocks.size() ||
        queries.ndim() != 3 || queries.shape(0) != rows) {
        return std::nullopt;
    }
    for (const auto& bank : banks) {
        if (!usable(queries, bank)) {
            return std::nullopt;
        }
    }
    int widest = 0;
    for (int r = 0; r < rows; ++r) {
        if (blocks[r] <= 512 || blocks[r] > threads * 512 || tails[r] < 0 || tails[r] > 3 ||
            banks[r / rpl].shape(0) < blocks[r]) {
            return std::nullopt;
        }
        widest = std::max(widest, blocks[r]);
    }
    const int per = blocks_per_thread(widest);
    const int keep = qualified_keep(per);
    if (keep < 0) {
        return std::nullopt;
    }
    auto keys = launch(queries, banks, blocks, rpl, 0);
    const int slots = rows == 1 ? 2048 + tails[0] : token_slots;
    auto packed = select(keys, blocks, tails, per, keep, slots);
    Selected out{{}, packed};
    for (int r = 0; r < rows; ++r) {
        out.rows.push_back(rows == 1 ? packed : mx::slice(packed, {r, 0}, {r + 1, 2048 + tails[r]}));
    }
    return out;
}

inline void prewarm() {
    if (!enabled() || !qualified()) {
        return;
    }
    const auto stream = probe_stream();
    auto bank = mx::zeros({520, index_dim}, mx::bfloat16, stream);
    for (const int rpl : {1, 2}) {
        auto q = mx::zeros({rpl, index_heads, index_dim}, mx::bfloat16, stream);
        const std::array<Array, 1> banks{bank};
        const std::vector<int> counts(rpl, 520);
        mx::eval(launch(q, banks, counts, rpl, 0, stream));
    }
    for (const int per : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}) {
        (void)qualified_keep(per);
    }
}

} // namespace vf::qsa_block_keys
