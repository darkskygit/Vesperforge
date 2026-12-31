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

#include "stream_sync.hpp"
#include "device_verdicts.hpp"
#include "glm_kda_prefill.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_qsa/decode_select_source.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/backend/metal/utils.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sys/sysctl.h>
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
    const auto* flag = std::getenv("VESPERFORGE_QSA_FUSED_KEYS");
    return (!flag || std::string_view(flag) != "0") && mx::default_device() == mx::Device::gpu;
}

// VESPERFORGE_QSA_WIDE_ROWS=0 keeps pair selection and per-row attention.
inline bool wide_rows_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_WIDE_ROWS");
    return !flag || std::string_view(flag) != "0";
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
                    std::optional<Variant> forced = std::nullopt, int out_width = 0) {
    static const auto simdgroup_kernel = vf::metal_kernel(
        "vf_qsa_block_keys", {"query", "bank0", "bank1", "bank2", "bank3", "counts", "divisor"}, {"out"},
        score_source, std::string("#include <metal_simdgroup_matrix>\n") + omlx_qsa::decode_select_header,
        true);
    static const auto nax_kernel = vf::metal_kernel(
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
    int width = out_width;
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

inline constexpr int decode_select_threads = 512;
inline constexpr int decode_tile_blocks = 8192;
inline constexpr int decode_single_stage_max_blocks = 32768;
inline constexpr int max_decode_tiles = 64;
inline constexpr int decode_max_blocks = decode_tile_blocks * max_decode_tiles;

inline void replace_exact(std::string& text, std::string_view from, std::string_view to, int count) {
    size_t pos = 0;
    int replaced = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
        ++replaced;
    }
    if (replaced != count) {
        throw std::logic_error("unexpected QSA selector replacement count near: " + std::string(from));
    }
}

inline void use_decode_threadgroup(std::string& text) {
    replace_once(text, "constexpr uint TG = 1024;",
                 "constexpr uint TG = " + std::to_string(decode_select_threads) + ";");
    replace_exact(text, "const uint v = sg_counts[j][lane];",
                  "const uint v = lane < (TG / 32) ? uint(sg_counts[j][lane]) : 0u;", 2);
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

// Stage 1 of two-stage decode selection: reduce each TILE_BLOCKS tile to <= K uint64 (key, block_id) pairs.
inline const std::string& decode_tile_candidates_source() {
    static const std::string source = [] {
        std::string text(omlx_qsa::decode_select_pair_source);
        use_decode_threadgroup(text);
        replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                     "const uint tile = threadgroup_position_in_grid.x;\n"
                     "    const uint total_blocks = uint(counts[1 + 2 * row]);\n"
                     "    const uint base = tile * TILE_BLOCKS;\n"
                     "    if (base >= total_blocks) return;\n"
                     "    const uint stride = uint(block_keys_shape[1]);");
        replace_once(text, "const uint n = uint(counts[row]);",
                     "const uint n = min(uint(TILE_BLOCKS), total_blocks - base);");
        replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                     "const device uint* hs = block_keys + size_t(row) * stride + base;");
        replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                     "device ulong* out = candidates + size_t(row) * uint(counts[counts_shape[0] - 1]) + size_t(tile) * K;");
        replace_once(text, "const uint tail = uint(counts[2 + row]);", "");
        replace_once(text, "const float div = divisor[0];", "");
        replace_once(text, "uint keys[KEEP > 0 ? KEEP : 1];",
                     "if (n <= K) {\n"
                     "        if (tid < n) {\n"
                     "            out[tid] = (ulong(hs[tid]) << 32) | ulong(base + tid);\n"
                     "        }\n"
                     "        return;\n"
                     "    }\n"
                     "    uint keys[KEEP > 0 ? KEEP : 1];");
        replace_once(text, "keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;",
                     "keys[j] = e < n ? hs[e] : 0u;");
        replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div))", "hs[(j) * TG + tid])");
        replace_once(text,
                     "for (uint r = 0; r < R; ++r) {\n"
                     "                out[rank * R + r] = int(e * R + r);\n"
                     "            }",
                     "out[rank] = (ulong(QSA_KEY(j)) << 32) | ulong(base + e);");
        replace_once(text,
                     "if (tid < tail) {\n"
                     "        out[K * R + tid] = int(n * R + tid);\n"
                     "    }",
                     "");
        return text;
    }();
    return source;
}

// Stage 2 of two-stage decode selection: merge per-tile candidates into final token ids.
inline const std::string& decode_merge_source() {
    static const std::string source = [] {
        std::string text(omlx_qsa::decode_select_pair_source);
        use_decode_threadgroup(text);
        replace_once(text, "const uint stride = uint(head_scores_shape[head_scores_ndim - 1]);",
                     "const uint stride = uint(candidates_shape[1]);");
        replace_once(text, "const uint n = uint(counts[row]);",
                     "const uint total_blocks = uint(counts[1 + 2 * row]);\n"
                     "    const uint n = (total_blocks / TILE_BLOCKS) * K + min(uint(K), total_blocks % TILE_BLOCKS);");
        replace_once(text, "const device float* hs = head_scores + size_t(row) * H * stride;",
                     "const device ulong* hs = candidates + size_t(row) * stride;");
        replace_once(text, "device int* out = row == 0 ? tokens0 : tokens1;",
                     "device int* out = tokens + size_t(row) * uint(counts[0]);");
        replace_once(text, "const uint tail = uint(counts[2 + row]);",
                     "const uint tail = uint(counts[2 + 2 * row]);");
        replace_once(text, "const float div = divisor[0];", "");
        replace_once(text, "keys[j] = e < n ? qsa_block_key(hs, stride, e, H, div) : 0u;",
                     "keys[j] = e < n ? uint(hs[e] >> 32) : 0u;");
        replace_once(text, "qsa_block_key(hs, stride, (j) * TG + tid, H, div))",
                     "uint(hs[(j) * TG + tid] >> 32))");
        replace_once(text,
                     "for (uint r = 0; r < R; ++r) {\n"
                     "                out[rank * R + r] = int(e * R + r);\n"
                     "            }",
                     "const uint blk = uint(hs[e]);\n"
                     "            for (uint r = 0; r < R; ++r) {\n"
                     "                out[rank * R + r] = int(blk * R + r);\n"
                     "            }");
        replace_once(text, "out[K * R + tid] = int(n * R + tid);",
                     "out[K * R + tid] = int(total_blocks * R + tid);");
        return text;
    }();
    return source;
}

inline int blocks_per_thread(int blocks) {
    return static_cast<int>(std::bit_ceil(static_cast<unsigned>((blocks + threads - 1) / threads)));
}

inline int decode_merge_per(int max_tiles) {
    return std::max(2, static_cast<int>(std::bit_ceil(static_cast<unsigned>(max_tiles))));
}

inline Array make_select_counts(std::span<const int> blocks, std::span<const int> tails, int slots,
                                int cand_stride = 0) {
    const int rows = static_cast<int>(blocks.size());
    std::vector<int32_t> meta(2 + 2 * rows);
    meta[0] = slots;
    for (int r = 0; r < rows; ++r) {
        meta[1 + 2 * r] = blocks[r];
        meta[2 + 2 * r] = tails[r];
    }
    meta.back() = cand_stride;
    return Array(meta.data(), {2 + 2 * rows}, mx::int32);
}

// VESPERFORGE_QSA_DECODE_SELECT_FAST=0 selects the stock decode selector control.
inline bool decode_select_fast_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_DECODE_SELECT_FAST");
    return !flag || std::string_view(flag) != "0";
}

// VESPERFORGE_QSA_DECODE_SEG_EXTENDED controls extended segmented decode selection:
// 0 restores the baseline 16-seg gate (rows < 4 && widest > 131072),
// 1 forces extended segmented selection on all GPUs,
// unset (auto) enables it on GPUs with <= 32 cores and keeps the baseline gate on > 32 cores.
inline int decode_select_seg_extended_mode() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_DECODE_SEG_EXTENDED");
    if (!flag || flag[0] == '\0') {
        return -1;
    }
    if (std::string_view(flag) == "0") {
        return 0;
    }
    if (std::string_view(flag) == "1") {
        return 1;
    }
    return -1;
}

inline bool decode_select_seg_extended_enabled(int gpu_cores = vf::device_gpu_cores()) {
    const int mode = decode_select_seg_extended_mode();
    return mode == 1 || (mode < 0 && gpu_cores <= 32);
}

inline constexpr int decode_fast_seg_min_blocks = 32768;
inline constexpr int decode_fast_single_tg_max_blocks = 131072;
inline constexpr int decode_fast_tg_cap = 3072;
inline constexpr int decode_fast_seg_cap = 3584;
inline constexpr int decode_fast_seg_bin_cap = 3072;

inline int decode_select_num_segs(int rows, int widest, int gpu_cores = vf::device_gpu_cores()) {
    if (!decode_select_seg_extended_enabled(gpu_cores)) {
        return (rows < 4 && widest > decode_fast_single_tg_max_blocks) ? 16 : 1;
    }
    int num_segs = 1;
    if (widest >= decode_fast_seg_min_blocks) {
        if (gpu_cores > 32 && widest >= decode_fast_single_tg_max_blocks && rows <= 4) {
            num_segs = rows <= 2 ? 32 : 16;
        } else if (rows <= 2) {
            num_segs = 16;
        } else if (rows <= 4 || (rows <= 8 && widest >= decode_fast_single_tg_max_blocks)) {
            num_segs = 8;
        }
    }
    if (num_segs > 1) {
        const uint32_t seg_len =
            (((static_cast<uint32_t>(widest) + static_cast<uint32_t>(num_segs) - 1u) /
              static_cast<uint32_t>(num_segs)) +
             3u) &
            ~3u;
        if (seg_len > 65535u && num_segs < 16) {
            num_segs = 16;
        }
    }
    return num_segs;
}

inline Array make_fast_select_counts(std::span<const int> blocks, std::span<const int> tails, int slots) {
    const int rows = static_cast<int>(blocks.size());
    std::vector<int32_t> meta(static_cast<size_t>(1 + 2 * rows), 0);
    meta[0] = slots;
    for (int r = 0; r < rows; ++r) {
        meta[1 + 2 * r] = blocks[r];
        meta[2 + 2 * r] = tails[r];
    }
    return Array(meta.data(), {1 + 2 * rows}, mx::int32);
}

inline constexpr auto decode_fast_helpers = R"metal(
// Strictly monotonic map from decode qsa_order_key uint32 -> [0, 2047] with 6-bit mantissa
// (64 bins/octave = 16x finer than key>>21) across positive float32 exp [118, 145] ([2^-9, 2^18)).
inline uint qsa_fast_hi_bin(uint key) {
    if (key < 0x3B000000u) {
        return key >> 24u;                                      // [0..58]: exp [0..117] (< 2^-9, incl. +0.0)
    }
    if (key < 0x49000000u) {                                    // exp in [118..145] ([2^-9, 2^18))
        return 64u + ((key - 0x3B000000u) >> 17u);              // [64..1855] (28 * 64 = 1792 bins)
    }
    if (key < 0x80000000u) {                                    // exp in [146..255] (>= 2^18, +Inf)
        return 1856u + ((key - 0x49000000u) >> 23u);            // [1856..1965]
    }
    return 1968u + ((key - 0x80000000u) >> 25u);                // [1968..2031]: NaN (0xFFFFFFFF) & high-bit keys
}

inline uint4 qsa_load_keys4(const device uint* hs, uint off, uint n) {
    if (off + 3u < n) {
        return uint4(*reinterpret_cast<const device packed_uint4*>(hs + off));
    }
    uint4 kv(0u);
    for (uint j = 0u; j < 4u && off + j < n; ++j) {
        kv[j] = hs[off + j];
    }
    return kv;
}
)metal";

// Single-TG vectorized 11-bit radix + Pass-2 TG SRAM capture selector (TG = 1024).
// Uses zero intermediate device buffers; when the cutoff 11-bit bin exceeds CAP_TG,
// falls back in-kernel to a 3-pass vectorized radix select with ascending block_id emit.
inline constexpr auto decode_select_fast_tg_source = R"metal(
    constexpr uint TG = 1024u;
    constexpr uint K = 512u;
    constexpr uint R = 4u;
    constexpr uint BINS11 = 2048u;
    constexpr uint BINS10 = 1024u;
    constexpr uint CAP_TG = 3072u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(block_keys_shape[1]);
    const uint slots = uint(counts[0]);
    const uint n = uint(counts[1u + 2u * row]);
    const uint tail = uint(counts[2u + 2u * row]);
    const device uint* hs = block_keys + size_t(row) * stride;
    device int* out = tokens + size_t(row) * slots;

    struct CapturedTG {
        uint strict_ids[K];
        uint cand_keys[CAP_TG];
        uint cand_ids[CAP_TG];
    };
    union ScratchTG {
        atomic_uint hist[2][BINS11];
        CapturedTG cap;
    };
    static_assert(sizeof(ScratchTG) + sizeof(uint) * (256u + 44u) <= 32u * 1024u,
                  "QSA decode TG capture exceeds 32 KiB threadgroup budget");
    threadgroup ScratchTG scratch;
    threadgroup atomic_uint sub_hist[256];
    threadgroup uint sg_sum[32];
    threadgroup uint sg_total;
    threadgroup uint tg_cut;
    threadgroup uint tg_strict_above;
    threadgroup uint tg_bin_count;
    threadgroup atomic_uint strict_cnt;
    threadgroup atomic_uint cand_cnt;

    const auto tg_scan = [&](uint v, thread uint& total_out) -> uint {
        const uint p = simd_prefix_exclusive_sum(v);
        const uint s = simd_sum(v);
        if (lane == 0u) sg_sum[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint sv = sg_sum[lane];
            const uint sp = simd_prefix_exclusive_sum(sv);
            sg_sum[lane] = sp;
            const uint st = simd_sum(sv);
            if (lane == 0u) sg_total = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_sum[sg] + p;
        total_out = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return rank;
    };

    const auto load_bin = [&](uint b) -> uint {
        return atomic_load_explicit(&scratch.hist[0][b], memory_order_relaxed) +
               atomic_load_explicit(&scratch.hist[1][b], memory_order_relaxed);
    };

    const uint shard = sg & 1u;

    // Pass 1: 11-bit refined monotonic histogram.
    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint bin = (off + j < n) ? qsa_fast_hi_bin(kv[j]) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over 2048 bins to locate hi_cut.
    const uint r0 = 2047u - 2u * tid;
    const uint r1 = 2046u - 2u * tid;
    const uint c0 = load_bin(r0);
    const uint c1 = load_bin(r1);
    uint dummy_total = 0u;
    const uint before0 = tg_scan(c0 + c1, dummy_total);
    if (before0 < K && K <= before0 + c0) {
        tg_cut = r0;
        tg_strict_above = before0;
        tg_bin_count = c0;
    } else if (before0 + c0 < K && K <= before0 + c0 + c1) {
        tg_cut = r1;
        tg_strict_above = before0 + c0;
        tg_bin_count = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi_cut = tg_cut;
    const uint strict_above = tg_strict_above;
    const uint bin_count = tg_bin_count;
    const uint need = K - strict_above;

    if (bin_count <= CAP_TG) {
        // Pass 2: capture strict winners and cutoff-bin candidates into TG SRAM.
        if (tid == 0u) {
            atomic_store_explicit(&strict_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const auto reserve = [&](threadgroup atomic_uint* counter, uint count) -> uint {
            const uint rank = simd_prefix_exclusive_sum(count);
            const uint total = simd_sum(count);
            uint base_slot = 0u;
            if (lane == 0u && total > 0u) {
                base_slot = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base_slot) + rank;
        };
        for (uint base = 0u; base < n; base += 4u * TG) {
            const uint off = base + 4u * tid;
            const uint4 kv = qsa_load_keys4(hs, off, n);
            uint s_mask = 0u, c_mask = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (off + j < n) {
                    const uint hi = qsa_fast_hi_bin(kv[j]);
                    s_mask |= uint(hi > hi_cut) << j;
                    c_mask |= uint(hi == hi_cut) << j;
                }
            }
            uint s_slot = reserve(&strict_cnt, popcount(s_mask));
            uint c_slot = reserve(&cand_cnt, popcount(c_mask));
            for (uint j = 0u; j < 4u; ++j) {
                if ((s_mask & (1u << j)) != 0u) {
                    scratch.cap.strict_ids[s_slot++] = off + j;
                } else if ((c_mask & (1u << j)) != 0u) {
                    scratch.cap.cand_keys[c_slot] = kv[j];
                    scratch.cap.cand_ids[c_slot++] = off + j;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Select top `need` from cutoff-bin candidates using in-SRAM radix refinement.
        if (need == bin_count) {
            for (uint i = tid; i < need; i += TG) {
                scratch.cap.strict_ids[strict_above + i] = scratch.cap.cand_ids[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Sub-pass 1: resolve top 16 bits [31:16].
            uint sub_prefix = 0u;
            uint sub_rem = need;
            if (hi_cut >= 64u && hi_cut < 1856u) {
                const uint p15 = 0x1D80u + (hi_cut - 64u);
                if (tid < 2u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[(scratch.cap.cand_keys[i] >> 16u) & 1u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint c1 = atomic_load_explicit(&sub_hist[1], memory_order_relaxed);
                    if (need <= c1) {
                        tg_cut = 1u;
                        tg_strict_above = need;
                    } else {
                        tg_cut = 0u;
                        tg_strict_above = need - c1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (p15 << 1u) | tg_cut;
                sub_rem = tg_strict_above;
            } else {
                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[scratch.cap.cand_keys[i] >> 24u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < need && need <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= need) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_strict_above = need - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b31_24 = tg_cut;
                const uint rem_24 = tg_strict_above;

                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    const uint key = scratch.cap.cand_keys[i];
                    if ((key >> 24u) == b31_24) {
                        atomic_fetch_add_explicit(&sub_hist[(key >> 16u) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < rem_24 && rem_24 <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= rem_24) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_strict_above = rem_24 - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (b31_24 << 8u) | tg_cut;
                sub_rem = tg_strict_above;
            }

            // Sub-pass 2: bits [15:8] (256 bins).
            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 16u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[(key >> 8u) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_strict_above = sub_rem - acc;
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sub_prefix = (sub_prefix << 8u) | tg_cut;
            sub_rem = tg_strict_above;

            // Sub-pass 3: bits [7:0] (256 bins).
            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 8u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[key & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_strict_above = sub_rem - acc;
                            tg_bin_count = cnts[j];
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint thresh = (sub_prefix << 8u) | tg_cut;
            const uint tie_rem = tg_strict_above;
            const uint tie_cnt = tg_bin_count;
            if (tid == 0u) {
                atomic_store_explicit(&strict_cnt, strict_above, memory_order_relaxed);
                atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tie_cnt == tie_rem) {
                for (uint base = 0u; base < bin_count; base += TG) {
                    const uint i = base + tid;
                    const bool hit = (i < bin_count) && (scratch.cap.cand_keys[i] >= thresh);
                    const uint slot = reserve(&strict_cnt, uint(hit));
                    if (hit) scratch.cap.strict_ids[slot] = scratch.cap.cand_ids[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint my_k[3], my_id[3];
                uint my_n = 0u;
                for (uint m = 0u; m < 3u; ++m) {
                    const uint i = m * TG + tid;
                    if (i < bin_count) {
                        my_k[m] = scratch.cap.cand_keys[i];
                        my_id[m] = scratch.cap.cand_ids[i];
                        ++my_n;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < 3u; ++m) {
                    const bool gt = (m < my_n) && (my_k[m] > thresh);
                    const bool eq = (m < my_n) && (my_k[m] == thresh);
                    const uint s_slot = reserve(&strict_cnt, uint(gt));
                    const uint t_slot = reserve(&cand_cnt, uint(eq));
                    if (gt) scratch.cap.strict_ids[s_slot] = my_id[m];
                    if (eq) scratch.cap.cand_keys[t_slot] = my_id[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 2u; width / 2u < tie_cnt; width *= 2u) {
                    for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                        const uint pairs = ((tie_cnt + width - 1u) / width) * (width / 2u);
                        for (uint t = tid; t < pairs; t += TG) {
                            const uint i = 2u * t - (t & (gap - 1u));
                            const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                            if (j >= tie_cnt) continue;
                            const uint a = scratch.cap.cand_keys[i], b = scratch.cap.cand_keys[j];
                            scratch.cap.cand_keys[i] = max(a, b);
                            scratch.cap.cand_keys[j] = min(a, b);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const uint dst0 = K - tie_rem;
                for (uint i = tid; i < tie_rem; i += TG) {
                    scratch.cap.strict_ids[dst0 + i] = scratch.cap.cand_keys[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Sort the 512 winning block_ids ascending.
        if (tid < K) {
            uint val = scratch.cap.strict_ids[tid];
            for (uint width = 2u; width <= 32u; width *= 2u) {
                for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ (gap == width / 2u ? width - 1u : gap);
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
            }
            scratch.cap.strict_ids[tid] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = 64u; width <= K; width *= 2u) {
            for (uint gap = width / 2u; gap >= 32u; gap /= 2u) {
                if (tid < K / 2u) {
                    const uint i = 2u * tid - (tid & (gap - 1u));
                    const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                    const uint a = scratch.cap.strict_ids[i], b = scratch.cap.strict_ids[j];
                    scratch.cap.strict_ids[i] = min(a, b);
                    scratch.cap.strict_ids[j] = max(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < K) {
                uint val = scratch.cap.strict_ids[tid];
                for (uint gap = 16u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ gap;
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
                if (width == K) {
                    for (uint r = 0u; r < R; ++r) {
                        out[tid * R + r] = int(val * R + r);
                    }
                } else {
                    scratch.cap.strict_ids[tid] = val;
                }
            }
            if (width < K) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < tail) {
            out[K * R + tid] = int(n * R + tid);
        }
        return;
    }

    // Overflow fallback: finish remaining bits in vectorized radix passes.
    const bool hot_hi = (hi_cut >= 64u && hi_cut < 1856u);
    uint prefix = hot_hi ? ((0x1D80u + (hi_cut - 64u)) >> 4u) : 0u;
    uint rem = need;

    if (!hot_hi) {
        // Pass 1.5 (coarse zone): resolve top 11 bits [31:21] within hi_cut.
        for (uint b = tid; b < BINS11; b += TG) {
            atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
            atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < n; base += 4u * TG) {
            const uint off = base + 4u * tid;
            const uint4 kv = qsa_load_keys4(hs, off, n);
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = kv[j];
                const uint bin = (off + j < n && qsa_fast_hi_bin(key) == hi_cut) ? (key >> 21u) : BINS11;
                const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < BINS11 && (!uni || lane == 0u)) {
                    atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint p15_c0 = load_bin(r0);
        const uint p15_c1 = load_bin(r1);
        const uint p15_bef = tg_scan(p15_c0 + p15_c1, dummy_total);
        if (p15_bef < rem && rem <= p15_bef + p15_c0) {
            tg_cut = r0;
            tg_strict_above = rem - p15_bef;
        } else if (p15_bef + p15_c0 < rem && rem <= p15_bef + p15_c0 + p15_c1) {
            tg_cut = r1;
            tg_strict_above = rem - (p15_bef + p15_c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = tg_cut;
        rem = tg_strict_above;
    }

    // Pass 2: bits [20:10] (11 bits, 2048 bins).
    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const bool match = (off + j < n) && (hot_hi ? (qsa_fast_hi_bin(key) == hi_cut)
                                                        : ((key >> 21u) == prefix));
            const uint bin = match ? ((key >> 10u) & 0x7FFu) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint p2_c0 = load_bin(r0);
        const uint p2_c1 = load_bin(r1);
        const uint p2_bef = tg_scan(p2_c0 + p2_c1, dummy_total);
        if (p2_bef < rem && rem <= p2_bef + p2_c0) {
            tg_cut = r0;
            tg_strict_above = rem - p2_bef;
        } else if (p2_bef + p2_c0 < rem && rem <= p2_bef + p2_c0 + p2_c1) {
            tg_cut = r1;
            tg_strict_above = rem - (p2_bef + p2_c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 11u) | tg_cut;
        rem = tg_strict_above;
    }

    // Pass 3: bits [9:0] (10 bits, 1024 bins).
    atomic_store_explicit(&scratch.hist[0][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&scratch.hist[1][tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const uint bin = (off + j < n && (key >> 10u) == prefix) ? (key & 0x3FFu) : BINS10;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS10 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint r = 1023u - tid;
        const uint c = load_bin(r);
        const uint bef = tg_scan(c, dummy_total);
        if (bef < rem && rem <= bef + c) {
            tg_cut = r;
            tg_strict_above = rem - bef;
            tg_bin_count = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = (prefix << 10u) | tg_cut;
    const uint skip = tg_bin_count - tg_strict_above;

    // Ascending emit pass with exact high-index tie breaking.
    uint tie_carry = 0u;
    uint hit_carry = 0u;
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        uint tie_base = 0u;
        if (skip != 0u) {
            uint my_ties = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (off + j < n && kv[j] == threshold) ++my_ties;
            }
            uint chunk_ties = 0u;
            tie_base = tie_carry + tg_scan(my_ties, chunk_ties);
            tie_carry += chunk_ties;
        }
        uint hit_mask = 0u;
        uint my_hits = 0u;
        uint t_idx = tie_base;
        for (uint j = 0u; j < 4u; ++j) {
            if (off + j < n) {
                const uint key = kv[j];
                const bool is_tie = (key == threshold);
                const bool hit = (key > threshold) || (is_tie && (skip == 0u || t_idx >= skip));
                if (is_tie) ++t_idx;
                if (hit) {
                    hit_mask |= (1u << j);
                    ++my_hits;
                }
            }
        }
        uint chunk_hits = 0u;
        uint rank = hit_carry + tg_scan(my_hits, chunk_hits);
        hit_carry += chunk_hits;
        if (hit_mask != 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                if ((hit_mask & (1u << j)) != 0u) {
                    const uint blk = off + j;
                    for (uint r = 0u; r < R; ++r) {
                        out[rank * R + r] = int(blk * R + r);
                    }
                    ++rank;
                }
            }
        }
    }
    if (tid < tail) {
        out[K * R + tid] = int(n * R + tid);
    }
)metal";

// Narrow-batch long-context segmented capture (Stage 1): per-segment 11-bit histogram.
inline constexpr auto decode_seg_hist_source = R"metal(
    constexpr uint TG = 512u;
    constexpr uint BINS11 = 2048u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint seg = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(block_keys_shape[1]);
    const uint n = uint(counts[1u + 2u * row]);
    const uint seg_len = (((n + NUM_SEGS - 1u) / NUM_SEGS) + 3u) & ~3u;
    const uint seg_start = min(seg * seg_len, n);
    const uint seg_end = min(seg_start + seg_len, n);
    const device uint* hs = block_keys + size_t(row) * stride + seg_start;
    const uint seg_n = seg_end - seg_start;
    device ushort* ph_out = part_hist + (size_t(row) * NUM_SEGS + seg) * BINS11;

    threadgroup atomic_uint hist[2][BINS11];
    static_assert(sizeof(hist) <= 32u * 1024u, "seg hist exceeds 32 KiB");
    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint shard = sg & 1u;
    for (uint base = 0u; base < seg_n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, seg_n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint bin = (off + j < seg_n) ? qsa_fast_hi_bin(kv[j]) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < BINS11; b += TG) {
        const uint total = atomic_load_explicit(&hist[0][b], memory_order_relaxed) +
                           atomic_load_explicit(&hist[1][b], memory_order_relaxed);
        ph_out[b] = ushort(total);
    }
)metal";

// Narrow-batch long-context segmented capture (Stage 2): reduce part_hist, early-exit empty segments,
// and write disjoint per-segment (key << 32 | block_id) into captured[row, 4096].
inline constexpr auto decode_seg_capture_source = R"metal(
    constexpr uint TG = 512u;
    constexpr uint K = 512u;
    constexpr uint BINS11 = 2048u;
    constexpr uint CAP_SEG = 3584u;
    constexpr uint CAP_SEG_BIN = 3072u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint seg = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(block_keys_shape[1]);
    const uint n = uint(counts[1u + 2u * row]);
    const device ushort* ph_row = part_hist + size_t(row) * NUM_SEGS * BINS11;

    threadgroup uint sg_sum[16];
    threadgroup uint sg_total;
    threadgroup uint tg_hi_cut;
    threadgroup uint tg_strict_above;
    threadgroup uint tg_bin_count;
    threadgroup uint tg_my_cand;
    threadgroup uint tg_pre_cand;
    threadgroup atomic_uint local_strict;
    threadgroup atomic_uint local_cand;

    const auto tg_scan = [&](uint v, thread uint& total_out) -> uint {
        const uint p = simd_prefix_exclusive_sum(v);
        const uint s = simd_sum(v);
        if (lane == 0u) sg_sum[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint sv = lane < 16u ? sg_sum[lane] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (lane < 16u) sg_sum[lane] = sp;
            const uint st = simd_sum(sv);
            if (lane == 0u) sg_total = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_sum[sg] + p;
        total_out = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return rank;
    };

    const uint b_lo = 2044u - 4u * tid;
    uint4 tot(0u), my_v(0u), pre_v(0u);
    for (uint s = 0u; s < NUM_SEGS; ++s) {
        const ushort4 v = ushort4(*reinterpret_cast<const device packed_ushort4*>(
            ph_row + size_t(s) * BINS11 + b_lo));
        const uint4 uv = uint4(v);
        tot += uv;
        if (s == seg) my_v = uv;
        if (s < seg) pre_v += uv;
    }

    uint dummy_total = 0u;
    const uint before0 = tg_scan(tot[3] + tot[2] + tot[1] + tot[0], dummy_total);
    uint acc = before0;
    for (int j = 3; j >= 0; --j) {
        const uint c = tot[j];
        if (acc < K && K <= acc + c) {
            tg_hi_cut = b_lo + uint(j);
            tg_strict_above = acc;
            tg_bin_count = c;
            tg_my_cand = my_v[j];
            tg_pre_cand = pre_v[j];
        }
        acc += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi_cut = tg_hi_cut;
    const uint strict_above = tg_strict_above;
    const uint bin_count = tg_bin_count;
    if (seg == 0u && tid == 0u) {
        device uint* meta = seg_meta + size_t(row) * 8u;
        meta[0] = hi_cut;
        meta[1] = strict_above;
        meta[2] = bin_count;
        meta[3] = strict_above + bin_count;
    }
    if (bin_count > CAP_SEG_BIN) {
        return;
    }

    uint my_s = 0u, pre_s = 0u;
    for (uint j = 0u; j < 4u; ++j) {
        if (b_lo + j > hi_cut) {
            my_s += my_v[j];
            pre_s += pre_v[j];
        }
    }
    uint total_my_s = 0u, total_pre_s = 0u;
    (void)tg_scan(my_s, total_my_s);
    (void)tg_scan(pre_s, total_pre_s);

    // Segments with zero qualifying blocks exit without touching block_keys.
    if (total_my_s + tg_my_cand == 0u) {
        return;
    }

    if (tid == 0u) {
        atomic_store_explicit(&local_strict, 0u, memory_order_relaxed);
        atomic_store_explicit(&local_cand, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const auto reserve = [&](threadgroup atomic_uint* counter, uint count) -> uint {
        const uint rank = simd_prefix_exclusive_sum(count);
        const uint total = simd_sum(count);
        uint base_slot = 0u;
        if (lane == 0u && total > 0u) {
            base_slot = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
        }
        return simd_broadcast_first(base_slot) + rank;
    };

    const uint seg_len = (((n + NUM_SEGS - 1u) / NUM_SEGS) + 3u) & ~3u;
    const uint seg_start = min(seg * seg_len, n);
    const uint seg_end = min(seg_start + seg_len, n);
    const uint seg_n = seg_end - seg_start;
    const device uint* hs = block_keys + size_t(row) * stride + seg_start;
    device ulong* cap_row = captured + size_t(row) * CAP_SEG;
    const uint strict_base = total_pre_s;
    const uint cand_base = strict_above + tg_pre_cand;

    for (uint base = 0u; base < seg_n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, seg_n);
        uint s_mask = 0u, c_mask = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            if (off + j < seg_n) {
                const uint hi = qsa_fast_hi_bin(kv[j]);
                s_mask |= uint(hi > hi_cut) << j;
                c_mask |= uint(hi == hi_cut) << j;
            }
        }
        uint s_slot = reserve(&local_strict, popcount(s_mask));
        uint c_slot = reserve(&local_cand, popcount(c_mask));
        for (uint j = 0u; j < 4u; ++j) {
            if ((s_mask & (1u << j)) != 0u) {
                cap_row[strict_base + s_slot++] = (ulong(kv[j]) << 32) | ulong(seg_start + off + j);
            } else if ((c_mask & (1u << j)) != 0u) {
                cap_row[cand_base + c_slot++] = (ulong(kv[j]) << 32) | ulong(seg_start + off + j);
            }
        }
    }
)metal";

// Narrow-batch long-context segmented capture (Stage 3): finish exact low-21-bit selection
// in TG SRAM and emit 2048 + tail token ids; on overflow, run 3-pass vectorized fallback.
inline constexpr auto decode_seg_finish_source = R"metal(
    constexpr uint TG = 1024u;
    constexpr uint K = 512u;
    constexpr uint R = 4u;
    constexpr uint BINS11 = 2048u;
    constexpr uint BINS10 = 1024u;
    constexpr uint CAP_SEG = 3584u;
    constexpr uint CAP_SEG_BIN = 3072u;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint stride = uint(block_keys_shape[1]);
    const uint slots = uint(counts[0]);
    const uint n = uint(counts[1u + 2u * row]);
    const uint tail = uint(counts[2u + 2u * row]);
    const device uint* hs = block_keys + size_t(row) * stride;
    const device ulong* cap_row = captured + size_t(row) * CAP_SEG;
    const device uint* meta = seg_meta + size_t(row) * 8u;
    device int* out = tokens + size_t(row) * slots;

    struct CapturedSeg {
        uint strict_ids[K];
        uint cand_keys[CAP_SEG_BIN];
        uint cand_ids[CAP_SEG_BIN];
    };
    union ScratchSeg {
        atomic_uint hist[2][BINS11];
        CapturedSeg cap;
    };
    static_assert(sizeof(ScratchSeg) + sizeof(uint) * (256u + 44u) <= 32u * 1024u,
                  "QSA decode seg finish exceeds 32 KiB threadgroup budget");
    threadgroup ScratchSeg scratch;
    threadgroup atomic_uint sub_hist[256];
    threadgroup uint sg_sum[32];
    threadgroup uint sg_total;
    threadgroup uint tg_cut;
    threadgroup uint tg_rem;
    threadgroup uint tg_cnt;
    threadgroup atomic_uint strict_cnt;
    threadgroup atomic_uint tie_wr_cnt;

    const uint hi_cut = meta[0];
    const uint strict_above = meta[1];
    const uint bin_count = meta[2];
    const uint need = K - strict_above;

    if (bin_count <= CAP_SEG_BIN) {
        if (tid < strict_above) {
            scratch.cap.strict_ids[tid] = uint(cap_row[tid]);
        }
        for (uint i = tid; i < bin_count; i += TG) {
            const ulong v = cap_row[strict_above + i];
            scratch.cap.cand_keys[i] = uint(v >> 32);
            scratch.cap.cand_ids[i] = uint(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need == bin_count) {
            for (uint i = tid; i < need; i += TG) {
                scratch.cap.strict_ids[strict_above + i] = scratch.cap.cand_ids[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const auto reserve = [&](threadgroup atomic_uint* counter, uint count) -> uint {
                const uint rank = simd_prefix_exclusive_sum(count);
                const uint total = simd_sum(count);
                uint base_slot = 0u;
                if (lane == 0u && total > 0u) {
                    base_slot = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
                }
                return simd_broadcast_first(base_slot) + rank;
            };
            uint sub_prefix = 0u;
            uint sub_rem = need;
            if (hi_cut >= 64u && hi_cut < 1856u) {
                const uint p15 = 0x1D80u + (hi_cut - 64u);
                if (tid < 2u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[(scratch.cap.cand_keys[i] >> 16u) & 1u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint c1 = atomic_load_explicit(&sub_hist[1], memory_order_relaxed);
                    if (need <= c1) {
                        tg_cut = 1u;
                        tg_rem = need;
                    } else {
                        tg_cut = 0u;
                        tg_rem = need - c1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (p15 << 1u) | tg_cut;
                sub_rem = tg_rem;
            } else {
                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[scratch.cap.cand_keys[i] >> 24u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < need && need <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= need) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_rem = need - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b31_24 = tg_cut;
                const uint rem_24 = tg_rem;

                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    const uint key = scratch.cap.cand_keys[i];
                    if ((key >> 24u) == b31_24) {
                        atomic_fetch_add_explicit(&sub_hist[(key >> 16u) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < rem_24 && rem_24 <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= rem_24) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_rem = rem_24 - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (b31_24 << 8u) | tg_cut;
                sub_rem = tg_rem;
            }

            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 16u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[(key >> 8u) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_rem = sub_rem - acc;
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sub_prefix = (sub_prefix << 8u) | tg_cut;
            sub_rem = tg_rem;

            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 8u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[key & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_rem = sub_rem - acc;
                            tg_cnt = cnts[j];
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint thresh = (sub_prefix << 8u) | tg_cut;
            const uint tie_rem = tg_rem;
            const uint tie_cnt = tg_cnt;
            if (tid == 0u) {
                atomic_store_explicit(&strict_cnt, strict_above, memory_order_relaxed);
                atomic_store_explicit(&tie_wr_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tie_cnt == tie_rem) {
                for (uint base = 0u; base < bin_count; base += TG) {
                    const uint i = base + tid;
                    const bool hit = (i < bin_count) && (scratch.cap.cand_keys[i] >= thresh);
                    const uint slot = reserve(&strict_cnt, uint(hit));
                    if (hit) scratch.cap.strict_ids[slot] = scratch.cap.cand_ids[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint my_k[3], my_id[3];
                uint my_n = 0u;
                for (uint m = 0u; m < 3u; ++m) {
                    const uint i = m * TG + tid;
                    if (i < bin_count) {
                        my_k[m] = scratch.cap.cand_keys[i];
                        my_id[m] = scratch.cap.cand_ids[i];
                        ++my_n;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < 3u; ++m) {
                    const bool gt = (m < my_n) && (my_k[m] > thresh);
                    const bool eq = (m < my_n) && (my_k[m] == thresh);
                    const uint s_slot = reserve(&strict_cnt, uint(gt));
                    const uint t_slot = reserve(&tie_wr_cnt, uint(eq));
                    if (gt) scratch.cap.strict_ids[s_slot] = my_id[m];
                    if (eq) scratch.cap.cand_keys[t_slot] = my_id[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 2u; width / 2u < tie_cnt; width *= 2u) {
                    for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                        const uint pairs = ((tie_cnt + width - 1u) / width) * (width / 2u);
                        for (uint t = tid; t < pairs; t += TG) {
                            const uint i = 2u * t - (t & (gap - 1u));
                            const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                            if (j >= tie_cnt) continue;
                            const uint a = scratch.cap.cand_keys[i], b = scratch.cap.cand_keys[j];
                            scratch.cap.cand_keys[i] = max(a, b);
                            scratch.cap.cand_keys[j] = min(a, b);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const uint dst0 = K - tie_rem;
                for (uint i = tid; i < tie_rem; i += TG) {
                    scratch.cap.strict_ids[dst0 + i] = scratch.cap.cand_keys[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid < K) {
            uint val = scratch.cap.strict_ids[tid];
            for (uint width = 2u; width <= 32u; width *= 2u) {
                for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ (gap == width / 2u ? width - 1u : gap);
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
            }
            scratch.cap.strict_ids[tid] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = 64u; width <= K; width *= 2u) {
            for (uint gap = width / 2u; gap >= 32u; gap /= 2u) {
                if (tid < K / 2u) {
                    const uint i = 2u * tid - (tid & (gap - 1u));
                    const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                    const uint a = scratch.cap.strict_ids[i], b = scratch.cap.strict_ids[j];
                    scratch.cap.strict_ids[i] = min(a, b);
                    scratch.cap.strict_ids[j] = max(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < K) {
                uint val = scratch.cap.strict_ids[tid];
                for (uint gap = 16u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ gap;
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
                if (width == K) {
                    for (uint r = 0u; r < R; ++r) {
                        out[tid * R + r] = int(val * R + r);
                    }
                } else {
                    scratch.cap.strict_ids[tid] = val;
                }
            }
            if (width < K) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < tail) {
            out[K * R + tid] = int(n * R + tid);
        }
        return;
    }

    // Overflow fallback: finish remaining 21 bits in 2 vectorized radix passes (11 + 10 bits).
    const auto tg_scan = [&](uint v, thread uint& total_out) -> uint {
        const uint p = simd_prefix_exclusive_sum(v);
        const uint s = simd_sum(v);
        if (lane == 0u) sg_sum[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint sv = sg_sum[lane];
            const uint sp = simd_prefix_exclusive_sum(sv);
            sg_sum[lane] = sp;
            const uint st = simd_sum(sv);
            if (lane == 0u) sg_total = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_sum[sg] + p;
        total_out = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return rank;
    };
    const auto load_bin = [&](uint b) -> uint {
        return atomic_load_explicit(&scratch.hist[0][b], memory_order_relaxed) +
               atomic_load_explicit(&scratch.hist[1][b], memory_order_relaxed);
    };
    const uint shard = sg & 1u;
    const uint r0 = 2047u - 2u * tid;
    const uint r1 = 2046u - 2u * tid;
    const bool hot_hi = (hi_cut >= 64u && hi_cut < 1856u);
    uint dummy_total = 0u;
    uint prefix = hot_hi ? ((0x1D80u + (hi_cut - 64u)) >> 4u) : 0u;
    uint rem = need;

    if (!hot_hi) {
        for (uint b = tid; b < BINS11; b += TG) {
            atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
            atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < n; base += 4u * TG) {
            const uint off = base + 4u * tid;
            const uint4 kv = qsa_load_keys4(hs, off, n);
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = kv[j];
                const uint bin = (off + j < n && qsa_fast_hi_bin(key) == hi_cut) ? (key >> 21u) : BINS11;
                const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < BINS11 && (!uni || lane == 0u)) {
                    atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = load_bin(r0);
        const uint c1 = load_bin(r1);
        const uint bef = tg_scan(c0 + c1, dummy_total);
        if (bef < rem && rem <= bef + c0) {
            tg_cut = r0;
            tg_rem = rem - bef;
        } else if (bef + c0 < rem && rem <= bef + c0 + c1) {
            tg_cut = r1;
            tg_rem = rem - (bef + c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = tg_cut;
        rem = tg_rem;
    }

    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const bool match = (off + j < n) && (hot_hi ? (qsa_fast_hi_bin(key) == hi_cut)
                                                        : ((key >> 21u) == prefix));
            const uint bin = match ? ((key >> 10u) & 0x7FFu) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint c0 = load_bin(r0);
        const uint c1 = load_bin(r1);
        const uint bef = tg_scan(c0 + c1, dummy_total);
        if (bef < rem && rem <= bef + c0) {
            tg_cut = r0;
            tg_rem = rem - bef;
        } else if (bef + c0 < rem && rem <= bef + c0 + c1) {
            tg_cut = r1;
            tg_rem = rem - (bef + c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 11u) | tg_cut;
        rem = tg_rem;
    }

    atomic_store_explicit(&scratch.hist[0][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&scratch.hist[1][tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const uint bin = (off + j < n && (key >> 10u) == prefix) ? (key & 0x3FFu) : BINS10;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS10 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint r = 1023u - tid;
        const uint c = load_bin(r);
        const uint bef = tg_scan(c, dummy_total);
        if (bef < rem && rem <= bef + c) {
            tg_cut = r;
            tg_rem = rem - bef;
            tg_cnt = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = (prefix << 10u) | tg_cut;
    const uint skip = tg_cnt - tg_rem;

    uint tie_carry = 0u;
    uint hit_carry = 0u;
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_keys4(hs, off, n);
        uint tie_base = 0u;
        if (skip != 0u) {
            uint my_ties = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (off + j < n && kv[j] == threshold) ++my_ties;
            }
            uint chunk_ties = 0u;
            tie_base = tie_carry + tg_scan(my_ties, chunk_ties);
            tie_carry += chunk_ties;
        }
        uint hit_mask = 0u;
        uint my_hits = 0u;
        uint t_idx = tie_base;
        for (uint j = 0u; j < 4u; ++j) {
            if (off + j < n) {
                const uint key = kv[j];
                const bool is_tie = (key == threshold);
                const bool hit = (key > threshold) || (is_tie && (skip == 0u || t_idx >= skip));
                if (is_tie) ++t_idx;
                if (hit) {
                    hit_mask |= (1u << j);
                    ++my_hits;
                }
            }
        }
        uint chunk_hits = 0u;
        uint rank = hit_carry + tg_scan(my_hits, chunk_hits);
        hit_carry += chunk_hits;
        if (hit_mask != 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                if ((hit_mask & (1u << j)) != 0u) {
                    const uint blk = off + j;
                    for (uint r = 0u; r < R; ++r) {
                        out[rank * R + r] = int(blk * R + r);
                    }
                    ++rank;
                }
            }
        }
    }
    if (tid < tail) {
        out[K * R + tid] = int(n * R + tid);
    }
)metal";

inline Array select_fast_tg(const Array& keys, std::span<const int> blocks, std::span<const int> tails,
                            int slots, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_decode_select_fast_tg", {"block_keys", "counts"}, {"tokens"},
        decode_select_fast_tg_source, decode_fast_helpers, true);
    const int rows = static_cast<int>(blocks.size());
    return kernel({keys, make_fast_select_counts(blocks, tails, slots)}, {{rows, slots}}, {mx::int32},
                  {threads, rows, 1}, {threads, 1, 1}, {}, std::nullopt, false, stream)[0];
}

inline Array select_fast_segmented(const Array& keys, std::span<const int> blocks,
                                   std::span<const int> tails, int slots, int num_segs,
                                   mx::StreamOrDevice stream = {}) {
    static const auto hist_kernel = vf::metal_kernel(
        "vf_qsa_decode_seg_hist", {"block_keys", "counts"}, {"part_hist"},
        decode_seg_hist_source, decode_fast_helpers, true);
    static const auto cap_kernel = vf::metal_kernel(
        "vf_qsa_decode_seg_capture", {"block_keys", "counts", "part_hist"}, {"captured", "seg_meta"},
        decode_seg_capture_source, decode_fast_helpers, true);
    static const auto finish_kernel = vf::metal_kernel(
        "vf_qsa_decode_seg_finish", {"block_keys", "counts", "captured", "seg_meta"}, {"tokens"},
        decode_seg_finish_source, decode_fast_helpers, true);
    const int rows = static_cast<int>(blocks.size());
    auto counts = make_fast_select_counts(blocks, tails, slots);
    auto part_hist = hist_kernel({keys, counts}, {{rows, num_segs, 2048}}, {mx::uint16},
                                 {num_segs * decode_select_threads, rows, 1},
                                 {decode_select_threads, 1, 1}, {{"NUM_SEGS", num_segs}},
                                 std::nullopt, false, stream)[0];
    auto cap_out = cap_kernel({keys, counts, part_hist},
                              {{rows, decode_fast_seg_cap}, {rows, 8}}, {mx::uint64, mx::uint32},
                              {num_segs * decode_select_threads, rows, 1},
                              {decode_select_threads, 1, 1}, {{"NUM_SEGS", num_segs}},
                              std::nullopt, false, stream);
    return finish_kernel({keys, counts, cap_out[0], cap_out[1]}, {{rows, slots}}, {mx::int32},
                         {threads, rows, 1}, {threads, 1, 1}, {}, std::nullopt, false, stream)[0];
}

// Token ids [rows, slots] of uint32 keys [rows, width]: row r ranks its first blocks[r] keys.
inline Array select(const Array& keys, std::span<const int> blocks, std::span<const int> tails, int per,
                    int keep, int slots, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_select_keys", {"block_keys", "counts"}, {"tokens"}, select_source(),
        omlx_qsa::decode_select_header, true);
    const int rows = static_cast<int>(blocks.size());
    return kernel({keys, make_select_counts(blocks, tails, slots)}, {{rows, slots}}, {mx::int32},
                  {threads, rows, 1}, {threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", per}, {"KEEP", keep}},
                  std::nullopt, false, stream)[0];
}

inline Array decode_tile_candidates(const Array& keys, const Array& counts, int rows, int max_tiles,
                                    mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_decode_tile_candidates", {"block_keys", "counts"}, {"candidates"},
        decode_tile_candidates_source(), omlx_qsa::decode_select_header, true);
    return kernel({keys, counts}, {{rows, max_tiles * 512}}, {mx::uint64},
                  {max_tiles * decode_select_threads, rows, 1}, {decode_select_threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 1}, {"PER", 16}, {"KEEP", 16},
                   {"TILE_BLOCKS", decode_tile_blocks}},
                  std::nullopt, false, stream)[0];
}

inline Array decode_merge_counts(const Array& candidates, const Array& counts, int rows, int slots,
                                 int merge_per, int merge_keep, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_decode_merge_tokens", {"candidates", "counts"}, {"tokens"},
        decode_merge_source(), omlx_qsa::decode_select_header, true);
    return kernel({candidates, counts}, {{rows, slots}}, {mx::int32},
                  {decode_select_threads, rows, 1}, {decode_select_threads, 1, 1},
                  {{"H", 4}, {"K", 512}, {"R", 4}, {"PER", merge_per}, {"KEEP", merge_keep},
                   {"TILE_BLOCKS", decode_tile_blocks}},
                  std::nullopt, false, stream)[0];
}

inline Array decode_merge(const Array& candidates, std::span<const int> blocks, std::span<const int> tails,
                          int slots, int merge_per, int merge_keep, mx::StreamOrDevice stream = {}) {
    return decode_merge_counts(candidates, make_select_counts(blocks, tails, slots),
                               static_cast<int>(blocks.size()), slots, merge_per, merge_keep, stream);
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

inline constexpr auto prefill_fast_select_header = R"metal(
// Strictly monotonic map from prefill qsa_prefill_key uint32 -> [0, 2047] with 6-bit mantissa
// (64 bins/octave = 16x finer than key>>21) across positive float32 exp [118, 145] ([2^-9, 2^18)).
inline uint qsa_fast_hi_bin(uint key) {
    if (key < 0x80000000u) {
        return key >> 25u;                                      // [0..63]: negative floats
    }
    if (key < 0xBB000000u) {                                    // exp in [0..117] (< 2^-9, incl. +0.0)
        return 64u + (((key >> 23u) & 0xFFu) >> 1u);            // [64..122]
    }
    if (key < 0xC9000000u) {                                    // exp in [118..145] ([2^-9, 2^18))
        return 128u + ((key - 0xBB000000u) >> 17u);             // [128..1919] (28 * 64 = 1792 bins)
    }
    return 1920u + ((key - 0xC9000000u) >> 23u);                // [1920..2029]: >= 2^18, +Inf, NaN
}

inline uint4 qsa_load_prefill_keys4(const device float* hs, uint off, uint n) {
    if (off + 3u < n) {
        const float4 fv = float4(*reinterpret_cast<const device packed_float4*>(hs + off));
        return uint4(qsa_prefill_key(fv[0]), qsa_prefill_key(fv[1]),
                     qsa_prefill_key(fv[2]), qsa_prefill_key(fv[3]));
    }
    uint4 kv(0u);
    for (uint j = 0u; j < 4u && off + j < n; ++j) {
        kv[j] = qsa_prefill_key(hs[off + j]);
    }
    return kv;
}
inline void qsa_prefill_emit(device int* out, uint rank, uint blk, uint col_base, uint key) {
    (void)col_base;
    (void)key;
    out[rank] = int(blk);
}
inline void qsa_prefill_emit(device ulong* out, uint rank, uint blk, uint col_base, uint key) {
    out[rank] = (ulong(key) << 32) | ulong(col_base + blk);
}
inline void qsa_prefill_emit_from_hs(device int* out, uint rank, uint blk, uint col_base,
                                     const device float* hs) {
    (void)col_base;
    (void)hs;
    out[rank] = int(blk);
}
inline void qsa_prefill_emit_from_hs(device ulong* out, uint rank, uint blk, uint col_base,
                                     const device float* hs) {
    out[rank] = (ulong(qsa_prefill_key(hs[blk])) << 32) | ulong(col_base + blk);
}
inline void qsa_prefill_emit_short(device int* out, uint tid, uint n, uint col_base,
                                   const device float* hs) {
    (void)col_base;
    (void)hs;
    out[tid] = int(tid < n ? tid : 0u);
}
inline void qsa_prefill_emit_short(device ulong* out, uint tid, uint n, uint col_base,
                                   const device float* hs) {
    out[tid] = tid < n ? ((ulong(qsa_prefill_key(hs[tid])) << 32) | ulong(col_base + tid))
                       : ulong(0xFFFFFFFFu);
}
)metal";

// VESPERFORGE_QSA_PREFILL_FAST_SELECT=0 selects the stock full-sheet prefill_scores_tile +
// scalar 5-pass prefill_select / PrefillCandidates control.
inline bool prefill_fast_select_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_PREFILL_FAST_SELECT");
    return !flag || std::string_view(flag) != "0";
}

// Shared packed_float4 2-pass 11-bit radix + TG SRAM capture selector (TG = 1024, K = 512).
// Expects hs (const device float*), out (device int* or device ulong*), n (uint), col_base (uint),
// tid, lane, sg to be defined in the enclosing scope.
inline constexpr auto prefill_fast_select_body = R"metal(
    constexpr uint TG = 1024u;
    constexpr uint K = 512u;
    constexpr uint BINS11 = 2048u;
    constexpr uint BINS10 = 1024u;
    constexpr uint CAP_TG = 3072u;

    if (n <= K) {
        if (tid < K) {
            qsa_prefill_emit_short(out, tid, n, col_base, hs);
        }
        return;
    }

    struct CapturedTG {
        uint strict_ids[K];
        uint cand_keys[CAP_TG];
        uint cand_ids[CAP_TG];
    };
    union ScratchTG {
        atomic_uint hist[2][BINS11];
        CapturedTG cap;
    };
    static_assert(sizeof(ScratchTG) + sizeof(uint) * (256u + 44u) <= 32u * 1024u,
                  "QSA prefill TG capture exceeds 32 KiB threadgroup budget");
    threadgroup ScratchTG scratch;
    threadgroup atomic_uint sub_hist[256];
    threadgroup uint sg_sum[32];
    threadgroup uint sg_total;
    threadgroup uint tg_cut;
    threadgroup uint tg_strict_above;
    threadgroup uint tg_bin_count;
    threadgroup atomic_uint strict_cnt;
    threadgroup atomic_uint cand_cnt;

    const auto tg_scan = [&](uint v, thread uint& total_out) -> uint {
        const uint p = simd_prefix_exclusive_sum(v);
        const uint s = simd_sum(v);
        if (lane == 0u) sg_sum[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint sv = sg_sum[lane];
            const uint sp = simd_prefix_exclusive_sum(sv);
            sg_sum[lane] = sp;
            const uint st = simd_sum(sv);
            if (lane == 0u) sg_total = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_sum[sg] + p;
        total_out = sg_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return rank;
    };

    const auto load_bin = [&](uint b) -> uint {
        return atomic_load_explicit(&scratch.hist[0][b], memory_order_relaxed) +
               atomic_load_explicit(&scratch.hist[1][b], memory_order_relaxed);
    };

    const uint shard = sg & 1u;

    // Pass 1: 11-bit refined monotonic histogram.
    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint bin = (off + j < n) ? qsa_fast_hi_bin(kv[j]) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over 2048 bins to locate hi_cut.
    const uint r0 = 2047u - 2u * tid;
    const uint r1 = 2046u - 2u * tid;
    const uint c0 = load_bin(r0);
    const uint c1 = load_bin(r1);
    uint dummy_total = 0u;
    const uint before0 = tg_scan(c0 + c1, dummy_total);
    if (before0 < K && K <= before0 + c0) {
        tg_cut = r0;
        tg_strict_above = before0;
        tg_bin_count = c0;
    } else if (before0 + c0 < K && K <= before0 + c0 + c1) {
        tg_cut = r1;
        tg_strict_above = before0 + c0;
        tg_bin_count = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint hi_cut = tg_cut;
    const uint strict_above = tg_strict_above;
    const uint bin_count = tg_bin_count;
    const uint need = K - strict_above;

    if (bin_count <= CAP_TG) {
        // Pass 2: capture strict winners and cutoff-bin candidates into TG SRAM.
        if (tid == 0u) {
            atomic_store_explicit(&strict_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const auto reserve = [&](threadgroup atomic_uint* counter, uint count) -> uint {
            const uint rank = simd_prefix_exclusive_sum(count);
            const uint total = simd_sum(count);
            uint base_slot = 0u;
            if (lane == 0u && total > 0u) {
                base_slot = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base_slot) + rank;
        };
        for (uint base = 0u; base < n; base += 4u * TG) {
            const uint off = base + 4u * tid;
            const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
            uint s_mask = 0u, c_mask = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (off + j < n) {
                    const uint hi = qsa_fast_hi_bin(kv[j]);
                    s_mask |= uint(hi > hi_cut) << j;
                    c_mask |= uint(hi == hi_cut) << j;
                }
            }
            uint s_slot = reserve(&strict_cnt, popcount(s_mask));
            uint c_slot = reserve(&cand_cnt, popcount(c_mask));
            for (uint j = 0u; j < 4u; ++j) {
                if ((s_mask & (1u << j)) != 0u) {
                    scratch.cap.strict_ids[s_slot++] = off + j;
                } else if ((c_mask & (1u << j)) != 0u) {
                    scratch.cap.cand_keys[c_slot] = kv[j];
                    scratch.cap.cand_ids[c_slot++] = off + j;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Select top `need` from cutoff-bin candidates using in-SRAM radix refinement.
        if (need == bin_count) {
            for (uint i = tid; i < need; i += TG) {
                scratch.cap.strict_ids[strict_above + i] = scratch.cap.cand_ids[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Sub-pass 1: resolve top 16 bits [31:16].
            uint sub_prefix = 0u;
            uint sub_rem = need;
            if (hi_cut >= 128u && hi_cut < 1920u) {
                const uint p15 = 0x5D80u + (hi_cut - 128u);
                if (tid < 2u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[(scratch.cap.cand_keys[i] >> 16u) & 1u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint c1 = atomic_load_explicit(&sub_hist[1], memory_order_relaxed);
                    if (need <= c1) {
                        tg_cut = 1u;
                        tg_strict_above = need;
                    } else {
                        tg_cut = 0u;
                        tg_strict_above = need - c1;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (p15 << 1u) | tg_cut;
                sub_rem = tg_strict_above;
            } else {
                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    atomic_fetch_add_explicit(&sub_hist[scratch.cap.cand_keys[i] >> 24u], 1u,
                                              memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < need && need <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= need) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_strict_above = need - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b31_24 = tg_cut;
                const uint rem_24 = tg_strict_above;

                if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < bin_count; i += TG) {
                    const uint key = scratch.cap.cand_keys[i];
                    if ((key >> 24u) == b31_24) {
                        atomic_fetch_add_explicit(&sub_hist[(key >> 16u) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint cnts[8];
                    uint owned = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                        owned += cnts[j];
                    }
                    const uint above = simd_prefix_exclusive_sum(owned);
                    if (above < rem_24 && rem_24 <= above + owned) {
                        uint acc = above;
                        for (uint j = 0u; j < 8u; ++j) {
                            if (acc + cnts[j] >= rem_24) {
                                tg_cut = 255u - 8u * lane - j;
                                tg_strict_above = rem_24 - acc;
                                break;
                            }
                            acc += cnts[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sub_prefix = (b31_24 << 8u) | tg_cut;
                sub_rem = tg_strict_above;
            }

            // Sub-pass 2: bits [15:8] (256 bins).
            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 16u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[(key >> 8u) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_strict_above = sub_rem - acc;
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sub_prefix = (sub_prefix << 8u) | tg_cut;
            sub_rem = tg_strict_above;

            // Sub-pass 3: bits [7:0] (256 bins).
            if (tid < 256u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < bin_count; i += TG) {
                const uint key = scratch.cap.cand_keys[i];
                if ((key >> 8u) == sub_prefix) {
                    atomic_fetch_add_explicit(&sub_hist[key & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint cnts[8];
                uint owned = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    cnts[j] = atomic_load_explicit(&sub_hist[255u - 8u * lane - j], memory_order_relaxed);
                    owned += cnts[j];
                }
                const uint above = simd_prefix_exclusive_sum(owned);
                if (above < sub_rem && sub_rem <= above + owned) {
                    uint acc = above;
                    for (uint j = 0u; j < 8u; ++j) {
                        if (acc + cnts[j] >= sub_rem) {
                            tg_cut = 255u - 8u * lane - j;
                            tg_strict_above = sub_rem - acc;
                            tg_bin_count = cnts[j];
                            break;
                        }
                        acc += cnts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint thresh = (sub_prefix << 8u) | tg_cut;
            const uint tie_rem = tg_strict_above;
            const uint tie_cnt = tg_bin_count;
            if (tid == 0u) {
                atomic_store_explicit(&strict_cnt, strict_above, memory_order_relaxed);
                atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tie_cnt == tie_rem) {
                for (uint base = 0u; base < bin_count; base += TG) {
                    const uint i = base + tid;
                    const bool hit = (i < bin_count) && (scratch.cap.cand_keys[i] >= thresh);
                    const uint slot = reserve(&strict_cnt, uint(hit));
                    if (hit) scratch.cap.strict_ids[slot] = scratch.cap.cand_ids[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint my_k[3], my_id[3];
                uint my_n = 0u;
                for (uint m = 0u; m < 3u; ++m) {
                    const uint i = m * TG + tid;
                    if (i < bin_count) {
                        my_k[m] = scratch.cap.cand_keys[i];
                        my_id[m] = scratch.cap.cand_ids[i];
                        ++my_n;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < 3u; ++m) {
                    const bool gt = (m < my_n) && (my_k[m] > thresh);
                    const bool eq = (m < my_n) && (my_k[m] == thresh);
                    const uint s_slot = reserve(&strict_cnt, uint(gt));
                    const uint t_slot = reserve(&cand_cnt, uint(eq));
                    if (gt) scratch.cap.strict_ids[s_slot] = my_id[m];
                    if (eq) scratch.cap.cand_keys[t_slot] = my_id[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 2u; width / 2u < tie_cnt; width *= 2u) {
                    for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                        const uint pairs = ((tie_cnt + width - 1u) / width) * (width / 2u);
                        for (uint t = tid; t < pairs; t += TG) {
                            const uint i = 2u * t - (t & (gap - 1u));
                            const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                            if (j >= tie_cnt) continue;
                            const uint a = scratch.cap.cand_keys[i], b = scratch.cap.cand_keys[j];
                            scratch.cap.cand_keys[i] = max(a, b);
                            scratch.cap.cand_keys[j] = min(a, b);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const uint dst0 = K - tie_rem;
                for (uint i = tid; i < tie_rem; i += TG) {
                    scratch.cap.strict_ids[dst0 + i] = scratch.cap.cand_keys[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Sort the 512 winning block ids ascending and emit.
        if (tid < K) {
            uint val = scratch.cap.strict_ids[tid];
            for (uint width = 2u; width <= 32u; width *= 2u) {
                for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ (gap == width / 2u ? width - 1u : gap);
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
            }
            scratch.cap.strict_ids[tid] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = 64u; width <= K; width *= 2u) {
            for (uint gap = width / 2u; gap >= 32u; gap /= 2u) {
                if (tid < K / 2u) {
                    const uint i = 2u * tid - (tid & (gap - 1u));
                    const uint j = i ^ (gap == width / 2u ? width - 1u : gap);
                    const uint a = scratch.cap.strict_ids[i], b = scratch.cap.strict_ids[j];
                    scratch.cap.strict_ids[i] = min(a, b);
                    scratch.cap.strict_ids[j] = max(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < K) {
                uint val = scratch.cap.strict_ids[tid];
                for (uint gap = 16u; gap > 0u; gap /= 2u) {
                    const uint partner = lane ^ gap;
                    const uint other = simd_shuffle(val, partner);
                    val = (lane < partner) ? min(val, other) : max(val, other);
                }
                if (width == K) {
                    qsa_prefill_emit_from_hs(out, tid, val, col_base, hs);
                } else {
                    scratch.cap.strict_ids[tid] = val;
                }
            }
            if (width < K) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Overflow fallback: finish remaining bits in vectorized radix passes.
    const bool hot_hi = (hi_cut >= 128u && hi_cut < 1920u);
    uint prefix = hot_hi ? ((0x5D80u + (hi_cut - 128u)) >> 4u) : 0u;
    uint rem = need;

    if (!hot_hi) {
        // Pass 1.5 (coarse zone): resolve top 11 bits [31:21] within hi_cut.
        for (uint b = tid; b < BINS11; b += TG) {
            atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
            atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0u; base < n; base += 4u * TG) {
            const uint off = base + 4u * tid;
            const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = kv[j];
                const uint bin = (off + j < n && qsa_fast_hi_bin(key) == hi_cut) ? (key >> 21u) : BINS11;
                const bool uni = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < BINS11 && (!uni || lane == 0u)) {
                    atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint p15_c0 = load_bin(r0);
        const uint p15_c1 = load_bin(r1);
        const uint p15_bef = tg_scan(p15_c0 + p15_c1, dummy_total);
        if (p15_bef < rem && rem <= p15_bef + p15_c0) {
            tg_cut = r0;
            tg_strict_above = rem - p15_bef;
        } else if (p15_bef + p15_c0 < rem && rem <= p15_bef + p15_c0 + p15_c1) {
            tg_cut = r1;
            tg_strict_above = rem - (p15_bef + p15_c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = tg_cut;
        rem = tg_strict_above;
    }

    // Pass 2: bits [20:10] (11 bits, 2048 bins).
    for (uint b = tid; b < BINS11; b += TG) {
        atomic_store_explicit(&scratch.hist[0][b], 0u, memory_order_relaxed);
        atomic_store_explicit(&scratch.hist[1][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const bool match = (off + j < n) && (hot_hi ? (qsa_fast_hi_bin(key) == hi_cut)
                                                        : ((key >> 21u) == prefix));
            const uint bin = match ? ((key >> 10u) & 0x7FFu) : BINS11;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS11 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint p2_c0 = load_bin(r0);
        const uint p2_c1 = load_bin(r1);
        const uint p2_bef = tg_scan(p2_c0 + p2_c1, dummy_total);
        if (p2_bef < rem && rem <= p2_bef + p2_c0) {
            tg_cut = r0;
            tg_strict_above = rem - p2_bef;
        } else if (p2_bef + p2_c0 < rem && rem <= p2_bef + p2_c0 + p2_c1) {
            tg_cut = r1;
            tg_strict_above = rem - (p2_bef + p2_c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 11u) | tg_cut;
        rem = tg_strict_above;
    }

    // Pass 3: bits [9:0] (10 bits, 1024 bins).
    atomic_store_explicit(&scratch.hist[0][tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&scratch.hist[1][tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kv[j];
            const uint bin = (off + j < n && (key >> 10u) == prefix) ? (key & 0x3FFu) : BINS10;
            const bool uni = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < BINS10 && (!uni || lane == 0u)) {
                atomic_fetch_add_explicit(&scratch.hist[shard][bin], uni ? 32u : 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint r = 1023u - tid;
        const uint c = load_bin(r);
        const uint bef = tg_scan(c, dummy_total);
        if (bef < rem && rem <= bef + c) {
            tg_cut = r;
            tg_strict_above = rem - bef;
            tg_bin_count = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = (prefix << 10u) | tg_cut;
    const uint skip = tg_bin_count - tg_strict_above;

    // Ascending emit pass with exact high-index tie breaking.
    uint tie_carry = 0u;
    uint hit_carry = 0u;
    for (uint base = 0u; base < n; base += 4u * TG) {
        const uint off = base + 4u * tid;
        const uint4 kv = qsa_load_prefill_keys4(hs, off, n);
        uint tie_base = 0u;
        if (skip != 0u) {
            uint my_ties = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (off + j < n && kv[j] == threshold) ++my_ties;
            }
            uint chunk_ties = 0u;
            tie_base = tie_carry + tg_scan(my_ties, chunk_ties);
            tie_carry += chunk_ties;
        }
        uint hit_mask = 0u;
        uint my_hits = 0u;
        uint t_idx = tie_base;
        for (uint j = 0u; j < 4u; ++j) {
            if (off + j < n) {
                const uint key = kv[j];
                const bool is_tie = (key == threshold);
                const bool hit = (key > threshold) || (is_tie && (skip == 0u || t_idx >= skip));
                if (is_tie) ++t_idx;
                if (hit) {
                    hit_mask |= (1u << j);
                    ++my_hits;
                }
            }
        }
        uint chunk_hits = 0u;
        uint rank = hit_carry + tg_scan(my_hits, chunk_hits);
        hit_carry += chunk_hits;
        if (hit_mask != 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                if ((hit_mask & (1u << j)) != 0u) {
                    qsa_prefill_emit(out, rank++, off + j, col_base, kv[j]);
                }
            }
        }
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
// sits at position `offset`; every row must see at least 512 blocks.
inline Array prefill_select_fast(const Array& scores, int offset, mx::StreamOrDevice stream = {}) {
    static const std::string source = std::string(R"metal(
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint row_offset = uint(bounds[0]) + row;
    const uint col_base = 0u;
    const uint stride = uint(scores_shape[scores_ndim - 1]);
    const uint n = min(stride, (row_offset + 1u) / 4u);
    const device float* hs = scores + size_t(row) * stride;
    device int* out = blocks + size_t(row) * 512u;
)metal") + prefill_fast_select_body;
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_prefill_select_fast", {"scores", "bounds"}, {"blocks"}, source,
        std::string(prefill_key_header) + prefill_fast_select_header, true);
    const int rows = scores.shape(1);
    const std::array<int32_t, 8> bound{offset, 0, scores.shape(2), rows, 0, 0, 0, 0};
    return kernel({scores, Array(bound.data(), {8}, mx::int32)}, {{rows, 512}}, {mx::int32},
                  {threads, rows, 1}, {threads, 1, 1}, {}, std::nullopt, false, stream)[0];
}

inline constexpr int prefill_fast_select_min_cols = 4 * threads + 1;

inline Array prefill_select(const Array& scores, int offset, int keep, mx::StreamOrDevice stream = {}) {
    if (prefill_fast_select_enabled() && scores.ndim() == 3 && scores.dtype() == mx::float32 &&
        scores.size() >= 8 && scores.shape(2) >= prefill_fast_select_min_cols) {
        return prefill_select_fast(scores, offset, stream);
    }
    static const auto kernel = vf::metal_kernel(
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

inline constexpr int prefill_register_tile = 32 * threads;
inline constexpr int prefill_block_tile = 16 * threads;
inline constexpr int prefill_row_tile = 64;
inline constexpr int prefill_column_group_count = 2;
inline constexpr int prefill_row_group_count = 4;
inline constexpr int prefill_score_threads = 32 * prefill_column_group_count * prefill_row_group_count;
inline constexpr int prefill_topk = 512;
inline constexpr int prefill_slc_band_rows = 512;

inline constexpr int default_prefill_slc_band_rows(int cores, uint64_t memory) {
    if (cores > 0 && cores <= 20) {
        return 256;
    }
    return memory >= (uint64_t{192} << 30) ? 1024 : prefill_slc_band_rows;
}

inline int effective_prefill_slc_band_rows() {
    static const int band = [] {
        if (const auto* value = std::getenv("VESPERFORGE_QSA_SLC_BAND_ROWS")) {
            const std::string_view text(value);
            int parsed = 0;
            const auto* end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, parsed);
            if (ec == std::errc{} && ptr == end && parsed > 0) {
                return parsed;
            }
        }
        uint64_t memory = 0;
        size_t size = sizeof(memory);
        if (sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) != 0 || size != sizeof(memory)) {
            memory = 0;
        }
        const int cores = mx::is_available(mx::Device::gpu) ? glm_kda_prefill::gpu_core_count() : 0;
        return default_prefill_slc_band_rows(cores, memory);
    }();
    return band;
}

inline const std::string& prefill_candidates_source() {
    static const auto source = [] {
        std::string text = prefill_select_source();
        replace_once(text, "const uint n = min(stride, (row_offset + 1) / 4);",
                     "const uint base = uint(bounds[1]);\n"
                     "    const uint end = (row_offset + 1) / 4;\n"
                     "    const uint n = end > base ? min(stride, end - base) : 0;");
        replace_once(text, "device int* out = blocks + size_t(row) * K;",
                     "device ulong* out = candidates + size_t(row) * K;");
        replace_once(text, "uint keys[KEEP > 0 ? KEEP : 1];",
                     "if (n <= K) {\n"
                     "        if (tid < K) {\n"
                     "            out[tid] = tid < n ? (ulong(qsa_prefill_key(hs[tid])) << 32) | (base + tid) : ulong(0xFFFFFFFFu);\n"
                     "        }\n"
                     "        return;\n"
                     "    }\n"
                     "    uint keys[KEEP];");
        replace_once(text, "out[rank * R + r] = int(e * R + r);",
                     "out[rank] = (ulong(QSA_KEY(j)) << 32) | (base + e);");
        return text;
    }();
    return source;
}

inline Array prefill_merge(const std::vector<Array>& tiles, bool final, mx::StreamOrDevice stream) {
    static const auto source = [] {
        std::string text = prefill_select_source();
        replace_once(text, "    const uint row_offset = uint(bounds[0]) + row;", "");
        replace_once(text, "uint(scores_shape[scores_ndim - 1])", "uint(candidates_shape[1])");
        replace_once(text, "const uint n = min(stride, (row_offset + 1) / 4);", "const uint n = stride;");
        replace_once(text, "const device float* hs = scores + size_t(row) * stride;",
                     "const device ulong* hs = candidates + size_t(row) * stride;");
        replace_once(text, "device int* out = blocks + size_t(row) * K;",
                     "device U* out = blocks + size_t(row) * K;");
        replace_once(text, "qsa_prefill_key(hs[e])", "uint(hs[e] >> 32)");
        replace_once(text, "qsa_prefill_key(hs[(j) * TG + tid])", "uint(hs[(j) * TG + tid] >> 32)");
        replace_once(text, "out[rank * R + r] = int(e * R + r);",
                     "out[rank] = FINAL ? U(uint(hs[e])) : U(hs[e]);");
        return text;
    }();
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_prefill_merge", {"candidates"}, {"blocks"}, source,
        omlx_qsa::decode_select_header, true);
    const auto joined = tiles.size() == 1 ? tiles.front() : mx::concatenate(tiles, 1, stream);
    const int rows = joined.shape(0);
    const int per = blocks_per_thread(joined.shape(1));
    const auto dtype = final ? mx::int32 : mx::uint64;
    return kernel({joined}, {{rows, prefill_topk}}, {dtype}, {threads, rows, 1}, {threads, 1, 1},
                  {{"U", dtype}, {"FINAL", final}, {"H", 4}, {"K", prefill_topk}, {"R", 1},
                   {"PER", per}, {"KEEP", per}}, std::nullopt, false, stream)[0];
}

// Prefill scores [1, M, N] in the reference Steel GEMM's FP32 accumulation order.
// Transpose each BF16/FP16 bank tile once into threadgroup memory and reuse it for
// all four heads. Each SIMD group computes independent 8x8 output fragments.
inline constexpr auto prefill_score_source = R"metal(
    #pragma clang fp contract(off)
    constexpr int D = 128;
    constexpr int BN = 64;
    constexpr int TM = 8 * WM;
    constexpr int TN = 8 * WN;
    constexpr int TG = 32 * WM * WN;
    constexpr int RM = BM / TM;
    constexpr int RN = BN / TN;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int M = int(queries_shape[2]);
    const int N = bounds[2];
    const int offset = bounds[0];
    const int first_block = bounds[1];
    const float masked = as_type<float>(0xFF7FFFFFu);
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const int fr = int(((lane >> 2) & 4) + ((lane >> 1) & 3));
    const int fc = int((((lane >> 2) & 2) | (lane & 1)) * 2);
    const int sm = int(sg / WN) * 8 + fr;
    const int sn = int(sg % WN) * 8 + fc;

    if (first_block + col0 >= (offset + min(row0 + BM, M)) / 4) {
        for (int i = int(tid); i < BM * BN; i += TG) {
            const int m = row0 + i / BN;
            const int n = col0 + i % BN;
            if (m < M && n < N) out[size_t(m) * N + n] = masked;
        }
        return;
    }

    // Pad the transposed bank so lanes reading different dimensions use different banks.
    threadgroup T bank_tile[D][BN + 8];
    for (int i = int(tid); i < BN * (D / 4); i += TG) {
        const int col = i / (D / 4);
        const int d = i % (D / 4) * 4;
        const vec<T, 4> v = col0 + col < N
            ? *reinterpret_cast<const device vec<T, 4>*>(bank + size_t(first_block + col0 + col) * D + d)
            : vec<T, 4>(0);
        for (int j = 0; j < 4; ++j) bank_tile[d + j][col] = v[j];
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
            simdgroup_matrix<float, 8, 8> qa[RM], kb[RN];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                const int m = row0 + r * TM + sm;
                const device T* q = queries + (size_t(h) * M + min(m, M - 1)) * D + k + fc;
                const vec<T, 2> qv = *reinterpret_cast<const device vec<T, 2>*>(q);
                reinterpret_cast<thread float2&>(qa[r].thread_elements()) = float2(float(qv[0]), float(qv[1]));
            }
            #pragma unroll
            for (int c = 0; c < RN; ++c) {
                const threadgroup T* v = &bank_tile[k + fr][c * TN + sn];
                const vec<T, 2> kv = *reinterpret_cast<const threadgroup vec<T, 2>*>(v);
                reinterpret_cast<thread float2&>(kb[c].thread_elements()) = float2(float(kv[0]), float(kv[1]));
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
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int m = row0 + r * TM + sm;
        if (m >= M) continue;
        const int complete = (offset + m + 1) / 4;
        #pragma unroll
        for (int c = 0; c < RN; ++c) {
            const int n0 = col0 + c * TN + sn;
            for (int j = 0; j < 2; ++j) {
                const int n = n0 + j;
                if (n < N) {
                    out[size_t(m) * N + n] = first_block + n < complete ? metal::precise::divide(total[r][c][j], div)
                                                           : masked;
                }
            }
        }
    }
)metal";

inline constexpr int prefill_nax_row_tile = 64;
inline constexpr int prefill_nax_col_tile = 64;
inline constexpr int prefill_nax_simdgroups = 4;
inline constexpr int prefill_nax_score_threads = 32 * prefill_nax_simdgroups;

// NAX prefill scores [1, M, N] using relaxed-precision 16x64x128 MPP matmul2d per
// SIMD group (4 SIMD groups cover 64x64). Matches stock FP32 matmul + head reduction
// at 0 ULP when TF32 is enabled on NAX GPUs.
inline constexpr auto prefill_nax_score_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr int D = 128;
    constexpr int BN = 64;
    constexpr int TG = SG * 32;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int M = bounds[3];
    const int N = bounds[2];
    const int offset = bounds[0];
    const int first_block = bounds[1];
    const int q_stride_m = bounds[6];
    const int q_row_base = bounds[7];
    const float masked = as_type<float>(0xFF7FFFFFu);
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    const int col0 = int(threadgroup_position_in_grid.x) * BN;

    if (first_block + col0 >= (offset + min(row0 + BM, M)) / 4) {
        for (int i = int(tid); i < BM * BN; i += TG) {
            const int m = row0 + i / BN;
            const int n = col0 + i % BN;
            if (m < M && n < N) out[size_t(m) * N + n] = masked;
        }
        return;
    }

    threadgroup float out_tiles[SG][16 * BN];
    const int m_off = row0 + int(sg) * 16;
    const int rows = min(16, M - m_off);
    const int cols = min(BN, N - col0);

    if (rows > 0 && cols > 0) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, BN, D, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        metal::tensor<device T, extents_t, metal::tensor_inline> q0(
            (device T*)queries + size_t(q_row_base + m_off) * D, extents_t(D, rows), strides_t{1, D});
        using a_t = decltype(q0.template slice<D, 16>(0, 0));
        metal::tensor<device T, extents_t, metal::tensor_inline> kd(
            (device T*)bank + size_t(first_block + col0) * D, extents_t(D, cols), strides_t{1, D});
        using b_t = decltype(kd.template slice<D, BN>(0, 0));
        auto total = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
        for (uint16_t i = 0; i < total.get_capacity(); i++) total[i] = 0.0f;

        for (int h = 0; h < 4; ++h) {
            metal::tensor<device T, extents_t, metal::tensor_inline> qh(
                (device T*)queries + (size_t(h) * q_stride_m + q_row_base + m_off) * D,
                extents_t(D, rows), strides_t{1, D});
            auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
            for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0.0f;
            op.run(qh, kd, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); i++) {
                const float v = acc[i];
                total[i] += (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f));
            }
        }
        metal::tensor<threadgroup float, extents_t, metal::tensor_inline> ot(
            out_tiles[sg], extents_t(BN, 16), strides_t{1, BN});
        total.store(ot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float div = divisor[0];
        for (int i = int(lane); i < 16 * BN; i += 32) {
            const int r = i / BN;
            const int c = i % BN;
            if (r < rows && c < cols) {
                const int m = m_off + r;
                const int n = col0 + c;
                out[size_t(m) * N + n] = (first_block + n < (offset + m + 1) / 4)
                    ? metal::precise::divide(out_tiles[sg][i], div) : masked;
            }
        }
    }
)metal";

inline Array prefill_scores_tile(const Array& queries, const Array& bank, int offset, int first_block,
                                 int blocks, mx::StreamOrDevice stream = {},
                                 std::optional<Variant> forced = std::nullopt) {
    static const auto simdgroup_kernel = vf::metal_kernel(
        "vf_qsa_prefill_scores", {"queries", "bank", "divisor", "bounds"}, {"out"}, prefill_score_source,
        "#include <metal_simdgroup_matrix>\n", true);
    static const auto nax_kernel = vf::metal_kernel(
        "vf_qsa_prefill_scores_nax", {"queries", "bank", "divisor", "bounds"}, {"out"},
        prefill_nax_score_source,
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n", true);
    const int rows = queries.shape(2);
    const auto variant = forced.value_or(current_variant());
    if (variant == Variant::nax) {
        const int32_t bound[] = {offset, first_block, blocks, rows, 0, 0, rows, 0};
        return nax_kernel({queries, bank, divisor(), Array(bound, {8}, mx::int32)},
                          {{1, rows, blocks}}, {mx::float32},
                          {((blocks + prefill_nax_col_tile - 1) / prefill_nax_col_tile) *
                               prefill_nax_score_threads,
                           (rows + prefill_nax_row_tile - 1) / prefill_nax_row_tile, 1},
                          {prefill_nax_score_threads, 1, 1},
                          {{"T", queries.dtype()}, {"BM", prefill_nax_row_tile},
                           {"SG", prefill_nax_simdgroups}},
                          std::nullopt, false, stream)[0];
    }
    const int32_t bound[] = {offset, first_block, blocks};
    return simdgroup_kernel({queries, bank, divisor(), Array(bound, {3}, mx::int32)}, {{1, rows, blocks}}, {mx::float32},
                  {((blocks + 63) / 64) * prefill_score_threads,
                   (rows + prefill_row_tile - 1) / prefill_row_tile, 1}, {prefill_score_threads, 1, 1},
                  {{"T", queries.dtype()}, {"BM", prefill_row_tile},
                   {"WM", prefill_row_group_count}, {"WN", prefill_column_group_count}}, std::nullopt, false, stream)[0];
}

inline Array prefill_scores(const Array& queries, const Array& bank, int offset,
                            mx::StreamOrDevice stream = {},
                            std::optional<Variant> forced = std::nullopt) {
    return prefill_scores_tile(queries, bank, offset, 0, bank.shape(0), stream, forced);
}

inline int prefill_select_band_rows(int band_rows, int visible) {
    const int clamped = std::max(1, band_rows);
    const int scaled = static_cast<int>((static_cast<int64_t>(clamped) * prefill_block_tile) /
                                        std::max(1, visible));
    if (visible <= prefill_block_tile) {
        return std::min(scaled, 4 * clamped);
    }
    return std::min(clamped, std::max(64, scaled));
}

// Banded score + fast 2-pass radix selection against one SLC-sized FP32 scratch allocation
// for visible <= prefill_register_tile, emitting ascending int32 block ids directly without
// materializing a full [1, rows, visible] score sheet or intermediate uint64 candidates.
class PrefillSelectBanded : public mx::Primitive {
public:
    PrefillSelectBanded(mx::Stream stream, int offset, int visible,
                        int band_rows = effective_prefill_slc_band_rows(),
                        Variant variant = current_variant())
        : Primitive(stream), offset_(offset), visible_(visible),
          band_rows_(std::max(1, band_rows)), variant_(variant) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("QSA banded prefill selection requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const auto& q = inputs[0];
        const auto& bank = inputs[1];
        auto& out = outputs[0];
        auto& d = mx::metal::device(stream().device);
        const int rows = q.shape(2);
        const int band_rows = std::min(rows, prefill_select_band_rows(band_rows_, visible_));
        const bool nax = variant_ == Variant::nax;
        const int score_threads = nax ? prefill_nax_score_threads : prefill_score_threads;
        const int row_tile = nax ? prefill_nax_row_tile : prefill_row_tile;
        const int col_tile = nax ? prefill_nax_col_tile : 64;
        auto* lib = library(d, q.dtype(), variant_);
        auto* score = d.get_kernel("prefill_score", lib);
        auto* select = d.get_kernel(
            visible_ >= prefill_fast_select_min_cols ? "prefill_select_band" : "prefill_select_band_small",
            lib);
        if (score->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(score_threads) ||
            select->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(threads)) {
            throw std::runtime_error(
                "QSA banded prefill pipeline maxTotalThreadsPerThreadgroup is below dispatch size");
        }
        auto& encoder = mx::metal::get_command_encoder(stream());
        Array scratch({band_rows, visible_}, mx::float32, nullptr, {});
        scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
        out.set_data(mx::allocator::malloc(out.nbytes()));
        encoder.add_temporary(scratch);

        const float scale = std::sqrt(128.0f);
        for (int row_base = 0; row_base < rows; row_base += band_rows) {
            const int sub_rows = std::min(band_rows, rows - row_base);
            const int bounds[8] = {
                offset_ + row_base,
                0,
                visible_,
                sub_rows,
                prefill_topk,
                0,
                rows,
                row_base,
            };
            if (row_base > 0) encoder.barrier();
            encoder.set_compute_pipeline_state(score);
            encoder.set_input_array(q, 0);
            encoder.set_input_array(bank, 1);
            encoder.set_output_array(scratch, 2);
            encoder.set_bytes(scale, 3);
            encoder.set_bytes(bounds, 8, 4);
            encoder.dispatch_threadgroups(
                MTL::Size((visible_ + col_tile - 1) / col_tile, (sub_rows + row_tile - 1) / row_tile, 1),
                MTL::Size(score_threads, 1, 1));
            encoder.set_compute_pipeline_state(select);
            encoder.set_input_array(scratch, 0);
            encoder.set_output_array(out, 1);
            encoder.set_bytes(bounds, 8, 2);
            encoder.dispatch_threadgroups(MTL::Size(1, sub_rows, 1), MTL::Size(threads, 1, 1));
        }
    }

    DEFINE_NAME(QSAPrefillSelectBanded)
    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        return {{inputs[0].shape(2), prefill_topk}};
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const PrefillSelectBanded&>(other);
        return offset_ == rhs.offset_ && visible_ == rhs.visible_ &&
               band_rows_ == rhs.band_rows_ && variant_ == rhs.variant_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, mx::Dtype dtype, Variant variant) {
        const std::string type = dtype == mx::bfloat16 ? "bfloat" : "half";
        const bool nax = variant == Variant::nax;
        const std::string name = std::string(nax ? "vf_qsa_prefill_select_banded_nax_"
                                                 : "vf_qsa_prefill_select_banded_") + type;
        return device.get_library(name, [&] {
            std::string small_select = prefill_select_source();
            replace_once(small_select, "uint(scores_shape[scores_ndim - 1])", "uint(bounds[2])");
            replace_once(small_select, "blocks + size_t(row) * K",
                         "blocks + (size_t(bounds[7]) + row) * K");
            const std::string select_kernel = std::string(threadgroup_attribute(threads)) + R"metal(kernel void prefill_select_band(
    const device float* scores [[buffer(0)]], device int* blocks [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint row_offset = uint(bounds[0]) + row;
    const uint col_base = 0u;
    const uint stride = uint(bounds[2]);
    const uint n = min(stride, (row_offset + 1u) / 4u);
    const device float* hs = scores + size_t(row) * stride;
    device int* out = blocks + (size_t(bounds[7]) + row) * 512u;
)metal" + prefill_fast_select_body + "}\n" + threadgroup_attribute(threads) + R"metal(kernel void prefill_select_band_small(
    const device float* scores [[buffer(0)]], device int* blocks [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int K = 512, R = 1, PER = 4, KEEP = 4;
)metal" + small_select + "}\n";
            if (nax) {
                return std::string("#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                   "using namespace metal;\n#define BM ") + std::to_string(prefill_nax_row_tile) +
                    "\n#define SG " + std::to_string(prefill_nax_simdgroups) + "\nusing T = " + type + ";\n" +
                    prefill_key_header + prefill_fast_select_header + "\n" +
                    threadgroup_attribute(prefill_nax_score_threads) +
                    R"metal(kernel void prefill_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device float* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + prefill_nax_score_source + "\n}\n" + select_kernel;
            }
            std::string score = prefill_score_source;
            replace_once(score, "int(queries_shape[2])", "bounds[3]");
            replace_once(score, "(size_t(h) * M + min(m, M - 1)) * D + k + fc",
                         "(size_t(h) * bounds[6] + bounds[7] + min(m, M - 1)) * D + k + fc");
            return std::string("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
                               "using namespace metal;\n#define BM ") + std::to_string(prefill_row_tile) +
                "\n#define WM " + std::to_string(prefill_row_group_count) +
                "\n#define WN " + std::to_string(prefill_column_group_count) + "\nusing T = " + type + ";\n" +
                prefill_key_header + prefill_fast_select_header + "\n" +
                threadgroup_attribute(prefill_score_threads) + R"metal(kernel void prefill_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device float* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + score + "\n}\n" + select_kernel;
        });
    }

    int offset_;
    int visible_;
    int band_rows_;
    Variant variant_;
};

// Encode score/select pairs against one score allocation. With independent MLX
// nodes, all score arrays remain live until the command buffer completes.
class PrefillCandidates : public mx::Primitive {
public:
    PrefillCandidates(mx::Stream stream, int offset, int visible,
                      int band_rows = effective_prefill_slc_band_rows(),
                      Variant variant = current_variant(), int first_block = 0,
                      bool fast_select = prefill_fast_select_enabled())
        : Primitive(stream), offset_(offset), visible_(visible),
          band_rows_(std::max(1, band_rows)), variant_(variant), first_block_(first_block),
          fast_select_(fast_select) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("QSA prefill candidates require Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const auto& q = inputs[0];
        const auto& bank = inputs[1];
        auto& out = outputs[0];
        auto& d = mx::metal::device(stream().device);
        const int rows = q.shape(2);
        const int band_rows = std::min(rows, band_rows_);
        const int width = std::min(prefill_block_tile, visible_);
        const bool nax = variant_ == Variant::nax;
        const int score_threads = nax ? prefill_nax_score_threads : prefill_score_threads;
        const int row_tile = nax ? prefill_nax_row_tile : prefill_row_tile;
        const int col_tile = nax ? prefill_nax_col_tile : 64;
        auto* lib = library(d, q.dtype(), variant_);
        auto* score = d.get_kernel("prefill_score", lib);
        auto* select = d.get_kernel(fast_select_ ? "prefill_candidates_fast" : "prefill_candidates", lib);
        if (score->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(score_threads) ||
            select->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(threads)) {
            throw std::runtime_error(
                "QSA prefill candidates pipeline maxTotalThreadsPerThreadgroup is below dispatch size");
        }
        auto& encoder = mx::metal::get_command_encoder(stream());
        Array scratch({band_rows, width}, mx::float32, nullptr, {});
        scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
        out.set_data(mx::allocator::malloc(out.nbytes()));
        encoder.add_temporary(scratch);

        const float scale = std::sqrt(128.0f);
        bool need_barrier = false;
        for (int first = 0, tile = 0; first < visible_; ++tile) {
            const int cols = std::min(prefill_block_tile, visible_ - first);
            for (int row_base = 0; row_base < rows; row_base += band_rows) {
                const int sub_rows = std::min(band_rows, rows - row_base);
                const int bounds[] = {
                    offset_ + row_base,
                    first_block_ + first,
                    cols,
                    sub_rows,
                    out.shape(1),
                    tile * prefill_topk,
                    rows,
                    row_base,
                };
                if (need_barrier) encoder.barrier(); // Wait for selection to finish reading scratch.
                need_barrier = true;
                encoder.set_compute_pipeline_state(score);
                encoder.set_input_array(q, 0);
                encoder.set_input_array(bank, 1);
                encoder.set_output_array(scratch, 2);
                encoder.set_bytes(scale, 3);
                encoder.set_bytes(bounds, 8, 4);
                encoder.dispatch_threadgroups(
                    MTL::Size((cols + col_tile - 1) / col_tile, (sub_rows + row_tile - 1) / row_tile, 1),
                    MTL::Size(score_threads, 1, 1));
                encoder.set_compute_pipeline_state(select);
                encoder.set_input_array(scratch, 0);
                encoder.set_output_array(out, 1);
                encoder.set_bytes(bounds, 8, 2);
                encoder.dispatch_threadgroups(MTL::Size(1, sub_rows, 1), MTL::Size(threads, 1, 1));
            }
            first += cols;
        }
    }

    DEFINE_NAME(QSAPrefillCandidates)
    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        const int tiles = (visible_ + prefill_block_tile - 1) / prefill_block_tile;
        return {{inputs[0].shape(2), tiles * prefill_topk}};
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const PrefillCandidates&>(other);
        return offset_ == rhs.offset_ && visible_ == rhs.visible_ &&
               band_rows_ == rhs.band_rows_ && variant_ == rhs.variant_ &&
               first_block_ == rhs.first_block_ && fast_select_ == rhs.fast_select_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, mx::Dtype dtype, Variant variant) {
        const std::string type = dtype == mx::bfloat16 ? "bfloat" : "half";
        const bool nax = variant == Variant::nax;
        const std::string name = std::string(nax ? "vf_qsa_prefill_candidates_nax_"
                                                : "vf_qsa_prefill_candidates_") + type;
        return device.get_library(name, [&] {
            std::string select = prefill_candidates_source();
            replace_once(select, "uint(scores_shape[scores_ndim - 1])", "uint(bounds[2])");
            replace_once(select, "candidates + size_t(row) * K",
                         "candidates + (size_t(bounds[7]) + row) * bounds[4] + bounds[5]");
            const std::string fast_select = std::string(threadgroup_attribute(threads)) + R"metal(kernel void prefill_candidates_fast(
    const device float* scores [[buffer(0)]], device ulong* candidates [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint row_offset = uint(bounds[0]) + row;
    const uint col_base = uint(bounds[1]);
    const uint stride = uint(bounds[2]);
    const uint end = (row_offset + 1u) / 4u;
    const uint n = end > col_base ? min(stride, end - col_base) : 0u;
    const device float* hs = scores + size_t(row) * stride;
    device ulong* out = candidates + (size_t(bounds[7]) + row) * bounds[4] + bounds[5];
)metal" + prefill_fast_select_body + "}\n";
            if (nax) {
                return std::string("#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                   "using namespace metal;\n#define BM ") + std::to_string(prefill_nax_row_tile) +
                    "\n#define SG " + std::to_string(prefill_nax_simdgroups) + "\nusing T = " + type + ";\n" +
                    prefill_key_header + prefill_fast_select_header + "\n" +
                    threadgroup_attribute(prefill_nax_score_threads) +
                    R"metal(kernel void prefill_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device float* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + prefill_nax_score_source + R"metal(
}
)metal" + threadgroup_attribute(threads) + R"metal(kernel void prefill_candidates(
    const device float* scores [[buffer(0)]], device ulong* candidates [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int K = 512, R = 1, PER = )metal" +
                    std::to_string(prefill_block_tile / threads) + ", KEEP = PER;\n" + select + "}\n" +
                    fast_select;
            }
            std::string score = prefill_score_source;
            replace_once(score, "int(queries_shape[2])", "bounds[3]");
            replace_once(score, "(size_t(h) * M + min(m, M - 1)) * D + k + fc",
                         "(size_t(h) * bounds[6] + bounds[7] + min(m, M - 1)) * D + k + fc");
            return std::string("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
                               "using namespace metal;\n#define BM ") + std::to_string(prefill_row_tile) +
                "\n#define WM " + std::to_string(prefill_row_group_count) +
                "\n#define WN " + std::to_string(prefill_column_group_count) + "\nusing T = " + type + ";\n" +
                prefill_key_header + prefill_fast_select_header + "\n" +
                threadgroup_attribute(prefill_score_threads) + R"metal(kernel void prefill_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device float* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + score + R"metal(
}
)metal" + threadgroup_attribute(threads) + R"metal(kernel void prefill_candidates(
    const device float* scores [[buffer(0)]], device ulong* candidates [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int K = 512, R = 1, PER = )metal" +
                std::to_string(prefill_block_tile / threads) + ", KEEP = PER;\n" + select + "}\n" +
                fast_select;
        });
    }

    int offset_;
    int visible_;
    int band_rows_;
    Variant variant_;
    int first_block_;
    bool fast_select_;
};

inline constexpr int prefill_threshold_compact_cap = 8192;

// VESPERFORGE_QSA_PREFILL_THRESHOLD=0 selects the stock full-tile score and select control.
inline bool prefill_threshold_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_PREFILL_THRESHOLD");
    return !flag || std::string_view(flag) != "0";
}

// VESPERFORGE_QSA_FAST_FINISH=0 keeps the original dual-seed merge and final selection.
inline bool prefill_fast_finish_enabled() {
    const auto* flag = std::getenv("VESPERFORGE_QSA_FAST_FINISH");
    return !flag || std::string_view(flag) != "0";
}

// Single-pass thresholded scoring over middle tiles [first_block, first_block + middle_blocks)
// using the exact dual-seed (tile 0 U tail) 512th-best (key << 32 | id) floor. Any row whose
// surviving count exceeds compact_cap falls back on-GPU to tiled FP32 scoring over a single
// band-sized scratch allocation so 0-ULP parity holds under all distributions.
class PrefillThresholdMiddle : public mx::Primitive {
public:
    PrefillThresholdMiddle(mx::Stream stream, int offset, int first_block, int middle_blocks,
                           int band_rows = effective_prefill_slc_band_rows(),
                           Variant variant = current_variant(),
                           int compact_cap = prefill_threshold_compact_cap)
        : Primitive(stream), offset_(offset), first_block_(first_block),
          middle_blocks_(middle_blocks), band_rows_(std::max(1, band_rows)),
          variant_(variant), compact_cap_(compact_cap) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("QSA thresholded prefill candidates require Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const auto& q = inputs[0];
        const auto& bank = inputs[1];
        const auto& tau = inputs[2];
        auto& out = outputs[0];
        auto& d = mx::metal::device(stream().device);
        const int rows = q.shape(2);
        const int stride = out.shape(1);
        const int band_rows = std::min(rows, band_rows_);
        const int tile_width = std::min(prefill_block_tile, middle_blocks_);
        const bool nax = variant_ == Variant::nax;
        const int score_threads = nax ? prefill_nax_score_threads : prefill_score_threads;
        const int row_tile = nax ? prefill_nax_row_tile : prefill_row_tile;
        const int col_tile = nax ? prefill_nax_col_tile : 64;
        auto* lib = library(d, q.dtype(), variant_, compact_cap_);
        auto& encoder = mx::metal::get_command_encoder(stream());

        Array counts({rows + 1}, mx::uint32, nullptr, {});
        counts.set_data(mx::allocator::malloc(counts.nbytes()));
        Array scratch({band_rows, tile_width}, mx::float32, nullptr, {});
        scratch.set_data(mx::allocator::malloc(scratch.nbytes()));
        out.set_data(mx::allocator::malloc(out.nbytes()));
        encoder.add_temporary(counts);
        encoder.add_temporary(scratch);

        const auto bind_kernel = [&](const char* name, int tg_threads) {
            auto* pipeline = d.get_kernel(name, lib);
            if (pipeline->maxTotalThreadsPerThreadgroup() < static_cast<size_t>(tg_threads)) {
                throw std::runtime_error(
                    std::string(name) + ": pipeline maxTotalThreadsPerThreadgroup is below dispatch size");
            }
            encoder.set_compute_pipeline_state(pipeline);
        };

        bind_kernel("init_counts", 128);
        encoder.set_output_array(counts, 0);
        encoder.set_bytes(rows, 1);
        encoder.dispatch_threadgroups(MTL::Size((rows + 128) / 128, 1, 1), MTL::Size(128, 1, 1));
        encoder.barrier();

        const float scale = std::sqrt(128.0f);
        {
            const int bounds[] = {offset_, first_block_, middle_blocks_, rows, stride, 0, rows, 0};
            bind_kernel("compact_score", score_threads);
            encoder.set_input_array(q, 0);
            encoder.set_input_array(bank, 1);
            encoder.set_output_array(out, 2);
            encoder.set_bytes(scale, 3);
            encoder.set_bytes(bounds, 8, 4);
            encoder.set_output_array(counts, 5);
            encoder.set_input_array(tau, 6);
            encoder.dispatch_threadgroups(
                MTL::Size((middle_blocks_ + col_tile - 1) / col_tile,
                          (rows + row_tile - 1) / row_tile, 1),
                MTL::Size(score_threads, 1, 1));
        }
        encoder.barrier();

        // On-GPU overflow fallback reuses one band-sized FP32 scratch tile and returns immediately
        // when counts[rows] == 0 (the common non-overflow case).
        for (int first = 0, tile = 0; first < middle_blocks_; ++tile) {
            const int cols = std::min(prefill_block_tile, middle_blocks_ - first);
            for (int row_base = 0; row_base < rows; row_base += band_rows) {
                const int sub_rows = std::min(band_rows, rows - row_base);
                const int bounds[] = {
                    offset_ + row_base,
                    first_block_ + first,
                    cols,
                    sub_rows,
                    stride,
                    compact_cap_ + tile * prefill_topk,
                    rows,
                    row_base,
                };
                bind_kernel("fallback_score", score_threads);
                encoder.set_input_array(q, 0);
                encoder.set_input_array(bank, 1);
                encoder.set_output_array(scratch, 2);
                encoder.set_bytes(scale, 3);
                encoder.set_bytes(bounds, 8, 4);
                encoder.set_input_array(counts, 5);
                encoder.dispatch_threadgroups(
                    MTL::Size((cols + col_tile - 1) / col_tile,
                              (sub_rows + row_tile - 1) / row_tile, 1),
                    MTL::Size(score_threads, 1, 1));
                encoder.barrier();
                bind_kernel("fallback_select", threads);
                encoder.set_input_array(scratch, 0);
                encoder.set_output_array(out, 1);
                encoder.set_bytes(bounds, 8, 2);
                encoder.set_input_array(counts, 3);
                encoder.dispatch_threadgroups(MTL::Size(1, sub_rows, 1), MTL::Size(threads, 1, 1));
                encoder.barrier();
            }
            first += cols;
        }

        bind_kernel("save_counts", 128);
        encoder.set_input_array(counts, 0);
        encoder.set_output_array(out, 1);
        encoder.set_bytes(rows, 2);
        encoder.set_bytes(stride, 3);
        encoder.dispatch_threadgroups(MTL::Size((rows + 127) / 128, 1, 1), MTL::Size(128, 1, 1));
    }

    DEFINE_NAME(QSAPrefillThresholdMiddle)
    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        return {{inputs[0].shape(2), width(middle_blocks_, compact_cap_)}};
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const PrefillThresholdMiddle&>(other);
        return offset_ == rhs.offset_ && first_block_ == rhs.first_block_ &&
               middle_blocks_ == rhs.middle_blocks_ && band_rows_ == rhs.band_rows_ &&
               variant_ == rhs.variant_ && compact_cap_ == rhs.compact_cap_;
    }
    static int width(int middle_blocks, int compact_cap) {
        const int tiles = (middle_blocks + prefill_block_tile - 1) / prefill_block_tile;
        return compact_cap + tiles * prefill_topk + 1;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, mx::Dtype dtype, Variant variant,
                                 int compact_cap) {
        const std::string type = dtype == mx::bfloat16 ? "bfloat" : "half";
        const bool nax = variant == Variant::nax;
        const std::string name = std::string(nax ? "vf_qsa_prefill_thresh_nax_"
                                                 : "vf_qsa_prefill_thresh_") +
                                 type + "_" + std::to_string(compact_cap);
        return device.get_library(name, [&] {
            std::string select = prefill_candidates_source();
            replace_once(select, "uint(scores_shape[scores_ndim - 1])", "uint(bounds[2])");
            replace_once(select, "const uint row = threadgroup_position_in_grid.y;",
                         "const uint row = threadgroup_position_in_grid.y;\n"
                         "    if (atomic_load_explicit(&counts[bounds[7] + row], memory_order_relaxed) <= CAP) return;");
            replace_once(select, "candidates + size_t(row) * K",
                         "candidates + (size_t(bounds[7]) + row) * bounds[4] + bounds[5]");

            std::string compact;
            std::string fallback;
            std::string header;
            int score_threads = 0;
            if (nax) {
                score_threads = prefill_nax_score_threads;
                compact = prefill_nax_score_source;
                replace_once(compact, "const float masked = as_type<float>(0xFF7FFFFFu);", "");
                const auto classify = compact.find("    if (first_block + col0");
                const auto storage = compact.find("    threadgroup float out_tiles", classify);
                if (classify == std::string::npos || storage == std::string::npos) {
                    throw std::logic_error("unexpected NAX prefill score mask");
                }
                compact.replace(classify, storage - classify,
                                "    if (first_block + col0 >= (offset + min(row0 + BM, M)) / 4) return;\n\n");
                replace_once(compact, "    const uint tid = thread_position_in_threadgroup.x;", "");
                const auto epilogue = compact.find("        const float div = divisor[0];");
                if (epilogue == std::string::npos) {
                    throw std::logic_error("unexpected NAX prefill score epilogue");
                }
                compact.resize(epilogue);
                compact += R"metal(        const float div = divisor[0];
        for (int r = 0; r < rows; ++r) {
            const int m = m_off + r;
            const int complete = (offset + m + 1) / 4;
            const int id0 = first_block + col0 + int(lane);
            const int id1 = id0 + 32;
            ulong a = 0, b = 0;
            if (int(lane) < cols && id0 < complete) {
                const float score = metal::precise::divide(out_tiles[sg][r * BN + lane], div);
                a = (ulong(qsa_prefill_key(score)) << 32) | uint(id0);
            }
            if (int(lane) + 32 < cols && id1 < complete) {
                const float score = metal::precise::divide(out_tiles[sg][r * BN + lane + 32], div);
                b = (ulong(qsa_prefill_key(score)) << 32) | uint(id1);
            }
            const uint ha = a > thresholds[m];
            const uint hb = b > thresholds[m];
            const uint next = ha + hb;
            const uint total = simd_sum(next);
            if (total == 0) continue;
            uint start = 0;
            if (lane == 0) {
                start = atomic_fetch_add_explicit(&counts[m], total, memory_order_relaxed);
                if (start <= CAP && start + total > CAP) {
                    atomic_store_explicit(&counts[bounds[6]], 1u, memory_order_relaxed);
                }
            }
            start = simd_broadcast_first(start) + simd_prefix_exclusive_sum(next);
            device ulong* row_out = out + size_t(m) * bounds[4];
            if (ha && start < CAP) row_out[start] = a;
            if (hb && start + ha < CAP) row_out[start + ha] = b;
        }
    }
)metal";

                fallback = prefill_nax_score_source;
                replace_once(fallback, "    if (first_block + col0",
                             R"metal(    if (atomic_load_explicit(&counts[bounds[6]], memory_order_relaxed) == 0) return;
    const int check_row = row0 + int(sg) * 16 + int(lane);
    const bool overflowing = lane < 16 && check_row < M &&
        atomic_load_explicit(&counts[q_row_base + check_row], memory_order_relaxed) > CAP;
    if (!simd_any(overflowing)) return;
    if (first_block + col0)metal");

                header = std::string("#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                                     "using namespace metal;\n#define BM ") +
                         std::to_string(prefill_nax_row_tile) + "\n#define SG " +
                         std::to_string(prefill_nax_simdgroups) + "\n#define CAP " +
                         std::to_string(compact_cap) + "\nusing T = " + type + ";\n" +
                         prefill_key_header + "\n";
            } else {
                score_threads = prefill_score_threads;
                compact = prefill_score_source;
                replace_once(compact, "int(queries_shape[2])", "bounds[3]");
                replace_once(compact, "(size_t(h) * M + min(m, M - 1)) * D + k + fc",
                             "(size_t(h) * bounds[6] + bounds[7] + min(m, M - 1)) * D + k + fc");
                replace_once(compact, "const float masked = as_type<float>(0xFF7FFFFFu);", "");
                const auto classify = compact.find("    if (first_block + col0");
                const auto storage = compact.find("    // Pad the transposed bank", classify);
                if (classify == std::string::npos || storage == std::string::npos) {
                    throw std::logic_error("unexpected simdgroup prefill score mask");
                }
                compact.replace(classify, storage - classify,
                                "    if (first_block + col0 >= (offset + min(row0 + BM, M)) / 4) return;\n\n");
                const auto epilogue = compact.find("    const float div = divisor[0];");
                if (epilogue == std::string::npos) {
                    throw std::logic_error("unexpected simdgroup prefill score epilogue");
                }
                compact.resize(epilogue);
                compact += R"metal(    const float div = divisor[0];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int m = row0 + r * TM + sm;
        if (m >= M) continue;
        const int complete = (offset + m + 1) / 4;
        const ulong thresh = thresholds[m];
        ulong hits[RN * 2];
        uint n_hits = 0;
        #pragma unroll
        for (int c = 0; c < RN; ++c) {
            const int n0 = col0 + c * TN + sn;
            for (int j = 0; j < 2; ++j) {
                const int n = n0 + j;
                const int id = first_block + n;
                if (n < N && id < complete) {
                    const float score = metal::precise::divide(total[r][c][j], div);
                    const ulong val = (ulong(qsa_prefill_key(score)) << 32) | uint(id);
                    if (val > thresh) {
                        hits[n_hits++] = val;
                    }
                }
            }
        }
        if (n_hits > 0) {
            const uint start = atomic_fetch_add_explicit(&counts[m], n_hits, memory_order_relaxed);
            if (start <= CAP && start + n_hits > CAP) {
                atomic_store_explicit(&counts[bounds[6]], 1u, memory_order_relaxed);
            }
            device ulong* row_out = out + size_t(m) * bounds[4];
            for (uint h = 0; h < n_hits; ++h) {
                if (start + h < CAP) row_out[start + h] = hits[h];
            }
        }
    }
)metal";

                fallback = prefill_score_source;
                replace_once(fallback, "int(queries_shape[2])", "bounds[3]");
                replace_once(fallback, "(size_t(h) * M + min(m, M - 1)) * D + k + fc",
                             "(size_t(h) * bounds[6] + bounds[7] + min(m, M - 1)) * D + k + fc");
                replace_once(fallback, "    if (first_block + col0",
                             R"metal(    if (atomic_load_explicit(&counts[bounds[6]], memory_order_relaxed) == 0) return;
    bool any_ov = false;
    for (int r = int(lane); r < BM; r += 32) {
        const int check_row = row0 + r;
        if (check_row < M &&
            atomic_load_explicit(&counts[bounds[7] + check_row], memory_order_relaxed) > CAP) {
            any_ov = true;
        }
    }
    if (!simd_any(any_ov)) return;
    if (first_block + col0)metal");

                header = std::string("#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
                                     "using namespace metal;\n#define BM ") +
                         std::to_string(prefill_row_tile) + "\n#define WM " +
                         std::to_string(prefill_row_group_count) + "\n#define WN " +
                         std::to_string(prefill_column_group_count) + "\n#define CAP " +
                         std::to_string(compact_cap) + "\nusing T = " + type + ";\n" +
                         prefill_key_header + "\n";
            }

            return header + R"metal(
kernel void init_counts(device atomic_uint* counts [[buffer(0)]], constant int& rows [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid <= uint(rows)) atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
}
kernel void save_counts(device atomic_uint* counts [[buffer(0)]], device ulong* out [[buffer(1)]],
                        constant int& rows [[buffer(2)]], constant int& stride [[buffer(3)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid < uint(rows)) out[size_t(tid + 1) * stride - 1] =
        atomic_load_explicit(counts + tid, memory_order_relaxed);
}
)metal" + threadgroup_attribute(score_threads) + R"metal(kernel void compact_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device ulong* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], device atomic_uint* counts [[buffer(5)]],
    const device ulong* thresholds [[buffer(6)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + compact + "}\n" + threadgroup_attribute(score_threads) + R"metal(kernel void fallback_score(
    const device T* queries [[buffer(0)]], const device T* bank [[buffer(1)]],
    device float* out [[buffer(2)]], const constant float* divisor [[buffer(3)]],
    const constant int* bounds [[buffer(4)]], device atomic_uint* counts [[buffer(5)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
)metal" + fallback + "}\n" + threadgroup_attribute(threads) + R"metal(kernel void fallback_select(
    const device float* scores [[buffer(0)]], device ulong* candidates [[buffer(1)]],
    const constant int* bounds [[buffer(2)]], device atomic_uint* counts [[buffer(3)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int K = 512, R = 1, PER = )metal" +
                   std::to_string(prefill_block_tile / threads) + ", KEEP = PER;\n" + select + "}\n";
        });
    }

    int offset_;
    int first_block_;
    int middle_blocks_;
    int band_rows_;
    Variant variant_;
    int compact_cap_;
};

// Final 8-pass byte radix Top-512 over seed [rows, 512] U middle [rows, stride],
// followed by ascending int32 sort. Pure Metal 3 (256 threads), 0-ULP exact.
inline Array prefill_threshold_finish(const Array& seed, const Array& middle,
                                      int compact_cap, mx::StreamOrDevice stream) {
    static const auto select = vf::metal_kernel(
        "vf_qsa_prefill_threshold_finish", {"seed", "middle"}, {"ids"}, R"metal(
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint stride = uint(middle_shape[1]);
    const device ulong* data = middle + size_t(row) * stride;
    const uint stored = uint(data[stride - 1]);
    const bool overflow = stored > uint(CAP);
    const uint n = uint(K) + (overflow ? stride - uint(CAP) - 1u : stored);
    const device ulong* pool = data + (overflow ? uint(CAP) : 0u);
    const device ulong* tail = seed + size_t(row) * uint(K);
    const auto key = [&](uint i) -> ulong { return i < uint(K) ? tail[i] : pool[i - uint(K)]; };
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup atomic_uint output_count;

    ulong prefix = 0;
    uint remaining = uint(K);
    for (int shift = 56; shift >= 0; shift -= 8) {
        atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += 256) {
            const ulong value = key(i);
            if (shift == 56 || (value >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(hist + ((value >> shift) & 255u), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint bins[8];
            uint total = 0;
            for (uint j = 0; j < 8; ++j) {
                bins[j] = atomic_load_explicit(hist + lane * 8 + j, memory_order_relaxed);
                total += bins[j];
            }
            uint above = simd_sum(total) - simd_prefix_inclusive_sum(total);
            if (above < remaining && remaining <= above + total) {
                for (int j = 7; j >= 0; --j) {
                    if (above + bins[j] >= remaining) {
                        decided[0] = lane * 8 + uint(j);
                        decided[1] = remaining - above;
                        break;
                    }
                    above += bins[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | decided[0];
        remaining = decided[1];
    }
    if (tid == 0) atomic_store_explicit(&output_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0; base < n; base += 256) {
        const uint i = base + tid;
        const ulong value = i < n ? key(i) : 0;
        if (i < n && value >= prefix) {
            const uint slot = atomic_fetch_add_explicit(&output_count, 1u, memory_order_relaxed);
            if (slot < uint(K)) ids[size_t(row) * uint(K) + slot] = int(uint(value));
        }
    }
)metal",
        "", true);
    const int rows = seed.shape(0);
    auto ids = select({seed, middle}, {{rows, prefill_topk}}, {mx::int32}, {256, rows, 1}, {256, 1, 1},
                      {{"CAP", compact_cap}, {"K", prefill_topk}}, std::nullopt, false, stream)[0];
    return mx::sort(ids, -1, stream);
}

// Each histogram covers the current cutoff prefix. Higher prefixes already win.
inline constexpr auto prefill_packed_radix_header = R"metal(
inline void qsa_radix_bucket(threadgroup atomic_uint* hist, threadgroup uint* bucket,
                             uint remaining, uint lane, uint sg) {
    if (sg == 0) {
        uint bins[8];
        uint total = 0;
        for (uint j = 0; j < 8; ++j) {
            bins[j] = atomic_load_explicit(hist + lane * 8 + j, memory_order_relaxed);
            total += bins[j];
        }
        uint above = simd_sum(total) - simd_prefix_inclusive_sum(total);
        if (above < remaining && remaining <= above + total) {
            for (int j = 7; j >= 0; --j) {
                if (above + bins[j] >= remaining) {
                    bucket[0] = lane * 8 + uint(j);
                    bucket[1] = remaining - above;
                    bucket[2] = bins[j];
                    break;
                }
                above += bins[j];
            }
        }
    }
}
)metal";

inline std::pair<Array, Array> prefill_seed_merge_threshold(
    const Array& first, const Array& tail, mx::StreamOrDevice stream) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_prefill_seed_merge_threshold", {"first", "tail"}, {"seed", "thresholds"}, R"metal(
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint bucket[3];
    threadgroup atomic_uint count;
    threadgroup ulong minima[8];

    ulong keys[2 + W / 256];
    for (uint j = 0; j < 2; ++j) keys[j] = first[size_t(row) * 512 + j * 256 + tid];
    for (uint j = 0; j < W / 256; ++j) keys[j + 2] = tail[size_t(row) * W + j * 256 + tid];

    ulong prefix = 0;
    uint remaining = 512;
    int shift = 56;
    for (; shift >= 0; shift -= 8) {
        atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ulong key : keys) {
            if (shift == 56 || (key >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_radix_bucket(hist, bucket, remaining, lane, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | bucket[0];
        remaining = bucket[1];
        const bool exact = remaining == bucket[2];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (exact) break;
    }
    const ulong cutoff = prefix << max(shift, 0);
    if (tid == 0) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong minimum = ~0ul;
    for (ulong key : keys) {
        if (key >= cutoff) {
            const uint slot = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
            seed[size_t(row) * 512 + slot] = key;
            minimum = min(minimum, key);
        }
    }
    const ulong group_min = (ulong(simd_min(uint(minimum >> 32))) << 32);
    const uint low = simd_min(group_min == (minimum & 0xffffffff00000000ul)
                                 ? uint(minimum) : 0xffffffffu);
    if (lane == 0) minima[sg] = group_min | low;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 0; i < 8; ++i) minimum = min(minimum, minima[i]);
        thresholds[row] = minimum;
    }
)metal", prefill_packed_radix_header, true);
    const int rows = first.shape(0);
    auto outputs = kernel({first, tail}, {{rows, prefill_topk}, {rows}},
                          {mx::uint64, mx::uint64}, {256, rows, 1}, {256, 1, 1},
                          {{"W", tail.shape(1)}}, std::nullopt, false, stream);
    return {std::move(outputs[0]), std::move(outputs[1])};
}

inline Array prefill_threshold_fast_finish(const Array& seed, const Array& middle, int compact_cap,
                                          int overflow_n, mx::StreamOrDevice stream) {
    static const auto kernel = vf::metal_kernel(
        "vf_qsa_prefill_threshold_fast_finish", {"seed", "middle", "params"}, {"ids"}, R"metal(
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint stride = uint(middle_shape[1]);
    const device ulong* pool = middle + size_t(row) * stride;
    const uint stored = uint(pool[stride - 1]);
    const device ulong* tail = seed + size_t(row) * 512;
    threadgroup uint tg_ids[512];
    if (stored == 0) {
        tg_ids[tid] = uint(tail[tid]);
        tg_ids[tid + 256] = uint(tail[tid + 256]);
    } else {
        const bool overflow = stored > uint(params[0]);
        const uint n = 512 + (overflow ? uint(params[1]) : stored);
        const uint base = overflow ? uint(params[0]) : 0;
        const auto load = [&](uint i) -> ulong { return i < 512 ? tail[i] : pool[i - 512 + base]; };
        ulong reg_k[4];
        const bool small = n <= 1024;
        if (small) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uint i = tid + j * 256;
                reg_k[j] = i < n ? load(i) : 0;
            }
        }

        threadgroup atomic_uint hist[256];
        threadgroup uint bucket[3];
        threadgroup ulong tie_buf[512];
        threadgroup atomic_uint tie_count;
        threadgroup atomic_uint output_count;
        if (tid == 0) atomic_store_explicit(&output_count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong prefix = 0;
        uint remaining = 512;
        uint live = n;
        bool captured = false;
        int shift = 56;
        for (; shift >= 0; shift -= 8) {
            atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const auto count_key = [&](ulong key) {
                if (shift == 56 || (key >> (shift + 8)) == prefix) {
                    atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
                }
            };
            if (small) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    if (tid + j * 256 < n) count_key(reg_k[j]);
                }
            } else {
                for (uint i = tid; i < live; i += 256) count_key(captured ? tie_buf[i] : load(i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qsa_radix_bucket(hist, bucket, remaining, lane, sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = (prefix << 8) | bucket[0];
            remaining = bucket[1];
            const uint bucket_count = bucket[2];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (remaining == bucket_count) break;
            if (!small && !captured && bucket_count <= 512 && shift > 0) {
                if (tid == 0) atomic_store_explicit(&tie_count, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < n; i += 256) {
                    const ulong key = load(i);
                    const ulong rank = key >> shift;
                    if (rank > prefix) {
                        const uint slot = atomic_fetch_add_explicit(&output_count, 1u, memory_order_relaxed);
                        tg_ids[slot] = uint(key);
                    } else if (rank == prefix) {
                        const uint slot = atomic_fetch_add_explicit(&tie_count, 1u, memory_order_relaxed);
                        tie_buf[slot] = key;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                captured = true;
                live = bucket_count;
            }
        }
        const ulong cutoff = prefix << max(shift, 0);
        const auto emit_key = [&](ulong key) {
            if (key >= cutoff) {
                const uint slot = atomic_fetch_add_explicit(&output_count, 1u, memory_order_relaxed);
                tg_ids[slot] = uint(key);
            }
        };
        if (small) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                if (tid + j * 256 < n) emit_key(reg_k[j]);
            }
        } else {
            for (uint i = tid; i < live; i += 256) emit_key(captured ? tie_buf[i] : load(i));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint length = 2; length <= 512; length <<= 1) {
        for (uint step = length >> 1; step > 0; step >>= 1) {
            // A wide pass changes which SIMD group owns each 64-key range.
            if (step > 16 && step == (length >> 1)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint low = tid & (step - 1u);
            const uint i = ((tid - low) << 1) | low;
            const uint a = tg_ids[i], b = tg_ids[i + step];
            const bool ascending = (i & length) == 0;
            tg_ids[i] = ascending ? min(a, b) : max(a, b);
            tg_ids[i + step] = ascending ? max(a, b) : min(a, b);
            if (step > 16) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const size_t out = size_t(row) * 512 + 2 * tid;
    ids[out] = int(tg_ids[2 * tid]);
    ids[out + 1] = int(tg_ids[2 * tid + 1]);
)metal", prefill_packed_radix_header, true);
    const int rows = seed.shape(0);
    const int32_t params[8] = {compact_cap, overflow_n};
    return kernel({seed, middle, Array(params, {8}, mx::int32)}, {{rows, prefill_topk}},
                  {mx::int32}, {256, rows, 1}, {256, 1, 1},
                  {}, std::nullopt, false, stream)[0];
}

// Each row must have at least 512 visible blocks. Tile candidates store an
// order-preserving FP32 key in the high word and a global ID in the low word.
// Padding has key 0 and ID -1. Tile and candidate order is ascending block ID,
// so stable cutoff ties keep the largest global IDs at every merge.
inline Array prefill_tiled_picks(const Array& queries, const Array& bank, int offset,
                                 mx::StreamOrDevice stream = {},
                                 int band_rows = effective_prefill_slc_band_rows(),
                                 std::optional<Variant> forced = std::nullopt,
                                 int compact_cap = prefill_threshold_compact_cap) {
    const int rows = queries.shape(2);
    const int visible = std::min(bank.shape(0), (offset + rows) / 4);
    const auto variant = forced.value_or(current_variant());
    if (visible <= prefill_register_tile) {
        if (prefill_fast_select_enabled() && rows > prefill_select_band_rows(band_rows, visible)) {
            const auto gpu = mx::to_stream(stream);
            const auto q_c = mx::contiguous(queries, false, gpu);
            const auto bank_c = mx::contiguous(bank, false, gpu);
            return Array({rows, prefill_topk}, mx::int32,
                         std::make_shared<PrefillSelectBanded>(gpu, offset, visible, band_rows, variant),
                         {q_c, bank_c});
        }
        auto sheet = prefill_scores_tile(queries, bank, offset, 0, visible, stream, variant);
        return prefill_select(sheet, offset, blocks_per_thread(visible), stream);
    }
    const auto gpu = mx::to_stream(stream);
    const auto q_c = mx::contiguous(queries, false, gpu);
    const auto bank_c = mx::contiguous(bank, false, gpu);

    // Dual-seed exact thresholding for >= 3 tiles (visible > 32,768 blocks):
    // seed with tile 0 (sink) U last tile (recency), scan middle tiles in one pass against
    // the exact 512th-best floor, and fall back on-GPU if any row overflows compact_cap.
    if (prefill_threshold_enabled() && compact_cap > 0 && (offset + 1) / 4 >= prefill_topk) {
        int tail_start = ((visible - 1) / prefill_block_tile) * prefill_block_tile;
        if (visible - tail_start < 4096 && tail_start >= 3 * prefill_block_tile) {
            tail_start -= prefill_block_tile;
        }
        const int middle_start = prefill_block_tile;
        const int middle_blocks = tail_start - middle_start;
        if (middle_blocks >= prefill_block_tile) {
            const int tail_blocks = visible - tail_start;
            const int tail_tiles = (tail_blocks + prefill_block_tile - 1) / prefill_block_tile;
            const Array seed0({rows, prefill_topk}, mx::uint64,
                              std::make_shared<PrefillCandidates>(
                                  gpu, offset, prefill_block_tile, band_rows, variant, 0),
                              {q_c, bank_c});
            const Array seed_tail({rows, tail_tiles * prefill_topk}, mx::uint64,
                                  std::make_shared<PrefillCandidates>(
                                      gpu, offset, tail_blocks, band_rows, variant, tail_start),
                                  {q_c, bank_c});
            const bool fast = prefill_fast_finish_enabled();
            const auto [seed, thresholds] = fast
                ? prefill_seed_merge_threshold(seed0, seed_tail, gpu)
                : std::pair{prefill_merge({seed0, seed_tail}, false, gpu), Array(0)};
            const Array floor = fast ? thresholds : mx::min(seed, 1, false, gpu);
            const Array middle(
                {rows, PrefillThresholdMiddle::width(middle_blocks, compact_cap)}, mx::uint64,
                std::make_shared<PrefillThresholdMiddle>(
                    gpu, offset, middle_start, middle_blocks, band_rows, variant, compact_cap),
                {q_c, bank_c, floor});
            const int middle_tiles = (middle_blocks + prefill_block_tile - 1) / prefill_block_tile;
            return fast ? prefill_threshold_fast_finish(seed, middle, compact_cap, middle_tiles * prefill_topk, gpu)
                        : prefill_threshold_finish(seed, middle, compact_cap, gpu);
        }
    }

    const int column_tiles = (visible + prefill_block_tile - 1) / prefill_block_tile;
    const int width = column_tiles * prefill_topk;
    const Array candidates({rows, width}, mx::uint64,
                           std::make_shared<PrefillCandidates>(gpu, offset, visible, band_rows, variant),
                           {q_c, bank_c});
    constexpr int merge_width = 16 * prefill_topk;
    if (width <= merge_width) return prefill_merge({candidates}, true, gpu);

    // Reduce very long banks in groups of tiles with a bounded radix register budget.
    std::vector<Array> parts;
    for (int first = 0; first < width;) {
        const int stop = first + std::min(merge_width, width - first);
        parts.push_back(mx::slice(candidates, {0, first}, {rows, stop}, gpu));
        first = stop;
        if (first < width) {
            auto selected = prefill_merge(parts, false, gpu);
            parts = {std::move(selected)};
        }
    }
    return prefill_merge(parts, true, gpu);
}

inline int prefill_score_columns(int visible) {
    return visible <= prefill_register_tile ? visible : prefill_block_tile;
}

inline mx::Stream probe_stream() {
    static thread_local std::map<mx::Device, mx::Stream> streams;
    const auto device = mx::default_device();
    auto it = streams.find(device);
    if (it == streams.end()) {
        it = streams.emplace(device, vf::new_stream(device)).first;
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
    static DeviceVerdicts<Key, int> qualified;
    return qualified.get({mx::default_device(), per}, [&]() -> int {
        int verdict = -1;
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
                    verdict = keep;
                    break;
                }
            } catch (const std::exception&) {
            }
        }
        return verdict;
    });
}

inline std::vector<int> merge_keep_candidates(int merge_per) {
    const int forced = keep_override();
    if (forced >= 0) {
        return {std::min(forced, merge_per)};
    }
    if (merge_per <= 32) {
        return {merge_per};
    }
    return {64, 32, 16};
}

inline int qualified_merge_keep(int merge_per) {
    using Key = std::tuple<mx::Device, int>;
    static DeviceVerdicts<Key, int> qualified;
    return qualified.get({mx::default_device(), merge_per}, [&]() -> int {
        int verdict = -1;
        const auto stream = probe_stream();
        const int probe_tiles = std::min(max_decode_tiles, std::max(2, merge_per / 2 + 1));
        const int cand_stride = probe_tiles * 512;
        const std::array<int, 4> blocks{
            (probe_tiles - 1) * decode_tile_blocks + 300,
            probe_tiles * decode_tile_blocks,
            (probe_tiles - 1) * decode_tile_blocks + 512,
            (probe_tiles - 1) * decode_tile_blocks + 518,
        };
        const std::array<int, 4> tails{1, 3, 0, 2};
        std::vector<uint64_t> cands(size_t{4} * cand_stride, uint64_t{0xFFFFFFFF} << 32);
        std::array<std::vector<int32_t>, 4> expected;
        for (int r = 0; r < 4; ++r) {
            const int full_tiles = blocks[r] / decode_tile_blocks;
            const int rem = blocks[r] % decode_tile_blocks;
            const int n = full_tiles * 512 + std::min(512, rem);
            int pos = 0;
            for (int t = 0; t < full_tiles; ++t) {
                const int first = t * decode_tile_blocks + decode_tile_blocks - 512;
                for (int i = 0; i < 512; ++i) {
                    cands[size_t(r) * cand_stride + pos++] = static_cast<uint64_t>(first + i);
                }
            }
            if (rem > 0) {
                const int count = std::min(512, rem);
                const int first = full_tiles * decode_tile_blocks + (rem - count);
                for (int i = 0; i < count; ++i) {
                    cands[size_t(r) * cand_stride + pos++] = static_cast<uint64_t>(first + i);
                }
            }
            for (int i = n - 512; i < n; ++i) {
                const int blk = static_cast<int>(static_cast<uint32_t>(cands[size_t(r) * cand_stride + i]));
                for (int k = 0; k < 4; ++k) {
                    expected[r].push_back(blk * 4 + k);
                }
            }
            for (int t = 0; t < tails[r]; ++t) {
                expected[r].push_back(blocks[r] * 4 + t);
            }
        }
        Array cand_arr(cands.data(), {4, cand_stride}, mx::uint64);
        for (const int keep : merge_keep_candidates(merge_per)) {
            try {
                auto probe = decode_merge(cand_arr, blocks, tails, token_slots, merge_per, keep, stream);
                mx::eval(probe);
                const auto* ids = probe.data<int32_t>();
                bool exact = true;
                for (int r = 0; r < 4; ++r) {
                    for (int i = 0; i < 2048 + tails[r]; ++i) {
                        exact &= ids[r * token_slots + i] == expected[r][i];
                    }
                }
                if (exact) {
                    verdict = keep;
                    break;
                }
            } catch (const std::exception&) {
            }
        }
        return verdict;
    });
}

inline bool qualified_tile_select() {
    static DeviceVerdicts<mx::Device, bool> qualified;
    return qualified.get(mx::default_device(), [&]() -> bool {
        bool verdict = false;
        const int merge_keep = qualified_merge_keep(2);
        if (merge_keep < 0) {
            return false;
        }
        try {
            const auto stream = probe_stream();
            const std::array<int, 4> blocks{520, decode_tile_blocks, decode_tile_blocks + 300, decode_tile_blocks + 520};
            const std::array<int, 4> tails{1, 3, 0, 2};
            auto keys = mx::zeros({4, decode_tile_blocks + 520}, mx::uint32, stream);
            auto counts = make_select_counts(blocks, tails, token_slots, 2 * 512);
            auto cands = decode_tile_candidates(keys, counts, 4, 2, stream);
            auto probe = decode_merge_counts(cands, counts, 4, token_slots, 2, merge_keep, stream);
            mx::eval(probe);
            const auto* ids = probe.data<int32_t>();
            bool exact = true;
            for (int r = 0; r < 4; ++r) {
                const int first = (blocks[r] - 512) * 4;
                for (int i = 0; i < 2048 + tails[r]; ++i) {
                    exact &= ids[r * token_slots + i] == first + i;
                }
            }
            verdict = exact;
        } catch (const std::exception&) {
            verdict = false;
        }
        return verdict;
    });
}

inline bool select_qualified(int blocks) {
    if (blocks <= 512 || blocks > decode_max_blocks) {
        return false;
    }
    if (blocks <= decode_single_stage_max_blocks) {
        return qualified_keep(blocks_per_thread(blocks)) >= 0;
    }
    const int max_tiles = (blocks + decode_tile_blocks - 1) / decode_tile_blocks;
    return qualified_tile_select() && qualified_merge_keep(decode_merge_per(max_tiles)) >= 0;
}

inline std::optional<Array> select_tokens(const Array& keys, std::span<const int> blocks,
                                          std::span<const int> tails, int slots,
                                          mx::StreamOrDevice stream = {}) {
    if (blocks.empty() || keys.size() == 0) {
        return std::nullopt;
    }
    int widest = 0;
    bool all_above_k = true;
    for (int b : blocks) {
        widest = std::max(widest, b);
        all_above_k &= (b > 512);
    }
    if (widest <= 512 || widest > decode_max_blocks) {
        return std::nullopt;
    }
    const int rows = static_cast<int>(blocks.size());
    if (decode_select_fast_enabled() && all_above_k && keys.ndim() == 2 &&
        keys.dtype() == mx::uint32 && keys.size() >= 8 && slots >= 2048) {
        const int num_segs = decode_select_num_segs(rows, widest);
        if (num_segs <= 1) {
            return select_fast_tg(keys, blocks, tails, slots, stream);
        }
        return select_fast_segmented(keys, blocks, tails, slots, num_segs, stream);
    }
    if (widest <= decode_single_stage_max_blocks) {
        const int per = blocks_per_thread(widest);
        const int keep = qualified_keep(per);
        if (keep < 0) {
            return std::nullopt;
        }
        return select(keys, blocks, tails, per, keep, slots, stream);
    }
    const int max_tiles = (widest + decode_tile_blocks - 1) / decode_tile_blocks;
    const int merge_per = decode_merge_per(max_tiles);
    const int merge_keep = qualified_merge_keep(merge_per);
    if (!qualified_tile_select() || merge_keep < 0) {
        return std::nullopt;
    }
    auto counts = make_select_counts(blocks, tails, slots, max_tiles * 512);
    auto cands = decode_tile_candidates(keys, counts, rows, max_tiles, stream);
    return decode_merge_counts(cands, counts, rows, slots, merge_per, merge_keep, stream);
}

// Reference head scores of one query row against a bank prefix (the decode graph).
inline Array reference_head_scores(const Array& query, const Array& bank, mx::StreamOrDevice stream = {}) {
    return mx::matmul(mx::astype(mx::transpose(query, {1, 0, 2}, stream), mx::float32, stream),
                      mx::transpose(mx::astype(bank, mx::float32, stream), stream), stream);
}

// The fused dots equal the MLX FP32 product bit for bit at small and large widths, one and
// two rows per lane and two banks, on random BF16 queries and keys.
inline bool qualified() {
    static DeviceVerdicts<std::tuple<mx::Device, Variant>, bool> result;
    const auto device = mx::default_device();
    return result.get({device, current_variant()}, [&]() -> bool {
        bool verdict = false;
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
                // Two lanes of two rows each. The first row of each lane sees one block less.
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
            verdict = same;
        } catch (const std::exception&) {
            verdict = false;
        }
        return verdict;
    });
}

inline bool usable(const Array& queries, const Array& bank) {
    return enabled() && bank.ndim() == 2 && bank.shape(1) == index_dim && bank.dtype() == mx::bfloat16 &&
           queries.ndim() == 3 && queries.shape(1) == index_heads && queries.shape(2) == index_dim &&
           (queries.dtype() == mx::bfloat16 || queries.dtype() == mx::float32) && qualified();
}

// The SIMD scorer fits eight head rows. Only the sixteen-row NAX tile fits four queries.
inline bool wide_scores_available(const Array& bank) {
    return bank.dtype() == mx::bfloat16 && current_variant() == Variant::nax;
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
    const int max_rpl = lanes == 1 ? 16 : 8;
    const bool valid_rpl = rpl == 1 || (rpl >= 2 && rpl % 2 == 0 && rpl <= max_rpl && lanes * rpl <= 32);
    if (lanes < 1 || lanes > max_lanes || !valid_rpl ||
        (rpl > 2 && !wide_rows_enabled()) ||
        rows != lanes * rpl || tails.size() != blocks.size() ||
        queries.ndim() != 3 || queries.shape(0) != rows) {
        return std::nullopt;
    }
    for (const auto& bank : banks) {
        if (!usable(queries, bank)) {
            return std::nullopt;
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (blocks[r] <= 512 || blocks[r] > decode_max_blocks || tails[r] < 0 || tails[r] > 3 ||
            banks[r / rpl].shape(0) < blocks[r]) {
            return std::nullopt;
        }
    }
    const int slots = rows == 1 ? 2048 + tails[0] : token_slots;
    const int widest = *std::max_element(blocks.begin(), blocks.end());
    if (!select_qualified(widest)) {
        return std::nullopt;
    }
    const int chunk_cap = (wide_rows_enabled() && wide_scores_available(banks.front())) ? 4 : 2;
    Array keys = [&] {
        if (rpl <= chunk_cap) {
            return launch(queries, banks, blocks, rpl, 0);
        }
        std::vector<Array> key_chunks;
        if (lanes == 1) {
            for (int off = 0; off < rpl; off += chunk_cap) {
                const int c_rpl = std::min(chunk_cap, rpl - off);
                auto q_chunk = mx::slice(queries, {off, 0, 0}, {off + c_rpl, index_heads, index_dim});
                key_chunks.push_back(launch(q_chunk, banks, blocks.subspan(off, c_rpl), c_rpl, 0,
                                            {}, 0, 0, std::nullopt, widest));
            }
            return mx::concatenate(std::move(key_chunks), 0);
        }
        auto q_4d = mx::reshape(queries, {lanes, rpl, index_heads, index_dim});
        std::vector<int> c_blocks;
        for (int off = 0; off < rpl; off += chunk_cap) {
            const int c_rpl = std::min(chunk_cap, rpl - off);
            auto q_chunk = mx::reshape(
                mx::contiguous(mx::slice(q_4d, {0, off, 0, 0}, {lanes, off + c_rpl, index_heads, index_dim})),
                {lanes * c_rpl, index_heads, index_dim});
            c_blocks.resize(static_cast<size_t>(lanes * c_rpl));
            for (int n = 0; n < lanes; ++n) {
                for (int j = 0; j < c_rpl; ++j) {
                    c_blocks[static_cast<size_t>(n * c_rpl + j)] = blocks[static_cast<size_t>(n * rpl + off + j)];
                }
            }
            auto k_chunk = launch(q_chunk, banks, c_blocks, c_rpl, 0, {}, 0, 0, std::nullopt, widest);
            key_chunks.push_back(mx::reshape(k_chunk, {lanes, c_rpl, widest}));
        }
        return mx::reshape(mx::concatenate(std::move(key_chunks), 1), {rows, widest});
    }();
    auto packed_opt = select_tokens(keys, blocks, tails, slots);
    if (!packed_opt) {
        return std::nullopt;
    }
    auto packed = std::move(*packed_opt);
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
    for (const int rpl : {1, 2, 4}) {
        if (rpl == 4 && !(wide_rows_enabled() && wide_scores_available(bank))) {
            continue;
        }
        auto q = mx::zeros({rpl, index_heads, index_dim}, mx::bfloat16, stream);
        const std::array<Array, 1> banks{bank};
        const std::vector<int> counts(rpl, 520);
        mx::eval(launch(q, banks, counts, rpl, 0, stream));
    }
    for (const int per : {1, 2, 4, 8, 16, 32}) {
        (void)qualified_keep(per);
    }
    (void)qualified_tile_select();
    for (const int merge_per : {2, 8, 16, 32, 64}) {
        (void)qualified_merge_keep(merge_per);
    }
    if (decode_select_fast_enabled()) {
        auto k_small = mx::zeros({1, 520}, mx::uint32, stream);
        const std::array<int, 1> b_small{520}, t_small{0};
        mx::eval(select_fast_tg(k_small, b_small, t_small, token_slots, stream));
        mx::eval(select_fast_segmented(k_small, b_small, t_small, token_slots, 8, stream));
        mx::eval(select_fast_segmented(k_small, b_small, t_small, token_slots, 16, stream));
        if (vf::device_gpu_cores() > 32) {
            mx::eval(select_fast_segmented(k_small, b_small, t_small, token_slots, 32, stream));
        }
    }
    if (prefill_fast_select_enabled()) {
        auto scores_small = mx::zeros({1, 1, 520}, mx::float32, stream);
        mx::eval(prefill_select_fast(scores_small, 4 * 520 - 1, stream));
        auto q_pre = mx::zeros({1, index_heads, 2, index_dim}, mx::bfloat16, stream);
        const auto variant = current_variant();
        mx::eval(Array({2, prefill_topk}, mx::int32,
                       std::make_shared<PrefillSelectBanded>(stream, 4 * 520 - 1, 520, 1, variant),
                       {q_pre, bank}));
        mx::eval(Array({2, prefill_topk}, mx::uint64,
                       std::make_shared<PrefillCandidates>(stream, 4 * 520 - 1, 520, 2, variant, 0, true),
                       {q_pre, bank}));
    }
}

} // namespace vf::qsa_block_keys
