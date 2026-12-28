#pragma once

#include "deepseek41_attention.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::dsv41 {

inline constexpr int kIndexerCohortMaxChunkLanes = 32;
inline constexpr int kIndexerCohortMaxSlabs = 16;
inline constexpr int kIndexerCohortMaxSlabGroup = 8;
inline constexpr int kIndexerCohortBudgetElements = 16 * 65536;
inline constexpr int kIndexerTopkMaxChunks = 4;
inline constexpr int kIndexerTopkShortThreshold = 32768;
inline constexpr int kIndexerTopkSegmentedThreshold = 65535;
inline constexpr int kIndexerTopkSegTarget = 6144;
inline constexpr int kIndexerTopkMaxSegs = 32;
inline constexpr int kIndexerCandSegmentedThreshold = 4096;
inline constexpr int kIndexerCandSegTarget = 1536;
inline constexpr int kIndexerTargetTotalTgs = 64;

// VESPERFORGE_DSV41_COHORT_SEG_EXTENDED=0 reverts to the legacy single-TG segment gating.
inline bool indexer_cohort_seg_extended_enabled() {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_SEG_EXTENDED");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// VESPERFORGE_DSV41_COHORT_REFINE_BIN=0 reverts cohort Top-K histograms to legacy 256-bin >>8 bucketing.
inline bool indexer_cohort_refine_bin_enabled() {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_REFINE_BIN");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// VESPERFORGE_DSV41_COHORT_SHORT_WIDE=0 reverts 4097..32768 rows to the 256-thread scalar short kernel.
inline bool indexer_cohort_short_wide_enabled() {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_SHORT_WIDE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// VESPERFORGE_DSV41_COHORT_SEG_MODE controls target threadgroups for segmented cohort Top-K:
// 0 forces 64, 1 forces 128, and unset selects 128 when device_gpu_cores() > 32.
inline bool indexer_cohort_wide_gpu_seg_enabled(int gpu_cores = vf::device_gpu_cores()) {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_SEG_MODE");
    if (v != nullptr) {
        if (std::strcmp(v, "0") == 0) return false;
        if (std::strcmp(v, "1") == 0) return true;
    }
    return gpu_cores > 32;
}

inline constexpr const char* kIndexerRank16BinMetalHeader = R"metal(
constant ushort kRank16HiLut[256] = {
    4096u, 4097u, 4098u, 4099u, 4100u, 4101u, 4102u, 4103u, 4104u, 4105u, 4106u, 4107u, 4108u, 4109u, 4110u, 4111u,
    4112u, 4113u, 4114u, 4115u, 4116u, 4117u, 4118u, 4119u, 4120u, 4121u, 4122u, 4123u, 4124u, 4125u, 4126u, 4127u,
    4128u, 4129u, 4130u, 4131u, 4132u, 4133u, 4134u, 4135u, 4136u, 4137u, 4138u, 4139u, 4140u, 4141u, 4142u, 4143u,
    4144u, 4145u, 4146u, 4147u, 4148u, 4149u, 4150u, 4151u, 4152u, 2105u, 2121u, 1625u, 1657u, 1689u, 1721u, 1753u,
    1785u, 2329u, 2345u, 4409u, 4410u, 4411u, 4412u, 4413u, 4414u, 4415u, 4416u, 4417u, 4418u, 4419u, 4420u, 4421u,
    4422u, 4423u, 4424u, 4425u, 4426u, 4427u, 4428u, 4429u, 4430u, 4431u, 4432u, 4433u, 4434u, 4435u, 4436u, 4437u,
    4438u, 4439u, 4440u, 4441u, 4442u, 4443u, 4444u, 4445u, 4446u, 4447u, 4448u, 4449u, 4450u, 4451u, 4452u, 4453u,
    4454u, 4455u, 4456u, 4457u, 4458u, 4459u, 4460u, 4461u, 4462u, 4463u, 4464u, 4465u, 4466u, 4467u, 4468u, 4469u,
    4470u, 4471u, 4472u, 4473u, 4474u, 4475u, 4476u, 4477u, 4478u, 4479u, 4480u, 4481u, 4482u, 4483u, 4484u, 4485u,
    4486u, 4487u, 4488u, 4489u, 4490u, 4491u, 4492u, 4493u, 4494u, 4495u, 4496u, 4497u, 4498u, 4499u, 4500u, 4501u,
    4502u, 4503u, 4504u, 4505u, 4506u, 4507u, 4508u, 4509u, 4510u, 4511u, 4512u, 4513u, 4514u, 4515u, 4516u, 4517u,
    4518u, 4519u, 4520u, 4521u, 4522u, 4523u, 4524u, 4525u, 4526u, 4527u, 4528u, 4529u, 4530u, 4531u, 4532u, 4533u,
    4534u, 4535u, 4536u, 4537u, 4538u, 4539u, 4540u, 4541u, 4542u, 4543u, 4544u, 4545u, 4546u, 4547u, 4548u, 4549u,
    4550u, 4551u, 4552u, 4553u, 4554u, 4555u, 4556u, 4557u, 4558u, 4559u, 4560u, 4561u, 4562u, 4563u, 4564u, 4565u,
    4566u, 4567u, 4568u, 4569u, 4570u, 4571u, 4572u, 4573u, 4574u, 4575u, 4576u, 4577u, 4578u, 4579u, 4580u, 4581u,
    4582u, 4583u, 4584u, 4585u, 4586u, 4587u, 4588u, 4589u, 4590u, 4591u, 4592u, 4593u, 4594u, 4595u, 4596u, 4597u
};
inline uint dsv41_rank16_hi_bin(uint rk) {
    const uint e = uint(kRank16HiLut[rk >> 8u]);
    return (e & 0x1FFu) + ((rk & 0xFFu) >> (e >> 9u));
}
inline uint4 dsv41_rank16_hi_bin4(uint4 rk) {
    const uint4 h = rk >> 8u;
    const uint4 e = uint4(kRank16HiLut[h.x], kRank16HiLut[h.y], kRank16HiLut[h.z], kRank16HiLut[h.w]);
    return (e & 0x1FFu) + ((rk & 0xFFu) >> (e >> 9u));
}
inline void dsv41_rank16_bin_range(uint bin, thread uint& base, thread uint& rem_mask) {
    if (bin < 57u)       { base = bin << 8u;                           rem_mask = 0xFFu; }
    else if (bin < 89u)  { base = 0x3900u + ((bin - 57u)  << 4u);      rem_mask = 0x0Fu; }
    else if (bin < 281u) { base = 0x3B00u + ((bin - 89u)  << 3u);      rem_mask = 0x07u; }
    else if (bin < 313u) { base = 0x4100u + ((bin - 281u) << 4u);      rem_mask = 0x0Fu; }
    else                 { base = 0x4300u + ((bin - 313u) << 8u);      rem_mask = 0xFFu; }
}
)metal";

struct IndexerCohortChunkItem {
    const void* slab = nullptr;
    int vis_len = 0;
    bool compact = false;
};

// Partition eligible rows into chunks within lane, slab and element budgets while keeping
// contiguous same-slab groups (up to kIndexerCohortMaxSlabGroup rows) from splitting across
// chunk boundaries.
inline size_t indexer_cohort_next_chunk_end(std::span<const IndexerCohortChunkItem> items,
                                            size_t pos,
                                            int compact_slots,
                                            bool single_session = false) {
    if (pos >= items.size()) return pos;
    const bool compact = items[pos].compact;
    // Keep short runs of consecutive verification rows together. Their ranks are
    // already retained across chunks, and padding costs only a few keys per row.
    if (single_session && pos == 0 && !compact &&
        items.size() > 1 && items.size() <= kIndexerCohortMaxSlabGroup) {
        const auto& first = items.front();
        if (std::all_of(items.begin(), items.end(), [&](const auto& row) {
                return !row.compact && row.slab == first.slab &&
                       row.vis_len >= first.vis_len &&
                       row.vis_len - first.vis_len < static_cast<int>(items.size());
            })) {
            return items.size();
        }
    }
    int chunk_max_kn = 0;
    int uniq_slab_count = 0;
    std::array<const void*, kIndexerCohortMaxSlabs> seen_slabs{};
    auto has_slab = [&](const void* s) {
        for (int i = 0; i < uniq_slab_count; ++i) {
            if (seen_slabs[static_cast<size_t>(i)] == s) return true;
        }
        return false;
    };

    size_t end = pos;
    while (end < items.size() &&
           static_cast<int>(end - pos) < kIndexerCohortMaxChunkLanes) {
        const auto& e = items[end];
        if (e.compact != compact) break;
        const bool known_slab = has_slab(e.slab);
        if (!known_slab && uniq_slab_count >= kIndexerCohortMaxSlabs) {
            break;
        }
        if (end > pos && !known_slab) {
            size_t run_end = end + 1;
            int run_max_kn = compact ? compact_slots : std::max(chunk_max_kn, e.vis_len);
            while (run_end < items.size() &&
                   static_cast<int>(run_end - end) < kIndexerCohortMaxSlabGroup &&
                   items[run_end].slab == e.slab &&
                   items[run_end].compact == compact) {
                if (!compact) {
                    run_max_kn = std::max(run_max_kn, items[run_end].vis_len);
                }
                ++run_end;
            }
            const int total_with_run = static_cast<int>(run_end - pos);
            if (total_with_run > kIndexerCohortMaxChunkLanes ||
                static_cast<int64_t>(total_with_run) * static_cast<int64_t>(run_max_kn) >
                    kIndexerCohortBudgetElements) {
                break;
            }
        }
        const int next_max_kn = compact ? compact_slots : std::max(chunk_max_kn, e.vis_len);
        const int next_count = static_cast<int>(end - pos) + 1;
        if (next_count > 1 &&
            static_cast<int64_t>(next_count) * static_cast<int64_t>(next_max_kn) >
                kIndexerCohortBudgetElements) {
            break;
        }
        if (!known_slab) {
            seen_slabs[static_cast<size_t>(uniq_slab_count++)] = e.slab;
        }
        chunk_max_kn = next_max_kn;
        ++end;
    }
    return end;
}

inline int indexer_choose_segments(int max_slots, int g_rows, int gpu_cores = vf::device_gpu_cores()) {
    if (g_rows <= 0) {
        return 1;
    }
    const int threshold =
        indexer_cohort_seg_extended_enabled() ? kIndexerTopkSegmentedThreshold : 65536;
    if (max_slots <= threshold) {
        return 1;
    }
    const int target_tgs = indexer_cohort_wide_gpu_seg_enabled(gpu_cores) ? 128 : kIndexerTargetTotalTgs;
    const int segs_for_gpu = 1 + (target_tgs - 1) / g_rows;
    if (segs_for_gpu <= 2) {
        return 1;
    }
    const int segs_for_len = 1 + (max_slots - 1) / kIndexerTopkSegTarget;
    const int segs = std::min(segs_for_gpu, segs_for_len);
    return segs <= 2 ? 1 : std::min(segs, kIndexerTopkMaxSegs);
}

inline int indexer_choose_cand_segments(int max_blocks, int c_lanes, int gpu_cores = vf::device_gpu_cores()) {
    if (max_blocks <= kIndexerCandSegmentedThreshold || c_lanes <= 0) {
        return 1;
    }
    const int target_tgs = indexer_cohort_wide_gpu_seg_enabled(gpu_cores) ? 128 : kIndexerTargetTotalTgs;
    const int segs_for_gpu = 1 + (target_tgs - 1) / c_lanes;
    if (segs_for_gpu <= 2) {
        return 1;
    }
    const int segs_for_len = 1 + (max_blocks - 1) / kIndexerCandSegTarget;
    const int segs = std::min(segs_for_gpu, segs_for_len);
    return segs <= 2 ? 1 : std::min(segs, kIndexerTopkMaxSegs);
}

inline Array make_host_zero_uint32_1x1() {
    auto buf = mx::allocator::malloc(sizeof(uint32_t));
    std::memset(buf.buffer().raw_ptr(), 0, sizeof(uint32_t));
    return Array(std::move(buf), {1, 1}, mx::uint32);
}

inline Array make_host_zero_int32_1x1() {
    auto buf = mx::allocator::malloc(sizeof(int32_t));
    std::memset(buf.buffer().raw_ptr(), 0, sizeof(int32_t));
    return Array(std::move(buf), {1, 1}, mx::int32);
}

// Single-kernel fused partial traditional RoPE and 8-lane SIMD FP4 UE8M0 quant-dequant for
// indexer queries [N, H, 128] with GS=32. Matches apply_partial_traditional_gpu followed by
// fp4_ue8m0_bf16_gpu bit for bit.
inline Array indexer_query_rope_fp4_gpu(const Array& x,
                                        const Array& inv_freqs,
                                        const Array& positions,
                                        int rope_dim,
                                        int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    if (cont.ndim() != 3) {
        return quant::fp4_ue8m0_bf16_gpu(
            rope::apply_partial_traditional_gpu(cont, inv_freqs, positions, rope_dim, false), gs);
    }
    const int n = cont.shape(0);
    const int heads = cont.shape(1);
    const int dim = cont.shape(2);
    const int nope_dim = dim - rope_dim;
    const int total_heads = n * heads;
    if (total_heads == 0) {
        return cont;
    }
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available() ||
        dim != 128 || gs != 32 || nope_dim < 0 || rope_dim <= 0 ||
        (nope_dim % 4) != 0 || (rope_dim % 4) != 0) {
        return quant::fp4_ue8m0_bf16_gpu(
            rope::apply_partial_traditional_gpu(cont, inv_freqs, positions, rope_dim, false), gs);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_q_rope_fp4",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head_idx = threadgroup_position_in_grid.x * 4u + sg;
        const uint total_heads = uint(params[0]);
        if (head_idx >= total_heads) return;
        const uint t = head_idx / uint(HEADS);
        const uint elem = head_idx * 128u + lane * 4u;
        const packed_bfloat4 v = *reinterpret_cast<const device packed_bfloat4*>(x + elem);
        bfloat4 r;
        if (lane < uint(NOPE_QUADS)) {
            r = bfloat4(v.x, v.y, v.z, v.w);
        } else {
            const uint rp0 = (lane - uint(NOPE_QUADS)) * 2u;
            const float pos = float(positions[t]);
            const float a0 = pos * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = sin(a0);
            const float a1 = pos * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = sin(a1);
            const float re0 = float(v.x);
            const float im0 = float(v.y);
            const float re1 = float(v.z);
            const float im1 = float(v.w);
            r = bfloat4(
                bfloat(re0 * c0 - im0 * s0),
                bfloat(re0 * s0 + im0 * c0),
                bfloat(re1 * c1 - im1 * s1),
                bfloat(re1 * s1 + im1 * c1));
        }
        float amax = 6.0f * ldexp(1.0f, -126);
        amax = max(amax, fabs(float(r.x)));
        amax = max(amax, fabs(float(r.y)));
        amax = max(amax, fabs(float(r.z)));
        amax = max(amax, fabs(float(r.w)));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 6.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        const auto qdq = [&](bfloat bv) -> bfloat {
            const uchar q = dsv41_f32_to_e2m1fn(clamp(float(bv) / sc, -6.0f, 6.0f));
            return bfloat(dsv41_e2m1fn_to_f32(q) * sc);
        };
        *reinterpret_cast<device packed_bfloat4*>(out + elem) = packed_bfloat4(
            qdq(r.x), qdq(r.y), qdq(r.z), qdq(r.w));
        )metal",
        quant::kQuantMetalHeader);

    std::array<int32_t, 1> pvals{total_heads};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {1}, mx::int32);

    auto flat = mx::reshape(cont, {n * heads * dim});
    const int tgs = (total_heads + 3) / 4;
    auto out = kernel({flat, mx::contiguous(inv_freqs), mx::contiguous(positions), params},
                      {{n * heads * dim}}, {mx::bfloat16},
                      {tgs * 128, 1, 1}, {128, 1, 1},
                      {{"HEADS", heads}, {"NOPE_QUADS", nope_dim / 4}},
                      std::nullopt, false, {})[0];
    return mx::reshape(std::move(out), cont.shape());
}

// Multi-slab ragged NAX indexer scorer for a chunk of C <= 32 query rows sharing <= 16 slabs.
// Four simdgroups share the unpacked key bank (10.75 KiB threadgroup memory) and keep each row's
// split-K NAX matmul order (matching q_len == 1 indexer_score_nax_gpu bit for bit).
// Emits uint16 rank16 sort keys (2 bytes/element) and, when EmitBlockKeys is true (Layer 20),
// computes uint16 block-max keys inline via SIMD shuffle without writing float32 scores.
template <bool EmitBlockKeys>
inline std::vector<Array> indexer_score_nax_cohort_chunk_gpu(
    const Array& iq,                        // [W, 32, 128] bf16
    const Array& iw,                        // [W, 32] bf16
    const Array& cand_mask,                 // [C, mask_words] uint32 or [1, 1] zero buffer
    std::span<const Array> unique_slabs,    // 1..16 contiguous [cap, idx_stride] uint8 slabs
    std::span<const int32_t> vis_lens,      // [C]
    std::span<const int32_t> slab_ids,      // [C] in [0, unique_slabs.size())
    std::span<const int32_t> src_rows,      // [C] row index into iq / iw
    int max_kn,
    bool uses_cands,
    int block_size,
    int mask_words,
    int idx_stride,
    int gs,
    const Array* compact_blocks = nullptr) {
    const int c_lanes = static_cast<int>(vis_lens.size());
    assert(c_lanes >= 1 && c_lanes <= kIndexerCohortMaxChunkLanes);
    assert(!unique_slabs.empty() && unique_slabs.size() <= kIndexerCohortMaxSlabs);
    if constexpr (EmitBlockKeys) {
        assert(compact_blocks == nullptr && (block_size == 8 || block_size == 4));
    }
    const int max_blocks = (max_kn + block_size - 1) / block_size;

    if (compact_blocks == nullptr && c_lanes > 1) {
        std::array<std::vector<int32_t>, kIndexerCohortMaxSlabs> by_slab;
        std::vector<int32_t> slab_order;
        int max_group_size = 0;
        for (int l = 0; l < c_lanes; ++l) {
            const int32_t sid = slab_ids[static_cast<size_t>(l)];
            auto& bucket = by_slab[static_cast<size_t>(sid)];
            if (bucket.empty()) slab_order.push_back(sid);
            bucket.push_back(l);
            max_group_size = std::max(max_group_size, static_cast<int>(bucket.size()));
        }
        if (max_group_size > 1) {
            static const auto grouped_kernel = [] {
                std::vector<std::string> inputs{"iq", "iw", "cand_mask", "params"};
                for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
                    inputs.push_back("slab" + std::to_string(s));
                }
                std::string body = R"metal(
                constexpr int tile = 32;
                constexpr int dim = 128;
                constexpr int half_dim = 64;
                constexpr int heads = 32;
                constexpr int bank_stride = dim + 8;
                constexpr int dot_stride = tile + 4;
                constexpr int max_rows = 32;
                constexpr int max_group = 8;
                constexpr int tg_threads = 128;
                const int num_groups = params[0];
                const int max_kn = params[1];
                const int masked = params[2];
                const int block_size = params[3];
                const int mask_words = params[4];
                const int g_idx = int(threadgroup_position_in_grid.y);
                if (g_idx >= num_groups) return;

                const int g_off = params[6 + 3 * max_rows + g_idx];
                const int g_cnt = params[6 + 4 * max_rows + g_idx];
                const int slab_id = params[6 + 5 * max_rows + g_idx];
                const int group_max_vis = params[6 + 6 * max_rows + g_idx];
                const int group_min_vis = params[6 + 7 * max_rows + g_idx];

                const int sg = int(simdgroup_index_in_threadgroup);
                const int lane = int(thread_index_in_simdgroup);
                const int tid = int(thread_index_in_threadgroup);
                const int span_first = int(threadgroup_position_in_grid.x) * TILES * tile;
#if DSV41_EMIT_BLOCK_KEYS
                const int max_blocks = (max_kn + BLOCK_SIZE - 1) / BLOCK_SIZE;
                constexpr int blocks_per_tile = tile / BLOCK_SIZE;
#endif

                const device uchar* index_k = slab0;
                switch (slab_id) {
                )metal";
                for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
                    const auto id = std::to_string(s);
                    body += "case " + id + ": index_k = slab" + id + "; break;\n";
                }
                body += R"metal(
                }

                const auto e2m1 = [](uint n) {
                    const uint m = n & 7u;
                    const uint mag = m < 2u ? m * 0x3F000000u : ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
                    return as_type<float>(((n & 8u) << 28) | mag);
                };
                alignas(16) threadgroup bfloat bank[tile * bank_stride];
                alignas(16) threadgroup bfloat reduced[heads][dot_stride];
                threadgroup uint tg_keep_masks[max_group];
                threadgroup uint tg_any_keep;
                threadgroup float tg_iw[max_group][heads];

                for (int i = tid; i < g_cnt * heads; i += tg_threads) {
                    const int r = i / heads;
                    const int h = i % heads;
                    const int l = params[6 + 2 * max_rows + g_off + r];
                    const int qr = params[6 + max_rows + l];
                    tg_iw[r][h] = float(iw[qr * heads + h]);
                }

                const int red_c = sg * 8 + (lane >> 2);
                const int red_sub = lane & 3;

                using Extents = metal::dextents<int32_t, 2>;
                using Strides = metal::array<int32_t, 2>;
                using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
                using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

                SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
                constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                    heads, tile, half_dim, false, true, true,
                    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                using Left = decltype(DeviceTile((device bfloat*)iq, Extents(dim, heads), Strides{1, dim})
                                          .template slice<half_dim, heads>(0, 0));
                using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
                mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
                auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
                auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
                SharedTile target(&reduced[0][0], Extents(tile, heads), Strides{1, dot_stride});

                for (int t = 0; t < TILES; ++t) {
                    const int first = span_first + t * tile;
                    if (first >= max_kn) break;
                    if (first >= group_max_vis) {
                        if (sg == 0) {
                            const int col = first + lane;
                            if (col < max_kn) {
                                for (int r = 0; r < g_cnt; ++r) {
                                    const int l = params[6 + 2 * max_rows + g_off + r];
                                    keys[size_t(l) * max_kn + col] = ushort(0xFFFFu);
                                }
                            }
#if DSV41_EMIT_BLOCK_KEYS
                            if (lane < blocks_per_tile) {
                                const int b = first / BLOCK_SIZE + lane;
                                if (b < max_blocks) {
                                    for (int r = 0; r < g_cnt; ++r) {
                                        const int l = params[6 + 2 * max_rows + g_off + r];
                                        block_keys[size_t(l) * max_blocks + b] = ushort(0xFFFFu);
                                    }
                                }
                            }
#endif
                        }
                        continue;
                    }

                    const bool fast_full = (masked == 0 && first + tile <= group_min_vis);
                    if (!fast_full) {
                        if (sg == 0) {
                            const int col = first + lane;
                            uint any_group = 0u;
                            for (int r = 0; r < g_cnt; ++r) {
                                const int l = params[6 + 2 * max_rows + g_off + r];
                                const int vis_len = params[6 + l];
                                bool keep = col < vis_len;
                                if (keep && masked != 0) {
                                    const int b = col / block_size;
                                    keep = ((cand_mask[size_t(l) * mask_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
                                }
                                const uint km = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
                                if (lane == 0) tg_keep_masks[r] = km;
                                any_group |= km;
                            }
                            if (lane == 0) tg_any_keep = any_group != 0u ? 1u : 0u;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tg_any_keep == 0u) {
                            if (sg == 0) {
                                const int col = first + lane;
                                if (col < max_kn) {
                                    for (int r = 0; r < g_cnt; ++r) {
                                        const int l = params[6 + 2 * max_rows + g_off + r];
                                        const int vis_len = params[6 + l];
                                        keys[size_t(l) * max_kn + col] = (col < vis_len) ? ushort(0xFF80u) : ushort(0xFFFFu);
                                    }
                                }
#if DSV41_EMIT_BLOCK_KEYS
                                if (lane < blocks_per_tile) {
                                    const int b = first / BLOCK_SIZE + lane;
                                    if (b < max_blocks) {
                                        for (int r = 0; r < g_cnt; ++r) {
                                            const int l = params[6 + 2 * max_rows + g_off + r];
                                            const int vis_len = params[6 + l];
                                            const int num_blocks = (vis_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
                                            const ushort bk = (vis_len == 0 || b >= num_blocks)
                                                                  ? ushort(0xFFFFu)
                                                                  : ((b == num_blocks - 1) ? ushort(0x007Fu) : ushort(0xFF80u));
                                            block_keys[size_t(l) * max_blocks + b] = bk;
                                        }
                                    }
                                }
#endif
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            continue;
                        }
                    }

                    for (int i = tid; i < tile * (dim / 8); i += tg_threads) {
                        const int c = i / (dim / 8);
                        const int word = i % (dim / 8);
                        bfloat4 lo = bfloat4(0);
                        bfloat4 hi = bfloat4(0);
                        const int src = first + c;
                        if (src < group_max_vis) {
                            const device uchar* k_row = index_k + size_t(src) * IDX_STRIDE;
                            const uint packed = *reinterpret_cast<const device uint*>(k_row + word * 4);
                            const float sc = dsv41_ue8m0_to_f32(k_row[dim / 2 + (word * 8) / GS]);
                            for (int j = 0; j < 4; ++j) {
                                const uint pk = (packed >> (8 * j)) & 0xFFu;
                                const bfloat even = bfloat(e2m1(pk & 0xFu) * sc);
                                const bfloat odd = bfloat(e2m1(pk >> 4) * sc);
                                if (j < 2) {
                                    lo[2 * j] = even;
                                    lo[2 * j + 1] = odd;
                                } else {
                                    hi[2 * j - 4] = even;
                                    hi[2 * j - 3] = odd;
                                }
                            }
                        }
                        auto* dst = reinterpret_cast<threadgroup bfloat4*>(bank + c * bank_stride + word * 8);
                        dst[0] = lo;
                        dst[1] = hi;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < g_cnt; ++r) {
                        const int l = params[6 + 2 * max_rows + g_off + r];
                        const int vis_len = params[6 + l];
                        const uint km = fast_full ? 0xFFFFFFFFu : tg_keep_masks[r];
                        if (!fast_full && km == 0u) {
                            if (sg == 0) {
                                const int col = first + lane;
                                if (col < max_kn) {
                                    keys[size_t(l) * max_kn + col] = (col < vis_len) ? ushort(0xFF80u) : ushort(0xFFFFu);
                                }
#if DSV41_EMIT_BLOCK_KEYS
                                if (lane < blocks_per_tile) {
                                    const int b = first / BLOCK_SIZE + lane;
                                    if (b < max_blocks) {
                                        const int num_blocks = (vis_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
                                        const ushort bk = (vis_len == 0 || b >= num_blocks)
                                                              ? ushort(0xFFFFu)
                                                              : ((b == num_blocks - 1) ? ushort(0x007Fu) : ushort(0xFF80u));
                                        block_keys[size_t(l) * max_blocks + b] = bk;
                                    }
                                }
#endif
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            continue;
                        }

                        const int q_row = params[6 + max_rows + l];
                        DeviceTile query((device bfloat*)iq + size_t(q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
                        auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
                        auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
                        for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                            lo[i] = 0.0f;
                            hi[i] = 0.0f;
                        }
                        auto q_lo = query.template slice<half_dim, heads>(0, 0);
                        op.run(q_lo, key_lo, lo);
                        auto q_hi = query.template slice<half_dim, heads>(half_dim, 0);
                        op.run(q_hi, key_hi, hi);
                        auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
                        for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
                        dots.store(target);
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const bool keep = fast_full || (((km >> red_c) & 1u) != 0u);
                        float sum = 0.0f;
                        if (keep) {
                            for (int j = 0; j < 8; ++j) {
                                const int h = j * 4 + red_sub;
                                const float dot = float(reduced[h][red_c]);
                                const float relu = dot > 0.0f ? dot : 0.0f;
                                const float term = float(bfloat(relu * tg_iw[r][h]));
                                const float t1 = simd_shuffle_xor(term, 1);
                                const float t2 = simd_shuffle_xor(term, 2);
                                const float t3 = simd_shuffle_xor(term, 3);
                                if (red_sub == 0) {
                                    sum += term;
                                    sum += t1;
                                    sum += t2;
                                    sum += t3;
                                }
                            }
                        }
#if DSV41_EMIT_BLOCK_KEYS
                        float b_score = -INFINITY;
#endif
                        if (red_sub == 0) {
                            const int col = first + red_c;
                            if (col < max_kn) {
                                const bool in_vis = fast_full || (col < vis_len);
                                const size_t out_idx = size_t(l) * max_kn + col;
                                if (in_vis) {
                                    const float score = keep ? float(bfloat(sum)) : -INFINITY;
#if DSV41_EMIT_BLOCK_KEYS
                                    b_score = isnan(score) ? -INFINITY : score;
#endif
                                    keys[out_idx] = ushort(dsv41_score_rank16(score));
                                } else {
                                    keys[out_idx] = ushort(0xFFFFu);
                                }
                            }
                        }
#if DSV41_EMIT_BLOCK_KEYS
                        b_score = max(b_score, simd_shuffle_xor(b_score, 4));
                        b_score = max(b_score, simd_shuffle_xor(b_score, 8));
                        if (BLOCK_SIZE == 8) {
                            b_score = max(b_score, simd_shuffle_xor(b_score, 16));
                            if (lane == 0) {
                                const int b = (first >> 3) + sg;
                                if (b < max_blocks) {
                                    const int num_blocks = (vis_len + 7) >> 3;
                                    ushort bk;
                                    if (vis_len == 0 || b >= num_blocks) {
                                        bk = ushort(0xFFFFu);
                                    } else if (b == num_blocks - 1) {
                                        bk = ushort(0x007Fu);
                                    } else {
                                        bk = ushort(dsv41_score_rank16(b_score));
                                    }
                                    block_keys[size_t(l) * max_blocks + b] = bk;
                                }
                            }
                        } else if (BLOCK_SIZE == 4) {
                            if (lane == 0 || lane == 16) {
                                const int b = (first >> 2) + sg * 2 + (lane >> 4);
                                if (b < max_blocks) {
                                    const int num_blocks = (vis_len + 3) >> 2;
                                    ushort bk;
                                    if (vis_len == 0 || b >= num_blocks) {
                                        bk = ushort(0xFFFFu);
                                    } else if (b == num_blocks - 1) {
                                        bk = ushort(0x007Fu);
                                    } else {
                                        bk = ushort(dsv41_score_rank16(b_score));
                                    }
                                    block_keys[size_t(l) * max_blocks + b] = bk;
                                }
                            }
                        }
#endif
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                )metal";
                return vf::metal_kernel(
                    EmitBlockKeys ? "vf_dsv41_indexer_nax_cohort_grouped_block_keys"
                                  : "vf_dsv41_indexer_nax_cohort_grouped_keys",
                    inputs,
                    EmitBlockKeys ? std::vector<std::string>{"keys", "block_keys"} : std::vector<std::string>{"keys"},
                    body,
                    std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
                        quant::kQuantMetalHeader +
                        (EmitBlockKeys ? "\n#define DSV41_EMIT_BLOCK_KEYS 1\n"
                                       : "\n#define DSV41_EMIT_BLOCK_KEYS 0\n"));
            }();

            std::array<int32_t, 6 + 8 * kIndexerCohortMaxChunkLanes> pvals{};
            int num_groups = 0;
            int flat_pos = 0;
            for (int32_t sid : slab_order) {
                const auto& rows = by_slab[static_cast<size_t>(sid)];
                for (size_t off = 0; off < rows.size(); off += kIndexerCohortMaxSlabGroup) {
                    const int cnt = static_cast<int>(std::min<size_t>(kIndexerCohortMaxSlabGroup, rows.size() - off));
                    int max_v = 0;
                    int min_v = std::numeric_limits<int>::max();
                    pvals[6 + 3 * kIndexerCohortMaxChunkLanes + num_groups] = flat_pos;
                    pvals[6 + 4 * kIndexerCohortMaxChunkLanes + num_groups] = cnt;
                    pvals[6 + 5 * kIndexerCohortMaxChunkLanes + num_groups] = sid;
                    for (int r = 0; r < cnt; ++r) {
                        const int32_t l = rows[off + static_cast<size_t>(r)];
                        pvals[6 + 2 * kIndexerCohortMaxChunkLanes + flat_pos++] = l;
                        max_v = std::max(max_v, vis_lens[static_cast<size_t>(l)]);
                        min_v = std::min(min_v, vis_lens[static_cast<size_t>(l)]);
                    }
                    pvals[6 + 6 * kIndexerCohortMaxChunkLanes + num_groups] = max_v;
                    pvals[6 + 7 * kIndexerCohortMaxChunkLanes + num_groups] = min_v;
                    ++num_groups;
                }
            }
            pvals[0] = num_groups;
            pvals[1] = max_kn;
            pvals[2] = uses_cands ? 1 : 0;
            pvals[3] = block_size;
            pvals[4] = mask_words;
            pvals[5] = idx_stride;
            for (int l = 0; l < c_lanes; ++l) {
                pvals[6 + l] = vis_lens[static_cast<size_t>(l)];
                pvals[6 + kIndexerCohortMaxChunkLanes + l] = src_rows[static_cast<size_t>(l)];
            }
            auto pbuf = mx::allocator::malloc(sizeof(pvals));
            std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
            Array params(std::move(pbuf), {static_cast<int>(pvals.size())}, mx::int32);

            std::vector<Array> inputs;
            inputs.reserve(4 + kIndexerCohortMaxSlabs);
            inputs.push_back(mx::contiguous(iq));
            inputs.push_back(mx::contiguous(iw));
            inputs.push_back(mx::contiguous(cand_mask));
            inputs.push_back(std::move(params));
            for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
                const size_t idx = static_cast<size_t>(s) < unique_slabs.size() ? static_cast<size_t>(s) : 0u;
                inputs.push_back(unique_slabs[idx]);
            }

            const int spans = (max_kn + indexer_nax_tiles * 32 - 1) / (indexer_nax_tiles * 32);
            const mx::Shape keys_shape{c_lanes, max_kn};
            const mx::Shape blk_shape{c_lanes, max_blocks};
            auto shapes = EmitBlockKeys ? std::vector<mx::Shape>{keys_shape, blk_shape}
                                        : std::vector<mx::Shape>{keys_shape};
            auto dtypes = EmitBlockKeys ? std::vector<mx::Dtype>{mx::uint16, mx::uint16}
                                        : std::vector<mx::Dtype>{mx::uint16};
            if constexpr (EmitBlockKeys) {
                return grouped_kernel(
                    inputs, shapes, dtypes,
                    {spans * 128, num_groups, 1}, {128, 1, 1},
                    {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride}, {"BLOCK_SIZE", block_size}},
                    std::nullopt, false, {});
            } else {
                return grouped_kernel(
                    inputs, shapes, dtypes,
                    {spans * 128, num_groups, 1}, {128, 1, 1},
                    {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride}},
                    std::nullopt, false, {});
            }
        }
    }

    static const auto kernel = [] {
        std::vector<std::string> inputs{"iq", "iw", "cand_mask", "params", "compact_blocks"};
        for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
            inputs.push_back("slab" + std::to_string(s));
        }
        std::string body = R"metal(
        constexpr int tile = 32;
        constexpr int dim = 128;
        constexpr int half_dim = 64;
        constexpr int heads = 32;
        constexpr int bank_stride = dim + 8;
        constexpr int dot_stride = tile + 4;
        constexpr int max_rows = 32;
        constexpr int tg_threads = 128;
        const int c_lanes = params[0];
        const int max_kn = params[1];
        const int masked = params[2];
        const int block_size = params[3];
        const int mask_words = params[4];
        const int l = int(threadgroup_position_in_grid.y);
        if (l >= c_lanes) return;
        const int vis_len = params[6 + l];
        const int slab_id = params[6 + max_rows + l];
        const int q_row = params[6 + 2 * max_rows + l];
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int tid = int(thread_index_in_threadgroup);
        const int span_first = int(threadgroup_position_in_grid.x) * TILES * tile;
#if DSV41_EMIT_BLOCK_KEYS
        const int max_blocks = (max_kn + BLOCK_SIZE - 1) / BLOCK_SIZE;
        constexpr int blocks_per_tile = tile / BLOCK_SIZE;
#endif

        const device uchar* index_k = slab0;
        switch (slab_id) {
        )metal";
        for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
            const auto id = std::to_string(s);
            body += "case " + id + ": index_k = slab" + id + "; break;\n";
        }
        body += R"metal(
        }

        const auto e2m1 = [](uint n) {
            const uint m = n & 7u;
            const uint mag = m < 2u ? m * 0x3F000000u : ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
            return as_type<float>(((n & 8u) << 28) | mag);
        };
        alignas(16) threadgroup bfloat bank[tile * bank_stride];
        alignas(16) threadgroup bfloat reduced[heads][dot_stride];
        threadgroup float tg_iw[heads];
        threadgroup int tg_g[tile];
        threadgroup uint tg_keep_mask;

        if (tid < heads) {
            tg_iw[tid] = float(iw[q_row * heads + tid]);
        }
        const int red_c = sg * 8 + (lane >> 2);
        const int red_sub = lane & 3;

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

        // Layer 20 supplies strictly increasing, unique block IDs in [0, num_blocks).
        const auto global_row = [&](int col) {
            if (!COMPACT) return col;
            const int block = compact_blocks[size_t(l) * (max_kn / block_size) + col / block_size];
            if (block < 0) return vis_len;
            const long row = long(block) * long(block_size) + long(col % block_size);
            return row < long(vis_len) ? int(row) : vis_len;
        };
        for (int t = 0; t < TILES; ++t) {
            const int first = span_first + t * tile;
            if (first >= max_kn) break;
            const int col = first + lane;
            const bool in_out = col < max_kn;
            if (!COMPACT && first >= vis_len) {
                if (sg == 0) {
                    if (in_out) {
                        keys[size_t(l) * max_kn + col] = ushort(0xFFFFu);
                    }
#if DSV41_EMIT_BLOCK_KEYS
                    if (lane < blocks_per_tile) {
                        const int b = first / BLOCK_SIZE + lane;
                        if (b < max_blocks) {
                            block_keys[size_t(l) * max_blocks + b] = ushort(0xFFFFu);
                        }
                    }
#endif
                }
                continue;
            }

            if (sg == 0) {
                const int g = in_out ? global_row(col) : vis_len;
                tg_g[lane] = g;
                bool keep = g >= 0 && g < vis_len;
                if (keep && masked != 0) {
                    const int b = g / block_size;
                    keep = ((cand_mask[size_t(l) * mask_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
                }
                const uint km = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
                if (lane == 0) tg_keep_mask = km;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint km = tg_keep_mask;
            if (km == 0u) {
                if (sg == 0) {
                    if (in_out) {
                        const int g = tg_g[lane];
                        const bool in_vis = g >= 0 && g < vis_len;
                        keys[size_t(l) * max_kn + col] = (COMPACT || in_vis) ? ushort(0xFF80u) : ushort(0xFFFFu);
                    }
#if DSV41_EMIT_BLOCK_KEYS
                    if (lane < blocks_per_tile) {
                        const int b = first / BLOCK_SIZE + lane;
                        if (b < max_blocks) {
                            const int num_blocks = (vis_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
                            const ushort bk = (vis_len == 0 || b >= num_blocks)
                                                  ? ushort(0xFFFFu)
                                                  : ((b == num_blocks - 1) ? ushort(0x007Fu) : ushort(0xFF80u));
                            block_keys[size_t(l) * max_blocks + b] = bk;
                        }
                    }
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            for (int i = tid; i < tile * (dim / 8); i += tg_threads) {
                const int c = i / (dim / 8);
                const int word = i % (dim / 8);
                bfloat4 lo = bfloat4(0);
                bfloat4 hi = bfloat4(0);
                if (((km >> c) & 1u) != 0u) {
                    const int src = tg_g[c];
                    const device uchar* k_row = index_k + size_t(src) * IDX_STRIDE;
                    const uint packed = *reinterpret_cast<const device uint*>(k_row + word * 4);
                    const float sc = dsv41_ue8m0_to_f32(k_row[dim / 2 + (word * 8) / GS]);
                    for (int j = 0; j < 4; ++j) {
                        const uint pk = (packed >> (8 * j)) & 0xFFu;
                        const bfloat even = bfloat(e2m1(pk & 0xFu) * sc);
                        const bfloat odd = bfloat(e2m1(pk >> 4) * sc);
                        if (j < 2) {
                            lo[2 * j] = even;
                            lo[2 * j + 1] = odd;
                        } else {
                            hi[2 * j - 4] = even;
                            hi[2 * j - 3] = odd;
                        }
                    }
                }
                auto* dst = reinterpret_cast<threadgroup bfloat4*>(bank + c * bank_stride + word * 8);
                dst[0] = lo;
                dst[1] = hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            DeviceTile query((device bfloat*)iq + size_t(q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
            SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
            constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                heads, tile, half_dim, false, true, true,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            using Left = decltype(query.template slice<half_dim, heads>(0, 0));
            using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
            mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
            auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
            auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                lo[i] = 0.0f;
                hi[i] = 0.0f;
            }
            auto q_lo = query.template slice<half_dim, heads>(0, 0);
            auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
            op.run(q_lo, key_lo, lo);
            auto q_hi = query.template slice<half_dim, heads>(half_dim, 0);
            auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
            op.run(q_hi, key_hi, hi);
            auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
            for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
            SharedTile target(&reduced[0][0], Extents(tile, heads), Strides{1, dot_stride});
            dots.store(target);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool red_keep = ((km >> red_c) & 1u) != 0u;
            float sum = 0.0f;
            if (red_keep) {
                for (int j = 0; j < 8; ++j) {
                    const int h = j * 4 + red_sub;
                    const float dot = float(reduced[h][red_c]);
                    const float relu = dot > 0.0f ? dot : 0.0f;
                    const float term = float(bfloat(relu * tg_iw[h]));
                    const float t1 = simd_shuffle_xor(term, 1);
                    const float t2 = simd_shuffle_xor(term, 2);
                    const float t3 = simd_shuffle_xor(term, 3);
                    if (red_sub == 0) {
                        sum += term;
                        sum += t1;
                        sum += t2;
                        sum += t3;
                    }
                }
            }
#if DSV41_EMIT_BLOCK_KEYS
            float b_score = -INFINITY;
#endif
            if (red_sub == 0) {
                const int out_col = first + red_c;
                if (out_col < max_kn) {
                    const int out_g = tg_g[red_c];
                    const bool out_in_vis = out_g >= 0 && out_g < vis_len;
                    const size_t out_idx = size_t(l) * max_kn + out_col;
                    if (COMPACT || out_in_vis) {
                        const float score = red_keep ? float(bfloat(sum)) : -INFINITY;
#if DSV41_EMIT_BLOCK_KEYS
                        b_score = isnan(score) ? -INFINITY : score;
#endif
                        keys[out_idx] = ushort(dsv41_score_rank16(score));
                    } else {
                        keys[out_idx] = ushort(0xFFFFu);
                    }
                }
            }
#if DSV41_EMIT_BLOCK_KEYS
            b_score = max(b_score, simd_shuffle_xor(b_score, 4));
            b_score = max(b_score, simd_shuffle_xor(b_score, 8));
            if (BLOCK_SIZE == 8) {
                b_score = max(b_score, simd_shuffle_xor(b_score, 16));
                if (lane == 0) {
                    const int b = (first >> 3) + sg;
                    if (b < max_blocks) {
                        const int num_blocks = (vis_len + 7) >> 3;
                        ushort bk;
                        if (vis_len == 0 || b >= num_blocks) {
                            bk = ushort(0xFFFFu);
                        } else if (b == num_blocks - 1) {
                            bk = ushort(0x007Fu);
                        } else {
                            bk = ushort(dsv41_score_rank16(b_score));
                        }
                        block_keys[size_t(l) * max_blocks + b] = bk;
                    }
                }
            } else if (BLOCK_SIZE == 4) {
                if (lane == 0 || lane == 16) {
                    const int b = (first >> 2) + sg * 2 + (lane >> 4);
                    if (b < max_blocks) {
                        const int num_blocks = (vis_len + 3) >> 2;
                        ushort bk;
                        if (vis_len == 0 || b >= num_blocks) {
                            bk = ushort(0xFFFFu);
                        } else if (b == num_blocks - 1) {
                            bk = ushort(0x007Fu);
                        } else {
                            bk = ushort(dsv41_score_rank16(b_score));
                        }
                        block_keys[size_t(l) * max_blocks + b] = bk;
                    }
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal";
        return vf::metal_kernel(
            EmitBlockKeys ? "vf_dsv41_indexer_nax_cohort_block_keys" : "vf_dsv41_indexer_nax_cohort_keys",
            inputs,
            EmitBlockKeys ? std::vector<std::string>{"keys", "block_keys"} : std::vector<std::string>{"keys"},
            body,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
                quant::kQuantMetalHeader +
                (EmitBlockKeys ? "\n#define DSV41_EMIT_BLOCK_KEYS 1\n"
                               : "\n#define DSV41_EMIT_BLOCK_KEYS 0\n"));
    }();

    std::array<int32_t, 6 + 3 * kIndexerCohortMaxChunkLanes> pvals{};
    pvals[0] = c_lanes;
    pvals[1] = max_kn;
    pvals[2] = uses_cands ? 1 : 0;
    pvals[3] = block_size;
    pvals[4] = mask_words;
    pvals[5] = idx_stride;
    for (int l = 0; l < c_lanes; ++l) {
        pvals[6 + l] = vis_lens[static_cast<size_t>(l)];
        pvals[6 + kIndexerCohortMaxChunkLanes + l] = slab_ids[static_cast<size_t>(l)];
        pvals[6 + 2 * kIndexerCohortMaxChunkLanes + l] = src_rows[static_cast<size_t>(l)];
    }
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {static_cast<int>(pvals.size())}, mx::int32);

    std::vector<Array> inputs;
    inputs.reserve(5 + kIndexerCohortMaxSlabs);
    inputs.push_back(mx::contiguous(iq));
    inputs.push_back(mx::contiguous(iw));
    inputs.push_back(mx::contiguous(cand_mask));
    inputs.push_back(params);
    inputs.push_back(compact_blocks ? mx::contiguous(*compact_blocks) : std::move(params));
    for (int s = 0; s < kIndexerCohortMaxSlabs; ++s) {
        const size_t idx = static_cast<size_t>(s) < unique_slabs.size() ? static_cast<size_t>(s) : 0u;
        inputs.push_back(unique_slabs[idx]);
    }

    const int spans = (max_kn + indexer_nax_tiles * 32 - 1) / (indexer_nax_tiles * 32);
    const mx::Shape keys_shape{c_lanes, max_kn};
    const mx::Shape blk_shape{c_lanes, max_blocks};
    auto shapes = EmitBlockKeys ? std::vector<mx::Shape>{keys_shape, blk_shape}
                                : std::vector<mx::Shape>{keys_shape};
    auto dtypes = EmitBlockKeys ? std::vector<mx::Dtype>{mx::uint16, mx::uint16}
                                : std::vector<mx::Dtype>{mx::uint16};
    if constexpr (EmitBlockKeys) {
        return kernel(
            inputs, shapes, dtypes,
            {spans * 128, c_lanes, 1}, {128, 1, 1},
            {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride},
             {"COMPACT", compact_blocks != nullptr}, {"BLOCK_SIZE", block_size}},
            std::nullopt, false, {});
    } else {
        return kernel(
            inputs, shapes, dtypes,
            {spans * 128, c_lanes, 1}, {128, 1, 1},
            {{"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride},
             {"COMPACT", compact_blocks != nullptr}},
            std::nullopt, false, {});
    }
}

// VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE=0 selects the baseline scalar three-pass cohort Top-K kernels.
inline bool indexer_cohort_topk_capture_enabled() {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_TOPK_CAPTURE");
    return !(v && std::string_view(v) == "0");
}

// Multi-chunk ragged two-pass 256-bin histogram Top-K with native ascending index output.
// Consumes uint16 rank16 sort keys (2 bytes/element). For compact-cone chunks, resolves
// global token IDs from compact_blocks only for the emitted top-k slots.
// Dispatches a 256-thread single-group kernel for short contexts (<= 32K), a wide
// single-group kernel with Pass-2 TG SRAM candidate capture for medium contexts or wide
// batches, and a segmented multi-group kernel that captures <= cap_slots candidates into
// part_hist2 in ascending pos order so Pass-3 avoids re-reading row_keys, matching
// select_topk_gpu bit for bit for every row.
inline Array indexer_topk_ragged_hist_chunks_gpu(std::span<const Array> keys_chunks,
                                                 std::span<const int32_t> chunk_ids,
                                                 std::span<const int32_t> local_rows,
                                                 std::span<const int32_t> vis_lens,
                                                 std::span<const int32_t> chunk_max_kns,
                                                 int topk_k,
                                                 std::span<const Array> compact_blocks_chunks = {},
                                                 int block_size = 0) {
    const int total_rows = static_cast<int>(vis_lens.size());
    const bool has_compact = !compact_blocks_chunks.empty();
    if (keys_chunks.empty() || total_rows <= 0 || topk_k <= 0 ||
        static_cast<int>(chunk_ids.size()) != total_rows ||
        static_cast<int>(local_rows.size()) != total_rows ||
        static_cast<int>(chunk_max_kns.size()) != total_rows ||
        (has_compact && (compact_blocks_chunks.size() != keys_chunks.size() || block_size <= 0))) {
        throw std::invalid_argument("indexer_topk_ragged_hist_chunks_gpu: invalid input dimensions or topk_k");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_ragged_hist_chunks",
        {"keys0", "keys1", "keys2", "keys3", "blocks0", "blocks1", "blocks2", "blocks3", "row_meta", "params"},
        {"out"},
        R"metal(
        constexpr uint bins = 256, simd_width = 32;
        static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 5u + 0u]);
        const uint local_row = uint(row_meta[row * 5u + 1u]);
        const uint size = uint(row_meta[row * 5u + 2u]);
        const uint max_kn = uint(row_meta[row * 5u + 3u]);
        const uint blocks_per_row = uint(row_meta[row * 5u + 4u]);
        const uint topk_k = uint(params[0]);
        const uint block_size = uint(params[1]);
        const device ushort* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ushort* row_keys = base_keys + size_t(local_row) * max_kn;
        device int* dst = out + size_t(row) * topk_k;

        const auto emit_id = [&](uint pos) -> int {
            if (HAS_COMPACT && blocks_per_row != 0u) {
                const size_t bidx = size_t(local_row) * blocks_per_row + pos / block_size;
                int blk;
                if (chunk_id == 0u) blk = blocks0[bidx];
                else if (chunk_id == 1u) blk = blocks1[bidx];
                else if (chunk_id == 2u) blk = blocks2[bidx];
                else blk = blocks3[bidx];
                return blk * int(block_size) + int(pos % block_size);
            }
            return int(pos);
        };

        if (size <= topk_k) {
            for (uint i = tid; i < topk_k; i += TG) {
                if (i < size) {
                    const uint score16 = uint(row_keys[i]);
                    dst[i] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(i) : -1;
                } else {
                    dst[i] = -1;
                }
            }
            return;
        }

        constexpr uint copies = 4;
        threadgroup atomic_uint histogram[copies][bins];
        threadgroup uint cutoff_byte, remaining;
        uint cutoff = 0u, need = topk_k;
        for (int shift = 8; shift >= 0; shift -= 8) {
            for (uint bank = 0; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint mask = shift == 8 ? 0u : (~0u << uint(shift + 8));
            for (uint base = 0; base < size; base += TG) {
                const uint pos = base + tid;
                uint bin = bins;
                if (pos < size) {
                    const uint key16 = uint(row_keys[pos]);
                    if ((key16 & mask) == cutoff) {
                        bin = (key16 >> uint(shift)) & 255u;
                    }
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                uint counts[8];
                uint total = 0u;
                for (uint j = 0; j < 8u; ++j) {
                    uint bin_count = 0u;
                    for (uint bank = 0; bank < copies; ++bank) {
                        bin_count += atomic_load_explicit(&histogram[bank][lane * 8u + j],
                                                          memory_order_relaxed);
                    }
                    counts[j] = bin_count;
                    total += bin_count;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint j = 0; j < 8u; ++j) {
                        if (need <= before + counts[j]) {
                            cutoff_byte = lane * 8u + j;
                            remaining = need - before;
                            break;
                        }
                        before += counts[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cutoff |= cutoff_byte << uint(shift);
            need = remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup uint by_group[TG / simd_width];
        const auto exclusive = [&](uint value) -> uint {
            const uint local = simd_prefix_exclusive_sum(value);
            if (lane == simd_width - 1u) by_group[sg] = local + value;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < TG / simd_width) by_group[lane] = before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint result = by_group[sg] + local;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return result;
        };

        const uint span = (size + TG - 1u) / TG;
        const uint begin = min(tid * span, size);
        const uint end = min(begin + span, size);
        uint first_count = 0u, equal_count = 0u;
        for (uint i = begin; i < end; ++i) {
            const uint key16 = uint(row_keys[i]);
            first_count += uint(key16 < cutoff);
            equal_count += uint(key16 == cutoff);
        }
        const uint equal_before = exclusive(equal_count);
        uint take = equal_before < need ? min(need - equal_before, equal_count) : 0u;
        uint slot = exclusive(first_count + take);
        for (uint i = begin; i < end; ++i) {
            const uint score16 = uint(row_keys[i]);
            if (score16 < cutoff || (score16 == cutoff && take != 0u)) {
                if (score16 == cutoff) --take;
                dst[slot++] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(i) : -1;
            }
        }
        )metal");

    static const auto wide_kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_ragged_hist_wide",
        {"keys0", "keys1", "keys2", "keys3", "blocks0", "blocks1", "blocks2", "blocks3", "row_meta", "params"},
        {"out"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint lo_per_lane = lo_bins / simd_width;
        constexpr uint capture_capacity = CAPTURE ? 4096u : 1u;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 5u + 0u]);
        const uint local_row = uint(row_meta[row * 5u + 1u]);
        const uint size = uint(row_meta[row * 5u + 2u]);
        const uint max_kn = uint(row_meta[row * 5u + 3u]);
        const uint blocks_per_row = uint(row_meta[row * 5u + 4u]);
        const uint topk_k = uint(params[0]);
        const uint block_size = uint(params[1]);
        const device ushort* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ushort* row_keys = base_keys + size_t(local_row) * max_kn;
        device int* dst = out + size_t(row) * topk_k;

        const auto emit_id = [&](uint pos) -> int {
            if (HAS_COMPACT && blocks_per_row != 0u) {
                const size_t bidx = size_t(local_row) * blocks_per_row + pos / block_size;
                int blk;
                if (chunk_id == 0u) blk = blocks0[bidx];
                else if (chunk_id == 1u) blk = blocks1[bidx];
                else if (chunk_id == 2u) blk = blocks2[bidx];
                else blk = blocks3[bidx];
                return blk * int(block_size) + int(pos % block_size);
            }
            return int(pos);
        };

        if (size <= topk_k) {
            for (uint i = tid; i < topk_k; i += TG) {
                if (i < size) {
                    const uint score16 = uint(row_keys[i]);
                    dst[i] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(i) : -1;
                } else {
                    dst[i] = -1;
                }
            }
            return;
        }

        constexpr uint copies = 4u;
        constexpr uint lo_hist_words = copies * lo_bins;
        constexpr uint scratch_words = CAPTURE ? (lo_hist_words + capture_capacity) : (copies * hi_bins);
        threadgroup atomic_uint scratch[scratch_words];
        threadgroup uint by_group[TG / simd_width];
        threadgroup atomic_uint captured_count;
        threadgroup uint cutoff_byte, remaining, high_count, tg_tile_total;
        static_assert(copies * hi_bins <= scratch_words);
        static_assert(!CAPTURE || (copies * lo_bins == lo_hist_words &&
                                   lo_hist_words + capture_capacity <= scratch_words));
        static_assert(sizeof(scratch) + sizeof(by_group) +
                      sizeof(captured_count) + 4u * sizeof(uint) <= 20992u);
        threadgroup uint* const captured = CAPTURE
            ? reinterpret_cast<threadgroup uint*>(&scratch[lo_hist_words])
            : reinterpret_cast<threadgroup uint*>(&scratch[0]);
        const auto hist_at = [&](uint bank, uint bin, uint stride) -> threadgroup atomic_uint* {
            return &scratch[bank * stride + bin];
        };

        const auto hi_bin = [](uint rk) -> uint {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin(rk);
            } else {
                return rk >> 8u;
            }
        };
        const auto hi_bin4 = [](uint4 rk) -> uint4 {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin4(rk);
            } else {
                return rk >> 8u;
            }
        };

        const auto pack_cand = [](uint pos, uint key16, uint chi_base) -> uint {
            const uint code = (key16 < chi_base) ? 0u : ((key16 - chi_base) + 1u);
            const uint valid = uint(key16 >= 0x007Fu && key16 < 0xFF80u);
            return (pos << 10) | (code << 1) | valid;
        };

        uint cutoff_hi = 0u, chi_base = 0u, chi_end = 0xFFFFu;
        uint cutoff_lo = 0u, cutoff = 0u, need = topk_k;
        uint candidates = capture_capacity + 1u;
        const uint vec_count = size >> 2;
        const uint vec_end = vec_count << 2;
        const device packed_ushort4* keys4 = reinterpret_cast<const device packed_ushort4*>(row_keys);

        for (int pass = 0; pass < 2; ++pass) {
            const uint active_bins = (pass == 0) ? hi_bins : lo_bins;
            const uint hist_stride = active_bins;
            for (uint b = tid; b < active_bins; b += TG) {
                for (uint bank = 0u; bank < copies; ++bank) {
                    atomic_store_explicit(hist_at(bank, b, hist_stride), 0u, memory_order_relaxed);
                }
            }
            const bool do_capture = CAPTURE && (pass == 1) &&
                                    (candidates <= capture_capacity) && (size <= max_capture_size) &&
                                    (size > 32768u);
            if constexpr (CAPTURE) {
                if (do_capture && tid == 0u) {
                    atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if constexpr (CAPTURE) {
                if (pass == 0) {
                    for (uint base = 0u; base < vec_count; base += TG) {
                        const uint vidx = base + tid;
                        const bool in_bounds = vidx < vec_count;
                        const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0);
                        const uint4 b4 = in_bounds ? hi_bin4(uint4(v)) : uint4(hi_bins);
                        const uint b0 = b4.x, b1 = b4.y, b2 = b4.z, b3 = b4.w;
                        const bool quad_same = in_bounds && (b0 == b1) && (b0 == b2) && (b0 == b3);
                        const bool sg_same = simd_all(quad_same && (simd_broadcast_first(b0) == b0));
                        if (sg_same) {
                            if (lane == 0u) {
                                atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins),
                                                          simd_width * 4u, memory_order_relaxed);
                            }
                        } else if (quad_same) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins), 4u, memory_order_relaxed);
                        } else if (in_bounds) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b1, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b2, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b3, hi_bins), 1u, memory_order_relaxed);
                        }
                    }
                    if (tid < (size & 3u)) {
                        const uint bin = hi_bin(uint(row_keys[vec_end + tid]));
                        atomic_fetch_add_explicit(hist_at(sg % copies, bin, hi_bins), 1u, memory_order_relaxed);
                    }
                } else {
                    for (uint base = 0u; base < vec_count; base += TG) {
                        const uint vidx = base + tid;
                        const bool in_bounds = vidx < vec_count;
                        const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0xFFFFu);
                        const uint4 k4 = uint4(v);
                        if (do_capture) {
                            const bool4 take = in_bounds ? (k4 <= chi_end) : bool4(false);
                            if (simd_any(any(take))) {
                                const uint cnt = uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w);
                                const uint before = simd_prefix_exclusive_sum(cnt);
                                const uint total = simd_sum(cnt);
                                uint offset = 0u;
                                if (lane == 0u) {
                                    offset = atomic_fetch_add_explicit(&captured_count, total, memory_order_relaxed);
                                }
                                uint slot = simd_broadcast_first(offset) + before;
                                const uint pos0 = vidx << 2;
                                if (take.x) captured[slot++] = pack_cand(pos0, k4.x, chi_base);
                                if (take.y) captured[slot++] = pack_cand(pos0 + 1u, k4.y, chi_base);
                                if (take.z) captured[slot++] = pack_cand(pos0 + 2u, k4.z, chi_base);
                                if (take.w) captured[slot] = pack_cand(pos0 + 3u, k4.w, chi_base);
                            }
                        }
                        const bool4 eq_hi = in_bounds ? ((k4 >= chi_base) && (k4 <= chi_end)) : bool4(false);
                        if (simd_any(any(eq_hi))) {
                            const uint4 lo4 = k4 - chi_base;
                            const uint m = uint(eq_hi.x) + uint(eq_hi.y) + uint(eq_hi.z) + uint(eq_hi.w);
                            const uint my_lo = eq_hi.x ? lo4.x : (eq_hi.y ? lo4.y : (eq_hi.z ? lo4.z : lo4.w));
                            const bool my_same = (m == 0u) ||
                                ((!eq_hi.x || lo4.x == my_lo) && (!eq_hi.y || lo4.y == my_lo) &&
                                 (!eq_hi.z || lo4.z == my_lo) && (!eq_hi.w || lo4.w == my_lo));
                            const uint common_lo = simd_min(m != 0u ? my_lo : lo_bins);
                            if (simd_all(my_same && (m == 0u || my_lo == common_lo))) {
                                const uint sg_tot = simd_sum(m);
                                if (lane == 0u && common_lo < lo_bins) {
                                    atomic_fetch_add_explicit(hist_at(sg % copies, common_lo, lo_bins),
                                                              sg_tot, memory_order_relaxed);
                                }
                            } else {
                                if (eq_hi.x) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.x, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.y) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.y, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.z) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.z, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.w) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.w, lo_bins), 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (tid < (size & 3u)) {
                        const uint pos = vec_end + tid;
                        const uint key16 = uint(row_keys[pos]);
                        if (do_capture && key16 <= chi_end) {
                            const uint slot = atomic_fetch_add_explicit(&captured_count, 1u, memory_order_relaxed);
                            captured[slot] = pack_cand(pos, key16, chi_base);
                        }
                        if (key16 >= chi_base && key16 <= chi_end) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, key16 - chi_base, lo_bins), 1u, memory_order_relaxed);
                        }
                    }
                }
            } else {
                for (uint base = 0; base < size; base += TG) {
                    const uint pos = base + tid;
                    uint bin = active_bins;
                    if (pos < size) {
                        const uint key16 = uint(row_keys[pos]);
                        if (pass == 0) {
                            bin = hi_bin(key16);
                        } else if (key16 >= chi_base && key16 <= chi_end) {
                            bin = key16 - chi_base;
                        }
                    }
                    const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                    if (bin < active_bins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(hist_at(sg % copies, bin, hist_stride),
                                                  uniform ? simd_width : 1u,
                                                  memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                if (pass == 0) {
                    uint counts[hi_per_lane];
                    uint total = 0u;
                    for (uint j = 0u; j < hi_per_lane; ++j) {
                        uint bin_count = 0u;
                        for (uint bank = 0u; bank < copies; ++bank) {
                            bin_count += atomic_load_explicit(hist_at(bank, lane * hi_per_lane + j, hi_bins),
                                                              memory_order_relaxed);
                        }
                        counts[j] = bin_count;
                        total += bin_count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0u; j < hi_per_lane; ++j) {
                            if (need <= before + counts[j]) {
                                cutoff_byte = lane * hi_per_lane + j;
                                remaining = need - before;
                                if constexpr (CAPTURE) {
                                    high_count = before + counts[j];
                                }
                                break;
                            }
                            before += counts[j];
                        }
                    }
                } else {
                    uint counts[lo_per_lane];
                    uint total = 0u;
                    for (uint j = 0u; j < lo_per_lane; ++j) {
                        uint bin_count = 0u;
                        for (uint bank = 0u; bank < copies; ++bank) {
                            bin_count += atomic_load_explicit(hist_at(bank, lane * lo_per_lane + j, lo_bins),
                                                              memory_order_relaxed);
                        }
                        counts[j] = bin_count;
                        total += bin_count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0u; j < lo_per_lane; ++j) {
                            if (need <= before + counts[j]) {
                                cutoff_byte = lane * lo_per_lane + j;
                                remaining = need - before;
                                break;
                            }
                            before += counts[j];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 0) {
                cutoff_hi = cutoff_byte;
                need = remaining;
                if constexpr (CAPTURE) {
                    candidates = high_count;
                }
                if constexpr (REFINE_BIN) {
                    uint rem_mask = 0u;
                    dsv41_rank16_bin_range(cutoff_hi, chi_base, rem_mask);
                    chi_end = chi_base + rem_mask;
                } else {
                    chi_base = cutoff_hi << 8u;
                    chi_end = chi_base + 0xFFu;
                }
            } else {
                cutoff_lo = cutoff_byte;
                cutoff = chi_base + cutoff_lo;
                need = remaining;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (CAPTURE) {
            if (candidates <= capture_capacity && size <= max_capture_size && size > 32768u) {
                const uint padded = candidates <= 1u ? 1u : (1u << (32u - clz(candidates - 1u)));
                for (uint i = tid + candidates; i < padded; i += TG) {
                    captured[i] = ~0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 2u; width <= padded; width <<= 1) {
                    for (uint gap = width >> 1; gap != 0u; gap >>= 1) {
                        for (uint pair = tid; pair < padded / 2u; pair += TG) {
                            const uint left = 2u * pair - (pair & (gap - 1u));
                            const uint right = left + gap;
                            const uint a = captured[left], b = captured[right];
                            if ((a > b) == ((left & width) == 0u)) {
                                captured[left] = b;
                                captured[right] = a;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                const uint span = (candidates + TG - 1u) / TG;
                const uint begin = min(tid * span, candidates);
                const uint end = min(begin + span, candidates);
                uint counts = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint code = (captured[i] >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    counts += uint(is_lt) + (uint(is_eq) << 16);
                }
                const uint local = simd_prefix_exclusive_sum(counts);
                if (lane == simd_width - 1u) by_group[sg] = local + counts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint c = lane < (TG / simd_width) ? by_group[lane] : 0u;
                    const uint b = simd_prefix_exclusive_sum(c);
                    if (lane < (TG / simd_width)) by_group[lane] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = by_group[sg] + local;
                uint eq_rank = prefix >> 16;
                uint slot = (prefix & 0xFFFFu) + min(need, eq_rank);
                for (uint i = begin; i < end; ++i) {
                    const uint entry = captured[i];
                    const uint code = (entry >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    if (is_lt || (is_eq && eq_rank++ < need)) {
                        dst[slot++] = (entry & 1u) ? emit_id(entry >> 10) : -1;
                    }
                }
                return;
            }
        }

        uint out_slot = 0u;
        uint take_rem = need;
        if constexpr (CAPTURE) {
            for (uint base = 0u; base < vec_count && out_slot < topk_k; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0xFFFFu);
                const uint4 s4 = uint4(v);
                const bool4 lt4 = in_bounds ? (s4 < cutoff) : bool4(false);
                const bool4 eq4 = in_bounds ? (s4 == cutoff) : bool4(false);
                const uint lt_cnt = uint(lt4.x) + uint(lt4.y) + uint(lt4.z) + uint(lt4.w);
                const uint eq_cnt = uint(eq4.x) + uint(eq4.y) + uint(eq4.z) + uint(eq4.w);
                const uint packed = (eq_cnt << 16) | lt_cnt;
                const uint local = simd_prefix_exclusive_sum(packed);
                if (lane == simd_width - 1u) by_group[sg] = local + packed;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                    const uint before = simd_prefix_exclusive_sum(count);
                    if (lane < (TG / simd_width)) by_group[lane] = before;
                    if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tile_total = tg_tile_total;
                if (tile_total != 0u) {
                    if (packed != 0u) {
                        const uint packed_before = by_group[sg] + local;
                        uint lt_b = packed_before & 0xFFFFu;
                        uint eq_b = packed_before >> 16;
                        uint slot = out_slot + lt_b + min(eq_b, take_rem);
                        const uint pos0 = vidx << 2;
                        if (lt4.x || (eq4.x && eq_b < take_rem)) {
                            if (eq4.x) ++eq_b;
                            dst[slot++] = (s4.x >= 0x007Fu && s4.x < 0xFF80u) ? emit_id(pos0) : -1;
                        }
                        if (lt4.y || (eq4.y && eq_b < take_rem)) {
                            if (eq4.y) ++eq_b;
                            dst[slot++] = (s4.y >= 0x007Fu && s4.y < 0xFF80u) ? emit_id(pos0 + 1u) : -1;
                        }
                        if (lt4.z || (eq4.z && eq_b < take_rem)) {
                            if (eq4.z) ++eq_b;
                            dst[slot++] = (s4.z >= 0x007Fu && s4.z < 0xFF80u) ? emit_id(pos0 + 2u) : -1;
                        }
                        if (lt4.w || (eq4.w && eq_b < take_rem)) {
                            dst[slot] = (s4.w >= 0x007Fu && s4.w < 0xFF80u) ? emit_id(pos0 + 3u) : -1;
                        }
                    }
                    const uint tile_lt = tile_total & 0xFFFFu;
                    const uint tile_eq = tile_total >> 16;
                    const uint taken_eq = min(tile_eq, take_rem);
                    out_slot += tile_lt + taken_eq;
                    take_rem -= taken_eq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (out_slot < topk_k && tid == 0u) {
                for (uint pos = vec_end; pos < size && out_slot < topk_k; ++pos) {
                    const uint score16 = uint(row_keys[pos]);
                    if (score16 < cutoff || (score16 == cutoff && take_rem != 0u)) {
                        if (score16 == cutoff) --take_rem;
                        dst[out_slot++] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(pos) : -1;
                    }
                }
            }
            return;
        }

        for (uint base = 0u; base < size && out_slot < topk_k; base += TG) {
            const uint pos = base + tid;
            uint score16 = 0xFFFFu;
            bool is_lt = false;
            bool is_eq = false;
            if (pos < size) {
                score16 = uint(row_keys[pos]);
                is_lt = (score16 < cutoff);
                is_eq = (score16 == cutoff);
            }
            const uint packed = (uint(is_eq) << 16) | uint(is_lt);
            const uint local = simd_prefix_exclusive_sum(packed);
            if (lane == simd_width - 1u) by_group[sg] = local + packed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < (TG / simd_width)) by_group[lane] = before;
                if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tile_total = tg_tile_total;
            if (tile_total != 0u) {
                const uint packed_before = by_group[sg] + local;
                const uint lt_before = packed_before & 0xFFFFu;
                const uint eq_before = packed_before >> 16;
                const bool take_eq = is_eq && (eq_before < take_rem);
                if (is_lt || take_eq) {
                    const uint my_slot = out_slot + lt_before + min(eq_before, take_rem);
                    dst[my_slot] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(pos) : -1;
                }
                const uint tile_lt = tile_total & 0xFFFFu;
                const uint tile_eq = tile_total >> 16;
                const uint taken_eq = min(tile_eq, take_rem);
                out_slot += tile_lt + taken_eq;
                take_rem -= taken_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto seg_hist_hi_kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_seg_hist_hi",
        {"keys0", "keys1", "keys2", "keys3", "row_meta", "params"},
        {"part_hist"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint simd_width = 32u;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 5u + 0u]);
        const uint local_row = uint(row_meta[row * 5u + 1u]);
        const uint size = uint(row_meta[row * 5u + 2u]);
        const uint max_kn = uint(row_meta[row * 5u + 3u]);
        const uint topk_k = uint(params[0]);
        const uint num_segs = uint(params[1]);
        if (size <= topk_k) return;

        const device ushort* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ushort* row_keys = base_keys + size_t(local_row) * max_kn;

        const uint seg_len = (size + num_segs - 1u) / num_segs;
        const uint seg_begin = min(seg * seg_len, size);
        const uint seg_end = min(seg_begin + seg_len, size);

        constexpr uint copies = 4u;
        threadgroup atomic_uint histogram[copies][hi_bins];
        for (uint b = tid; b < hi_bins; b += TG) {
            for (uint bank = 0u; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][b], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto hi_bin = [](uint rk) -> uint {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin(rk);
            } else {
                return rk >> 8u;
            }
        };
        const auto hi_bin4 = [](uint4 rk) -> uint4 {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin4(rk);
            } else {
                return rk >> 8u;
            }
        };

        if constexpr (CAPTURE) {
            const uint seg_count = seg_end - seg_begin;
            const uint vec_count = seg_count >> 2;
            const uint vec_end = seg_begin + (vec_count << 2);
            const device packed_ushort4* seg_keys4 =
                reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
            for (uint base = 0u; base < vec_count; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0);
                const uint4 b4 = in_bounds ? hi_bin4(uint4(v)) : uint4(hi_bins);
                const uint b0 = b4.x, b1 = b4.y, b2 = b4.z, b3 = b4.w;
                const bool quad_same = in_bounds && (b0 == b1) && (b0 == b2) && (b0 == b3);
                const bool sg_same = simd_all(quad_same && (simd_broadcast_first(b0) == b0));
                if (sg_same) {
                    if (lane == 0u) {
                        atomic_fetch_add_explicit(&histogram[sg % copies][b0],
                                                  simd_width * 4u, memory_order_relaxed);
                    }
                } else if (quad_same) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][b0], 4u, memory_order_relaxed);
                } else if (in_bounds) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][b0], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b1], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b2], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b3], 1u, memory_order_relaxed);
                }
            }
            if (tid < (seg_count & 3u)) {
                const uint bin = hi_bin(uint(row_keys[vec_end + tid]));
                atomic_fetch_add_explicit(&histogram[sg % copies][bin], 1u, memory_order_relaxed);
            }
        } else {
            for (uint base = seg_begin; base < seg_end; base += TG) {
                const uint pos = base + tid;
                uint bin = hi_bins;
                if (pos < seg_end) {
                    bin = hi_bin(uint(row_keys[pos]));
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < hi_bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device H* dst_hist = part_hist + (size_t(row) * num_segs + seg) * hi_bins;
        for (uint b = tid; b < hi_bins; b += TG) {
            uint sum = 0u;
            for (uint bank = 0u; bank < copies; ++bank) {
                sum += atomic_load_explicit(&histogram[bank][b], memory_order_relaxed);
            }
            dst_hist[b] = H(sum);
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto seg_hist_lo_kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_seg_hist_lo",
        {"keys0", "keys1", "keys2", "keys3", "row_meta", "part_hist", "params"},
        {"part_hist2"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 5u + 0u]);
        const uint local_row = uint(row_meta[row * 5u + 1u]);
        const uint size = uint(row_meta[row * 5u + 2u]);
        const uint max_kn = uint(row_meta[row * 5u + 3u]);
        const uint topk_k = uint(params[0]);
        const uint num_segs = uint(params[1]);
        const uint h2_segs = uint(params[3]);
        if (size <= topk_k) return;

        const device H* row_ph = part_hist + size_t(row) * num_segs * hi_bins;
        threadgroup uint shared_bins[hi_bins];
        threadgroup uint by_group[2][TG / simd_width];
        threadgroup uint tg_cutoff_hi, tg_total_cap, tg_cap_off, tg_seg_cap, tg_tile_total;
        uint b_before = 0u, b_this = 0u;
        if (tid < hi_bins) {
            uint sum = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                const uint v = uint(row_ph[size_t(s) * hi_bins + tid]);
                sum += v;
                if (s < seg) b_before += v;
                else if (s == seg) b_this = v;
            }
            shared_bins[tid] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint counts[hi_per_lane];
            uint total = 0u;
            for (uint j = 0u; j < hi_per_lane; ++j) {
                counts[j] = shared_bins[lane * hi_per_lane + j];
                total += counts[j];
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < topk_k && topk_k <= before + total) {
                for (uint j = 0u; j < hi_per_lane; ++j) {
                    if (topk_k <= before + counts[j]) {
                        tg_cutoff_hi = lane * hi_per_lane + j;
                        tg_total_cap = before + counts[j];
                        break;
                    }
                    before += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_hi = tg_cutoff_hi;
        uint chi_base = cutoff_hi << 8u;
        uint chi_mask = 0xFFu;
        if constexpr (REFINE_BIN) {
            dsv41_rank16_bin_range(cutoff_hi, chi_base, chi_mask);
        }
        const uint chi_end = chi_base + chi_mask;
        const uint cap_slots = min(h2_segs * lo_bins, 4096u);
        const bool can_capture = CAPTURE && (tg_total_cap <= cap_slots) && (size <= max_capture_size);

        const device ushort* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ushort* row_keys = base_keys + size_t(local_row) * max_kn;

        const uint seg_len = (size + num_segs - 1u) / num_segs;
        const uint seg_begin = min(seg * seg_len, size);
        const uint seg_end = min(seg_begin + seg_len, size);

        if constexpr (CAPTURE) {
            if (can_capture) {
                const uint my_before = (tid <= cutoff_hi) ? b_before : 0u;
                const uint my_this = (tid <= cutoff_hi) ? b_this : 0u;
                const uint sg_before = simd_sum(my_before);
                const uint sg_this = simd_sum(my_this);
                if (lane == 0u) {
                    by_group[0][sg] = sg_before;
                    by_group[1][sg] = sg_this;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint vb = lane < (TG / simd_width) ? by_group[0][lane] : 0u;
                    const uint vt = lane < (TG / simd_width) ? by_group[1][lane] : 0u;
                    const uint tb = simd_sum(vb);
                    const uint tt = simd_sum(vt);
                    if (lane == 0u) {
                        tg_cap_off = tb;
                        tg_seg_cap = tt;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint rem = tg_seg_cap;
                if (rem == 0u) return;

                const auto pack_cand = [](uint pos, uint key16, uint cbase) -> uint {
                    const uint code = (key16 < cbase) ? 0u : ((key16 - cbase) + 1u);
                    const uint valid = uint(key16 >= 0x007Fu && key16 < 0xFF80u);
                    return (pos << 10) | (code << 1) | valid;
                };

                device uint* row_cap = part_hist2 + size_t(row) * h2_segs * lo_bins;
                uint write_off = tg_cap_off;
                const uint seg_count = seg_end - seg_begin;
                const uint vec_count = seg_count >> 2;
                const uint vec_end = seg_begin + (vec_count << 2);
                const device packed_ushort4* seg_keys4 =
                    reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);

                uint tile_idx = 0u;
                for (uint base = 0u; base < vec_count && rem != 0u; base += TG, ++tile_idx) {
                    const uint buf = tile_idx & 1u;
                    const uint vidx = base + tid;
                    const bool in_bounds = vidx < vec_count;
                    const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0xFFFFu);
                    const uint4 k4 = uint4(v);
                    const bool4 take = in_bounds ? (k4 <= chi_end) : bool4(false);
                    const uint cnt = uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w);
                    const uint local = simd_prefix_exclusive_sum(cnt);
                    if (lane == simd_width - 1u) by_group[buf][sg] = local + cnt;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint c = lane < (TG / simd_width) ? by_group[buf][lane] : 0u;
                        const uint b = simd_prefix_exclusive_sum(c);
                        if (lane < (TG / simd_width)) by_group[buf][lane] = b;
                        if (lane == (TG / simd_width) - 1u) tg_tile_total = b + c;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tile_total = tg_tile_total;
                    if (tile_total != 0u) {
                        if (cnt != 0u) {
                            uint slot = write_off + by_group[buf][sg] + local;
                            const uint pos0 = seg_begin + (vidx << 2);
                            if (take.x) row_cap[slot++] = pack_cand(pos0, k4.x, chi_base);
                            if (take.y) row_cap[slot++] = pack_cand(pos0 + 1u, k4.y, chi_base);
                            if (take.z) row_cap[slot++] = pack_cand(pos0 + 2u, k4.z, chi_base);
                            if (take.w) row_cap[slot] = pack_cand(pos0 + 3u, k4.w, chi_base);
                        }
                        write_off += tile_total;
                        rem -= tile_total;
                    }
                }
                if (rem != 0u && tid == 0u) {
                    for (uint pos = vec_end; pos < seg_end; ++pos) {
                        const uint key16 = uint(row_keys[pos]);
                        if (key16 <= chi_end) {
                            row_cap[write_off++] = pack_cand(pos, key16, chi_base);
                        }
                    }
                }
                return;
            }
        }

        device uint* dst_hist2 = part_hist2 + (size_t(row) * h2_segs + seg) * lo_bins;
        if (uint(row_ph[size_t(seg) * hi_bins + cutoff_hi]) == 0u) {
            for (uint b = tid; b < lo_bins; b += TG) {
                dst_hist2[b] = 0u;
            }
            return;
        }

        constexpr uint copies = 4u;
        threadgroup atomic_uint histogram[copies][lo_bins];
        for (uint b = tid; b < lo_bins; b += TG) {
            for (uint bank = 0u; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][b], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (CAPTURE) {
            const uint seg_count = seg_end - seg_begin;
            const uint vec_count = seg_count >> 2;
            const uint vec_end = seg_begin + (vec_count << 2);
            const device packed_ushort4* seg_keys4 =
                reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
            for (uint base = 0u; base < vec_count; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0);
                const uint4 k4 = uint4(v);
                const bool4 eq_hi = in_bounds ? ((k4 >= chi_base) && (k4 <= chi_end)) : bool4(false);
                if (simd_any(any(eq_hi))) {
                    const uint4 lo4 = k4 - chi_base;
                    const uint m = uint(eq_hi.x) + uint(eq_hi.y) + uint(eq_hi.z) + uint(eq_hi.w);
                    const uint my_lo = eq_hi.x ? lo4.x : (eq_hi.y ? lo4.y : (eq_hi.z ? lo4.z : lo4.w));
                    const bool my_same = (m == 0u) ||
                        ((!eq_hi.x || lo4.x == my_lo) && (!eq_hi.y || lo4.y == my_lo) &&
                         (!eq_hi.z || lo4.z == my_lo) && (!eq_hi.w || lo4.w == my_lo));
                    const uint common_lo = simd_min(m != 0u ? my_lo : lo_bins);
                    if (simd_all(my_same && (m == 0u || my_lo == common_lo))) {
                        const uint sg_tot = simd_sum(m);
                        if (lane == 0u && common_lo < lo_bins) {
                            atomic_fetch_add_explicit(&histogram[sg % copies][common_lo],
                                                      sg_tot, memory_order_relaxed);
                        }
                    } else {
                        if (eq_hi.x) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.x], 1u, memory_order_relaxed);
                        if (eq_hi.y) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.y], 1u, memory_order_relaxed);
                        if (eq_hi.z) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.z], 1u, memory_order_relaxed);
                        if (eq_hi.w) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.w], 1u, memory_order_relaxed);
                    }
                }
            }
            if (tid < (seg_count & 3u)) {
                const uint key16 = uint(row_keys[vec_end + tid]);
                if (key16 >= chi_base && key16 <= chi_end) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][key16 - chi_base], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (uint base = seg_begin; base < seg_end; base += TG) {
                const uint pos = base + tid;
                uint bin = lo_bins;
                if (pos < seg_end) {
                    const uint key16 = uint(row_keys[pos]);
                    if (key16 >= chi_base && key16 <= chi_end) {
                        bin = key16 - chi_base;
                    }
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < lo_bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < lo_bins; b += TG) {
            uint sum = 0u;
            for (uint bank = 0u; bank < copies; ++bank) {
                sum += atomic_load_explicit(&histogram[bank][b], memory_order_relaxed);
            }
            dst_hist2[b] = sum;
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto seg_emit_kernel = vf::metal_kernel(
        "vf_dsv41_indexer_topk_seg_emit",
        {"keys0", "keys1", "keys2", "keys3", "blocks0", "blocks1", "blocks2", "blocks3",
         "row_meta", "part_hist", "part_hist2", "params"},
        {"out"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint chunk_id = uint(row_meta[row * 5u + 0u]);
        const uint local_row = uint(row_meta[row * 5u + 1u]);
        const uint size = uint(row_meta[row * 5u + 2u]);
        const uint max_kn = uint(row_meta[row * 5u + 3u]);
        const uint blocks_per_row = uint(row_meta[row * 5u + 4u]);
        const uint topk_k = uint(params[0]);
        const uint num_segs = uint(params[1]);
        const uint block_size = uint(params[2]);
        const uint h2_segs = uint(params[3]);
        const device ushort* base_keys = keys0;
        if (chunk_id == 1u) base_keys = keys1;
        else if (chunk_id == 2u) base_keys = keys2;
        else if (chunk_id == 3u) base_keys = keys3;
        const device ushort* row_keys = base_keys + size_t(local_row) * max_kn;
        device int* dst = out + size_t(row) * topk_k;

        const auto emit_id = [&](uint pos) -> int {
            if (HAS_COMPACT && blocks_per_row != 0u) {
                const size_t bidx = size_t(local_row) * blocks_per_row + pos / block_size;
                int blk;
                if (chunk_id == 0u) blk = blocks0[bidx];
                else if (chunk_id == 1u) blk = blocks1[bidx];
                else if (chunk_id == 2u) blk = blocks2[bidx];
                else blk = blocks3[bidx];
                return blk * int(block_size) + int(pos % block_size);
            }
            return int(pos);
        };

        if (size <= topk_k) {
            if (seg == 0u) {
                for (uint i = tid; i < topk_k; i += TG) {
                    if (i < size) {
                        const uint score16 = uint(row_keys[i]);
                        dst[i] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(i) : -1;
                    } else {
                        dst[i] = -1;
                    }
                }
            }
            return;
        }

        threadgroup uint s_h1_tot[hi_bins];
        threadgroup uint s_h2_tot[lo_bins];
        threadgroup atomic_uint lo_hist[CAPTURE ? lo_bins : 1];
        threadgroup uint by_group[TG / simd_width];
        threadgroup uint by_group_b[TG / simd_width];
        threadgroup uint tg_cutoff_hi, tg_need_hi, tg_total_cap;
        threadgroup uint tg_cutoff_lo, tg_need;
        threadgroup uint tg_eq_before, tg_eq_this, tg_first_before, tg_first_this, tg_tile_total;

        const device H* row_h1 = part_hist + size_t(row) * num_segs * hi_bins;
        const device uint* row_h2 = part_hist2 + size_t(row) * h2_segs * lo_bins;

        uint h1_before = 0u, h1_this = 0u;
        if (tid < hi_bins) {
            uint h1_tot = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                const uint v1 = uint(row_h1[size_t(s) * hi_bins + tid]);
                h1_tot += v1;
                if (s < seg) h1_before += v1;
                else if (s == seg) h1_this = v1;
            }
            s_h1_tot[tid] = h1_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint counts1[hi_per_lane];
            uint total1 = 0u;
            for (uint j = 0u; j < hi_per_lane; ++j) {
                counts1[j] = s_h1_tot[lane * hi_per_lane + j];
                total1 += counts1[j];
            }
            uint before1 = simd_prefix_exclusive_sum(total1);
            if (before1 < topk_k && topk_k <= before1 + total1) {
                for (uint j = 0u; j < hi_per_lane; ++j) {
                    if (topk_k <= before1 + counts1[j]) {
                        tg_cutoff_hi = lane * hi_per_lane + j;
                        tg_need_hi = topk_k - before1;
                        tg_total_cap = before1 + counts1[j];
                        break;
                    }
                    before1 += counts1[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_hi = tg_cutoff_hi;
        const uint need_hi = tg_need_hi;
        const uint total_cap = tg_total_cap;
        const uint cap_slots = min(h2_segs * lo_bins, 4096u);

        if constexpr (CAPTURE) {
            if (total_cap <= cap_slots && size <= max_capture_size) {
                if (seg != 0u) return;
                if (tid < lo_bins) {
                    atomic_store_explicit(&lo_hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < total_cap; i += TG) {
                    const uint code = (row_h2[i] >> 1) & 0x1FFu;
                    if (code != 0u) {
                        atomic_fetch_add_explicit(&lo_hist[code - 1u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint counts2[8];
                    uint total2 = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        counts2[j] = atomic_load_explicit(&lo_hist[lane * 8u + j], memory_order_relaxed);
                        total2 += counts2[j];
                    }
                    uint before2 = simd_prefix_exclusive_sum(total2);
                    if (before2 < need_hi && need_hi <= before2 + total2) {
                        for (uint j = 0u; j < 8u; ++j) {
                            if (need_hi <= before2 + counts2[j]) {
                                tg_cutoff_lo = lane * 8u + j;
                                tg_need = need_hi - before2;
                                break;
                            }
                            before2 += counts2[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint cutoff_lo = tg_cutoff_lo;
                const uint need = tg_need;
                const uint span = (total_cap + TG - 1u) / TG;
                const uint begin = min(tid * span, total_cap);
                const uint end = min(begin + span, total_cap);
                uint counts = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint code = (row_h2[i] >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    counts += uint(is_lt) + (uint(is_eq) << 16);
                }
                const uint local = simd_prefix_exclusive_sum(counts);
                if (lane == simd_width - 1u) by_group[sg] = local + counts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint c = lane < (TG / simd_width) ? by_group[lane] : 0u;
                    const uint b = simd_prefix_exclusive_sum(c);
                    if (lane < (TG / simd_width)) by_group[lane] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = by_group[sg] + local;
                uint eq_rank = prefix >> 16;
                uint slot = (prefix & 0xFFFFu) + min(need, eq_rank);
                for (uint i = begin; i < end; ++i) {
                    const uint entry = row_h2[i];
                    const uint code = (entry >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    if (is_lt || (is_eq && eq_rank++ < need)) {
                        dst[slot++] = (entry & 1u) ? emit_id(entry >> 10) : -1;
                    }
                }
                return;
            }
        }

        uint h2_before = 0u, h2_this = 0u;
        if (tid < lo_bins) {
            uint h2_tot = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                const uint v2 = row_h2[size_t(s) * lo_bins + tid];
                h2_tot += v2;
                if (s < seg) h2_before += v2;
                else if (s == seg) h2_this = v2;
            }
            s_h2_tot[tid] = h2_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint counts2[8];
            uint total2 = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                counts2[j] = s_h2_tot[lane * 8u + j];
                total2 += counts2[j];
            }
            uint before2 = simd_prefix_exclusive_sum(total2);
            if (before2 < need_hi && need_hi <= before2 + total2) {
                for (uint j = 0u; j < 8u; ++j) {
                    if (need_hi <= before2 + counts2[j]) {
                        tg_cutoff_lo = lane * 8u + j;
                        tg_need = need_hi - before2;
                        break;
                    }
                    before2 += counts2[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_lo = tg_cutoff_lo;
        uint chi_base = cutoff_hi << 8u;
        if constexpr (REFINE_BIN) {
            uint rem_mask = 0u;
            dsv41_rank16_bin_range(cutoff_hi, chi_base, rem_mask);
        }
        const uint cutoff = chi_base + cutoff_lo;
        const uint need = tg_need;

        uint my_fb = 0u, my_ft = 0u;
        if (tid < cutoff_hi) {
            my_fb += h1_before;
            my_ft += h1_this;
        }
        if (tid < cutoff_lo) {
            my_fb += h2_before;
            my_ft += h2_this;
        }
        if (tid == cutoff_lo) {
            tg_eq_before = h2_before;
            tg_eq_this = h2_this;
        }
        const uint fb_sg = simd_sum(my_fb);
        const uint ft_sg = simd_sum(my_ft);
        if (lane == 0u) {
            by_group[sg] = fb_sg;
            by_group_b[sg] = ft_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint fb_v = lane < (TG / simd_width) ? by_group[lane] : 0u;
            const uint ft_v = lane < (TG / simd_width) ? by_group_b[lane] : 0u;
            const uint fb_tot = simd_sum(fb_v);
            const uint ft_tot = simd_sum(ft_v);
            if (lane == 0u) {
                tg_first_before = fb_tot;
                tg_first_this = ft_tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint equal_before_seg = tg_eq_before;
        const uint equal_this_seg = tg_eq_this;
        const uint first_before_seg = tg_first_before;
        const uint first_this_seg = tg_first_this;
        uint seg_take = equal_before_seg < need ? min(need - equal_before_seg, equal_this_seg) : 0u;
        uint remaining_emit = first_this_seg + seg_take;
        if (remaining_emit == 0u) return;

        uint seg_out_offset = first_before_seg + min(equal_before_seg, need);
        const uint seg_len = (size + num_segs - 1u) / num_segs;
        const uint seg_begin = min(seg * seg_len, size);
        const uint seg_end = min(seg_begin + seg_len, size);

        if constexpr (CAPTURE) {
            const uint seg_count = seg_end - seg_begin;
            const uint vec_count = seg_count >> 2;
            const uint vec_end = seg_begin + (vec_count << 2);
            const device packed_ushort4* seg_keys4 =
                reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
            for (uint base = 0u; base < vec_count && remaining_emit != 0u; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0xFFFFu);
                const uint4 s4 = uint4(v);
                const bool4 lt4 = in_bounds ? (s4 < cutoff) : bool4(false);
                const bool4 eq4 = in_bounds ? (s4 == cutoff) : bool4(false);
                const uint lt_cnt = uint(lt4.x) + uint(lt4.y) + uint(lt4.z) + uint(lt4.w);
                const uint eq_cnt = uint(eq4.x) + uint(eq4.y) + uint(eq4.z) + uint(eq4.w);
                const uint packed = (eq_cnt << 16) | lt_cnt;
                const uint local = simd_prefix_exclusive_sum(packed);
                if (lane == simd_width - 1u) by_group[sg] = local + packed;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                    const uint before = simd_prefix_exclusive_sum(count);
                    if (lane < (TG / simd_width)) by_group[lane] = before;
                    if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tile_total = tg_tile_total;
                if (tile_total != 0u) {
                    if (packed != 0u) {
                        const uint packed_before = by_group[sg] + local;
                        uint lt_b = packed_before & 0xFFFFu;
                        uint eq_b = packed_before >> 16;
                        uint slot = seg_out_offset + lt_b + min(eq_b, seg_take);
                        const uint pos0 = seg_begin + (vidx << 2);
                        if (lt4.x || (eq4.x && eq_b < seg_take)) {
                            if (eq4.x) ++eq_b;
                            dst[slot++] = (s4.x >= 0x007Fu && s4.x < 0xFF80u) ? emit_id(pos0) : -1;
                        }
                        if (lt4.y || (eq4.y && eq_b < seg_take)) {
                            if (eq4.y) ++eq_b;
                            dst[slot++] = (s4.y >= 0x007Fu && s4.y < 0xFF80u) ? emit_id(pos0 + 1u) : -1;
                        }
                        if (lt4.z || (eq4.z && eq_b < seg_take)) {
                            if (eq4.z) ++eq_b;
                            dst[slot++] = (s4.z >= 0x007Fu && s4.z < 0xFF80u) ? emit_id(pos0 + 2u) : -1;
                        }
                        if (lt4.w || (eq4.w && eq_b < seg_take)) {
                            dst[slot] = (s4.w >= 0x007Fu && s4.w < 0xFF80u) ? emit_id(pos0 + 3u) : -1;
                        }
                    }
                    const uint tile_lt = tile_total & 0xFFFFu;
                    const uint tile_eq = tile_total >> 16;
                    const uint taken_eq = min(tile_eq, seg_take);
                    const uint emitted = tile_lt + taken_eq;
                    seg_out_offset += emitted;
                    seg_take -= taken_eq;
                    remaining_emit -= emitted;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (remaining_emit != 0u && tid == 0u) {
                for (uint pos = vec_end; pos < seg_end && remaining_emit != 0u; ++pos) {
                    const uint score16 = uint(row_keys[pos]);
                    if (score16 < cutoff || (score16 == cutoff && seg_take != 0u)) {
                        if (score16 == cutoff) --seg_take;
                        dst[seg_out_offset++] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(pos) : -1;
                        --remaining_emit;
                    }
                }
            }
            return;
        }

        for (uint base = seg_begin; base < seg_end && remaining_emit != 0u; base += TG) {
            const uint pos = base + tid;
            uint score16 = 0xFFFFu;
            bool is_lt = false;
            bool is_eq = false;
            if (pos < seg_end) {
                score16 = uint(row_keys[pos]);
                is_lt = (score16 < cutoff);
                is_eq = (score16 == cutoff);
            }
            const uint packed = (uint(is_eq) << 16) | uint(is_lt);
            const uint local = simd_prefix_exclusive_sum(packed);
            if (lane == simd_width - 1u) by_group[sg] = local + packed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < (TG / simd_width)) by_group[lane] = before;
                if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tile_total = tg_tile_total;
            if (tile_total != 0u) {
                const uint packed_before = by_group[sg] + local;
                const uint lt_before = packed_before & 0xFFFFu;
                const uint eq_before = packed_before >> 16;
                const bool take_eq = is_eq && (eq_before < seg_take);
                if (is_lt || take_eq) {
                    const uint my_slot = seg_out_offset + lt_before + min(eq_before, seg_take);
                    dst[my_slot] = (score16 >= 0x007Fu && score16 < 0xFF80u) ? emit_id(pos) : -1;
                }
                const uint tile_lt = tile_total & 0xFFFFu;
                const uint tile_eq = tile_total >> 16;
                const uint taken_eq = min(tile_eq, seg_take);
                const uint emitted = tile_lt + taken_eq;
                seg_out_offset += emitted;
                seg_take -= taken_eq;
                remaining_emit -= emitted;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    const bool capture_enabled = indexer_cohort_topk_capture_enabled();
    const bool seg_extended = indexer_cohort_seg_extended_enabled();
    const bool refine_bin = indexer_cohort_refine_bin_enabled();
    const bool short_wide_enabled = indexer_cohort_short_wide_enabled();
    const bool wide_gpu = indexer_cohort_wide_gpu_seg_enabled();
    std::optional<Array> dummy_blocks;
    auto dummy_blocks_buf = [&]() -> const Array& {
        if (!dummy_blocks) {
            dummy_blocks = make_host_zero_int32_1x1();
        }
        return *dummy_blocks;
    };

    auto launch_group = [&](int chunk_base, int chunk_end, int row_begin, int row_end) -> Array {
        const int g_rows = row_end - row_begin;
        int max_row_vis = 0;
        bool group_has_compact = false;
        const int meta_elems = std::max(g_rows * 5, 8);
        auto mbuf = mx::allocator::malloc(static_cast<size_t>(meta_elems) * sizeof(int32_t));
        auto* mptr = static_cast<int32_t*>(mbuf.buffer().raw_ptr());
        std::memset(mptr, 0, static_cast<size_t>(meta_elems) * sizeof(int32_t));
        for (int r = 0; r < g_rows; ++r) {
            const size_t idx = static_cast<size_t>(row_begin + r);
            const int cid = chunk_ids[idx];
            int bpr = 0;
            if (has_compact) {
                const Array& cb = compact_blocks_chunks[static_cast<size_t>(cid)];
                const bool is_placeholder = (cb.ndim() == 2 && cb.shape(0) == 1 && cb.shape(1) == 1 &&
                                             !(keys_chunks[static_cast<size_t>(cid)].shape(0) == 1 &&
                                               block_size == chunk_max_kns[idx]));
                if (!is_placeholder) {
                    if (cb.ndim() != 2 || cb.dtype() != mx::int32 ||
                        cb.shape(0) != keys_chunks[static_cast<size_t>(cid)].shape(0) ||
                        cb.shape(1) * block_size != chunk_max_kns[idx]) {
                        throw std::invalid_argument(
                            "indexer_topk_ragged_hist_chunks_gpu: compact_blocks_chunks shape/dtype mismatch");
                    }
                    bpr = cb.shape(1);
                    group_has_compact = true;
                }
            }
            mptr[r * 5 + 0] = cid - chunk_base;
            mptr[r * 5 + 1] = local_rows[idx];
            mptr[r * 5 + 2] = vis_lens[idx];
            mptr[r * 5 + 3] = chunk_max_kns[idx];
            mptr[r * 5 + 4] = bpr;
            max_row_vis = std::max(max_row_vis, vis_lens[idx]);
        }
        Array row_meta(std::move(mbuf), {meta_elems}, mx::int32);

        const int num_segs = indexer_choose_segments(max_row_vis, g_rows);
        const bool single_tg_row_cap =
            seg_extended ? (wide_gpu ? (g_rows > 32) : (g_rows > 16)) : (g_rows >= 8);
        const bool use_wide_single_tg = (num_segs <= 1) ||
                                        (capture_enabled && single_tg_row_cap &&
                                         max_row_vis > kIndexerTopkShortThreshold);

        std::vector<Array> key_inputs;
        key_inputs.reserve(kIndexerTopkMaxChunks);
        std::vector<Array> blk_inputs;
        blk_inputs.reserve(kIndexerTopkMaxChunks);
        for (int c = 0; c < kIndexerTopkMaxChunks; ++c) {
            const int cid = (chunk_base + c < chunk_end) ? (chunk_base + c) : chunk_base;
            key_inputs.push_back(mx::contiguous(keys_chunks[static_cast<size_t>(cid)]));
            if (group_has_compact) {
                const Array& cb = compact_blocks_chunks[static_cast<size_t>(cid)];
                blk_inputs.push_back(cb.ndim() == 2 ? mx::contiguous(cb) : dummy_blocks_buf());
            } else {
                blk_inputs.push_back(dummy_blocks_buf());
            }
        }

        if (use_wide_single_tg) {
            std::array<int32_t, 8> pvals{topk_k, block_size, 0, 0, 0, 0, 0, 0};
            auto pbuf = mx::allocator::malloc(sizeof(pvals));
            std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
            Array params(std::move(pbuf), {8}, mx::int32);

            std::vector<Array> inputs;
            inputs.reserve(10);
            for (auto& k : key_inputs) inputs.push_back(std::move(k));
            for (auto& b : blk_inputs) inputs.push_back(std::move(b));
            inputs.push_back(std::move(row_meta));
            inputs.push_back(std::move(params));
            const int short_threshold =
                (capture_enabled && short_wide_enabled) ? 4096 : kIndexerTopkShortThreshold;
            if (max_row_vis <= short_threshold || max_row_vis <= topk_k) {
                return kernel(inputs, {{g_rows, topk_k}}, {mx::int32},
                              {g_rows * indexer_select_threads, 1, 1}, {indexer_select_threads, 1, 1},
                              {{"TG", indexer_select_threads}, {"HAS_COMPACT", group_has_compact}},
                              std::nullopt, false, {})[0];
            }
            const int wide_tg = capture_enabled ? 1024 : 512;
            return wide_kernel(inputs, {{g_rows, topk_k}}, {mx::int32},
                               {g_rows * wide_tg, 1, 1}, {wide_tg, 1, 1},
                               {{"TG", wide_tg}, {"HAS_COMPACT", group_has_compact},
                                {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}},
                               std::nullopt, false, {})[0];
        }

        const int h2_segs = (capture_enabled && seg_extended) ? std::max(num_segs, 16) : num_segs;
        std::array<int32_t, 8> pvals{topk_k, num_segs, block_size, h2_segs, 0, 0, 0, 0};
        auto pbuf = mx::allocator::malloc(sizeof(pvals));
        std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
        Array params(std::move(pbuf), {8}, mx::int32);

        const int seg_tg = (capture_enabled || refine_bin) ? 512 : 256;
        const int max_seg_len = (max_row_vis + num_segs - 1) / num_segs;
        const bool hist1_u16 = refine_bin && (max_seg_len <= 65535);
        const mx::Dtype hist1_dtype = hist1_u16 ? mx::uint16 : mx::uint32;
        const int hi_bins = refine_bin ? 512 : 256;
        const std::tuple<int, int, int> grid{num_segs * seg_tg, g_rows, 1};
        const std::tuple<int, int, int> tg{seg_tg, 1, 1};
        const mx::Shape hist_shape{g_rows, num_segs, hi_bins};
        const mx::Shape hist2_shape{g_rows, h2_segs, 256};

        std::vector<Array> s1_inputs;
        s1_inputs.reserve(6);
        for (const auto& k : key_inputs) s1_inputs.push_back(k);
        s1_inputs.push_back(row_meta);
        s1_inputs.push_back(params);
        Array part_hist = seg_hist_hi_kernel(s1_inputs, {hist_shape}, {hist1_dtype}, grid, tg,
                                             {{"TG", seg_tg}, {"CAPTURE", capture_enabled},
                                              {"REFINE_BIN", refine_bin}, {"H", hist1_dtype}},
                                             std::nullopt, false, {})[0];

        std::vector<Array> s2_inputs;
        s2_inputs.reserve(7);
        for (const auto& k : key_inputs) s2_inputs.push_back(k);
        s2_inputs.push_back(row_meta);
        s2_inputs.push_back(part_hist);
        s2_inputs.push_back(params);
        Array part_hist2 = seg_hist_lo_kernel(s2_inputs, {hist2_shape}, {mx::uint32}, grid, tg,
                                              {{"TG", seg_tg}, {"CAPTURE", capture_enabled},
                                               {"REFINE_BIN", refine_bin}, {"H", hist1_dtype}},
                                              std::nullopt, false, {})[0];

        std::vector<Array> s3_inputs;
        s3_inputs.reserve(12);
        for (auto& k : key_inputs) s3_inputs.push_back(std::move(k));
        for (auto& b : blk_inputs) s3_inputs.push_back(std::move(b));
        s3_inputs.push_back(std::move(row_meta));
        s3_inputs.push_back(std::move(part_hist));
        s3_inputs.push_back(std::move(part_hist2));
        s3_inputs.push_back(std::move(params));
        return seg_emit_kernel(s3_inputs, {{g_rows, topk_k}}, {mx::int32}, grid, tg,
                               {{"TG", seg_tg}, {"HAS_COMPACT", group_has_compact},
                                {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin},
                                {"H", hist1_dtype}},
                               std::nullopt, false, {})[0];
    };

    const int num_chunks = static_cast<int>(keys_chunks.size());
    if (num_chunks <= kIndexerTopkMaxChunks) {
        return launch_group(0, num_chunks, 0, total_rows);
    }

    std::vector<Array> parts;
    int row_begin = 0;
    for (int c_base = 0; c_base < num_chunks; c_base += kIndexerTopkMaxChunks) {
        const int c_end = std::min(c_base + kIndexerTopkMaxChunks, num_chunks);
        int row_end = row_begin;
        while (row_end < total_rows && chunk_ids[static_cast<size_t>(row_end)] < c_end) {
            ++row_end;
        }
        if (row_end > row_begin) {
            parts.push_back(launch_group(c_base, c_end, row_begin, row_end));
            row_begin = row_end;
        }
    }
    return (parts.size() == 1) ? std::move(parts[0]) : mx::concatenate(parts, 0);
}

// Single-chunk wrapper for ragged two-pass 256-bin histogram Top-K.
inline Array indexer_topk_ragged_hist_gpu(const Array& keys,
                                          std::span<const int32_t> vis_lens,
                                          int topk_k,
                                          const Array* compact_blocks = nullptr,
                                          int block_size = 0) {
    const int c_lanes = keys.shape(0);
    const int max_kn = keys.shape(1);
    if (c_lanes <= 0 || c_lanes != static_cast<int>(vis_lens.size()) || topk_k <= 0) {
        throw std::invalid_argument("indexer_topk_ragged_hist_gpu: invalid input dimensions or topk_k");
    }
    std::vector<int32_t> chunk_ids(static_cast<size_t>(c_lanes), 0);
    std::vector<int32_t> local_rows(static_cast<size_t>(c_lanes));
    std::vector<int32_t> chunk_max_kns(static_cast<size_t>(c_lanes), max_kn);
    for (int i = 0; i < c_lanes; ++i) local_rows[static_cast<size_t>(i)] = i;
    const std::array<Array, 1> chunks{keys};
    if (compact_blocks != nullptr) {
        const std::array<Array, 1> bchunks{*compact_blocks};
        return indexer_topk_ragged_hist_chunks_gpu(
            chunks, chunk_ids, local_rows, vis_lens, chunk_max_kns, topk_k, bchunks, block_size);
    }
    return indexer_topk_ragged_hist_chunks_gpu(chunks, chunk_ids, local_rows, vis_lens, chunk_max_kns, topk_k);
}

// Fast path for Layer-20 candidate bitmask when every lane has num_blocks <= candidate_topk_blocks.
// Consumes inline uint16 rank16 block_keys and packs [C, max_mask_words] uint32 in one launch.
inline Array cohort_cand_mask_all_blocks_gpu(const Array& block_keys,
                                             std::span<const int32_t> vis_lens,
                                             int block_size,
                                             int output_words = 0) {
    if (block_keys.ndim() != 2 || block_keys.dtype() != mx::uint16 ||
        static_cast<int>(vis_lens.size()) != block_keys.shape(0) || block_size <= 0) {
        throw std::invalid_argument(
            "cohort_cand_mask_all_blocks_gpu: invalid input dimensions, dtype, or block_size");
    }
    const int c_lanes = block_keys.shape(0);
    const int max_blocks_in = block_keys.shape(1);
    int max_blocks = 1;
    for (int32_t v : vis_lens) {
        if (v > 0) {
            max_blocks = std::max(max_blocks, 1 + (v - 1) / block_size);
        }
    }
    const int max_words = std::max(output_words, 1 + (max_blocks - 1) / 32);

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_cohort_cand_mask_fast",
        {"block_keys", "vis_lens", "params"},
        {"mask"},
        R"metal(
        const uint word_idx = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint max_blocks_in = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint max_words = uint(params[2]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const uint b = word_idx * 32u + lane;
        bool active = false;
        if (b < num_blocks && vis_len > 0u) {
            const uint score16 = uint(block_keys[size_t(row) * max_blocks_in + b]);
            active = (score16 >= 0x007Fu && score16 < 0xFF80u);
        }
        const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
        if (lane == 0u) {
            mask[size_t(row) * max_words + word_idx] = bits;
        }
        )metal");

    auto vbuf = mx::allocator::malloc(vis_lens.size() * sizeof(int32_t));
    std::memcpy(vbuf.buffer().raw_ptr(), vis_lens.data(), vis_lens.size() * sizeof(int32_t));
    Array vis_arr(std::move(vbuf), {c_lanes}, mx::int32);

    std::array<int32_t, 3> pvals{max_blocks_in, block_size, max_words};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {3}, mx::int32);

    return kernel({mx::contiguous(block_keys), std::move(vis_arr), std::move(params)},
                  {{c_lanes, max_words}}, {mx::uint32},
                  {max_words * 32, c_lanes, 1}, {32, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

// VESPERFORGE_DSV41_COHORT_CAND_CAPTURE=0 selects the baseline scalar three-pass candidate mask Top-K kernels.
inline bool indexer_cohort_cand_capture_enabled() {
    const auto* v = std::getenv("VESPERFORGE_DSV41_COHORT_CAND_CAPTURE");
    return !(v && std::string_view(v) == "0");
}

// General Layer-20 ragged histogram Top-K candidate bitmask and sorted block IDs from uint16 block_keys.
// Uses Pass-2 candidate capture in threadgroup memory (wide single-TG) or in-place part_hist2
// (segmented multi-TG) to avoid the third full-row read of block_keys, with vectorized fallback.
// Returns {cand_mask [C, max_words] uint32, cand_blocks [C, k_blk] int32}.
inline std::pair<Array, Array> cohort_cand_mask_topk_gpu(const Array& block_keys,
                                                         std::span<const int32_t> vis_lens,
                                                         int block_size,
                                                         int topk_blocks,
                                                         int output_words = 0) {
    const int c_lanes = block_keys.shape(0);
    const int max_blocks_in = block_keys.shape(1);
    if (c_lanes <= 0 || max_blocks_in <= 0 || block_keys.size() == 0 ||
        static_cast<int>(vis_lens.size()) != c_lanes ||
        block_size <= 0 || topk_blocks <= 0 || block_keys.dtype() != mx::uint16) {
        throw std::invalid_argument("cohort_cand_mask_topk_gpu: invalid input dimensions, dtype, block_size, or topk_blocks");
    }
    int max_blocks = 1;
    for (int32_t v : vis_lens) {
        if (v > 0) {
            max_blocks = std::max(max_blocks, 1 + (v - 1) / block_size);
        }
    }
    const int max_words = std::max(output_words, 1 + (max_blocks - 1) / 32);

    static const auto select_kernel = vf::metal_kernel(
        "vf_dsv41_cohort_cand_select_hist",
        {"block_keys", "vis_lens", "params"},
        {"mask", "cand_blocks"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint lo_per_lane = lo_bins / simd_width;
        constexpr uint capture_capacity = CAPTURE ? 4096u : 1u;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= 256u && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_blocks_in = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint topk_blocks = uint(params[2]);
        const uint max_words = uint(params[3]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const device ushort* row_keys = block_keys + size_t(row) * max_blocks_in;
        device uint* row_mask = mask + size_t(row) * max_words;
        device int* row_blocks = cand_blocks + size_t(row) * topk_blocks;

        if (num_blocks <= topk_blocks) {
            for (uint b = tid; b < topk_blocks; b += TG) {
                row_blocks[b] = (b < num_blocks) ? int(b) : -1;
            }
            for (uint w = sg; w < max_words; w += TG / simd_width) {
                const uint b = w * 32u + lane;
                bool active = false;
                if (b < num_blocks && vis_len > 0u) {
                    const uint score16 = uint(row_keys[b]);
                    active = (score16 >= 0x007Fu && score16 < 0xFF80u);
                }
                const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
                if (lane == 0u) row_mask[w] = bits;
            }
            return;
        }

        constexpr uint copies = 4u;
        constexpr uint lo_hist_words = copies * lo_bins;
        constexpr uint scratch_words = CAPTURE ? (lo_hist_words + capture_capacity) : (copies * hi_bins);
        threadgroup atomic_uint scratch[scratch_words];
        threadgroup uint by_group[2][TG / simd_width];
        threadgroup uint cutoff_byte, remaining, high_count, tg_tile_total;
        static_assert(copies * hi_bins <= scratch_words);
        static_assert(!CAPTURE || (copies * lo_bins == lo_hist_words &&
                                   lo_hist_words + capture_capacity <= scratch_words));
        static_assert(sizeof(scratch) + sizeof(by_group) +
                      4u * sizeof(uint) <= 20992u);
        threadgroup uint* const captured = CAPTURE
            ? reinterpret_cast<threadgroup uint*>(&scratch[lo_hist_words])
            : reinterpret_cast<threadgroup uint*>(&scratch[0]);
        const auto hist_at = [&](uint bank, uint bin, uint stride) -> threadgroup atomic_uint* {
            return &scratch[bank * stride + bin];
        };

        const auto hi_bin = [](uint rk) -> uint {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin(rk);
            } else {
                return rk >> 8u;
            }
        };
        const auto hi_bin4 = [](uint4 rk) -> uint4 {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin4(rk);
            } else {
                return rk >> 8u;
            }
        };

        const auto pack_cand = [](uint pos, uint key16, uint cbase) -> uint {
            const uint code = (key16 < cbase) ? 0u : ((key16 - cbase) + 1u);
            const uint valid = uint(key16 >= 0x007Fu && key16 < 0xFF80u);
            return (pos << 10) | (code << 1) | valid;
        };

        uint cutoff_hi = 0u, chi_base = 0u, chi_end = 0xFFFFu;
        uint cutoff_lo = 0u, cutoff = 0u, need = topk_blocks;
        uint candidates = capture_capacity + 1u;
        const uint vec_count = num_blocks >> 2;
        const uint vec_end = vec_count << 2;
        const device packed_ushort4* keys4 = reinterpret_cast<const device packed_ushort4*>(row_keys);

        for (int pass = 0; pass < 2; ++pass) {
            const uint active_bins = (pass == 0) ? hi_bins : lo_bins;
            const uint hist_stride = active_bins;
            for (uint b = tid; b < active_bins; b += TG) {
                for (uint bank = 0u; bank < copies; ++bank) {
                    atomic_store_explicit(hist_at(bank, b, hist_stride), 0u, memory_order_relaxed);
                }
            }
            const bool do_capture = CAPTURE && (pass == 1) &&
                                    (candidates <= capture_capacity) && (num_blocks <= max_capture_size);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if constexpr (CAPTURE) {
                if (pass == 0) {
                    for (uint base = 0u; base < vec_count; base += TG) {
                        const uint vidx = base + tid;
                        const bool in_bounds = vidx < vec_count;
                        const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0);
                        const uint4 b4 = in_bounds ? hi_bin4(uint4(v)) : uint4(hi_bins);
                        const uint b0 = b4.x, b1 = b4.y, b2 = b4.z, b3 = b4.w;
                        const bool quad_same = in_bounds && (b0 == b1) && (b0 == b2) && (b0 == b3);
                        const bool sg_same = simd_all(quad_same && (simd_broadcast_first(b0) == b0));
                        if (sg_same) {
                            if (lane == 0u) {
                                atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins),
                                                          simd_width * 4u, memory_order_relaxed);
                            }
                        } else if (quad_same) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins), 4u, memory_order_relaxed);
                        } else if (in_bounds) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, b0, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b1, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b2, hi_bins), 1u, memory_order_relaxed);
                            atomic_fetch_add_explicit(hist_at(sg % copies, b3, hi_bins), 1u, memory_order_relaxed);
                        }
                    }
                    if (tid < (num_blocks & 3u)) {
                        const uint bin = hi_bin(uint(row_keys[vec_end + tid]));
                        atomic_fetch_add_explicit(hist_at(sg % copies, bin, hi_bins), 1u, memory_order_relaxed);
                    }
                } else {
                    uint cap_write = 0u;
                    uint tile_idx = 0u;
                    for (uint base = 0u; base < vec_count; base += TG, ++tile_idx) {
                        const uint vidx = base + tid;
                        const bool in_bounds = vidx < vec_count;
                        const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0xFFFFu);
                        const uint4 k4 = uint4(v);
                        if (do_capture) {
                            const uint buf = tile_idx & 1u;
                            const bool4 take = in_bounds ? (k4 <= chi_end) : bool4(false);
                            const uint cnt = uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w);
                            const uint local = simd_prefix_exclusive_sum(cnt);
                            if (lane == simd_width - 1u) by_group[buf][sg] = local + cnt;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (sg == 0u) {
                                const uint c = lane < (TG / simd_width) ? by_group[buf][lane] : 0u;
                                const uint b = simd_prefix_exclusive_sum(c);
                                if (lane < (TG / simd_width)) by_group[buf][lane] = b;
                                if (lane == (TG / simd_width) - 1u) tg_tile_total = b + c;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            const uint tile_total = tg_tile_total;
                            if (tile_total != 0u) {
                                if (cnt != 0u) {
                                    uint slot = cap_write + by_group[buf][sg] + local;
                                    const uint pos0 = vidx << 2;
                                    if (take.x) captured[slot++] = pack_cand(pos0, k4.x, chi_base);
                                    if (take.y) captured[slot++] = pack_cand(pos0 + 1u, k4.y, chi_base);
                                    if (take.z) captured[slot++] = pack_cand(pos0 + 2u, k4.z, chi_base);
                                    if (take.w) captured[slot] = pack_cand(pos0 + 3u, k4.w, chi_base);
                                }
                                cap_write += tile_total;
                            }
                        }
                        const bool4 eq_hi = in_bounds ? ((k4 >= chi_base) && (k4 <= chi_end)) : bool4(false);
                        if (simd_any(any(eq_hi))) {
                            const uint4 lo4 = k4 - chi_base;
                            const uint m = uint(eq_hi.x) + uint(eq_hi.y) + uint(eq_hi.z) + uint(eq_hi.w);
                            const uint my_lo = eq_hi.x ? lo4.x : (eq_hi.y ? lo4.y : (eq_hi.z ? lo4.z : lo4.w));
                            const bool my_same = (m == 0u) ||
                                ((!eq_hi.x || lo4.x == my_lo) && (!eq_hi.y || lo4.y == my_lo) &&
                                 (!eq_hi.z || lo4.z == my_lo) && (!eq_hi.w || lo4.w == my_lo));
                            const uint common_lo = simd_min(m != 0u ? my_lo : lo_bins);
                            if (simd_all(my_same && (m == 0u || my_lo == common_lo))) {
                                const uint sg_tot = simd_sum(m);
                                if (lane == 0u && common_lo < lo_bins) {
                                    atomic_fetch_add_explicit(hist_at(sg % copies, common_lo, lo_bins),
                                                              sg_tot, memory_order_relaxed);
                                }
                            } else {
                                if (eq_hi.x) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.x, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.y) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.y, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.z) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.z, lo_bins), 1u, memory_order_relaxed);
                                if (eq_hi.w) atomic_fetch_add_explicit(hist_at(sg % copies, lo4.w, lo_bins), 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (do_capture) {
                        if (tid == 0u) {
                            for (uint pos = vec_end; pos < num_blocks; ++pos) {
                                const uint key16 = uint(row_keys[pos]);
                                if (key16 <= chi_end) {
                                    captured[cap_write++] = pack_cand(pos, key16, chi_base);
                                }
                                if (key16 >= chi_base && key16 <= chi_end) {
                                    atomic_fetch_add_explicit(hist_at(sg % copies, key16 - chi_base, lo_bins), 1u, memory_order_relaxed);
                                }
                            }
                        }
                    } else if (tid < (num_blocks & 3u)) {
                        const uint pos = vec_end + tid;
                        const uint key16 = uint(row_keys[pos]);
                        if (key16 >= chi_base && key16 <= chi_end) {
                            atomic_fetch_add_explicit(hist_at(sg % copies, key16 - chi_base, lo_bins), 1u, memory_order_relaxed);
                        }
                    }
                }
            } else {
                for (uint base = 0; base < num_blocks; base += TG) {
                    const uint pos = base + tid;
                    uint bin = active_bins;
                    if (pos < num_blocks) {
                        const uint key16 = uint(row_keys[pos]);
                        if (pass == 0) {
                            bin = hi_bin(key16);
                        } else if (key16 >= chi_base && key16 <= chi_end) {
                            bin = key16 - chi_base;
                        }
                    }
                    const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                    if (bin < active_bins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(hist_at(sg % copies, bin, hist_stride),
                                                  uniform ? simd_width : 1u,
                                                  memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                if (pass == 0) {
                    uint counts[hi_per_lane];
                    uint total = 0u;
                    for (uint j = 0u; j < hi_per_lane; ++j) {
                        uint bin_count = 0u;
                        for (uint bank = 0u; bank < copies; ++bank) {
                            bin_count += atomic_load_explicit(hist_at(bank, lane * hi_per_lane + j, hi_bins),
                                                              memory_order_relaxed);
                        }
                        counts[j] = bin_count;
                        total += bin_count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0u; j < hi_per_lane; ++j) {
                            if (need <= before + counts[j]) {
                                cutoff_byte = lane * hi_per_lane + j;
                                remaining = need - before;
                                if constexpr (CAPTURE) {
                                    high_count = before + counts[j];
                                }
                                break;
                            }
                            before += counts[j];
                        }
                    }
                } else {
                    uint counts[lo_per_lane];
                    uint total = 0u;
                    for (uint j = 0u; j < lo_per_lane; ++j) {
                        uint bin_count = 0u;
                        for (uint bank = 0u; bank < copies; ++bank) {
                            bin_count += atomic_load_explicit(hist_at(bank, lane * lo_per_lane + j, lo_bins),
                                                              memory_order_relaxed);
                        }
                        counts[j] = bin_count;
                        total += bin_count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0u; j < lo_per_lane; ++j) {
                            if (need <= before + counts[j]) {
                                cutoff_byte = lane * lo_per_lane + j;
                                remaining = need - before;
                                break;
                            }
                            before += counts[j];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 0) {
                cutoff_hi = cutoff_byte;
                need = remaining;
                if constexpr (CAPTURE) {
                    candidates = high_count;
                }
                if constexpr (REFINE_BIN) {
                    uint rem_mask = 0u;
                    dsv41_rank16_bin_range(cutoff_hi, chi_base, rem_mask);
                    chi_end = chi_base + rem_mask;
                } else {
                    chi_base = cutoff_hi << 8u;
                    chi_end = chi_base + 0xFFu;
                }
            } else {
                cutoff_lo = cutoff_byte;
                cutoff = chi_base + cutoff_lo;
                need = remaining;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (CAPTURE) {
            if (candidates <= capture_capacity && num_blocks <= max_capture_size) {
                device atomic_uint* row_mask_atomic = reinterpret_cast<device atomic_uint*>(row_mask);
                for (uint w = tid; w < max_words; w += TG) {
                    atomic_store_explicit(&row_mask_atomic[w], 0u, memory_order_relaxed);
                }
                const uint span = (candidates + TG - 1u) / TG;
                const uint begin = min(tid * span, candidates);
                const uint end = min(begin + span, candidates);
                uint counts = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint code = (captured[i] >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    counts += uint(is_lt) + (uint(is_eq) << 16);
                }
                const uint local = simd_prefix_exclusive_sum(counts);
                if (lane == simd_width - 1u) by_group[0][sg] = local + counts;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint c = lane < (TG / simd_width) ? by_group[0][lane] : 0u;
                    const uint b = simd_prefix_exclusive_sum(c);
                    if (lane < (TG / simd_width)) by_group[0][lane] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = by_group[0][sg] + local;
                uint eq_rank = prefix >> 16;
                uint slot = (prefix & 0xFFFFu) + min(need, eq_rank);
                uint cur_word = ~0u;
                uint cur_bits = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint entry = captured[i];
                    const uint code = (entry >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    if (is_lt || (is_eq && eq_rank++ < need)) {
                        const uint pos = entry >> 10;
                        row_blocks[slot++] = int(pos);
                        if ((entry & 1u) != 0u) {
                            const uint w = pos >> 5;
                            const uint bit = 1u << (pos & 31u);
                            if (w == cur_word) {
                                cur_bits |= bit;
                            } else {
                                if (cur_bits != 0u) {
                                    atomic_fetch_or_explicit(&row_mask_atomic[cur_word], cur_bits, memory_order_relaxed);
                                }
                                cur_word = w;
                                cur_bits = bit;
                            }
                        }
                    }
                }
                if (cur_bits != 0u) {
                    atomic_fetch_or_explicit(&row_mask_atomic[cur_word], cur_bits, memory_order_relaxed);
                }
                return;
            }
        }

        const uint valid_words = (num_blocks + 31u) >> 5;
        uint out_slot = 0u;
        uint take_rem = need;
        if constexpr (CAPTURE) {
            uint zero_from = valid_words;
            bool broke_early = false;
            for (uint base = 0u; base < vec_count; base += TG) {
                if (out_slot >= topk_blocks) {
                    zero_from = base >> 3;
                    broke_early = true;
                    break;
                }
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(keys4[vidx]) : ushort4(0xFFFFu);
                const uint4 s4 = uint4(v);
                const bool4 lt4 = in_bounds ? (s4 < cutoff) : bool4(false);
                const bool4 eq4 = in_bounds ? (s4 == cutoff) : bool4(false);
                const uint lt_cnt = uint(lt4.x) + uint(lt4.y) + uint(lt4.z) + uint(lt4.w);
                const uint eq_cnt = uint(eq4.x) + uint(eq4.y) + uint(eq4.z) + uint(eq4.w);
                const uint packed = (eq_cnt << 16) | lt_cnt;
                const uint local = simd_prefix_exclusive_sum(packed);
                if (lane == simd_width - 1u) by_group[0][sg] = local + packed;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint count = lane < (TG / simd_width) ? by_group[0][lane] : 0u;
                    const uint before = simd_prefix_exclusive_sum(count);
                    if (lane < (TG / simd_width)) by_group[0][lane] = before;
                    if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tile_total = tg_tile_total;
                uint nibble = 0u;
                if (tile_total != 0u) {
                    if (packed != 0u) {
                        const uint packed_before = by_group[0][sg] + local;
                        uint lt_b = packed_before & 0xFFFFu;
                        uint eq_b = packed_before >> 16;
                        uint slot = out_slot + lt_b + min(eq_b, take_rem);
                        const uint pos0 = vidx << 2;
                        if (lt4.x || (eq4.x && eq_b < take_rem)) {
                            if (eq4.x) ++eq_b;
                            row_blocks[slot++] = int(pos0);
                            if (s4.x >= 0x007Fu && s4.x < 0xFF80u) nibble |= 1u;
                        }
                        if (lt4.y || (eq4.y && eq_b < take_rem)) {
                            if (eq4.y) ++eq_b;
                            row_blocks[slot++] = int(pos0 + 1u);
                            if (s4.y >= 0x007Fu && s4.y < 0xFF80u) nibble |= 2u;
                        }
                        if (lt4.z || (eq4.z && eq_b < take_rem)) {
                            if (eq4.z) ++eq_b;
                            row_blocks[slot++] = int(pos0 + 2u);
                            if (s4.z >= 0x007Fu && s4.z < 0xFF80u) nibble |= 4u;
                        }
                        if (lt4.w || (eq4.w && eq_b < take_rem)) {
                            row_blocks[slot] = int(pos0 + 3u);
                            if (s4.w >= 0x007Fu && s4.w < 0xFF80u) nibble |= 8u;
                        }
                    }
                    const uint tile_lt = tile_total & 0xFFFFu;
                    const uint tile_eq = tile_total >> 16;
                    const uint taken_eq = min(tile_eq, take_rem);
                    out_slot += tile_lt + taken_eq;
                    take_rem -= taken_eq;
                }
                uint word_bits = nibble << ((lane & 7u) * 4u);
                word_bits |= simd_shuffle_xor(word_bits, 1u);
                word_bits |= simd_shuffle_xor(word_bits, 2u);
                word_bits |= simd_shuffle_xor(word_bits, 4u);
                if ((lane & 7u) == 0u && vidx < vec_count) {
                    row_mask[vidx >> 3] = word_bits;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (!broke_early && (num_blocks & 3u) != 0u) {
                threadgroup_barrier(mem_flags::mem_device);
                if (tid == 0u) {
                    uint tail_bits = 0u;
                    for (uint pos = vec_end; pos < num_blocks; ++pos) {
                        if (out_slot >= topk_blocks) break;
                        const uint score16 = uint(row_keys[pos]);
                        if (score16 < cutoff || (score16 == cutoff && take_rem != 0u)) {
                            if (score16 == cutoff) --take_rem;
                            row_blocks[out_slot++] = int(pos);
                            if (score16 >= 0x007Fu && score16 < 0xFF80u) {
                                tail_bits |= (1u << (pos & 31u));
                            }
                        }
                    }
                    const uint tail_w = vec_end >> 5;
                    if ((vec_end & 31u) == 0u) {
                        row_mask[tail_w] = tail_bits;
                    } else if (tail_bits != 0u) {
                        row_mask[tail_w] |= tail_bits;
                    }
                }
            }
            for (uint w = zero_from + tid; w < max_words; w += TG) {
                row_mask[w] = 0u;
            }
            return;
        }

        for (uint base = 0u; base < num_blocks; base += TG) {
            const uint w = (base >> 5) + sg;
            if (out_slot >= topk_blocks) {
                if (lane == 0u && w < valid_words) row_mask[w] = 0u;
                continue;
            }
            const uint pos = base + tid;
            uint score16 = 0xFFFFu;
            bool is_lt = false;
            bool is_eq = false;
            if (pos < num_blocks) {
                score16 = uint(row_keys[pos]);
                is_lt = (score16 < cutoff);
                is_eq = (score16 == cutoff);
            }
            const uint packed = (uint(is_eq) << 16) | uint(is_lt);
            const uint local = simd_prefix_exclusive_sum(packed);
            if (lane == simd_width - 1u) by_group[0][sg] = local + packed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint count = lane < (TG / simd_width) ? by_group[0][lane] : 0u;
                const uint before = simd_prefix_exclusive_sum(count);
                if (lane < (TG / simd_width)) by_group[0][lane] = before;
                if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tile_total = tg_tile_total;
            bool bit_on = false;
            if (tile_total != 0u) {
                const uint packed_before = by_group[0][sg] + local;
                const uint lt_before = packed_before & 0xFFFFu;
                const uint eq_before = packed_before >> 16;
                const bool take_eq = is_eq && (eq_before < take_rem);
                if (is_lt || take_eq) {
                    const uint my_slot = out_slot + lt_before + min(eq_before, take_rem);
                    row_blocks[my_slot] = int(pos);
                    bit_on = (score16 >= 0x007Fu && score16 < 0xFF80u);
                }
                const uint tile_lt = tile_total & 0xFFFFu;
                const uint tile_eq = tile_total >> 16;
                const uint taken_eq = min(tile_eq, take_rem);
                out_slot += tile_lt + taken_eq;
                take_rem -= taken_eq;
            }
            const uint word_bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(bit_on)));
            if (lane == 0u && w < valid_words) row_mask[w] = word_bits;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint w = valid_words + tid; w < max_words; w += TG) {
            row_mask[w] = 0u;
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto cand_seg_hist_hi_kernel = vf::metal_kernel(
        "vf_dsv41_cand_seg_hist_hi",
        {"block_keys", "vis_lens", "params"},
        {"part_hist"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint simd_width = 32u;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_blocks_in = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint topk_blocks = uint(params[2]);
        const uint num_segs = uint(params[4]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        if (num_blocks <= topk_blocks) return;

        const device ushort* row_keys = block_keys + size_t(row) * max_blocks_in;
        const uint seg_len = (((num_blocks + num_segs - 1u) / num_segs) + TG - 1u) & ~(TG - 1u);
        const uint seg_begin = min(seg * seg_len, num_blocks);
        const uint seg_end = min(seg_begin + seg_len, num_blocks);

        device H* dst_hist = part_hist + (size_t(row) * num_segs + seg) * hi_bins;
        if (seg_begin >= seg_end) {
            for (uint b = tid; b < hi_bins; b += TG) {
                dst_hist[b] = H(0u);
            }
            return;
        }

        constexpr uint copies = 4u;
        threadgroup atomic_uint histogram[copies][hi_bins];
        for (uint b = tid; b < hi_bins; b += TG) {
            for (uint bank = 0u; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][b], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto hi_bin = [](uint rk) -> uint {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin(rk);
            } else {
                return rk >> 8u;
            }
        };
        const auto hi_bin4 = [](uint4 rk) -> uint4 {
            if constexpr (REFINE_BIN) {
                return dsv41_rank16_hi_bin4(rk);
            } else {
                return rk >> 8u;
            }
        };

        if constexpr (CAPTURE) {
            const uint seg_count = seg_end - seg_begin;
            const uint vec_count = seg_count >> 2;
            const uint vec_end = seg_begin + (vec_count << 2);
            const device packed_ushort4* seg_keys4 =
                reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
            for (uint base = 0u; base < vec_count; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0);
                const uint4 b4 = in_bounds ? hi_bin4(uint4(v)) : uint4(hi_bins);
                const uint b0 = b4.x, b1 = b4.y, b2 = b4.z, b3 = b4.w;
                const bool quad_same = in_bounds && (b0 == b1) && (b0 == b2) && (b0 == b3);
                const bool sg_same = simd_all(quad_same && (simd_broadcast_first(b0) == b0));
                if (sg_same) {
                    if (lane == 0u) {
                        atomic_fetch_add_explicit(&histogram[sg % copies][b0],
                                                  simd_width * 4u, memory_order_relaxed);
                    }
                } else if (quad_same) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][b0], 4u, memory_order_relaxed);
                } else if (in_bounds) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][b0], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b1], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b2], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&histogram[sg % copies][b3], 1u, memory_order_relaxed);
                }
            }
            if (tid < (seg_count & 3u)) {
                const uint bin = hi_bin(uint(row_keys[vec_end + tid]));
                atomic_fetch_add_explicit(&histogram[sg % copies][bin], 1u, memory_order_relaxed);
            }
        } else {
            for (uint base = seg_begin; base < seg_end; base += TG) {
                const uint pos = base + tid;
                uint bin = hi_bins;
                if (pos < seg_end) {
                    bin = hi_bin(uint(row_keys[pos]));
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < hi_bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < hi_bins; b += TG) {
            uint sum = 0u;
            for (uint bank = 0u; bank < copies; ++bank) {
                sum += atomic_load_explicit(&histogram[bank][b], memory_order_relaxed);
            }
            dst_hist[b] = H(sum);
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto cand_seg_hist_lo_kernel = vf::metal_kernel(
        "vf_dsv41_cand_seg_hist_lo",
        {"block_keys", "vis_lens", "part_hist", "params"},
        {"part_hist2"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_blocks_in = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint topk_blocks = uint(params[2]);
        const uint num_segs = uint(params[4]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        if (num_blocks <= topk_blocks) return;

        const device H* row_ph = part_hist + size_t(row) * num_segs * hi_bins;
        threadgroup uint shared_bins[hi_bins];
        threadgroup uint by_group[2][TG / simd_width];
        threadgroup uint tg_cutoff_hi, tg_total_cap, tg_cap_off, tg_seg_cap, tg_tile_total;
        uint b_before = 0u, b_this = 0u;
        if (tid < hi_bins) {
            uint sum_b = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                const uint v = uint(row_ph[size_t(s) * hi_bins + tid]);
                sum_b += v;
                if (s < seg) b_before += v;
                else if (s == seg) b_this = v;
            }
            shared_bins[tid] = sum_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint counts[hi_per_lane];
            uint total = 0u;
            for (uint j = 0u; j < hi_per_lane; ++j) {
                counts[j] = shared_bins[lane * hi_per_lane + j];
                total += counts[j];
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < topk_blocks && topk_blocks <= before + total) {
                for (uint j = 0u; j < hi_per_lane; ++j) {
                    if (topk_blocks <= before + counts[j]) {
                        tg_cutoff_hi = lane * hi_per_lane + j;
                        tg_total_cap = before + counts[j];
                        break;
                    }
                    before += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_hi = tg_cutoff_hi;
        uint chi_base = cutoff_hi << 8u;
        uint chi_mask = 0xFFu;
        if constexpr (REFINE_BIN) {
            dsv41_rank16_bin_range(cutoff_hi, chi_base, chi_mask);
        }
        const uint chi_end = chi_base + chi_mask;
        const uint cap_slots = min(num_segs * lo_bins, 4096u);
        const bool can_capture = CAPTURE && (tg_total_cap <= cap_slots) && (num_blocks <= max_capture_size);

        const device ushort* row_keys = block_keys + size_t(row) * max_blocks_in;
        const uint seg_len = (((num_blocks + num_segs - 1u) / num_segs) + TG - 1u) & ~(TG - 1u);
        const uint seg_begin = min(seg * seg_len, num_blocks);
        const uint seg_end = min(seg_begin + seg_len, num_blocks);

        if constexpr (CAPTURE) {
            if (can_capture) {
                const uint my_before = (tid <= cutoff_hi) ? b_before : 0u;
                const uint my_this = (tid <= cutoff_hi) ? b_this : 0u;
                const uint sg_before = simd_sum(my_before);
                const uint sg_this = simd_sum(my_this);
                if (lane == 0u) {
                    by_group[0][sg] = sg_before;
                    by_group[1][sg] = sg_this;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint vb = lane < (TG / simd_width) ? by_group[0][lane] : 0u;
                    const uint vt = lane < (TG / simd_width) ? by_group[1][lane] : 0u;
                    const uint tb = simd_sum(vb);
                    const uint tt = simd_sum(vt);
                    if (lane == 0u) {
                        tg_cap_off = tb;
                        tg_seg_cap = tt;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint rem = tg_seg_cap;
                if (rem == 0u) return;

                const auto pack_cand = [](uint pos, uint key16, uint cbase) -> uint {
                    const uint code = (key16 < cbase) ? 0u : ((key16 - cbase) + 1u);
                    const uint valid = uint(key16 >= 0x007Fu && key16 < 0xFF80u);
                    return (pos << 10) | (code << 1) | valid;
                };

                device uint* row_cap = part_hist2 + size_t(row) * num_segs * lo_bins;
                uint write_off = tg_cap_off;
                const uint seg_count = seg_end - seg_begin;
                const uint vec_count = seg_count >> 2;
                const uint vec_end = seg_begin + (vec_count << 2);
                const device packed_ushort4* seg_keys4 =
                    reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);

                uint tile_idx = 0u;
                for (uint base = 0u; base < vec_count && rem != 0u; base += TG, ++tile_idx) {
                    const uint buf = tile_idx & 1u;
                    const uint vidx = base + tid;
                    const bool in_bounds = vidx < vec_count;
                    const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0xFFFFu);
                    const uint4 k4 = uint4(v);
                    const bool4 take = in_bounds ? (k4 <= chi_end) : bool4(false);
                    const uint cnt = uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w);
                    const uint local = simd_prefix_exclusive_sum(cnt);
                    if (lane == simd_width - 1u) by_group[buf][sg] = local + cnt;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint c = lane < (TG / simd_width) ? by_group[buf][lane] : 0u;
                        const uint b = simd_prefix_exclusive_sum(c);
                        if (lane < (TG / simd_width)) by_group[buf][lane] = b;
                        if (lane == (TG / simd_width) - 1u) tg_tile_total = b + c;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tile_total = tg_tile_total;
                    if (tile_total != 0u) {
                        if (cnt != 0u) {
                            uint slot = write_off + by_group[buf][sg] + local;
                            const uint pos0 = seg_begin + (vidx << 2);
                            if (take.x) row_cap[slot++] = pack_cand(pos0, k4.x, chi_base);
                            if (take.y) row_cap[slot++] = pack_cand(pos0 + 1u, k4.y, chi_base);
                            if (take.z) row_cap[slot++] = pack_cand(pos0 + 2u, k4.z, chi_base);
                            if (take.w) row_cap[slot] = pack_cand(pos0 + 3u, k4.w, chi_base);
                        }
                        write_off += tile_total;
                        rem -= tile_total;
                    }
                }
                if (rem != 0u && tid == 0u) {
                    for (uint pos = vec_end; pos < seg_end; ++pos) {
                        const uint key16 = uint(row_keys[pos]);
                        if (key16 <= chi_end) {
                            row_cap[write_off++] = pack_cand(pos, key16, chi_base);
                        }
                    }
                }
                return;
            }
        }

        device uint* dst_hist2 = part_hist2 + (size_t(row) * num_segs + seg) * lo_bins;
        if (uint(row_ph[size_t(seg) * hi_bins + cutoff_hi]) == 0u) {
            for (uint b = tid; b < lo_bins; b += TG) {
                dst_hist2[b] = 0u;
            }
            return;
        }

        constexpr uint copies = 4u;
        threadgroup atomic_uint histogram[copies][lo_bins];
        for (uint b = tid; b < lo_bins; b += TG) {
            for (uint bank = 0u; bank < copies; ++bank) {
                atomic_store_explicit(&histogram[bank][b], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (CAPTURE) {
            const uint seg_count = seg_end - seg_begin;
            const uint vec_count = seg_count >> 2;
            const uint vec_end = seg_begin + (vec_count << 2);
            const device packed_ushort4* seg_keys4 =
                reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
            for (uint base = 0u; base < vec_count; base += TG) {
                const uint vidx = base + tid;
                const bool in_bounds = vidx < vec_count;
                const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0);
                const uint4 k4 = uint4(v);
                const bool4 eq_hi = in_bounds ? ((k4 >= chi_base) && (k4 <= chi_end)) : bool4(false);
                if (simd_any(any(eq_hi))) {
                    const uint4 lo4 = k4 - chi_base;
                    const uint m = uint(eq_hi.x) + uint(eq_hi.y) + uint(eq_hi.z) + uint(eq_hi.w);
                    const uint my_lo = eq_hi.x ? lo4.x : (eq_hi.y ? lo4.y : (eq_hi.z ? lo4.z : lo4.w));
                    const bool my_same = (m == 0u) ||
                        ((!eq_hi.x || lo4.x == my_lo) && (!eq_hi.y || lo4.y == my_lo) &&
                         (!eq_hi.z || lo4.z == my_lo) && (!eq_hi.w || lo4.w == my_lo));
                    const uint common_lo = simd_min(m != 0u ? my_lo : lo_bins);
                    if (simd_all(my_same && (m == 0u || my_lo == common_lo))) {
                        const uint sg_tot = simd_sum(m);
                        if (lane == 0u && common_lo < lo_bins) {
                            atomic_fetch_add_explicit(&histogram[sg % copies][common_lo],
                                                      sg_tot, memory_order_relaxed);
                        }
                    } else {
                        if (eq_hi.x) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.x], 1u, memory_order_relaxed);
                        if (eq_hi.y) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.y], 1u, memory_order_relaxed);
                        if (eq_hi.z) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.z], 1u, memory_order_relaxed);
                        if (eq_hi.w) atomic_fetch_add_explicit(&histogram[sg % copies][lo4.w], 1u, memory_order_relaxed);
                    }
                }
            }
            if (tid < (seg_count & 3u)) {
                const uint key16 = uint(row_keys[vec_end + tid]);
                if (key16 >= chi_base && key16 <= chi_end) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][key16 - chi_base], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (uint base = seg_begin; base < seg_end; base += TG) {
                const uint pos = base + tid;
                uint bin = lo_bins;
                if (pos < seg_end) {
                    const uint key16 = uint(row_keys[pos]);
                    if (key16 >= chi_base && key16 <= chi_end) {
                        bin = key16 - chi_base;
                    }
                }
                const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
                if (bin < lo_bins && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&histogram[sg % copies][bin],
                                              uniform ? simd_width : 1u,
                                              memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < lo_bins; b += TG) {
            uint sum = 0u;
            for (uint bank = 0u; bank < copies; ++bank) {
                sum += atomic_load_explicit(&histogram[bank][b], memory_order_relaxed);
            }
            dst_hist2[b] = sum;
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    static const auto cand_seg_emit_kernel = vf::metal_kernel(
        "vf_dsv41_cand_seg_emit",
        {"block_keys", "vis_lens", "part_hist", "part_hist2", "params"},
        {"mask", "cand_blocks"},
        R"metal(
        constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
        constexpr uint lo_bins = 256u;
        constexpr uint simd_width = 32u;
        constexpr uint hi_per_lane = hi_bins / simd_width;
        constexpr uint max_capture_size = 0x3FFFFFu;
        static_assert(TG >= hi_bins && (TG % simd_width) == 0 && (TG / simd_width) <= simd_width);
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * simd_width + lane;
        const uint max_blocks_in = uint(params[0]);
        const uint block_size = uint(params[1]);
        const uint topk_blocks = uint(params[2]);
        const uint max_words = uint(params[3]);
        const uint num_segs = uint(params[4]);
        const uint vis_len = uint(vis_lens[row]);
        const uint num_blocks = (vis_len + block_size - 1u) / block_size;
        const device ushort* row_keys = block_keys + size_t(row) * max_blocks_in;
        device uint* row_mask = mask + size_t(row) * max_words;
        device int* row_blocks = cand_blocks + size_t(row) * topk_blocks;

        if (num_blocks <= topk_blocks) {
            if (seg == 0u) {
                for (uint b = tid; b < topk_blocks; b += TG) {
                    row_blocks[b] = (b < num_blocks) ? int(b) : -1;
                }
                for (uint w = sg; w < max_words; w += TG / simd_width) {
                    const uint b = w * 32u + lane;
                    bool active = false;
                    if (b < num_blocks && vis_len > 0u) {
                        const uint score16 = uint(row_keys[b]);
                        active = (score16 >= 0x007Fu && score16 < 0xFF80u);
                    }
                    const uint bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(active)));
                    if (lane == 0u) row_mask[w] = bits;
                }
            }
            return;
        }

        const uint seg_len = (((num_blocks + num_segs - 1u) / num_segs) + TG - 1u) & ~(TG - 1u);
        const uint seg_begin = min(seg * seg_len, num_blocks);
        const uint seg_end = min(seg_begin + seg_len, num_blocks);
        const uint valid_words = (num_blocks + 31u) >> 5;

        threadgroup uint s_h1_tot[hi_bins];
        threadgroup uint s_h2_tot[lo_bins];
        threadgroup atomic_uint lo_hist[CAPTURE ? lo_bins : 1];
        threadgroup uint by_group[TG / simd_width];
        threadgroup uint by_group_b[TG / simd_width];
        threadgroup uint tg_cutoff_hi, tg_need_hi, tg_total_cap;
        threadgroup uint tg_cutoff_lo, tg_need;
        threadgroup uint tg_eq_before, tg_eq_this, tg_first_before, tg_first_this, tg_tile_total;

        const device H* row_h1 = part_hist + size_t(row) * num_segs * hi_bins;
        const device uint* row_h2 = part_hist2 + size_t(row) * num_segs * lo_bins;

        uint h1_before = 0u, h1_this = 0u;
        if (tid < hi_bins) {
            uint h1_tot = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                const uint v1 = uint(row_h1[size_t(s) * hi_bins + tid]);
                h1_tot += v1;
                if (s < seg) h1_before += v1;
                else if (s == seg) h1_this = v1;
            }
            s_h1_tot[tid] = h1_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint counts1[hi_per_lane];
            uint total1 = 0u;
            for (uint j = 0u; j < hi_per_lane; ++j) {
                counts1[j] = s_h1_tot[lane * hi_per_lane + j];
                total1 += counts1[j];
            }
            uint before1 = simd_prefix_exclusive_sum(total1);
            if (before1 < topk_blocks && topk_blocks <= before1 + total1) {
                for (uint j = 0u; j < hi_per_lane; ++j) {
                    if (topk_blocks <= before1 + counts1[j]) {
                        tg_cutoff_hi = lane * hi_per_lane + j;
                        tg_need_hi = topk_blocks - before1;
                        tg_total_cap = before1 + counts1[j];
                        break;
                    }
                    before1 += counts1[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_hi = tg_cutoff_hi;
        const uint need_hi = tg_need_hi;
        const uint total_cap = tg_total_cap;
        const uint cap_slots = min(num_segs * lo_bins, 4096u);

        if constexpr (CAPTURE) {
            if (total_cap <= cap_slots && num_blocks <= max_capture_size) {
                if (seg != 0u) return;
                device atomic_uint* row_mask_atomic = reinterpret_cast<device atomic_uint*>(row_mask);
                for (uint w = tid; w < max_words; w += TG) {
                    atomic_store_explicit(&row_mask_atomic[w], 0u, memory_order_relaxed);
                }
                if (tid < lo_bins) {
                    atomic_store_explicit(&lo_hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (uint i = tid; i < total_cap; i += TG) {
                    const uint code = (row_h2[i] >> 1) & 0x1FFu;
                    if (code != 0u) {
                        atomic_fetch_add_explicit(&lo_hist[code - 1u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    uint counts2[8];
                    uint total2 = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        counts2[j] = atomic_load_explicit(&lo_hist[lane * 8u + j], memory_order_relaxed);
                        total2 += counts2[j];
                    }
                    uint before2 = simd_prefix_exclusive_sum(total2);
                    if (before2 < need_hi && need_hi <= before2 + total2) {
                        for (uint j = 0u; j < 8u; ++j) {
                            if (need_hi <= before2 + counts2[j]) {
                                tg_cutoff_lo = lane * 8u + j;
                                tg_need = need_hi - before2;
                                break;
                            }
                            before2 += counts2[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint cutoff_lo = tg_cutoff_lo;
                const uint need = tg_need;
                const uint span = (total_cap + TG - 1u) / TG;
                const uint begin = min(tid * span, total_cap);
                const uint end = min(begin + span, total_cap);
                uint counts = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint code = (row_h2[i] >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    counts += uint(is_lt) + (uint(is_eq) << 16);
                }
                const uint local = simd_prefix_exclusive_sum(counts);
                if (lane == simd_width - 1u) by_group[sg] = local + counts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint c = lane < (TG / simd_width) ? by_group[lane] : 0u;
                    const uint b = simd_prefix_exclusive_sum(c);
                    if (lane < (TG / simd_width)) by_group[lane] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint prefix = by_group[sg] + local;
                uint eq_rank = prefix >> 16;
                uint slot = (prefix & 0xFFFFu) + min(need, eq_rank);
                uint cur_word = ~0u;
                uint cur_bits = 0u;
                for (uint i = begin; i < end; ++i) {
                    const uint entry = row_h2[i];
                    const uint code = (entry >> 1) & 0x1FFu;
                    const bool is_lt = (code == 0u) || ((code - 1u) < cutoff_lo);
                    const bool is_eq = (code != 0u) && ((code - 1u) == cutoff_lo);
                    if (is_lt || (is_eq && eq_rank++ < need)) {
                        const uint pos = entry >> 10;
                        row_blocks[slot++] = int(pos);
                        if ((entry & 1u) != 0u) {
                            const uint w = pos >> 5;
                            const uint bit = 1u << (pos & 31u);
                            if (w == cur_word) {
                                cur_bits |= bit;
                            } else {
                                if (cur_bits != 0u) {
                                    atomic_fetch_or_explicit(&row_mask_atomic[cur_word], cur_bits, memory_order_relaxed);
                                }
                                cur_word = w;
                                cur_bits = bit;
                            }
                        }
                    }
                }
                if (cur_bits != 0u) {
                    atomic_fetch_or_explicit(&row_mask_atomic[cur_word], cur_bits, memory_order_relaxed);
                }
                return;
            }
        }

        if (seg_begin < seg_end) {
            uint h2_before = 0u, h2_this = 0u;
            if (tid < lo_bins) {
                uint h2_tot = 0u;
                for (uint s = 0u; s < num_segs; ++s) {
                    const uint v2 = row_h2[size_t(s) * lo_bins + tid];
                    h2_tot += v2;
                    if (s < seg) h2_before += v2;
                    else if (s == seg) h2_this = v2;
                }
                s_h2_tot[tid] = h2_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                uint counts2[8];
                uint total2 = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    counts2[j] = s_h2_tot[lane * 8u + j];
                    total2 += counts2[j];
                }
                uint before2 = simd_prefix_exclusive_sum(total2);
                if (before2 < need_hi && need_hi <= before2 + total2) {
                    for (uint j = 0u; j < 8u; ++j) {
                        if (need_hi <= before2 + counts2[j]) {
                            tg_cutoff_lo = lane * 8u + j;
                            tg_need = need_hi - before2;
                            break;
                        }
                        before2 += counts2[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cutoff_lo = tg_cutoff_lo;
            uint chi_base = cutoff_hi << 8u;
            if constexpr (REFINE_BIN) {
                uint rem_mask = 0u;
                dsv41_rank16_bin_range(cutoff_hi, chi_base, rem_mask);
            }
            const uint cutoff = chi_base + cutoff_lo;
            const uint need = tg_need;

            uint my_fb = 0u, my_ft = 0u;
            if (tid < cutoff_hi) {
                my_fb += h1_before;
                my_ft += h1_this;
            }
            if (tid < cutoff_lo) {
                my_fb += h2_before;
                my_ft += h2_this;
            }
            if (tid == cutoff_lo) {
                tg_eq_before = h2_before;
                tg_eq_this = h2_this;
            }
            const uint fb_sg = simd_sum(my_fb);
            const uint ft_sg = simd_sum(my_ft);
            if (lane == 0u) {
                by_group[sg] = fb_sg;
                by_group_b[sg] = ft_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint fb_v = lane < (TG / simd_width) ? by_group[lane] : 0u;
                const uint ft_v = lane < (TG / simd_width) ? by_group_b[lane] : 0u;
                const uint fb_tot = simd_sum(fb_v);
                const uint ft_tot = simd_sum(ft_v);
                if (lane == 0u) {
                    tg_first_before = fb_tot;
                    tg_first_this = ft_tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint equal_before_seg = tg_eq_before;
            const uint equal_this_seg = tg_eq_this;
            const uint first_before_seg = tg_first_before;
            const uint first_this_seg = tg_first_this;
            uint seg_take = equal_before_seg < need ? min(need - equal_before_seg, equal_this_seg) : 0u;
            uint remaining_emit = first_this_seg + seg_take;
            const uint seg_w_begin = seg_begin >> 5;
            const uint seg_w_end = (seg_end + 31u) >> 5;

            if (remaining_emit == 0u) {
                for (uint w = seg_w_begin + tid; w < seg_w_end; w += TG) {
                    row_mask[w] = 0u;
                }
            } else if constexpr (CAPTURE) {
                uint seg_out_offset = first_before_seg + min(equal_before_seg, need);
                const uint seg_count = seg_end - seg_begin;
                const uint vec_count = seg_count >> 2;
                const uint vec_end = seg_begin + (vec_count << 2);
                const device packed_ushort4* seg_keys4 =
                    reinterpret_cast<const device packed_ushort4*>(row_keys + seg_begin);
                uint zero_from = seg_w_end;
                bool broke_early = false;
                for (uint base = 0u; base < vec_count; base += TG) {
                    if (remaining_emit == 0u) {
                        zero_from = seg_w_begin + (base >> 3);
                        broke_early = true;
                        break;
                    }
                    const uint vidx = base + tid;
                    const bool in_bounds = vidx < vec_count;
                    const ushort4 v = in_bounds ? ushort4(seg_keys4[vidx]) : ushort4(0xFFFFu);
                    const uint4 s4 = uint4(v);
                    const bool4 lt4 = in_bounds ? (s4 < cutoff) : bool4(false);
                    const bool4 eq4 = in_bounds ? (s4 == cutoff) : bool4(false);
                    const uint lt_cnt = uint(lt4.x) + uint(lt4.y) + uint(lt4.z) + uint(lt4.w);
                    const uint eq_cnt = uint(eq4.x) + uint(eq4.y) + uint(eq4.z) + uint(eq4.w);
                    const uint packed = (eq_cnt << 16) | lt_cnt;
                    const uint local = simd_prefix_exclusive_sum(packed);
                    if (lane == simd_width - 1u) by_group[sg] = local + packed;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                        const uint before = simd_prefix_exclusive_sum(count);
                        if (lane < (TG / simd_width)) by_group[lane] = before;
                        if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tile_total = tg_tile_total;
                    uint nibble = 0u;
                    if (tile_total != 0u) {
                        if (packed != 0u) {
                            const uint packed_before = by_group[sg] + local;
                            uint lt_b = packed_before & 0xFFFFu;
                            uint eq_b = packed_before >> 16;
                            uint slot = seg_out_offset + lt_b + min(eq_b, seg_take);
                            const uint pos0 = seg_begin + (vidx << 2);
                            if (lt4.x || (eq4.x && eq_b < seg_take)) {
                                if (eq4.x) ++eq_b;
                                row_blocks[slot++] = int(pos0);
                                if (s4.x >= 0x007Fu && s4.x < 0xFF80u) nibble |= 1u;
                            }
                            if (lt4.y || (eq4.y && eq_b < seg_take)) {
                                if (eq4.y) ++eq_b;
                                row_blocks[slot++] = int(pos0 + 1u);
                                if (s4.y >= 0x007Fu && s4.y < 0xFF80u) nibble |= 2u;
                            }
                            if (lt4.z || (eq4.z && eq_b < seg_take)) {
                                if (eq4.z) ++eq_b;
                                row_blocks[slot++] = int(pos0 + 2u);
                                if (s4.z >= 0x007Fu && s4.z < 0xFF80u) nibble |= 4u;
                            }
                            if (lt4.w || (eq4.w && eq_b < seg_take)) {
                                row_blocks[slot] = int(pos0 + 3u);
                                if (s4.w >= 0x007Fu && s4.w < 0xFF80u) nibble |= 8u;
                            }
                        }
                        const uint tile_lt = tile_total & 0xFFFFu;
                        const uint tile_eq = tile_total >> 16;
                        const uint taken_eq = min(tile_eq, seg_take);
                        const uint emitted = tile_lt + taken_eq;
                        seg_out_offset += emitted;
                        seg_take -= taken_eq;
                        remaining_emit -= emitted;
                    }
                    uint word_bits = nibble << ((lane & 7u) * 4u);
                    word_bits |= simd_shuffle_xor(word_bits, 1u);
                    word_bits |= simd_shuffle_xor(word_bits, 2u);
                    word_bits |= simd_shuffle_xor(word_bits, 4u);
                    if ((lane & 7u) == 0u && vidx < vec_count) {
                        row_mask[seg_w_begin + (vidx >> 3)] = word_bits;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (!broke_early && (seg_count & 3u) != 0u) {
                    threadgroup_barrier(mem_flags::mem_device);
                    if (tid == 0u) {
                        uint tail_bits = 0u;
                        for (uint pos = vec_end; pos < seg_end; ++pos) {
                            if (remaining_emit == 0u) break;
                            const uint score16 = uint(row_keys[pos]);
                            if (score16 < cutoff || (score16 == cutoff && seg_take != 0u)) {
                                if (score16 == cutoff) --seg_take;
                                row_blocks[seg_out_offset++] = int(pos);
                                --remaining_emit;
                                if (score16 >= 0x007Fu && score16 < 0xFF80u) {
                                    tail_bits |= (1u << (pos & 31u));
                                }
                            }
                        }
                        const uint tail_w = vec_end >> 5;
                        if ((vec_end & 31u) == 0u) {
                            row_mask[tail_w] = tail_bits;
                        } else if (tail_bits != 0u) {
                            row_mask[tail_w] |= tail_bits;
                        }
                    }
                }
                for (uint w = zero_from + tid; w < seg_w_end; w += TG) {
                    row_mask[w] = 0u;
                }
            } else {
                uint seg_out_offset = first_before_seg + min(equal_before_seg, need);
                for (uint base = seg_begin; base < seg_end; base += TG) {
                    const uint w = (base >> 5) + sg;
                    if (remaining_emit == 0u) {
                        if (lane == 0u && w < seg_w_end) row_mask[w] = 0u;
                        continue;
                    }
                    const uint pos = base + tid;
                    uint score16 = 0xFFFFu;
                    bool is_lt = false;
                    bool is_eq = false;
                    if (pos < seg_end) {
                        score16 = uint(row_keys[pos]);
                        is_lt = (score16 < cutoff);
                        is_eq = (score16 == cutoff);
                    }
                    const uint packed = (uint(is_eq) << 16) | uint(is_lt);
                    const uint local = simd_prefix_exclusive_sum(packed);
                    if (lane == simd_width - 1u) by_group[sg] = local + packed;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint count = lane < (TG / simd_width) ? by_group[lane] : 0u;
                        const uint before = simd_prefix_exclusive_sum(count);
                        if (lane < (TG / simd_width)) by_group[lane] = before;
                        if (lane == (TG / simd_width) - 1u) tg_tile_total = before + count;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tile_total = tg_tile_total;
                    bool bit_on = false;
                    if (tile_total != 0u) {
                        const uint packed_before = by_group[sg] + local;
                        const uint lt_before = packed_before & 0xFFFFu;
                        const uint eq_before = packed_before >> 16;
                        const bool take_eq = is_eq && (eq_before < seg_take);
                        if (is_lt || take_eq) {
                            const uint my_slot = seg_out_offset + lt_before + min(eq_before, seg_take);
                            row_blocks[my_slot] = int(pos);
                            bit_on = (score16 >= 0x007Fu && score16 < 0xFF80u);
                        }
                        const uint tile_lt = tile_total & 0xFFFFu;
                        const uint tile_eq = tile_total >> 16;
                        const uint taken_eq = min(tile_eq, seg_take);
                        const uint emitted = tile_lt + taken_eq;
                        seg_out_offset += emitted;
                        seg_take -= taken_eq;
                        remaining_emit -= emitted;
                    }
                    const uint word_bits = uint(static_cast<simd_vote::vote_t>(simd_ballot(bit_on)));
                    if (lane == 0u && w < seg_w_end) row_mask[w] = word_bits;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (seg == num_segs - 1u) {
            for (uint w = valid_words + tid; w < max_words; w += TG) {
                row_mask[w] = 0u;
            }
        }
        )metal",
        kIndexerRank16BinMetalHeader);

    const int vis_pad = std::max(c_lanes, 8);
    auto vbuf = mx::allocator::malloc(static_cast<size_t>(vis_pad) * sizeof(int32_t));
    std::memset(vbuf.buffer().raw_ptr(), 0, static_cast<size_t>(vis_pad) * sizeof(int32_t));
    std::memcpy(vbuf.buffer().raw_ptr(), vis_lens.data(), vis_lens.size() * sizeof(int32_t));
    Array vis_arr(std::move(vbuf), {vis_pad}, mx::int32);
    Array bk_cont = mx::contiguous(block_keys);

    const bool capture_enabled = indexer_cohort_cand_capture_enabled();
    const bool refine_bin = indexer_cohort_refine_bin_enabled();
    const bool wide_gpu = indexer_cohort_wide_gpu_seg_enabled();
    const int num_segs = indexer_choose_cand_segments(max_blocks, c_lanes);
    const bool use_wide_single_tg = (num_segs <= 1) ||
                                    (capture_enabled && ((wide_gpu ? (c_lanes >= 16) : (c_lanes >= 8)) || max_blocks <= 32768));

    std::array<int32_t, 8> spvals{max_blocks_in, block_size, topk_blocks, max_words, num_segs, 0, 0, 0};
    auto spbuf = mx::allocator::malloc(sizeof(spvals));
    std::memcpy(spbuf.buffer().raw_ptr(), spvals.data(), sizeof(spvals));
    Array sparams(std::move(spbuf), {8}, mx::int32);

    if (use_wide_single_tg) {
        const int wide_tg = capture_enabled ? 1024 : indexer_select_threads;
        auto res = select_kernel({std::move(bk_cont), std::move(vis_arr), std::move(sparams)},
                                 {{c_lanes, max_words}, {c_lanes, topk_blocks}},
                                 {mx::uint32, mx::int32},
                                 {wide_tg, c_lanes, 1}, {wide_tg, 1, 1},
                                 {{"TG", wide_tg}, {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}},
                                 std::nullopt, false, {});
        return {std::move(res[0]), std::move(res[1])};
    }

    const int seg_tg = (capture_enabled || refine_bin) ? 512 : 256;
    const int max_seg_len = (((max_blocks + num_segs - 1) / num_segs) + seg_tg - 1) & ~(seg_tg - 1);
    const bool hist1_u16 = refine_bin && (max_seg_len <= 65535);
    const mx::Dtype hist1_dtype = hist1_u16 ? mx::uint16 : mx::uint32;
    const int hi_bins = refine_bin ? 512 : 256;
    const std::tuple<int, int, int> grid{num_segs * seg_tg, c_lanes, 1};
    const std::tuple<int, int, int> tg{seg_tg, 1, 1};
    const mx::Shape hist_shape{c_lanes, num_segs, hi_bins};
    const mx::Shape hist2_shape{c_lanes, num_segs, 256};

    Array part_hist = cand_seg_hist_hi_kernel(
        {bk_cont, vis_arr, sparams}, {hist_shape}, {hist1_dtype}, grid, tg,
        {{"TG", seg_tg}, {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}, {"H", hist1_dtype}},
        std::nullopt, false, {})[0];
    Array part_hist2 = cand_seg_hist_lo_kernel(
        {bk_cont, vis_arr, part_hist, sparams}, {hist2_shape}, {mx::uint32}, grid, tg,
        {{"TG", seg_tg}, {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}, {"H", hist1_dtype}},
        std::nullopt, false, {})[0];
    auto res = cand_seg_emit_kernel(
        {std::move(bk_cont), std::move(vis_arr), std::move(part_hist), std::move(part_hist2), std::move(sparams)},
        {{c_lanes, max_words}, {c_lanes, topk_blocks}},
        {mx::uint32, mx::int32}, grid, tg,
        {{"TG", seg_tg}, {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}, {"H", hist1_dtype}},
        std::nullopt, false, {});
    return {std::move(res[0]), std::move(res[1])};
}

// Batched multi-slab ragged NAX indexer + histogram Top-K for single-row and mixed multi-row
// decode cohorts. Each expanded row keeps its own single-row split-K NAX order (0-ULP).
inline CohortGlobalSelection attention_select_globals_ragged_cohort_batched(
    const Array* iq_rot,
    const Array* iw,
    const std::vector<int>& starts,
    const std::vector<int>& lengths,
    int layer,
    const std::vector<Session*>& sessions,
    std::vector<LaneSharedAttn>& shared_attns,
    bool shard_prefill,
    std::vector<Array>* profile_roots = nullptr) {
    const Config& cfg = sessions.front()->config;
    const int width = static_cast<int>(sessions.size());
    const int ratio = cfg.compress_ratio(layer);
    const bool is_index_src = (ratio > 0 && cfg.is_index_source(layer));
    const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
    const bool all_single = std::all_of(lengths.begin(), lengths.end(), [](int len) { return len == 1; });
    const auto valid_block_row = [&cfg](const Array& blocks) {
        return blocks.ndim() == 2 && blocks.shape(0) == 1 &&
               blocks.shape(1) == cfg.candidate_topk_blocks && blocks.dtype() == mx::int32;
    };

    int total_rows = 0;
    std::vector<int> lane_row_offsets(static_cast<size_t>(width), 0);
    for (int i = 0; i < width; ++i) {
        const auto lane = static_cast<size_t>(i);
        lane_row_offsets[lane] = total_rows;
        total_rows += lengths[lane];
        if (is_index_src && uses_cands && lengths[lane] == 1) {
            auto& blocks = shared_attns[lane].cand_blocks;
            // The single-row fallback also reads this optional directly.
            if (blocks && !valid_block_row(*blocks)) blocks.reset();
        }
    }

    const int owner_idx = ratio > 0 ? cfg.kv_source_index(layer) : -1;
    const bool nax_ok = iq_rot && iw && !stock_indexer_control() &&
                        indexer_nax_route(iq_rot->dtype(), cfg.index_n_heads, cfg.index_head_dim,
                                          cfg.index_k_group_size);
    const Array* batch_mask = nullptr;
    const Array* batch_blocks = nullptr;
    if (is_index_src && uses_cands && shared_attns.front().cand_mask_batched) {
        batch_mask = &*shared_attns.front().cand_mask_batched;
        const auto& first_blocks = shared_attns.front().cand_blocks_batched;
        batch_blocks = first_blocks ? &*first_blocks : nullptr;
        bool direct = nax_ok && cfg.index_topk > 0 && batch_mask->shape(0) == total_rows;
        for (size_t lane = 0; direct && lane < sessions.size(); ++lane) {
            const auto& shared = shared_attns[lane];
            const int min_vis = (starts[lane] + 1) / ratio;
            const int max_vis = (starts[lane] + lengths[lane]) / ratio;
            const auto& pool = sessions[lane]->global_pools[static_cast<size_t>(owner_idx)];
            direct = shared.cand_mask_batched && shared.cand_mask_batched->id() == batch_mask->id() &&
                     shared.cand_batched_row == lane_row_offsets[lane] &&
                     shared.cand_blocks_batched.has_value() == (batch_blocks != nullptr) &&
                     (!batch_blocks || shared.cand_blocks_batched->id() == batch_blocks->id()) &&
                     min_vis >= 256 && pool.page_ptr(0) != nullptr &&
                     batch_mask->shape(1) >= (max_vis + cfg.candidate_block_size * 32 - 1) /
                                                 (cfg.candidate_block_size * 32) &&
                     (lengths[lane] != 1 || !shard_prefill ||
                      !use_sharded_indexer(1, min_vis, cfg.index_topk) ||
                      (batch_blocks && use_compact_cone(cfg, min_vis)));
        }
        if (!direct) {
            for (size_t lane = 0; lane < sessions.size(); ++lane) {
                auto& shared = shared_attns[lane];
                if (!shared.cand_mask_batched) continue;
                const auto& mask = *shared.cand_mask_batched;
                shared.cand_by_row.clear();
                shared.cand_blocks_by_row.clear();
                for (int r = 0; r < lengths[lane]; ++r) {
                    const int row = shared.cand_batched_row + r;
                    const int vis = (starts[lane] + r + 1) / ratio;
                    const int words = (vis + cfg.candidate_block_size * 32 - 1) /
                                      (cfg.candidate_block_size * 32);
                    auto mask_row = mx::slice(mask, {row, 0}, {row + 1, words});
                    std::optional<Array> blocks_row;
                    if (shared.cand_blocks_batched && use_compact_cone(cfg, vis)) {
                        blocks_row = mx::slice(*shared.cand_blocks_batched, {row, 0},
                                               {row + 1, cfg.candidate_topk_blocks});
                    }
                    if (lengths[lane] == 1) {
                        shared.cand_mask = std::move(mask_row);
                        shared.cand_blocks = std::move(blocks_row);
                    } else {
                        shared.cand_by_row.push_back(std::move(mask_row));
                        shared.cand_blocks_by_row.push_back(
                            blocks_row ? std::move(*blocks_row) : make_host_zero_int32_1x1());
                    }
                }
                shared.cand_mask_batched.reset();
                shared.cand_blocks_batched.reset();
                shared.cand_batched_row = -1;
            }
            batch_mask = nullptr;
            batch_blocks = nullptr;
        }
    }

    if (all_single && (!is_index_src || !iq_rot || !iw || stock_indexer_control() ||
                       !indexer_nax_route(iq_rot->dtype(), cfg.index_n_heads, cfg.index_head_dim,
                                          cfg.index_k_group_size))) {
        return attention_select_globals_single_row_cohort(
            iq_rot, iw, starts, layer, sessions, shared_attns, shard_prefill, profile_roots);
    }

    std::optional<Array> shared_dummy_global;
    std::optional<Array> shared_dummy_topk;
    auto dummy_global_buf = [&]() -> const Array& {
        if (!shared_dummy_global) {
            shared_dummy_global = make_host_zero_uint8(1, cfg.packed_global_kv_bytes_per_row());
        }
        return *shared_dummy_global;
    };
    auto dummy_topk_buf = [&]() -> const Array& {
        if (!shared_dummy_topk) {
            shared_dummy_topk = mx::reshape(make_host_filled_int32(1, -1), {1, 1});
        }
        return *shared_dummy_topk;
    };

    if (ratio <= 0) {
        CohortGlobalSelection out;
        out.lanes.reserve(static_cast<size_t>(total_rows));
        for (int r = 0; r < total_rows; ++r) {
            out.lanes.emplace_back(dummy_global_buf(), dummy_topk_buf(), false);
        }
        return out;
    }

    if (!is_index_src) {
        CohortGlobalSelection out;
        out.lanes.reserve(static_cast<size_t>(total_rows));
        for (int i = 0; i < width; ++i) {
            const auto& session = *sessions[static_cast<size_t>(i)];
            const auto& shared = shared_attns[static_cast<size_t>(i)];
            const int len = lengths[static_cast<size_t>(i)];
            const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
            for (int r = 0; r < len; ++r) {
                const int vis_r = (starts[static_cast<size_t>(i)] + r + 1) / ratio;
                bool has_global = false;
                Array topk_arg = dummy_topk_buf();
                if (len == 1) {
                    has_global = (vis_r > 0 && shared.topk_idxs.has_value());
                    if (has_global) topk_arg = *shared.topk_idxs;
                } else {
                    has_global = (vis_r > 0 && r < static_cast<int>(shared.topk_by_row.size()));
                    if (has_global) topk_arg = shared.topk_by_row[static_cast<size_t>(r)];
                }
                Array global_main = has_global ? pool.main_slab_bytes(vis_r) : dummy_global_buf();
                out.lanes.emplace_back(std::move(global_main), std::move(topk_arg), has_global);
            }
        }
        if (total_rows > 0 && width > 0 && shared_attns[0].topk_batched.has_value() &&
            shared_attns[0].topk_batched->shape(0) == total_rows) {
            const auto ref_id = shared_attns[0].topk_batched->id();
            bool all_match = true;
            for (int i = 0; i < width; ++i) {
                const auto& shared = shared_attns[static_cast<size_t>(i)];
                const int row0 = lane_row_offsets[static_cast<size_t>(i)];
                if (!shared.topk_batched.has_value() || shared.topk_batched->id() != ref_id ||
                    shared.topk_batched_row != row0) {
                    all_match = false;
                    break;
                }
                for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r) {
                    if (!std::get<2>(out.lanes[static_cast<size_t>(row0 + r)])) {
                        all_match = false;
                        break;
                    }
                }
                if (!all_match) break;
            }
            if (all_match) out.batched_topk = *shared_attns[0].topk_batched;
        }
        return out;
    }

    const bool is_cand_src = (layer == cfg.candidate_source_layer);
    const int idx_stride = cfg.packed_index_k_bytes_per_row();
    // Set VESPERFORGE_DSV41_COHORT_CAND_DIRECT=0 to use per-row candidates.
    const char* direct_control = is_cand_src && width > 1
                                     ? std::getenv("VESPERFORGE_DSV41_COHORT_CAND_DIRECT")
                                     : nullptr;
    const bool cand_block_ok = !is_cand_src || (cfg.candidate_topk_blocks > 0 &&
                                                (cfg.candidate_block_size == 8 || cfg.candidate_block_size == 4));
    bool publish_batch = direct_control == nullptr || std::strcmp(direct_control, "0") != 0;
    publish_batch = publish_batch && is_cand_src && width > 1 &&
                    nax_ok && cfg.index_topk > 0 && cand_block_ok;
    for (size_t lane = 0; publish_batch && lane < sessions.size(); ++lane) {
        const auto& pool = sessions[lane]->global_pools[static_cast<size_t>(owner_idx)];
        publish_batch = (starts[lane] + 1) / ratio >= 256 && pool.page_ptr(0) != nullptr;
    }

    std::vector<std::optional<std::tuple<Array, Array, bool>>> slots(static_cast<size_t>(total_rows));

    struct EligibleRow {
        int row_idx = 0;
        int lane = 0;
        int local_r = 0;
        int lane_len = 1;
        int vis_len = 0;
        const GlobalKvSlab* slab = nullptr;
        const Array* compact_blocks = nullptr;
    };
    std::vector<EligibleRow> eligible;
    eligible.reserve(static_cast<size_t>(total_rows));
    int max_vis_eligible = 0;

    for (int i = 0; i < width; ++i) {
        const auto& session = *sessions[static_cast<size_t>(i)];
        auto& shared = shared_attns[static_cast<size_t>(i)];
        const int len = lengths[static_cast<size_t>(i)];
        const int row0 = lane_row_offsets[static_cast<size_t>(i)];
        const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
        const GlobalKvSlab* slab = pool.page_ptr(0);

        if (is_cand_src) {
            shared.cand_mask_batched.reset();
            shared.cand_blocks_batched.reset();
            shared.cand_batched_row = -1;
        }
        if (len > 1) {
            shared.topk_by_row.assign(static_cast<size_t>(len), dummy_topk_buf());
            shared.topk_batched.reset();
            shared.topk_batched_row = -1;
            if (is_cand_src) {
                shared.cand_by_row.clear();
                shared.cand_blocks_by_row.clear();
                if (!publish_batch) {
                    shared.cand_by_row.assign(static_cast<size_t>(len), make_host_zero_uint32_1x1());
                    shared.cand_blocks_by_row.assign(static_cast<size_t>(len), make_host_zero_int32_1x1());
                }
            }
        }

        for (int r = 0; r < len; ++r) {
            const int row_idx = row0 + r;
            const int pos_r = starts[static_cast<size_t>(i)] + r;
            const int vis_r = (pos_r + 1) / ratio;

            const Array* cm_ptr = batch_mask;
            if (uses_cands && !batch_mask) {
                if (len == 1 && shared.cand_mask.has_value()) {
                    cm_ptr = &*shared.cand_mask;
                } else if (len > 1 && r < static_cast<int>(shared.cand_by_row.size())) {
                    cm_ptr = &shared.cand_by_row[static_cast<size_t>(r)];
                }
            }
            const int req_mask_words = (uses_cands && vis_r > 0)
                                           ? ((vis_r + cfg.candidate_block_size * 32 - 1) /
                                              (cfg.candidate_block_size * 32))
                                           : 0;
            const bool has_cm = cm_ptr != nullptr && cm_ptr->ndim() == 2 && cm_ptr->shape(1) >= req_mask_words;
            if (uses_cands && vis_r > 0 && !has_cm) {
                throw std::logic_error("dsv41 ragged cohort missing or short candidate bitmask");
            }
            const Array* cb_ptr = nullptr;
            if (uses_cands && has_cm && use_compact_cone(cfg, vis_r)) {
                if (batch_mask) {
                    cb_ptr = batch_blocks;
                } else if (len == 1 && shared.cand_blocks) {
                    cb_ptr = &*shared.cand_blocks;
                } else if (len > 1 && r < static_cast<int>(shared.cand_blocks_by_row.size()) &&
                           valid_block_row(shared.cand_blocks_by_row[static_cast<size_t>(r)])) {
                    cb_ptr = &shared.cand_blocks_by_row[static_cast<size_t>(r)];
                }
            }
            const bool sharded = (len == 1) && !is_cand_src && shard_prefill &&
                                 use_sharded_indexer(1, vis_r, cfg.index_topk);
            // Compact chunks budget candidate slots independently of the visible length.
            const bool ok = nax_ok && cfg.index_topk > 0 && cand_block_ok &&
                            vis_r >= 256 && slab != nullptr &&
                            (cb_ptr || !sharded);
            if (ok) {
                eligible.push_back({row_idx, i, r, len, vis_r, slab, cb_ptr});
                max_vis_eligible = std::max(max_vis_eligible, vis_r);
                continue;
            }

            if (len == 1) {
                std::optional<Array> iq_row, iw_row;
                if (iq_rot && iw && vis_r > 0) {
                    iq_row = mx::slice(*iq_rot, {row_idx, 0, 0}, {row_idx + 1, cfg.index_n_heads, cfg.index_head_dim});
                    iw_row = mx::slice(*iw, {row_idx, 0}, {row_idx + 1, cfg.index_n_heads});
                }
                slots[static_cast<size_t>(row_idx)] = attention_select_globals(
                    iq_row ? &*iq_row : nullptr, iw_row ? &*iw_row : nullptr, pos_r, 1, layer,
                    session, shared, shard_prefill, profile_roots);
                if (!std::get<2>(*slots[static_cast<size_t>(row_idx)])) {
                    std::get<0>(*slots[static_cast<size_t>(row_idx)]) = dummy_global_buf();
                    std::get<1>(*slots[static_cast<size_t>(row_idx)]) = dummy_topk_buf();
                }
            } else if (vis_r == 0 || !iq_rot || !iw) {
                shared.topk_by_row[static_cast<size_t>(r)] = dummy_topk_buf();
                slots[static_cast<size_t>(row_idx)].emplace(dummy_global_buf(), dummy_topk_buf(), false);
            } else {
                auto iq_r = mx::slice(*iq_rot, {row_idx, 0, 0}, {row_idx + 1, cfg.index_n_heads, cfg.index_head_dim});
                auto iw_r = mx::slice(*iw, {row_idx, 0}, {row_idx + 1, cfg.index_n_heads});
                Array idx_k_r = pool.index_view(vis_r);
                if (cb_ptr) {
                    shared.topk_by_row[static_cast<size_t>(r)] = select_cone_index_gpu(
                        iq_r, iw_r, idx_k_r, *cb_ptr,
                        shared.cand_by_row[static_cast<size_t>(r)], pos_r, ratio,
                        cfg.index_k_group_size, cfg.index_topk);
                } else {
                    const Array cm_r = has_cm ? shared.cand_by_row[static_cast<size_t>(r)]
                                              : make_host_zero_uint32_1x1();
                    const int cand_words_r = has_cm ? cm_r.shape(1) : 1;
                    auto [sc_r, keys_r] = indexer_score_and_keys_gpu(
                        iq_r, iw_r, idx_k_r, cm_r, pos_r, ratio, cfg.candidate_block_size,
                        cand_words_r, uses_cands, cfg.index_k_group_size, nullptr);
                    if (is_cand_src) {
                        const int num_blocks_r = (vis_r + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        auto [b_sc, b_keys] = block_scores_and_keys_gpu(
                            sc_r, pos_r, ratio, cfg.candidate_block_size);
                        const int k_blk = std::min(cfg.candidate_topk_blocks, num_blocks_r);
                        Array top_b = (k_blk < num_blocks_r)
                                          ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}),
                                                       mx::int32)
                                          : mx::broadcast_to(mx::expand_dims(mx::arange(0, num_blocks_r, mx::int32), 0),
                                                             {1, num_blocks_r});
                        shared.cand_by_row[static_cast<size_t>(r)] =
                            pack_candidate_bitmask_gpu(top_b, b_sc, num_blocks_r);
                        shared.cand_blocks_by_row[static_cast<size_t>(r)] =
                            use_compact_cone(cfg, vis_r) ? mx::sort(top_b, -1) : make_host_zero_int32_1x1();
                    }
                    shared.topk_by_row[static_cast<size_t>(r)] = select_topk_gpu(sc_r, keys_r, cfg.index_topk);
                }
                Array topk_arg = shared.topk_by_row[static_cast<size_t>(r)];
                if (active_profile) {
                    if (is_cand_src) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           shared.cand_by_row[static_cast<size_t>(r)],
                                           shared.cand_blocks_by_row[static_cast<size_t>(r)]);
                    } else {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg);
                    }
                }
                slots[static_cast<size_t>(row_idx)].emplace(pool.main_slab_bytes(vis_r), std::move(topk_arg), true);
            }
        }
    }

    std::optional<Array> batched_topk_out;
    if (!eligible.empty()) {
        const int topk_k = std::min(cfg.index_topk, max_vis_eligible);
        const bool all_eligible = static_cast<int>(eligible.size()) == total_rows;
        const int global_mask_words = publish_batch
            ? 1 + (max_vis_eligible - 1) / cfg.candidate_block_size / 32
            : 0;
        std::vector<Array> mask_chunks;
        std::vector<std::optional<Array>> candidate_block_chunks;
        Array iq_cont = mx::contiguous(*iq_rot);
        Array iw_cont = mx::contiguous(*iw);
        std::optional<Array> zero_mask;
        auto zero_mask_buf = [&]() -> const Array& {
            if (!zero_mask) {
                zero_mask = make_host_zero_uint32_1x1();
            }
            return *zero_mask;
        };

        std::vector<Array> chunk_keys_list;
        std::vector<Array> chunk_blocks_list;
        bool any_compact_chunk = false;
        std::vector<int32_t> topk_chunk_ids;
        std::vector<int32_t> topk_local_rows;
        std::vector<int32_t> topk_vis_lens;
        std::vector<int32_t> topk_max_kns;
        topk_chunk_ids.reserve(eligible.size());
        topk_local_rows.reserve(eligible.size());
        topk_vis_lens.reserve(eligible.size());
        topk_max_kns.reserve(eligible.size());

        std::vector<IndexerCohortChunkItem> chunk_items;
        chunk_items.reserve(eligible.size());
        for (const auto& e : eligible) {
            chunk_items.push_back({e.slab, e.vis_len, e.compact_blocks != nullptr});
        }
        const int compact_slots = cfg.candidate_topk_blocks * cfg.candidate_block_size;

        size_t pos = 0;
        while (pos < eligible.size()) {
            std::vector<Array> uniq_slabs;
            std::unordered_map<const GlobalKvSlab*, int32_t> slab_map;
            std::vector<int32_t> vis_lens;
            std::vector<int32_t> slab_ids;
            std::vector<int32_t> src_rows;
            std::vector<size_t> chunk_elig_indices;
            std::vector<Array> block_rows;
            const bool compact = eligible[pos].compact_blocks != nullptr;
            int chunk_max_kn = compact ? compact_slots : 0;

            const size_t end = indexer_cohort_next_chunk_end(chunk_items, pos, compact_slots, width == 1);
            for (size_t idx = pos; idx < end; ++idx) {
                const auto& e = eligible[idx];
                int32_t sid = 0;
                if (auto it = slab_map.find(e.slab); it != slab_map.end()) {
                    sid = it->second;
                } else {
                    sid = static_cast<int32_t>(uniq_slabs.size());
                    slab_map.emplace(e.slab, sid);
                    uniq_slabs.push_back(e.slab->index_bytes);
                }
                if (!compact) {
                    chunk_max_kn = std::max(chunk_max_kn, e.vis_len);
                }
                vis_lens.push_back(e.vis_len);
                slab_ids.push_back(sid);
                src_rows.push_back(e.row_idx);
                chunk_elig_indices.push_back(idx);
                if (compact && !batch_mask) block_rows.push_back(*e.compact_blocks);
            }

            const int c_lanes = static_cast<int>(chunk_elig_indices.size());
            int max_mask_words = 1;
            Array cm_chunk = zero_mask_buf();
            const auto candidate_slice = [&](const Array& batch) {
                const int first = eligible[pos].row_idx;
                return c_lanes == batch.shape(0) ? batch
                    : mx::slice(batch, {first, 0}, {first + c_lanes, batch.shape(1)});
            };
            if (batch_mask) {
                cm_chunk = candidate_slice(*batch_mask);
                max_mask_words = cm_chunk.shape(1);
            } else if (uses_cands) {
                auto get_cm = [&](size_t eidx) -> const Array& {
                    const auto& e = eligible[eidx];
                    const auto& shared = shared_attns[static_cast<size_t>(e.lane)];
                    return (e.lane_len == 1) ? *shared.cand_mask
                                             : shared.cand_by_row[static_cast<size_t>(e.local_r)];
                };
                for (size_t eidx : chunk_elig_indices) {
                    max_mask_words = std::max(max_mask_words, get_cm(eidx).shape(1));
                }
                if (c_lanes == 1) {
                    cm_chunk = get_cm(chunk_elig_indices[0]);
                } else {
                    std::vector<Array> rows;
                    rows.reserve(static_cast<size_t>(c_lanes));
                    for (size_t eidx : chunk_elig_indices) {
                        const Array& cm = get_cm(eidx);
                        const int w = cm.shape(1);
                        rows.push_back(w == max_mask_words
                                           ? cm
                                           : mx::pad(cm, {0, 1}, {0, 0}, {0, max_mask_words - w}));
                    }
                    cm_chunk = mx::concatenate(rows, 0);
                }
            }

            // Layer 20 guarantees sorted, unique block IDs in [0, num_blocks) for each row.
            // Keep every compact slot, including masked and causal padding.
            // The histogram emits global IDs in slot order even when fewer than k survive.
            std::optional<Array> blocks_chunk;
            if (compact) {
                blocks_chunk = batch_blocks ? candidate_slice(*batch_blocks)
                    : block_rows.size() == 1 ? block_rows.front() : mx::concatenate(block_rows, 0);
            }
            std::vector<Array> scored = is_cand_src
                ? indexer_score_nax_cohort_chunk_gpu<true>(
                      iq_cont, iw_cont, cm_chunk, uniq_slabs, vis_lens, slab_ids, src_rows,
                      chunk_max_kn, uses_cands, cfg.candidate_block_size, max_mask_words,
                      idx_stride, cfg.index_k_group_size)
                : indexer_score_nax_cohort_chunk_gpu<false>(
                      iq_cont, iw_cont, cm_chunk, uniq_slabs, vis_lens, slab_ids, src_rows,
                      chunk_max_kn, uses_cands, cfg.candidate_block_size, max_mask_words,
                      idx_stride, cfg.index_k_group_size, blocks_chunk ? &*blocks_chunk : nullptr);

            if (is_cand_src) {
                const Array& block_keys_chunk = scored[1];
                bool needs_topk_blocks = false;
                for (int32_t v : vis_lens) {
                    const int nb = (v + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                    if (nb > cfg.candidate_topk_blocks) {
                        needs_topk_blocks = true;
                        break;
                    }
                }
                if (publish_batch) {
                    if (needs_topk_blocks) {
                        auto [mask, blocks] = cohort_cand_mask_topk_gpu(
                            block_keys_chunk, vis_lens, cfg.candidate_block_size,
                            cfg.candidate_topk_blocks, global_mask_words);
                        mask_chunks.push_back(std::move(mask));
                        candidate_block_chunks.emplace_back(std::move(blocks));
                    } else {
                        mask_chunks.push_back(cohort_cand_mask_all_blocks_gpu(
                            block_keys_chunk, vis_lens, cfg.candidate_block_size, global_mask_words));
                        candidate_block_chunks.emplace_back();
                    }
                } else if (!needs_topk_blocks) {
                    Array mask_chunk = cohort_cand_mask_all_blocks_gpu(
                        block_keys_chunk, vis_lens, cfg.candidate_block_size);
                    for (int l = 0; l < c_lanes; ++l) {
                        const auto& e = eligible[chunk_elig_indices[static_cast<size_t>(l)]];
                        auto& shared = shared_attns[static_cast<size_t>(e.lane)];
                        const int nb = (e.vis_len + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        const int mw = (nb + 31) / 32;
                        Array m_row = mx::slice(mask_chunk, {l, 0}, {l + 1, mw});
                        if (e.lane_len == 1) {
                            shared.cand_mask = std::move(m_row);
                            shared.cand_blocks.reset();
                        } else {
                            shared.cand_by_row[static_cast<size_t>(e.local_r)] = std::move(m_row);
                            shared.cand_blocks_by_row[static_cast<size_t>(e.local_r)] = make_host_zero_int32_1x1();
                        }
                    }
                } else {
                    auto [mask_chunk, cand_blocks_chunk] = cohort_cand_mask_topk_gpu(
                        block_keys_chunk, vis_lens, cfg.candidate_block_size, cfg.candidate_topk_blocks);
                    for (int l = 0; l < c_lanes; ++l) {
                        const auto& e = eligible[chunk_elig_indices[static_cast<size_t>(l)]];
                        auto& shared = shared_attns[static_cast<size_t>(e.lane)];
                        const int nb = (e.vis_len + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        const int mw = (nb + 31) / 32;
                        Array m_row = mx::slice(mask_chunk, {l, 0}, {l + 1, mw});
                        if (e.lane_len == 1) {
                            shared.cand_mask = std::move(m_row);
                            if (use_compact_cone(cfg, e.vis_len)) {
                                shared.cand_blocks = mx::slice(cand_blocks_chunk, {l, 0},
                                                               {l + 1, cfg.candidate_topk_blocks});
                            } else {
                                shared.cand_blocks.reset();
                            }
                        } else {
                            shared.cand_by_row[static_cast<size_t>(e.local_r)] = std::move(m_row);
                            shared.cand_blocks_by_row[static_cast<size_t>(e.local_r)] =
                                use_compact_cone(cfg, e.vis_len)
                                    ? mx::slice(cand_blocks_chunk, {l, 0}, {l + 1, cfg.candidate_topk_blocks})
                                    : make_host_zero_int32_1x1();
                        }
                    }
                }
            }

            const int32_t cid = static_cast<int32_t>(chunk_keys_list.size());
            chunk_keys_list.push_back(std::move(scored[0]));
            if (compact) {
                any_compact_chunk = true;
                chunk_blocks_list.push_back(std::move(*blocks_chunk));
            } else {
                chunk_blocks_list.push_back(make_host_zero_int32_1x1());
            }
            for (int l = 0; l < c_lanes; ++l) {
                topk_chunk_ids.push_back(cid);
                topk_local_rows.push_back(l);
                topk_vis_lens.push_back(compact ? chunk_max_kn : vis_lens[static_cast<size_t>(l)]);
                topk_max_kns.push_back(chunk_max_kn);
            }
            pos = end;
        }

        if (publish_batch) {
            std::vector<Array> blocks;
            if (std::any_of(candidate_block_chunks.begin(), candidate_block_chunks.end(),
                            [](const auto& chunk) { return chunk.has_value(); })) {
                for (size_t c = 0; c < mask_chunks.size(); ++c) {
                    auto& cb = candidate_block_chunks[c];
                    blocks.push_back(cb ? std::move(*cb) :
                        mx::full({mask_chunks[c].shape(0), cfg.candidate_topk_blocks}, -1, mx::int32));
                }
            }
            const Array mask = mask_chunks.size() == 1 ? mask_chunks.front() : mx::concatenate(mask_chunks, 0);
            const auto compact = blocks.empty() ? std::optional<Array>{}
                : std::optional<Array>{blocks.size() == 1 ? blocks.front() : mx::concatenate(blocks, 0)};
            for (size_t lane = 0; lane < sessions.size(); ++lane) {
                auto& shared = shared_attns[lane];
                shared.cand_mask_batched = mask;
                shared.cand_blocks_batched = compact;
                shared.cand_batched_row = lane_row_offsets[lane];
            }
        }

        Array all_topk = any_compact_chunk
            ? indexer_topk_ragged_hist_chunks_gpu(
                  chunk_keys_list, topk_chunk_ids, topk_local_rows,
                  topk_vis_lens, topk_max_kns, topk_k, chunk_blocks_list, cfg.candidate_block_size)
            : indexer_topk_ragged_hist_chunks_gpu(
                  chunk_keys_list, topk_chunk_ids, topk_local_rows,
                  topk_vis_lens, topk_max_kns, topk_k);

        for (size_t ei = 0; ei < eligible.size(); ++ei) {
            const auto& e = eligible[ei];
            const int k_w = std::min(e.vis_len, topk_k);
            auto& shared = shared_attns[static_cast<size_t>(e.lane)];
            Array row_topk = mx::slice(all_topk, {static_cast<int>(ei), 0}, {static_cast<int>(ei) + 1, k_w});
            if (e.lane_len == 1) {
                shared.topk_idxs = std::move(row_topk);
                if (!all_eligible) {
                    shared.topk_batched.reset();
                    shared.topk_batched_row = -1;
                }
            } else {
                shared.topk_by_row[static_cast<size_t>(e.local_r)] = std::move(row_topk);
            }
        }

        if (all_eligible) {
            for (int i = 0; i < width; ++i) {
                auto& shared = shared_attns[static_cast<size_t>(i)];
                shared.topk_batched = all_topk;
                shared.topk_batched_row = lane_row_offsets[static_cast<size_t>(i)];
            }
            batched_topk_out = std::move(all_topk);
        }

        for (const auto& e : eligible) {
            const auto& session = *sessions[static_cast<size_t>(e.lane)];
            auto& shared = shared_attns[static_cast<size_t>(e.lane)];
            Array global_main = session.global_pools[static_cast<size_t>(owner_idx)].main_slab_bytes(e.vis_len);
            Array topk_arg = (e.lane_len == 1) ? *shared.topk_idxs
                                               : shared.topk_by_row[static_cast<size_t>(e.local_r)];
            if (active_profile) {
                if (is_cand_src) {
                    if (publish_batch) {
                        if (shared.cand_blocks_batched) {
                            profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                               *shared.cand_mask_batched, *shared.cand_blocks_batched);
                        } else {
                            profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                               *shared.cand_mask_batched);
                        }
                    } else if (e.lane_len == 1 && shared.cand_mask) {
                        if (shared.cand_blocks) {
                            profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                               *shared.cand_mask, *shared.cand_blocks);
                        } else {
                            profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                               *shared.cand_mask);
                        }
                    } else if (e.lane_len > 1) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           shared.cand_by_row[static_cast<size_t>(e.local_r)],
                                           shared.cand_blocks_by_row[static_cast<size_t>(e.local_r)]);
                    }
                } else {
                    profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg);
                }
            }
            slots[static_cast<size_t>(e.row_idx)].emplace(std::move(global_main), std::move(topk_arg), true);
        }
    }

    CohortGlobalSelection result;
    result.lanes.reserve(static_cast<size_t>(total_rows));
    for (auto& slot : slots) {
        result.lanes.push_back(std::move(*slot));
    }
    result.batched_topk = std::move(batched_topk_out);
    return result;
}

// Batched multi-slab ragged NAX indexer + histogram Top-K for single-row decode cohorts.
inline CohortGlobalSelection attention_select_globals_single_row_cohort_batched(
    const Array* iq_rot,
    const Array* iw,
    const std::vector<int>& starts,
    int layer,
    const std::vector<Session*>& sessions,
    std::vector<LaneSharedAttn>& shared_attns,
    bool shard_prefill,
    std::vector<Array>* profile_roots = nullptr) {
    return attention_select_globals_ragged_cohort_batched(
        iq_rot, iw, starts, std::vector<int>(sessions.size(), 1), layer,
        sessions, shared_attns, shard_prefill, profile_roots);
}

}  // namespace vf::dsv41
