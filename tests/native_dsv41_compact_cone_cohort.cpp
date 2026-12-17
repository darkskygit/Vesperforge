// DeepSeek-V4.1 compact candidate cone parity and cold-memory indexer benchmark.
//
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_dsv41_compact_cone_cohort.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_compact_cone_cohort
//   /tmp/native_dsv41_compact_cone_cohort
//   /tmp/native_dsv41_compact_cone_cohort --bench

#include "dsv41_indexer_cohort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mx = mlx::core;
using namespace vf::dsv41;

namespace {

constexpr int kBlockSize = 8;
constexpr int kBlocks = 2048;
constexpr int kHeads = 32;
constexpr int kDim = 128;
constexpr int kGroup = 32;
constexpr int kTopk = 512;
constexpr std::array<int, 4> kLayers{24, 28, 32, 36};

enum class Path { row, mask, gather, fused };

struct Fixture {
    Config cfg = Config::production_40();
    std::vector<int> lengths;
    std::vector<int> starts;
    std::vector<Session> sessions;
    std::vector<Session*> lanes;
    std::vector<LaneSharedAttn> shared;
    std::vector<Array> iq, iw;

    Fixture(int visible, std::vector<int> lengths_in, bool share_slabs, bool edges, int layers,
            std::span<const int> visible_by_lane = {})
        : lengths(std::move(lengths_in)), shared(lengths.size()) {
        const int width = static_cast<int>(lengths.size());
        const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
        const int owner = cfg.kv_source_index(kLayers.front());
        cfg.index_topk = kTopk;
        const int max_visible = visible_by_lane.empty()
                                    ? visible + (edges ? std::min(width - 1, 6) : 0)
                                    : *std::max_element(visible_by_lane.begin(), visible_by_lane.end());
        cfg.max_position_embeddings = std::max(cfg.max_position_embeddings,
                                               max_visible + int(share_slabs && edges));
        sessions.reserve(lengths.size());
        for (int lane = 0; lane < width; ++lane) {
            const int n = lengths[lane];
            const int end = visible_by_lane.empty() ? visible + (edges ? lane % 7 : 0) : visible_by_lane[lane];
            const int start = end - n;
            starts.push_back(start);
            sessions.emplace_back(cfg);
            auto& pool = sessions.back().global_pools[owner];
            if (share_slabs && lane % 2 == 1) {
                pool = sessions[lane - 1].global_pools[owner];
            } else {
                const int size = end + int(share_slabs && lane + 1 < width && edges);
                auto raw = mx::random::uniform(-0.75f, 0.75f, {size, kDim}, mx::float32,
                                               mx::random::key(91 + lane));
                auto packed = quant::pack_fp4_ue8m0_gpu(mx::astype(raw, mx::bfloat16), kGroup);
                auto main = mx::zeros({size, cfg.packed_global_kv_bytes_per_row()}, mx::uint8);
                pool.append_gpu(main, packed);
                mx::eval(pool.index_view(size), pool.main_view(size));
            }
            for (int r = 0; r < n; ++r) {
                const int vis = start + r + 1;
                const int num_blocks = (vis + kBlockSize - 1) / kBlockSize;
                const int num_candidates = std::min(kBlocks, num_blocks);
                const int phase = edges ? (lane + r) % 2 : (lane + r) % 7;
                std::vector<int32_t> blocks;
                std::vector<uint32_t> mask((num_blocks + 31) / 32);
                for (int b = 0; b < num_candidates; ++b) {
                    const int chosen = b + (b * (num_blocks - num_candidates) + phase) /
                                               std::max(1, num_candidates - 1);
                    blocks.push_back(chosen);
                    // Sparse rows also exercise the position of the -1 slots when fewer than k survive.
                    if (!edges || (lane + r) % 5 != 0 || b >= num_candidates - 5 || b == 1) {
                        mask[chosen / 32] |= uint32_t{1} << (chosen % 32);
                    }
                }
                auto block_row = Array(blocks.data(), {1, num_candidates}, mx::int32);
                auto mask_row = Array(mask.data(), {1, static_cast<int>(mask.size())}, mx::uint32);
                if (n == 1) {
                    shared[lane].cand_blocks = std::move(block_row);
                    shared[lane].cand_mask = std::move(mask_row);
                } else {
                    shared[lane].cand_blocks_by_row.push_back(std::move(block_row));
                    shared[lane].cand_by_row.push_back(std::move(mask_row));
                }
            }
        }
        for (auto& session : sessions) lanes.push_back(&session);
        for (int l = 0; l < layers; ++l) {
            auto q = mx::random::uniform(-0.75f, 0.75f, {rows, kHeads, kDim}, mx::float32,
                                         mx::random::key(512 + l));
            auto w = mx::random::uniform(-0.125f, 0.25f, {rows, kHeads}, mx::float32,
                                         mx::random::key(820 + l));
            iq.push_back(quant::fp4_ue8m0_bf16_gpu(mx::astype(q, mx::bfloat16), kGroup));
            iw.push_back(mx::astype(w, mx::bfloat16));
            if (edges) {
                for (int row = 1; row < rows; row += 3) {
                    iq.back() = mx::slice_update(iq.back(), mx::zeros({1, kHeads, kDim}, mx::bfloat16),
                                                 {row, 0, 0}, {row + 1, kHeads, kDim});
                }
            }
            mx::eval(iq.back(), iw.back());
        }
    }

    Array select(Path path, int l, bool* published_topk = nullptr) {
        if (path == Path::mask || path == Path::fused) {
            auto lane_shared = shared;
            if (path == Path::mask) {
                // Measure the existing dense-column four-SIMD-group route with the same mask.
                for (auto& lane : lane_shared) {
                    lane.cand_blocks.reset();
                    lane.cand_blocks_by_row.clear();
                }
            }
            auto result = attention_select_globals_ragged_cohort_batched(
                &iq[l], &iw[l], starts, lengths, kLayers[l], lanes, lane_shared, false);
            if (published_topk) *published_topk = result.batched_topk.has_value();
            if (result.batched_topk) return *result.batched_topk;
            std::vector<Array> picks;
            for (const auto& lane : result.lanes) picks.push_back(std::get<1>(lane));
            return mx::concatenate(picks, 0);
        }

        const int owner = cfg.kv_source_index(kLayers[l]);
        std::vector<Array> picks;
        int row = 0;
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            const int n = lengths[lane];
            const auto& pool = sessions[lane].global_pools[owner];
            const auto& sh = shared[lane];
            auto mask = [&](int r) -> const Array& { return n == 1 ? *sh.cand_mask : sh.cand_by_row[r]; };
            auto blocks = [&](int r) -> const Array& {
                return n == 1 ? *sh.cand_blocks : sh.cand_blocks_by_row[r];
            };
            for (int r = 0; r < n;) {
                const int pos = starts[lane] + r;
                const bool compact = use_compact_cone(cfg, pos + 1);
                const int count = path == Path::gather && compact ? n - r : 1;
                auto q = mx::slice(iq[l], {row, 0, 0}, {row + count, kHeads, kDim});
                auto w = mx::slice(iw[l], {row, 0}, {row + count, kHeads});
                auto packed = pool.index_view(pos + count);
                if (compact) {
                    auto ids = blocks(r);
                    auto cm = mask(r);
                    if (count > 1) {
                        const int words = mask(r + count - 1).shape(1);
                        std::vector<Array> id_rows, mask_rows;
                        for (int i = r; i < r + count; ++i) {
                            id_rows.push_back(blocks(i));
                            const auto& m = mask(i);
                            mask_rows.push_back(m.shape(1) == words
                                                    ? m
                                                    : mx::pad(m, {0, 1}, {0, 0}, {0, words - m.shape(1)}));
                        }
                        ids = mx::concatenate(id_rows, 0);
                        cm = mx::concatenate(mask_rows, 0);
                    }
                    picks.push_back(select_cone_index_gpu(q, w, packed, ids, cm, pos, 1, kGroup, kTopk));
                } else {
                    auto [scores, keys] = indexer_score_and_keys_gpu(
                        q, w, packed, mask(r), pos, 1, kBlockSize, mask(r).shape(1), true, kGroup, nullptr);
                    picks.push_back(select_topk_gpu(scores, keys, kTopk));
                }
                r += count;
                row += count;
            }
        }
        return mx::concatenate(picks, 0);
    }
};

void require_exact(const Array& expected, const Array& got, std::string_view label) {
    if (expected.shape() != got.shape()) {
        throw std::runtime_error(std::string(label) + " output shape differs");
    }
    if (!mx::array_equal(expected, got).item<bool>()) {
        auto want = mx::contiguous(expected);
        auto actual = mx::contiguous(got);
        mx::eval(want, actual);
        for (size_t i = 0; i < want.size(); ++i) {
            if (want.data<int32_t>()[i] != actual.data<int32_t>()[i]) {
                throw std::runtime_error(std::string(label) + " row " + std::to_string(i / kTopk) +
                                         " slot " + std::to_string(i % kTopk) + " want " +
                                         std::to_string(want.data<int32_t>()[i]) + " got " +
                                         std::to_string(actual.data<int32_t>()[i]));
            }
        }
        throw std::runtime_error(std::string(label) + " output dtype differs");
    }
}

void test_parity() {
    const std::array<std::vector<int>, 5> shapes{{{1, 4}, {4, 4, 4, 4}, {1, 3, 2, 4},
                                                 std::vector<int>(16, 1), std::vector<int>(32, 1)}};
    for (int visible : {20000, 32768, 65536, 16385, 131072}) {
        for (const auto& lengths : shapes) {
            if (visible == 131072 && lengths.size() != 2) continue;
            Fixture data(visible, lengths, visible == 32768, true, 1);
            auto expected = data.select(Path::row, 0);
            bool published_topk = false;
            auto got = data.select(Path::fused, 0, &published_topk);
            if (!published_topk) throw std::runtime_error("cohort did not publish batched Top-K");
            require_exact(expected, got, "compact cohort");
            require_exact(expected, data.select(Path::gather, 0), "same-slab gather");
            const bool mask_exact = mx::array_equal(expected, data.select(Path::mask, 0)).item<bool>();
            std::printf("parity,W=%zu,R=%d,vis=%d,indices=%zu,mask_exact=%d\n", lengths.size(),
                        got.shape(0), visible, got.size(), mask_exact);
        }
    }
}

void test_long_compact_case(Fixture& data, int layer) {
    const int width = static_cast<int>(data.lanes.size());
    const int owner = data.cfg.kv_source_index(kLayers[layer]);
    const int stride = data.cfg.packed_index_k_bytes_per_row();
    constexpr int slots = kBlocks * kBlockSize;
    std::vector<Array> slabs, blocks, masks;
    std::vector<int32_t> visible, rows;
    int mask_words = 0;
    for (int lane = 0; lane < width; ++lane) {
        slabs.push_back(data.sessions[lane].global_pools[owner].page_ptr(0)->index_bytes);
        blocks.push_back(*data.shared[lane].cand_blocks);
        mask_words = std::max(mask_words, data.shared[lane].cand_mask->shape(1));
        visible.push_back(data.starts[lane] + 1);
        rows.push_back(lane);
    }
    for (const auto& lane : data.shared) {
        const auto& mask = *lane.cand_mask;
        masks.push_back(mask.shape(1) == mask_words
                            ? mask
                            : mx::pad(mask, {0, 1}, {0, 0}, {0, mask_words - mask.shape(1)}));
    }
    const auto compact_blocks = mx::concatenate(blocks, 0);
    auto scored = indexer_score_nax_cohort_chunk_gpu<true>(
        data.iq[layer], data.iw[layer], mx::concatenate(masks, 0), slabs, visible, rows, rows,
        slots, true, kBlockSize, mask_words, stride, kGroup, &compact_blocks);
    mx::eval(scored.front());

    for (int lane = 0; lane < width; ++lane) {
        const auto& pool = data.sessions[lane].global_pools[owner];
        const auto& mask = *data.shared[lane].cand_mask;
        auto ids = mx::reshape(mx::add(mx::expand_dims(mx::multiply(blocks[lane], Array(kBlockSize)), -1),
                                      mx::arange(0, kBlockSize, mx::int32)), {1, slots});
        auto keys = mx::reshape(dequant_index_k_bf16_gpu(pool.index_view(visible[lane]), kDim, kGroup, &ids),
                                {1, slots, kDim});
        auto q = mx::slice(data.iq[layer], {lane, 0, 0}, {lane + 1, kHeads, kDim});
        auto w = mx::slice(data.iw[layer], {lane, 0}, {lane + 1, kHeads});
        auto [scores, sort_keys] = indexer_reduce_dots_and_keys_gpu(
            mx::matmul(q, mx::transpose(keys, {0, 2, 1})), w, mask, 1, kHeads, slots, 0,
            data.starts[lane], 1, kBlockSize, mask.shape(1), true, &ids);
        mx::eval(scores);
        const auto* expected = scores.data<float>();
        const auto* actual = scored.front().data<float>() + lane * slots;
        for (int slot = 0; slot < slots; ++slot) {
            if (std::bit_cast<uint32_t>(expected[slot]) != std::bit_cast<uint32_t>(actual[slot])) {
                throw std::runtime_error("compact score differs at visibility " +
                                         std::to_string(visible[lane]) + " slot " + std::to_string(slot));
            }
        }
    }
    bool published_topk = false;
    require_exact(data.select(Path::row, layer), data.select(Path::fused, layer, &published_topk),
                  "long compact cohort");
    if (!published_topk) throw std::runtime_error("long compact cohort did not publish batched Top-K");
    std::printf("parity,W=%d,layer=%d,scores=%d,indices=%d,max_ulp=0,vis=",
                width, kLayers[layer], width * slots, width * kTopk);
    for (int vis : visible) std::printf("%d/", vis);
    std::puts("");
}

void test_long_compact_parity() {
    for (int visible : {131071, 131072, 131073, 200000, 262144, 262145, 1048576}) {
        for (int width : {1, 4}) {
            Fixture data(visible, std::vector<int>(width, 1), false, false, 1);
            test_long_compact_case(data, 0);
        }
    }
    constexpr std::array<int, 4> ragged{131414, 130721, 129271, 128596};
    Fixture mixed(0, {1, 1, 1, 1}, false, false, static_cast<int>(kLayers.size()), ragged);
    for (size_t layer = 0; layer < kLayers.size(); ++layer) {
        test_long_compact_case(mixed, static_cast<int>(layer));
    }
}

void test_compact_fallbacks() {
    Fixture placeholder(20000, {1, 2}, false, false, 1);
    const auto zero_block = make_host_zero_int32_1x1();
    placeholder.shared[0].cand_blocks = zero_block;
    placeholder.shared[1].cand_blocks_by_row.assign(2, zero_block);
    require_exact(placeholder.select(Path::mask, 0), placeholder.select(Path::fused, 0),
                  "compact placeholder mask fallback");
    std::puts("parity,compact placeholder mask fallback");
}

double time_path(Fixture& data, Path path, const Array& evict) {
    constexpr int rounds = 10;
    double ms = 0.0;
    for (int round = 0; round < rounds; ++round) {
        for (size_t l = 0; l < kLayers.size(); ++l) {
            mx::eval(mx::sum(evict));
            mx::synchronize();
            const auto start = std::chrono::steady_clock::now();
            mx::eval(data.select(path, static_cast<int>(l)));
            mx::synchronize();
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
    }
    return ms;
}

void bench() {
    const std::array<std::vector<int>, 4> shapes{{{1, 1, 1, 1}, {2, 3, 3, 4},
                                                 std::vector<int>(16, 1), std::vector<int>(32, 1)}};
    constexpr int visible = 32768;
    constexpr int samples = 4;
    const auto evict = mx::arange(0, 1 << 26, mx::uint32);
    mx::eval(evict);
    std::puts("W,R,vis,pair,order,row_ms,mask_ms,gather_ms,fused_ms");
    for (const auto& lengths : shapes) {
        Fixture data(visible, lengths, false, false, static_cast<int>(kLayers.size()));
        for (size_t l = 0; l < kLayers.size(); ++l) {
            const int layer = static_cast<int>(l);
            const auto expected = data.select(Path::row, layer);
            require_exact(expected, data.select(Path::mask, layer), "benchmark masked NAX");
            require_exact(expected, data.select(Path::gather, layer), "benchmark slab gather");
            require_exact(expected, data.select(Path::fused, layer), "benchmark compact NAX");
        }
        const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
        for (int pair = 0; pair < samples; ++pair) {
            double row_ms, mask_ms, gather_ms, fused_ms;
            if (pair % 2 == 0) {
                row_ms = time_path(data, Path::row, evict);
                mask_ms = time_path(data, Path::mask, evict);
                gather_ms = time_path(data, Path::gather, evict);
                fused_ms = time_path(data, Path::fused, evict);
            } else {
                fused_ms = time_path(data, Path::fused, evict);
                gather_ms = time_path(data, Path::gather, evict);
                mask_ms = time_path(data, Path::mask, evict);
                row_ms = time_path(data, Path::row, evict);
            }
            std::printf("%zu,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f\n", lengths.size(), rows, visible,
                        pair, pair % 2 == 0 ? "AB" : "BA", row_ms, mask_ms, gather_ms, fused_ms);
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (argc != 1 && !benchmark) {
        std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return 2;
    }
    if (!mx::metal::is_available() || !mx::metal::is_nax_available()) {
        std::puts("compact cone cohort requires a NAX GPU");
        return benchmark ? 1 : 0;
    }
    mx::set_default_device(mx::Device::gpu);
    try {
        if (benchmark) {
            bench();
        } else {
            test_parity();
            test_long_compact_parity();
            test_compact_fallbacks();
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "compact cone cohort: %s\n", e.what());
        return 1;
    }
}
