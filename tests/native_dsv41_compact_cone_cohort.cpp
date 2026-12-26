// DeepSeek-V4.1 compact candidate cone parity, cohort tail DSpark/readout batching,
// and cold-memory indexer benchmark.
//
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp \
//     tests/native_dsv41_compact_cone_cohort.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_compact_cone_cohort
//   /tmp/native_dsv41_compact_cone_cohort
//   /tmp/native_dsv41_compact_cone_cohort --bench

#include "deepseek41.hpp"
#include "deepseek41_fixture.hpp"
#include "deepseek41_snapshot.hpp"
#include "dsv41_indexer_cohort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::dsv41 {
extern thread_local uint64_t cohort_tail_readout_batch_calls;
}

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
    auto scored = indexer_score_nax_cohort_chunk_gpu<false>(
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
        mx::eval(sort_keys);
        const auto* expected = sort_keys.data<uint64_t>();
        const auto* actual = scored.front().data<uint16_t>() + lane * slots;
        for (int slot = 0; slot < slots; ++slot) {
            if (static_cast<uint16_t>(expected[slot] >> 48) != actual[slot]) {
                throw std::runtime_error("compact rank16 key differs at visibility " +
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

struct ScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) prev = old;
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (prev) setenv(key.c_str(), prev->c_str(), 1);
        else unsetenv(key.c_str());
    }
};

void require_same_bytes(const Array& a, const Array& b, std::string_view label) {
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() ||
        std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) != 0) {
        throw std::runtime_error(std::string(label) + " byte mismatch");
    }
}

void add_trellis_projection(vf::Weights& weights, const std::string& key, int out_dim, int in_dim,
                            vf::TrellisCode code, uint32_t seed) {
    weights.tensors.erase(key + ".weight");
    weights.tensors.erase(key + ".scales");
    weights.tensors.erase(key + ".biases");
    const int twidth = static_cast<int>(code);
    auto words = mx::random::randint(0, 1 << 30, {out_dim, (in_dim * twidth) / 256},
                                     mx::uint32, mx::random::key(seed));
    auto rscale = mx::random::uniform(0.01f, 0.03f, {out_dim}, mx::float32, mx::random::key(seed + 1));
    auto isign = mx::random::randint(0, 1 << 30, {in_dim / 128, 4}, mx::uint32, mx::random::key(seed + 2));
    auto osign = mx::random::randint(0, 1 << 30, {out_dim / 128, 4}, mx::uint32, mx::random::key(seed + 3));
    mx::eval(words, rscale, isign, osign);
    weights.tensors.insert_or_assign(key + ".tq_words", std::move(words));
    weights.tensors.insert_or_assign(key + ".tq_rscale", std::move(rscale));
    weights.tensors.insert_or_assign(key + ".tq_isign", std::move(isign));
    weights.tensors.insert_or_assign(key + ".tq_osign", std::move(osign));
    const std::array<const char*, 1> keys{key.c_str()};
    const std::array<uint32_t, 1> widths{static_cast<uint32_t>(twidth)};
    weights.register_trellis_codes(keys, widths);
}

void add_affine_projection(vf::Weights& weights, const std::string& key, int out_dim, int in_dim,
                           int bits, int group_size, uint32_t seed) {
    weights.tensors.erase(key + ".weight");
    const int pack = 32 / bits;
    auto w = mx::random::randint(0, 1 << 30, {out_dim, in_dim / pack}, mx::uint32, mx::random::key(seed));
    auto s = mx::astype(mx::random::uniform(0.005f, 0.02f, {out_dim, in_dim / group_size},
                                            mx::float32, mx::random::key(seed + 1)), mx::bfloat16);
    auto b = mx::astype(mx::random::uniform(-0.02f, 0.02f, {out_dim, in_dim / group_size},
                                            mx::float32, mx::random::key(seed + 2)), mx::bfloat16);
    mx::eval(w, s, b);
    weights.tensors.insert_or_assign(key + ".weight", std::move(w));
    weights.tensors.insert_or_assign(key + ".scales", std::move(s));
    weights.tensors.insert_or_assign(key + ".biases", std::move(b));
    weights.overrides.insert_or_assign(key, vf::Quant{group_size, bits});
}

Model build_dspark_mini_model(Config& cfg, bool trellis_weights, uint32_t seed) {
    cfg = Config::mini_4();
    cfg.hidden_size = 512;
    cfg.vocab_size = 256;
    cfg.num_heads = 4;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 128;
    cfg.window_size = 16;
    cfg.swa_ring_size = 64;
    cfg.dspark_ring_size = 64;
    cfg.dspark_noise_token_id = 0;
    cfg.dspark_num_stages = 2;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.engram_layers.clear();
    cfg.prefill_chunk_rows = 64;
    cfg.global_page_rows = 64;
    cfg.max_position_embeddings = std::max(cfg.max_position_embeddings, 4096);
    cfg.cone_rows = cfg.default_cone_rows();
    auto model = vf::test::build_mini_model(cfg, seed);

    const std::string p0 = dspark_key(model.prefix, "mtp.0");
    const int main_in = cfg.hidden_size * static_cast<int>(cfg.dspark_target_layer_ids.size());
    model.weights.tensors.insert_or_assign(
        p0 + ".main_norm.weight",
        mx::astype(mx::random::uniform(0.5f, 1.5f, {cfg.hidden_size}, mx::float32, mx::random::key(seed + 10)),
                   mx::bfloat16));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(model.prefix, "mtp." + std::to_string(s) + ".attn");
        model.weights.tensors.insert_or_assign(
            ap + ".kv_norm.weight",
            mx::astype(mx::random::uniform(0.5f, 1.5f, {cfg.head_dim}, mx::float32, mx::random::key(seed + 20 + s)),
                       mx::bfloat16));
    }

    if (trellis_weights) {
        add_trellis_projection(model.weights, model.key("head"), cfg.vocab_size, cfg.hidden_size,
                               vf::TrellisCode::T3, seed + 100);
        add_trellis_projection(model.weights, p0 + ".main_proj", cfg.hidden_size, main_in,
                               vf::TrellisCode::T3, seed + 110);
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const std::string ap = dspark_key(model.prefix, "mtp." + std::to_string(s) + ".attn");
            add_trellis_projection(model.weights, ap + ".wkv", cfg.head_dim, cfg.hidden_size,
                                   vf::TrellisCode::T3, seed + 120 + s);
        }
        model.weights.finalize_trellis();
    } else {
        add_affine_projection(model.weights, model.key("head"), cfg.vocab_size, cfg.hidden_size,
                              4, 64, seed + 200);
        add_affine_projection(model.weights, p0 + ".main_proj", cfg.hidden_size, main_in,
                              4, 64, seed + 210);
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const std::string ap = dspark_key(model.prefix, "mtp." + std::to_string(s) + ".attn");
            add_affine_projection(model.weights, ap + ".wkv", cfg.head_dim, cfg.hidden_size,
                                  4, 64, seed + 220 + s);
        }
    }
    return model;
}

void test_cohort_tail_batch_parity() {
    for (const bool trellis_weights : {true, false}) {
        Config cfg;
        auto model = build_dspark_mini_model(cfg, trellis_weights, trellis_weights ? 6101u : 6201u);
        const SnapshotIdentity id{trellis_weights ? 6101u : 6201u, config_digest(cfg), vf::precision::exact,
                                  kSnapshotVersion};
        constexpr int kW = 4;
        const std::array<std::array<int, kW>, 2> chunk_lens{
            std::array<int, kW>{20, 20, 20, 20},
            std::array<int, kW>{11, 8, 15, 6},
        };
        const auto make_segs = [&](int cidx, bool emit, bool mix_full) {
            std::vector<PrefillSegment> segs;
            segs.reserve(kW);
            for (int lane = 0; lane < kW; ++lane) {
                const int len = chunk_lens[static_cast<size_t>(cidx)][static_cast<size_t>(lane)];
                std::vector<int32_t> toks(static_cast<size_t>(len));
                for (int t = 0; t < len; ++t) {
                    toks[static_cast<size_t>(t)] = ((cidx * 32 + t) * 13 + lane * 23 + 3) % cfg.vocab_size;
                }
                const bool full = mix_full && (lane == 1);
                segs.push_back({std::move(toks), {}, emit, full, emit});
            }
            return segs;
        };

        for (const bool use_cone : {false, true}) {
            const std::string tag = std::string(trellis_weights ? "oQ3h" : "oQ4e") +
                                    (use_cone ? " cone=1" : " cone=0");
            std::vector<Session> s_off, s_on;
            std::vector<Session*> p_off, p_on;
            s_off.reserve(kW);
            s_on.reserve(kW);
            for (int i = 0; i < kW; ++i) {
                p_off.push_back(&s_off.emplace_back(cfg));
                p_on.push_back(&s_on.emplace_back(cfg));
            }
            std::vector<Array> out_off, out_on;

            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", "0");
                const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
                const uint64_t ro0 = cohort_tail_readout_batch_calls;
                forward_prefill_cohort(model, p_off, make_segs(0, false, false), nullptr,
                                       vf::precision::exact, use_cone, out_off);
                if (use_cone && p_off[0]->cone.active == nullptr) {
                    throw std::runtime_error(tag + " ENV=0 chunk 0 must activate ConeCohort");
                }
                forward_prefill_cohort(model, p_off, make_segs(1, true, !use_cone), nullptr,
                                       vf::precision::exact, use_cone, out_off);
                if (use_cone && p_off[0]->cone.active != nullptr) {
                    throw std::runtime_error(tag + " ENV=0 chunk 1 must flush ConeCohort");
                }
                if (dspark_kv_rope_quant_spans_calls != kv0 || cohort_tail_readout_batch_calls != ro0) {
                    throw std::runtime_error(tag + " ENV=0 must keep cohort tail counters at 0");
                }
            }
            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", nullptr);
                const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
                const uint64_t ro0 = cohort_tail_readout_batch_calls;
                forward_prefill_cohort(model, p_on, make_segs(0, false, false), nullptr,
                                       vf::precision::exact, use_cone, out_on);
                if (use_cone && p_on[0]->cone.active == nullptr) {
                    throw std::runtime_error(tag + " default chunk 0 must activate ConeCohort");
                }
                forward_prefill_cohort(model, p_on, make_segs(1, true, !use_cone), nullptr,
                                       vf::precision::exact, use_cone, out_on);
                if (use_cone && p_on[0]->cone.active != nullptr) {
                    throw std::runtime_error(tag + " default chunk 1 must flush ConeCohort");
                }
                if (cohort_tail_readout_batch_calls != ro0 + 1) {
                    throw std::runtime_error(tag + " default must batch single-row tail final_readout");
                }
                if (trellis_weights && dspark_kv_rope_quant_spans_calls == kv0) {
                    throw std::runtime_error(tag + " Trellis default must batch DSpark KV injection");
                }
                if (!trellis_weights && dspark_kv_rope_quant_spans_calls != kv0) {
                    throw std::runtime_error(tag + " Affine multi-row must stay on per-lane DSpark path");
                }
            }

            for (int i = 0; i < kW; ++i) {
                require_same_bytes(out_on[static_cast<size_t>(i)], out_off[static_cast<size_t>(i)],
                                   tag + " logits lane=" + std::to_string(i));
                if (export_anchor(s_on[static_cast<size_t>(i)], id) !=
                    export_anchor(s_off[static_cast<size_t>(i)], id)) {
                    throw std::runtime_error(tag + " anchor mismatch lane=" + std::to_string(i));
                }
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    require_same_bytes(s_on[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       s_off[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       tag + " dspark ring lane=" + std::to_string(i) + " stage=" + std::to_string(s));
                }
            }
        }

        // Cross-group > 512 row cap boundary on Trellis (W=3 x 200 = 600 > 512 -> {0,1} batched + {2} singleton).
        if (trellis_weights) {
            Config wide_cfg = cfg;
            wide_cfg.dspark_ring_size = 256;
            wide_cfg.swa_ring_size = 256;
            wide_cfg.prefill_chunk_rows = 256;
            wide_cfg.global_page_rows = 256;
            model.config = wide_cfg;
            constexpr int kWideW = 3;
            std::vector<Session> s_off, s_on;
            std::vector<Session*> p_off, p_on;
            s_off.reserve(kWideW);
            s_on.reserve(kWideW);
            std::vector<PrefillSegment> segs;
            for (int i = 0; i < kWideW; ++i) {
                p_off.push_back(&s_off.emplace_back(wide_cfg));
                p_on.push_back(&s_on.emplace_back(wide_cfg));
                std::vector<int32_t> toks(200);
                for (size_t t = 0; t < toks.size(); ++t) {
                    toks[t] = static_cast<int32_t>((t * 11 + static_cast<size_t>(i) * 37 + 7) % wide_cfg.vocab_size);
                }
                segs.push_back({std::move(toks), {}, true, false, true});
            }
            std::vector<Array> out_off, out_on;
            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", "0");
                forward_prefill_cohort(model, p_off, segs, nullptr, vf::precision::exact, false, out_off);
            }
            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", nullptr);
                const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
                const uint64_t ro0 = cohort_tail_readout_batch_calls;
                forward_prefill_cohort(model, p_on, segs, nullptr, vf::precision::exact, false, out_on);
                if (dspark_kv_rope_quant_spans_calls != kv0 + static_cast<uint64_t>(wide_cfg.dspark_num_stages) ||
                    cohort_tail_readout_batch_calls != ro0 + 1) {
                    throw std::runtime_error("oQ3h >512 cap must split into one batched group plus one singleton tail");
                }
            }
            for (int i = 0; i < kWideW; ++i) {
                require_same_bytes(out_on[static_cast<size_t>(i)], out_off[static_cast<size_t>(i)],
                                   "oQ3h >512 logits lane=" + std::to_string(i));
                for (int s = 0; s < wide_cfg.dspark_num_stages; ++s) {
                    require_same_bytes(s_on[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       s_off[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       "oQ3h >512 dspark ring lane=" + std::to_string(i) + " stage=" + std::to_string(s));
                }
            }
        }

        // Single-row (keep == 1) cohort prefill must batch BOTH DSpark and final_readout on Affine too.
        if (!trellis_weights) {
            std::vector<Session> s_off, s_on;
            std::vector<Session*> p_off, p_on;
            s_off.reserve(kW);
            s_on.reserve(kW);
            std::vector<PrefillSegment> segs;
            for (int i = 0; i < kW; ++i) {
                p_off.push_back(&s_off.emplace_back(cfg));
                p_on.push_back(&s_on.emplace_back(cfg));
                segs.push_back({{static_cast<int32_t>((i * 17 + 9) % cfg.vocab_size)}, {}, true, false, true});
            }
            std::vector<Array> out_off, out_on;
            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", "0");
                forward_prefill_cohort(model, p_off, segs, nullptr, vf::precision::exact, false, out_off);
            }
            {
                ScopedEnv env("VESPERFORGE_DSV41_COHORT_TAIL_BATCH", nullptr);
                const uint64_t kv0 = dspark_kv_rope_quant_spans_calls;
                const uint64_t ro0 = cohort_tail_readout_batch_calls;
                forward_prefill_cohort(model, p_on, segs, nullptr, vf::precision::exact, false, out_on);
                if (dspark_kv_rope_quant_spans_calls != kv0 + static_cast<uint64_t>(cfg.dspark_num_stages) ||
                    cohort_tail_readout_batch_calls != ro0 + 1) {
                    throw std::runtime_error("oQ4e keep=1 must batch both DSpark and final_readout");
                }
            }
            for (int i = 0; i < kW; ++i) {
                require_same_bytes(out_on[static_cast<size_t>(i)], out_off[static_cast<size_t>(i)],
                                   "oQ4e keep=1 logits lane=" + std::to_string(i));
                if (export_anchor(s_on[static_cast<size_t>(i)], id) !=
                    export_anchor(s_off[static_cast<size_t>(i)], id)) {
                    throw std::runtime_error("oQ4e keep=1 anchor mismatch lane=" + std::to_string(i));
                }
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    require_same_bytes(s_on[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       s_off[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                       "oQ4e keep=1 dspark ring lane=" + std::to_string(i) + " stage=" + std::to_string(s));
                }
            }
        }
    }
    std::puts("parity,cohort tail DSpark + final_readout (oQ3h & oQ4e, cone=0/1, ENV=0, keep=1)");
}

void test_cohort_tail_unaligned_4b_slice() {
    Config cfg;
    auto model = build_dspark_mini_model(cfg, false, 6301u);
    constexpr int kRows = 4;
    const size_t n_elems = static_cast<size_t>(kRows * cfg.hidden_size);
    auto base1d = mx::astype(
        mx::random::uniform(-0.3f, 0.3f, {static_cast<int>(n_elems + 2)}, mx::float32, mx::random::key(6310u)),
        mx::bfloat16);
    mx::eval(base1d);
    auto sliced1d = mx::slice(base1d, {2}, {static_cast<int>(n_elems + 2)});
    mx::eval(sliced1d);
    const auto addr = reinterpret_cast<uintptr_t>(sliced1d.data<void>());
    if (sliced1d.offset() != 4u || (addr % 16u) != 4u) {
        throw std::runtime_error("expected true 4B 1D slice offset==4u && uintptr_t%16u==4u");
    }
    auto x_unaligned = mx::reshape(sliced1d, {kRows, cfg.hidden_size});
    auto x_aligned = mx::contiguous(mx::copy(x_unaligned));
    mx::eval(x_unaligned, x_aligned);

    // 1) Batched final_readout linear (exact_lanes=true) on 4B-offset view vs aligned copy.
    auto y_unaligned = decode_linear(model.weights, x_unaligned, model.key("head"), true, false);
    auto y_aligned = decode_linear(model.weights, x_aligned, model.key("head"), true, false);
    require_same_bytes(y_unaligned, y_aligned, "unaligned 4B slice batched head");

    // 2) Batched inject_dspark_context_kv_cohort on 4B-offset tap view vs aligned copy.
    std::vector<Session> sa, sb;
    std::vector<Session*> pa, pb;
    sa.reserve(kRows);
    sb.reserve(kRows);
    for (int i = 0; i < kRows; ++i) {
        pa.push_back(&sa.emplace_back(cfg));
        pb.push_back(&sb.emplace_back(cfg));
    }
    std::vector<Array> taps_u{x_unaligned, x_unaligned};
    std::vector<Array> taps_a{x_aligned, x_aligned};
    const std::vector<int> starts{0, 3, 7, 11};
    const std::vector<int> lens{1, 1, 1, 1};
    inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pa, taps_u, starts, lens, true);
    inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pb, taps_a, starts, lens, true);
    for (int i = 0; i < kRows; ++i) {
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            require_same_bytes(sa[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                               sb[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                               "unaligned 4B slice dspark ring lane=" + std::to_string(i));
        }
    }
    std::puts("parity,unaligned 4B 1D slice (offset==4u && ptr%16u==4u) 0-ULP");
}

void test_cohort_tail_row_isolation_qnan() {
    Config cfg;
    auto model = build_dspark_mini_model(cfg, true, 6401u);
    constexpr int kW = 4;
    auto h_clean = mx::astype(
        mx::random::uniform(-0.25f, 0.25f, {kW, cfg.hc_mult, cfg.hidden_size}, mx::float32, mx::random::key(6410u)),
        mx::bfloat16);
    auto pre_clean = mx::astype(
        mx::random::uniform(0.1f, 0.5f, {kW, cfg.hc_mult}, mx::float32, mx::random::key(6411u)),
        mx::bfloat16);
    auto tap_clean = mx::astype(
        mx::random::uniform(-0.25f, 0.25f, {kW * 2, cfg.hidden_size}, mx::float32, mx::random::key(6412u)),
        mx::bfloat16);
    mx::eval(h_clean, pre_clean, tap_clean);

    auto poison_lane1 = [](const Array& src, size_t lane_elems) {
        auto c = mx::contiguous(src);
        mx::eval(c);
        std::vector<uint16_t> bits(c.size());
        std::memcpy(bits.data(), c.data<void>(), bits.size() * sizeof(uint16_t));
        constexpr std::array<uint16_t, 5> specials{0x7fc0u, 0x7f80u, 0xff80u, 0x0001u, 0x8000u};
        for (size_t k = 0; k < lane_elems; ++k) bits[lane_elems + k] = specials[k % specials.size()];
        auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
        return Array(std::move(buf), c.shape(), mx::bfloat16);
    };

    auto h_poison = poison_lane1(h_clean, static_cast<size_t>(cfg.hc_mult * cfg.hidden_size));
    auto tap_poison = poison_lane1(tap_clean, static_cast<size_t>(2 * cfg.hidden_size));

    auto norm_w = model.weights.get(model.key("norm.weight"));
    auto out_clean = decode_linear(model.weights, hc_pre_norm(h_clean, pre_clean, norm_w, cfg.norm_eps),
                                   model.key("head"), true, false);
    auto out_poison = decode_linear(model.weights, hc_pre_norm(h_poison, pre_clean, norm_w, cfg.norm_eps),
                                    model.key("head"), true, false);
    for (int lane : {0, 2, 3}) {
        require_same_bytes(mx::slice(out_clean, {lane, 0}, {lane + 1, cfg.vocab_size}),
                           mx::slice(out_poison, {lane, 0}, {lane + 1, cfg.vocab_size}),
                           "qNaN row isolation head lane=" + std::to_string(lane));
    }

    std::vector<Session> sc, sp;
    std::vector<Session*> pc, pp;
    sc.reserve(kW);
    sp.reserve(kW);
    for (int i = 0; i < kW; ++i) {
        pc.push_back(&sc.emplace_back(cfg));
        pp.push_back(&sp.emplace_back(cfg));
    }
    const std::vector<int> starts{0, 4, 8, 12};
    const std::vector<int> lens{2, 2, 2, 2};
    inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pc, {tap_clean, tap_clean}, starts, lens, false);
    inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pp, {tap_poison, tap_poison}, starts, lens, false);
    for (int lane : {0, 2, 3}) {
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            require_same_bytes(sc[static_cast<size_t>(lane)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                               sp[static_cast<size_t>(lane)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                               "qNaN row isolation dspark lane=" + std::to_string(lane));
        }
    }
    std::puts("parity,row isolation qNaN/+Inf/-Inf/subnormal/-0.0f 0-ULP");
}

void test_cohort_tail_cpu_and_prewarm() {
    Config cfg;
    auto model = build_dspark_mini_model(cfg, false, 6501u);
    (void)prewarm_decode(cfg, vf::precision::exact);

    mx::set_default_device(mx::Device::cpu);
    try {
        constexpr int kW = 2;
        auto h = mx::astype(
            mx::random::uniform(-0.25f, 0.25f, {kW, cfg.hc_mult, cfg.hidden_size}, mx::float32, mx::random::key(6510u)),
            mx::bfloat16);
        auto pre = mx::astype(
            mx::random::uniform(0.1f, 0.5f, {kW, cfg.hc_mult}, mx::float32, mx::random::key(6511u)),
            mx::bfloat16);
        auto tap = mx::astype(
            mx::random::uniform(-0.25f, 0.25f, {kW, cfg.hidden_size}, mx::float32, mx::random::key(6512u)),
            mx::bfloat16);
        mx::eval(h, pre, tap);

        // 1) CPU batched final_readout path (hc_pre_norm + decode_linear exact_lanes=true) vs per-lane.
        auto norm_w = model.weights.get(model.key("norm.weight"));
        auto batch_logits = decode_linear(model.weights, hc_pre_norm(h, pre, norm_w, cfg.norm_eps),
                                          model.key("head"), true, false);
        for (int i = 0; i < kW; ++i) {
            auto hi = mx::slice(h, {i, 0, 0}, {i + 1, cfg.hc_mult, cfg.hidden_size});
            auto pi = mx::slice(pre, {i, 0}, {i + 1, cfg.hc_mult});
            auto ref = decode_linear(model.weights, hc_pre_norm(hi, pi, norm_w, cfg.norm_eps),
                                     model.key("head"), false, false);
            require_same_bytes(mx::slice(batch_logits, {i, 0}, {i + 1, cfg.vocab_size}), ref,
                               "CPU batched head lane=" + std::to_string(i));
        }

        // 2) CPU inject_dspark_context_kv_cohort vs per-lane inject_dspark_context_kv.
        std::vector<Session> sa, sb;
        std::vector<Session*> pa, pb;
        sa.reserve(kW);
        sb.reserve(kW);
        for (int i = 0; i < kW; ++i) {
            pa.push_back(&sa.emplace_back(cfg));
            pb.push_back(&sb.emplace_back(cfg));
        }
        const std::vector<int> starts{0, 5};
        const std::vector<int> lens{1, 1};
        inject_dspark_context_kv_cohort(model.weights, model.prefix, cfg, pa, {tap, tap}, starts, lens, true);
        for (int i = 0; i < kW; ++i) {
            auto ti = mx::slice(tap, {i, 0}, {i + 1, cfg.hidden_size});
            inject_dspark_context_kv(model.weights, model.prefix, cfg, *pb[static_cast<size_t>(i)],
                                     {ti, ti}, starts[static_cast<size_t>(i)], false);
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                require_same_bytes(sa[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                   sb[static_cast<size_t>(i)].dspark_rings[static_cast<size_t>(s)].ring_array(),
                                   "CPU cohort dspark lane=" + std::to_string(i));
            }
        }
    } catch (...) {
        mx::set_default_device(mx::Device::gpu);
        throw;
    }
    mx::set_default_device(mx::Device::gpu);
    std::puts("parity,CPU cohort tail + prewarm_decode 0-ULP");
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
            test_cohort_tail_batch_parity();
            test_cohort_tail_unaligned_4b_slice();
            test_cohort_tail_row_isolation_qnan();
            test_cohort_tail_cpu_and_prewarm();
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "compact cone cohort: %s\n", e.what());
        return 1;
    }
}
