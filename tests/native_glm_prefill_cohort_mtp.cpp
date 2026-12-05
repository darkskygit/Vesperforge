// Build against the same MLX headers and library as Vesperforge.
#include "glm_mtp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>

namespace {
using namespace vf;
namespace glm = glm53;
namespace mtp = glm_mtp;
namespace moe = glm_prefill_moe;

constexpr int segment_rows = 1024;
constexpr int cohort_rows = 4 * segment_rows;
constexpr int reps = 24;

void require(bool condition, const std::string& label) {
    if (!condition) {
        throw std::runtime_error(label);
    }
}

Array bf16(const mx::Shape& shape, uint64_t seed, float scale) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                        mx::random::key(seed)), mx::bfloat16);
}

void match(const Array& actual, const Array& expected, const std::string& label) {
    require(glm_g6::same_bits(actual, expected), label + ": bit mismatch");
}

void match(const std::optional<Array>& actual, const std::optional<Array>& expected,
           const std::string& label) {
    require(actual.has_value() == expected.has_value(), label + ": presence mismatch");
    if (actual) {
        match(*actual, *expected, label);
    }
}

struct PackedWeights {
    Array weight, scales, biases;

    operator moe::Packed() const { return {weight, scales, biases}; }
};

PackedWeights packed(int experts, int n, int k, int bits, uint32_t seed) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_test_glm_affine", {"seed", "size"}, {"weight", "scales", "biases"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        uint word = i ^ seed[0];
        word = (word ^ (word >> 16)) * 0x7feb352du;
        word = (word ^ (word >> 15)) * 0x846ca68bu;
        word ^= word >> 16;
        if (i < size[0]) {
            weight[i] = word;
        }
        if (i < size[1]) {
            const float s = float(16u + word % 97u) / (BITS == 4 ? 16384.f : 65536.f);
            scales[i] = static_cast<bfloat16_t>(s);
            biases[i] = static_cast<bfloat16_t>(s * (BITS == 4 ? -7.5f : -127.5f));
        }
        )metal");
    const int words = k * bits / 32;
    const int groups = k / 64;
    auto out = kernel({Array({seed}), Array({experts * n * words, experts * n * groups})},
                      {{experts, n, words}, {experts, n, groups}, {experts, n, groups}},
                      {mx::uint32, mx::bfloat16, mx::bfloat16},
                      {experts * n * words, 1, 1}, {256, 1, 1}, {{"BITS", bits}}, std::nullopt, false, {});
    mx::eval(out);
    return {out[0], out[1], out[2]};
}

void add_projection(Weights& w, const std::string& name, int n, int k, int bits, uint32_t seed) {
    if (bits == 0) {
        auto weight = bf16({n, k}, seed, 0.015f);
        mx::eval(weight);
        w.tensors.emplace(name + ".weight", std::move(weight));
        return;
    }
    const auto p = packed(1, n, k, bits, seed);
    w.tensors.emplace(name + ".weight", mx::squeeze(p.weight, 0));
    w.tensors.emplace(name + ".scales", mx::squeeze(p.scales, 0));
    w.tensors.emplace(name + ".biases", mx::squeeze(p.biases, 0));
    w.overrides.emplace(name, Quant{64, bits});
}

Weights nextn_weights(int fuse_bits, int kv_bits, int wk_bits) {
    Weights w;
    auto norm = [&](const std::string& key, int width) {
        w.tensors.emplace(key + ".weight", mx::ones({width}, mx::bfloat16));
    };
    const auto& p = mtp::prefix;
    const auto& a = mtp::attention;
    const auto index = a + "indexer";
    norm(p + "enorm", glm::hidden);
    norm(p + "hnorm", glm::hidden);
    norm(p + "input_layernorm", glm::hidden);
    norm(p + "post_attention_layernorm", glm::hidden);
    norm(p + "shared_head.norm", glm::hidden);
    norm(a + "kv_a_layernorm", glm::rank);
    norm(a + "q_a_layernorm", 1536);
    norm(index + ".k_norm", glm::index_dim);
    w.tensors.emplace(index + ".k_norm.bias", mx::zeros({glm::index_dim}, mx::bfloat16));
    w.tensors.emplace(index + ".index_kpool_compress_gate",
                      bf16({glm::index_dim, glm::hidden}, 10, 0.04f));
    w.tensors.emplace(index + ".index_kpool_compress_ape",
                      bf16({glm::pool_width, glm::index_dim}, 11, 0.04f));
    add_projection(w, p + "eh_proj", glm::hidden, 2 * glm::hidden, fuse_bits, 12);
    add_projection(w, a + "kv_a_proj_with_mqa", glm::rank, glm::hidden, kv_bits, 13);
    add_projection(w, index + ".wk", glm::index_dim, glm::hidden, wk_bits, 14);
    add_projection(w, a + "q_a_proj", 1536, glm::hidden, 4, 15);
    add_projection(w, a + "q_b_proj", glm::heads * glm::q_dim, 1536, 4, 16);
    add_projection(w, a + "kv_b_proj", glm::heads * 2 * glm::q_dim, glm::rank, 4, 17);
    add_projection(w, a + "o_proj", glm::hidden, glm::heads * glm::q_dim, 4, 18);
    add_projection(w, index + ".wq_b", glm::index_heads * glm::index_dim, 1536, 4, 19);
    add_projection(w, index + ".weights_proj", glm::index_heads, glm::hidden, 8, 20);
    // The draft runs the real attention and cache path. A smaller synthetic head
    // keeps the fixture focused on the fold and makes repeated draft checks cheap.
    add_projection(w, "lm_head", 1024, glm::hidden, 4, 21);
    const auto mlp = p + "mlp.";
    w.tensors.emplace(mlp + "gate.weight", bf16({glm::routed, glm::hidden}, 22, 0.015f));
    w.tensors.emplace(mlp + "gate.e_score_correction_bias", mx::zeros({glm::routed}, mx::bfloat16));
    for (const auto& [op, n, k] : std::array{
             std::tuple{"gate_proj", moe::intermediate, glm::hidden},
             std::tuple{"up_proj", moe::intermediate, glm::hidden},
             std::tuple{"down_proj", glm::hidden, moe::intermediate}}) {
        add_projection(w, mlp + "shared_experts." + op, n, k, 4, 30 + n);
        // All synthetic experts share one projection. The routed microbenchmark
        // below uses distinct packed weights at the full model shape.
        const auto q = packed(1, n, k, 4, 40 + n);
        const auto key = mlp + "switch_mlp." + op;
        w.tensors.emplace(key + ".weight", mx::broadcast_to(q.weight, {glm::routed, n, k / 8}));
        w.tensors.emplace(key + ".scales", mx::broadcast_to(q.scales, {glm::routed, n, k / 64}));
        w.tensors.emplace(key + ".biases", mx::broadcast_to(q.biases, {glm::routed, n, k / 64}));
    }
    return w;
}

void match_state(mtp::State& actual, mtp::State& expected) {
    require(actual.cache.latent.size() == expected.cache.latent.size(), "latent length");
    require(actual.cache.pools.size() == expected.cache.pools.size(), "pool length");
    if (expected.cache.latent.size()) {
        match(actual.cache.latent.active(), expected.cache.latent.active(), "latent");
    }
    if (expected.cache.pools.size()) {
        match(actual.cache.pools.active(), expected.cache.pools.active(), "index_kpool");
    }
    match(actual.cache.keys_tail, expected.cache.keys_tail, "keys tail");
    match(actual.cache.gate_tail, expected.cache.gate_tail, "gate tail");
    match(actual.pending, expected.pending, "pending");
    require(actual.drafted_input == expected.drafted_input && actual.valid == expected.valid &&
            actual.stats.folded_rows == expected.stats.folded_rows &&
            actual.stats.drafts == expected.stats.drafts &&
            actual.stats.draft_rows == expected.stats.draft_rows, "NextN state");
}

template <size_t N, class Run>
std::array<double, N> medians(Run run) {
    std::array<std::array<double, reps>, N> times{};
    for (int trial = -2; trial < reps; ++trial) {
        for (size_t i = 0; i < N; ++i) {
            const size_t candidate = (i + trial + 2) % N;
            const auto begin = std::chrono::steady_clock::now();
            run(candidate);
            mx::synchronize();
            if (trial >= 0) {
                times[candidate][trial] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count();
            }
        }
    }
    std::array<double, N> result{};
    for (size_t i = 0; i < N; ++i) {
        std::sort(times[i].begin(), times[i].end());
        result[i] = (times[i][reps / 2 - 1] + times[i][reps / 2]) / 2;
    }
    return result;
}

void test_nextn(const std::array<int, 3>& bits, bool bench) {
    auto w = nextn_weights(bits[0], bits[1], bits[2]);
    mtp::Parameters params;
    glm::prepare_mla_weights(w, params.absorb_key, params.absorb_value, mtp::attention);
    const auto raw = bf16({cohort_rows, glm::hidden}, 101, 0.4f);
    const auto emb = bf16({cohort_rows, glm::hidden}, 102, 0.2f);
    const auto seed = glm::row_slice(raw, 0, 1);
    const auto draft_embedding = glm::row_slice(emb, 0, 1);
    mx::eval(raw, emb, seed, draft_embedding);
    for (const int sessions : {1, 4}) {
        for (const bool pending : {false, true}) {
            auto states = [&] {
                std::vector<mtp::State> result;
                result.reserve(sessions);
                for (int i = 0; i < sessions; ++i) {
                    auto& state = result.emplace_back(cohort_rows + 4);
                    if (pending) {
                        state.pending = seed;
                    }
                }
                return result;
            };
            auto run = [&](bool batch, std::vector<mtp::State>& lanes) {
                std::vector<mtp::ObserveView> views;
                for (int i = 0; i < 4; ++i) {
                    views.push_back({&lanes[i % sessions],
                                     glm::row_slice(raw, i * segment_rows, (i + 1) * segment_rows),
                                     glm::row_slice(emb, i * segment_rows, (i + 1) * segment_rows),
                                     uint32_t(10 + i)});
                }
                if (batch) {
                    mtp::observe_cohort(w, views);
                } else {
                    for (const auto& v : views) {
                        mtp::observe(w, *v.state, v.raw, v.embedding, v.first_token);
                    }
                }
            };
            std::printf("NextN eh/kv/wk=%d/%d/%d sessions=%d pending=%d\n",
                        bits[0], bits[1], bits[2], sessions, pending);
            auto expected = states();
            auto actual = states();
            run(false, expected);
            const auto launches = mtp::fuse_kernel_calls;
            run(true, actual);
            require(mtp::fuse_kernel_calls - launches == 1, "expected one cohort fuse launch");
            for (int i = 0; i < sessions; ++i) {
                match_state(actual[i], expected[i]);
                glm_schedule::Decode schedule(0, 8);
                const auto serial = mtp::draft(w, params, expected[i], 99, draft_embedding, schedule);
                const auto cohort = mtp::draft(w, params, actual[i], 99, draft_embedding, schedule);
                require(cohort == serial, "draft token");
                match_state(actual[i], expected[i]);
            }
            std::puts("  cache and draft: 0 ULP");
            if (bench) {
                const auto ms = medians<2>([&](size_t variant) {
                    auto lanes = states();
                    run(variant, lanes);
                    for (auto& state : lanes) {
                        mtp::sync(state);
                    }
                });
                std::printf("  serial=%.3f ms cohort=%.3f ms speedup=%.3fx\n",
                            ms[0], ms[1], ms[0] / ms[1]);
            }
        }
    }
}

void test_nextn_long_and_rollback() {
    auto w = nextn_weights(4, 4, 8);
    const auto raw = bf16({cohort_rows, glm::hidden}, 150, 0.3f);
    const auto emb = bf16({cohort_rows, glm::hidden}, 151, 0.4f);
    constexpr int past = 193663;
    constexpr int context = 200000;
    auto seed = [&] {
        mtp::State state(context);
        state.cache.latent.append(mx::zeros({past, glm::rank}, mx::bfloat16));
        state.cache.pools.append(mx::zeros({past / glm::pool_width, glm::index_dim}, mx::bfloat16));
        state.cache.keys_tail = bf16({past % glm::pool_width, glm::index_dim}, 152, 0.1f);
        state.cache.gate_tail = bf16({past % glm::pool_width, glm::index_dim}, 153, 0.1f);
        state.pending = glm::row_slice(raw, 0, 1);
        mtp::sync(state);
        return state;
    };
    mx::eval(raw, emb);
    for (int sessions : {1, 4}) {
        std::vector<mtp::State> expected, actual;
        std::vector<mtp::Mark> expected_marks, actual_marks;
        for (int i = 0; i < sessions; ++i) {
            expected.push_back(seed());
            actual.push_back(seed());
            expected_marks.push_back(mtp::capture(expected.back()));
            actual_marks.push_back(mtp::capture(actual.back()));
        }
        auto run = [&](std::vector<mtp::State>& lanes, bool batch) {
            std::vector<mtp::ObserveView> views;
            for (int i = 0; i < 4; ++i) {
                const int first = i * segment_rows, last = first + segment_rows;
                views.push_back({&lanes[i % sessions], glm::row_slice(raw, first, last),
                                 glm::row_slice(emb, first, last), uint32_t(i)});
            }
            if (batch) {
                mtp::observe_cohort(w, views);
            } else {
                for (const auto& v : views) {
                    mtp::observe(w, *v.state, v.raw, v.embedding, v.first_token);
                }
            }
            for (auto& state : lanes) {
                mtp::sync(state);
            }
        };
        run(expected, false);
        run(actual, true);
        for (int i = 0; i < sessions; ++i) {
            match_state(actual[i], expected[i]);
        }
        const auto ms = medians<2>([&](size_t variant) {
            auto& lanes = variant ? actual : expected;
            auto& marks = variant ? actual_marks : expected_marks;
            for (int i = 0; i < sessions; ++i) {
                mtp::restore(lanes[i], marks[i]);
            }
            run(lanes, variant);
        });
        std::printf("NextN past=%d sessions=%d: 0 ULP, serial=%.3f ms cohort=%.3f ms %.3fx\n",
                    past, sessions, ms[0], ms[1], ms[0] / ms[1]);
    }

    auto left = seed();
    auto right = seed();
    right.drafted_input = 11;
    auto left_before = left, right_before = right;
    const auto short_raw = glm::row_slice(raw, 0, 1);
    const auto short_emb = glm::row_slice(emb, 0, 1);
    // The first view appends one row to the latent cache. The second
    // invalidates its speculative timeline. Fail during pool construction
    // after both mutations have been staged.
    const std::array views{
        mtp::ObserveView{&left, short_raw, short_emb, 0},
        mtp::ObserveView{&right, short_raw, short_emb, 12},
    };
    const auto k_norm = mtp::attention + "indexer.k_norm.weight";
    auto original = w.tensors.extract(k_norm);
    bool failed = false;
    try {
        mtp::observe_cohort(w, views);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed, "expected malformed weight to fail cohort");
    match_state(left, left_before);
    match_state(right, right_before);
    w.tensors.insert(std::move(original));
    mtp::observe_cohort(w, views);
    for (const auto& [state, source, embedding, first_token] : views) {
        mtp::observe(w, *(state == &left ? &left_before : &right_before),
                     source, embedding, first_token);
    }
    match_state(left, left_before);
    match_state(right, right_before);
    std::puts("NextN failed pool append, draft invalidation, and retry: 0 ULP");
}

std::pair<Array, Array> routes(std::string_view profile, int rows) {
    std::mt19937 rng(42);
    std::vector<uint32_t> ids(rows * glm::active_experts);
    std::vector<float> weights(ids.size());
    std::vector<double> frequency(glm::routed);
    for (int e = 0; e < glm::routed; ++e) {
        frequency[e] = profile == "zipf" ? 1.0 / std::pow(1 + e, 0.72) : 1.0;
    }
    std::discrete_distribution<int> pick(frequency.begin(), frequency.end());
    for (int r = 0; r < rows; ++r) {
        auto begin = ids.begin() + r * glm::active_experts;
        float sum = 0.f;
        for (int j = 0; j < glm::active_experts; ++j) {
            uint32_t e;
            do {
                e = profile == "singletons" && r < 192 && j == 0 ? 96 + r :
                    profile == "singletons" ? rng() % 96 : pick(rng);
            } while (std::find(begin, begin + j, e) != begin + j);
            begin[j] = e;
            auto& weight = weights[r * glm::active_experts + j];
            weight = float(1 + rng() % 100);
            sum += weight;
        }
        for (int j = 0; j < glm::active_experts; ++j) {
            weights[r * glm::active_experts + j] *= 2.5f / sum;
        }
    }
    return {Array(ids.data(), {rows, glm::active_experts}, mx::uint32),
            Array(weights.data(), {rows, glm::active_experts}, mx::float32)};
}

Array adaptive_down(const Array& x, moe::Packed d, const moe::Tiles& tiles) {
    static const auto project = [] {
        std::string source = vf::omlx_moe::seg::plain_source;
        const auto begin = source.find("    Q q{scales, biases};");
        source.replace(begin, source.size() - begin, R"metal(
            Q q{scales, biases};
            if (desc.z <= 64) {
                omlx_gqmm::gather_seg<T, Q, ShortGeo, true, true>(
                    x, tiles, (const device uint8_t*)w, q, desc, y_col, y, params[0],
                    params[1], Ws, simdgroup_index_in_threadgroup,
                    thread_index_in_simdgroup);
            } else {
                omlx_gqmm::gather_seg<T, Q, G, true, true>(
                    x, tiles, (const device uint8_t*)w, q, desc, y_col, y, params[0],
                    params[1], Ws, simdgroup_index_in_threadgroup,
                    thread_index_in_simdgroup);
            }
            )metal");
        return mx::fast::metal_kernel(
            "vf_test_glm_adaptive_down",
            {"x", "w", "scales", "biases", "tiles", "tile_count", "params"},
            {"y"}, source, moe::seg_header() + R"metal(
            struct ShortGeo {
                using Base = omlx_gqmm::Geo<64, 128>;
                STEEL_CONST int kThreads = 256;
                STEEL_CONST int kLT = Base::kLT, kVPT = Base::kVPT, kTPR = Base::kTPR;
                STEEL_CONST int kBK = Base::kBK;
            };
            )metal");
    }();
    const auto [gx, gy, gz] = moe::seg_grid(tiles, glm::hidden);
    return project({x, d.weight, d.scales, d.biases, tiles.tiles, tiles.count,
                    Array({glm::hidden, moe::intermediate})},
                   {{x.shape(0), 1, glm::hidden}}, {x.dtype()},
                   {gx, gy, gz}, {32, 2, 4},
                   {{"T", x.dtype()}, {"GS", 64}, {"BITS", 4}, {"BK", 128}, {"BM", 128},
                    {"GX", tiles.plan.gx}, {"SCHED", 0}, {"PAD", 8192}},
                   std::nullopt, false, {})[0];
}

Array production_moe(const Weights& w, const Array& x, const Array& ids, const Array& weights) {
    glm_decode_moe::State state;
    const auto previous = moe::usage.seg_calls;
    const auto out = glm::moe(w, "test.mlp", x, 3, true, state, nullptr, true,
                              glm_router::Selection{ids, weights});
    require(moe::usage.seg_calls == previous + 1, "production MoE fell back");
    return out;
}

void test_medium_moe(const Array& x, const Weights& w,
                     moe::Packed g, moe::Packed u, moe::Packed d) {
    constexpr int rows = 3072;
    const auto tokens = glm::row_slice(x, 0, rows);
    constexpr moe::Plan seg64{0, 64, 128, moe::seg_gx, 0};
    constexpr moe::Plan seg96{0, 96, 128, moe::seg_gx, 0};
    constexpr std::array plans{
        std::pair{moe::seg128, moe::seg128},
        std::pair{seg64, seg64},
        std::pair{seg64, seg96},
        std::pair{seg64, moe::seg128},
        std::pair{seg96, seg96},
        std::pair{seg96, moe::seg128},
    };
    for (const auto profile : {"uniform", "zipf", "singletons"}) {
        const auto [ids, weights] = routes(profile, rows);
        auto run = [&](size_t variant) {
            auto maps = moe::counting_route_maps(ids, glm::routed).value();
            if (variant == 0) {
                const auto act = moe::mapped_gate_up(tokens, g, u, maps.sorted_ids, maps.row_map);
                const auto out = mx::gather_qmm(act, d.weight, d.scales, d.biases, std::nullopt,
                                               maps.sorted_ids, true, 64, 4, "affine", std::nullopt, true);
                return moe::weighted_sum(out, maps.inverse, weights);
            }
            const auto [gate, down] = plans[variant - 1];
            const auto gt = moe::scan_tiles(maps.sorted_ids, glm::routed, gate);
            const auto dt = gate.bm == down.bm
                ? moe::Tiles{gt.tiles, gt.count, gt.max_tiles, down}
                : moe::scan_tiles(maps.sorted_ids, glm::routed, down);
            auto act = moe::seg_gate_up(tokens, g, u, maps.row_map, gt, ids.size(), 64, 4);
            return moe::weighted_sum(moe::seg_down(act, d, dt, 64, 4), maps.inverse, weights);
        };
        const auto expected = run(0);
        mx::eval(expected);
        match(production_moe(w, tokens, ids, weights), expected, std::string(profile) + " medium production MoE");
        for (size_t i = 1; i <= plans.size(); ++i) {
            match(run(i), expected, std::string(profile) + " medium MoE " + std::to_string(i));
        }
        const auto ms = medians<2 + plans.size()>([&](size_t variant) {
            mx::eval(variant <= plans.size() ? run(variant) : production_moe(w, tokens, ids, weights));
        });
        std::printf("MoE %s rows=%d: stock %.3f ms production %.3f ms %.3fx, 0 ULP\n",
                    profile, rows, ms[0], ms.back(), ms[0] / ms.back());
        for (size_t i = 1; i <= plans.size(); ++i) {
            std::printf("  %d/%d %.3f ms %.3fx\n",
                        plans[i - 1].first.bm, plans[i - 1].second.bm, ms[i], ms[0] / ms[i]);
        }
    }
}

void test_moe(bool bench) {
    auto x = bf16({cohort_rows, glm::hidden}, 200, 0.4f);
    const auto g = packed(glm::routed, moe::intermediate, glm::hidden, 4, 201);
    const auto u = packed(glm::routed, moe::intermediate, glm::hidden, 4, 202);
    const auto d = packed(glm::routed, glm::hidden, moe::intermediate, 4, 203);
    mx::eval(x);
    Weights w;
    for (const auto& [name, p] : std::array{
             std::pair{"gate_proj", &g}, std::pair{"up_proj", &u}, std::pair{"down_proj", &d}}) {
        const std::string prefix = std::string("test.mlp.switch_mlp.") + name;
        w.tensors.emplace(prefix + ".weight", p->weight);
        w.tensors.emplace(prefix + ".scales", p->scales);
        w.tensors.emplace(prefix + ".biases", p->biases);
    }
    test_medium_moe(x, w, g, u, d);
    constexpr moe::Plan seg64{0, 64, 128, moe::seg_gx, 0};
    constexpr moe::Plan seg96{0, 96, 128, moe::seg_gx, 0};
    constexpr moe::Plan seg128_unpadded{0, 128, 128, moe::seg_gx, 0};
    constexpr std::array plans{
        std::pair{moe::seg128, moe::seg128},
        std::pair{seg64, seg64},
        std::pair{moe::seg128, seg64},
        std::pair{seg64, moe::seg128},
        std::pair{seg96, seg96},
        std::pair{seg128_unpadded, seg128_unpadded},
        std::pair{moe::seg128, moe::seg128},
    };
    constexpr std::array<const char*, plans.size()> names{
        "128/128", "64/64", "128/64", "64/128", "96/96", "128/128 no pad",
        "adaptive down",
    };
    for (const auto profile : {"uniform", "zipf", "singletons"}) {
        const auto [ids, weights] = routes(profile, cohort_rows);
        auto run = [&](size_t variant) {
            const auto [gate, down] = plans[variant];
            auto maps = moe::counting_route_maps(ids, glm::routed).value();
            const auto gt = moe::scan_tiles(maps.sorted_ids, glm::routed, gate);
            const auto dt = gate.bm == down.bm
                ? moe::Tiles{gt.tiles, gt.count, gt.max_tiles, down}
                : moe::scan_tiles(maps.sorted_ids, glm::routed, down);
            auto act = moe::seg_gate_up(x, g, u, maps.row_map, gt, ids.size(), 64, 4);
            auto out = variant == plans.size() - 1 ? adaptive_down(act, d, dt)
                                                   : moe::seg_down(act, d, dt, 64, 4);
            return moe::weighted_sum(out, maps.inverse, weights);
        };
        auto baseline = run(0);
        mx::eval(baseline);
        match(production_moe(w, x, ids, weights), baseline, std::string(profile) + " production MoE");
        for (size_t i = 1; i < plans.size(); ++i) {
            match(run(i), baseline, std::string(profile) + " MoE " + names[i]);
        }
        std::printf("MoE %s: 0 ULP\n", profile);
        if (bench) {
            const auto ms = medians<plans.size() + 1>([&](size_t variant) {
                mx::eval(variant < plans.size() ? run(variant) : production_moe(w, x, ids, weights));
            });
            std::printf("  production %.3f ms %.3fx\n", ms.back(), ms[0] / ms.back());
            for (size_t i = 0; i < plans.size(); ++i) {
                std::printf("  %s %.3f ms %.3fx\n", names[i], ms[i], ms[0] / ms[i]);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "all";
        mx::set_default_device(mx::Device::gpu);
        require(mx::metal::is_nax_available(), "Metal NAX GPU required");
        mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        std::printf("MLX %s\n", mx::version());
        if (mode != "moe") {
            test_nextn({4, 4, 8}, true);
            test_nextn({8, 8, 0}, false);
            test_nextn({0, 0, 4}, false);
            test_nextn_long_and_rollback();
        }
        if (mode != "nextn") {
            test_moe(true);
        }
        std::puts("PASS");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
