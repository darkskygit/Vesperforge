// GLM-5.3 long-context sparse MLA decode: pool scoring, top-512 pool selection,
// sparse latent attention and the latent append, at depths up to L = 200,000.
//
// Checks (always, bitwise):
//   * row-tiled scores of a BF16 pool bank == those of its FP32 promotion (raw bits)
//   * head-tiled scores (staged and direct keys, 8..64 pools per threadgroup, BF16 and
//     FP32 banks) == row-tiled scores (raw bits)
//   * top-512 indices from either scoring kernel == stock argpartition select, at rows
//     1..4, on random, heavily tied, all-zero and NaN-carrying banks
//   * select_decode through its probe on BF16 and FP32 banks
//
// With --bench it times each operator for 11 MLA layers (distinct banks and latents, so
// nothing stays in the system cache between layers) at L = 65,536, 131,072 and 200,000,
// reporting microseconds per layer and effective GB/s, then the full decode selector
// chain before and after.
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_longctx.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_longctx
// target/native_glm_longctx [--bench]

#include "glm_batch.hpp"
#include "glm_mmap_embed.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
using vf::Array;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(a, bits), mx::view(b, bits)).item<bool>();
}

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f) {
    return mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed));
}

Array bf16(const Array& x) { return mx::astype(x, mx::bfloat16); }

struct Inputs {
    Array q, weights, bank;
};

// Index queries [rows, 32, 128] and head weights [rows, 32] as the decode layer makes
// them (BF16), with a BF16 pool bank [pools, 128].
Inputs inputs(int rows, int pools, uint64_t seed) {
    auto q = bf16(normal({rows, glm::index_heads, glm::index_dim}, seed));
    auto weights = bf16(normal({rows, glm::index_heads}, seed + 1, 0.1f));
    auto bank = bf16(normal({pools, glm::index_dim}, seed + 2));
    mx::eval(q, weights, bank);
    return {q, weights, bank};
}

void check_selection(const std::string& name, const Inputs& in, int rows) {
    const int pools = in.bank.shape(0);
    const int context = pools * glm::pool_width;
    const int past = context - rows;
    const auto f32 = mx::astype(in.bank, mx::float32);
    const auto scores16 = glm::decode_pool_scores(in.q, in.weights, in.bank);
    const auto scores32 = glm::decode_pool_scores(in.q, in.weights, f32);
    check(same_bits(scores16, scores32), name + " BF16 bank scores == FP32 bank scores");
    for (bool f32_bank : {false, true}) {
        const auto& bank = f32_bank ? f32 : in.bank;
        check(same_bits(glm::decode_pool_scores_heads(in.q, in.weights, bank), scores32),
              name + " head-tiled scores (" + (f32_bank ? "FP32" : "BF16") +
                  " bank) == row-tiled scores");
        for (int stage : {0, 1}) {
            for (int per_group : {8, 64}) {
                check(same_bits(glm::decode_pool_scores_heads(in.q, in.weights, bank,
                                                              stage, per_group), scores32),
                      name + " head-tiled stage=" + std::to_string(stage) + " P=" +
                          std::to_string(per_group) + (f32_bank ? " FP32" : " BF16") +
                          " bank == row-tiled scores");
            }
        }
    }
    const auto stock = glm::select(in.q, in.weights, f32, past, rows, context);
    const auto old_ids = glm::decode_pool_indices(scores32, past, context);
    const auto plain = glm::fast_decode_select(in.q, in.weights, in.bank, past, context, false);
    const auto heads = glm::fast_decode_select(in.q, in.weights, in.bank, past, context, true);
    check(mx::array_equal(old_ids, stock).item<bool>(), name + " FP32-bank indices == stock");
    check(mx::array_equal(plain, stock).item<bool>(), name + " BF16-bank indices == stock");
    check(mx::array_equal(heads, stock).item<bool>(), name + " head-tiled indices == stock");
}

void check_rows_slab_retirement() {
    struct ScopedGrowEnv {
        std::optional<std::string> prev;
        explicit ScopedGrowEnv(const char* val) {
            if (const char* p = std::getenv("VESPERFORGE_GLM_FUSED_KV_GROW")) {
                prev = p;
            }
            if (val != nullptr) {
                setenv("VESPERFORGE_GLM_FUSED_KV_GROW", val, 1);
            } else {
                unsetenv("VESPERFORGE_GLM_FUSED_KV_GROW");
            }
        }
        ~ScopedGrowEnv() {
            if (prev) {
                setenv("VESPERFORGE_GLM_FUSED_KV_GROW", prev->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_GLM_FUSED_KV_GROW");
            }
        }
    };

    auto same_raw_bits = [](const Array& a, const Array& b) {
        Array ca = mx::contiguous(a);
        Array cb = mx::contiguous(b);
        mx::eval(ca, cb);
        mx::synchronize();
        if (ca.shape() != cb.shape() || ca.dtype() != cb.dtype() || ca.nbytes() != cb.nbytes()) {
            return false;
        }
        return std::memcmp(ca.data<void>(), cb.data<void>(), ca.nbytes()) == 0;
    };

    // 1. Multi-round doubling 0-ULP parity, capacity() reporting, and flush counts.
    for (const char* mode : {static_cast<const char*>(nullptr), "1"}) {
        constexpr int dim = 32;
        constexpr int max_cap = 1048576;
        auto make_block = [&](int past, int count, uint16_t salt) {
            std::vector<uint16_t> bits(static_cast<size_t>(count) * static_cast<size_t>(dim));
            for (size_t i = 0; i < bits.size(); ++i) {
                bits[i] = static_cast<uint16_t>(0x3e00u + (i * 19u + past * 13u + salt * 7u) % 1024u);
            }
            bits[0] = 0x8000u;
            bits[1] = 0x7fc7u;
            bits[2] = 0x7f80u;
            bits[3] = 0xff80u;
            return mx::contiguous(
                mx::view(Array(bits.begin(), {count, dim}, mx::uint16), mx::bfloat16));
        };

        struct Step {
            int count;
            int expected_cap;
            uint64_t expected_flushes;
        };
        const std::array<Step, 6> steps{{
            {128, 256, 0u},
            {64, 256, 0u},
            {65, 512, 1u},
            {100, 512, 0u},
            {200, 1024, 1u},
            {500, 2048, 1u},
        }};

        glm::Rows retired(max_cap);
        glm::Rows stock(max_cap);
        const std::string tag = mode ? "mode=1" : "mode=auto";
        check(retired.capacity() == 0, "Rows::capacity() == 0 before first append (" + tag + ")");

        int past = 0;
        for (const auto& s : steps) {
            auto blk = make_block(past, s.count, 1);
            mx::eval(blk);

            {
                ScopedGrowEnv env(mode);
                glm::rows_slab_retire_flushes.store(0, std::memory_order_relaxed);
                retired.append(blk);
                const uint64_t flushes =
                    glm::rows_slab_retire_flushes.load(std::memory_order_relaxed);
                check(flushes == s.expected_flushes,
                      "Rows::append flush count " + tag + " cap=" + std::to_string(s.expected_cap));
                if (s.expected_flushes > 0) {
                    check(mx::get_cache_memory() == 0,
                          "Rows::append cache memory == 0 after growth (" + tag + " cap=" +
                              std::to_string(s.expected_cap) + ")");
                }
            }
            {
                ScopedGrowEnv env("0");
                stock.append(blk);
            }
            past += s.count;
            check(retired.capacity() == s.expected_cap,
                  "Rows::capacity() matches allocated slab (" + tag + " cap=" +
                      std::to_string(s.expected_cap) + ")");
            check(same_raw_bits(retired.active(), stock.active()),
                  "Rows::append 0-ULP parity (" + tag + " len=" + std::to_string(past) + ")");
        }

        // Rollback to length 0 then grow beyond current slab capacity.
        retired.truncate(0);
        stock.truncate(0);
        auto big = make_block(0, 2049, 9);
        mx::eval(big);
        {
            ScopedGrowEnv env(mode);
            glm::rows_slab_retire_flushes.store(0, std::memory_order_relaxed);
            retired.append(big);
            check(glm::rows_slab_retire_flushes.load(std::memory_order_relaxed) == 1u,
                  "Rows::append after truncate(0) flushes replaced slab (" + tag + ")");
            check(mx::get_cache_memory() == 0,
                  "Rows::append after truncate(0) clears cache (" + tag + ")");
        }
        {
            ScopedGrowEnv env("0");
            stock.append(big);
        }
        check(retired.capacity() == 4096,
              "Rows::capacity() after truncate(0) growth (" + tag + ")");
        check(same_raw_bits(retired.active(), stock.active()),
              "Rows::append after truncate(0) 0-ULP parity (" + tag + ")");
    }

    // 2. float32_active(true) promotion retires the old BF16 slab once.
    {
        auto seed = bf16(normal({256, glm::index_dim}, 0x70726f6du));
        mx::eval(seed);
        glm::Rows retired(1024);
        glm::Rows stock(1024);
        {
            ScopedGrowEnv env(nullptr);
            retired.append(seed);
            mx::eval(*retired.storage());
        }
        {
            ScopedGrowEnv env("0");
            stock.append(seed);
            mx::eval(*stock.storage());
        }
        mx::synchronize();
        mx::clear_cache();

        std::optional<Array> retired_f32;
        std::optional<Array> stock_f32;
        {
            ScopedGrowEnv env(nullptr);
            glm::rows_slab_retire_flushes.store(0, std::memory_order_relaxed);
            retired_f32 = retired.float32_active(true);
            check(glm::rows_slab_retire_flushes.load(std::memory_order_relaxed) == 1u,
                  "float32_active(true) flushes replaced BF16 slab once");
            check(mx::get_cache_memory() == 0,
                  "float32_active(true) clears cache memory");
            check(retired.float32_backing(), "float32_active(true) sets float32_backing");
            glm::rows_slab_retire_flushes.store(0, std::memory_order_relaxed);
            (void)retired.float32_active(true);
            (void)retired.float32_active(false);
            check(glm::rows_slab_retire_flushes.load(std::memory_order_relaxed) == 0u,
                  "float32_active repeated calls do not flush");
        }
        {
            ScopedGrowEnv env("0");
            stock_f32 = stock.float32_active(true);
        }
        check(same_raw_bits(*retired_f32, *stock_f32), "float32_active(true) 0-ULP parity");
    }

    // 3. 11-layer GLM Rows paired latent + pools doubling growth memory comparison.
    {
        constexpr int mla_layers = 11;
        constexpr int past = 16384;
        constexpr int past_pools = past / glm::pool_width;
        constexpr int max_ctx = 65536;

        auto lat_add = bf16(normal({4, glm::rank}, 0x6c617431u));
        auto pool_add = bf16(normal({1, glm::index_dim}, 0x706f6f31u));
        mx::eval(lat_add, pool_add);

        auto measure_layers = [&](bool retire_enabled, size_t& out_cache_after,
                                  size_t& out_peak_resident, uint64_t& out_flushes) {
            std::vector<glm::Cache> layers;
            layers.reserve(mla_layers);
            for (int l = 0; l < mla_layers; ++l) {
                layers.emplace_back(max_ctx);
                auto lat_seed = mx::contiguous(
                    mx::full({past, glm::rank}, Array(float(l + 1) * 0.125f), mx::bfloat16));
                auto pool_seed = mx::contiguous(
                    mx::full({past_pools, glm::index_dim}, Array(float(l + 1) * -0.125f),
                             mx::bfloat16));
                layers[l].latent.append(lat_seed);
                layers[l].pools.append(pool_seed);
                mx::eval(*layers[l].latent.storage(), *layers[l].pools.storage());
            }
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            glm::rows_slab_retire_flushes.store(0, std::memory_order_relaxed);
            out_peak_resident = mx::get_active_memory() + mx::get_cache_memory();

            ScopedGrowEnv env(retire_enabled ? nullptr : "0");
            for (int l = 0; l < mla_layers; ++l) {
                std::vector<Array> release_slabs;
                bool retired_slab = false;
                layers[l].latent.append(lat_add, &release_slabs, &retired_slab);
                layers[l].pools.append(pool_add, &release_slabs, &retired_slab);
                if (retire_enabled) {
                    glm::retire_grown_rows_slabs(release_slabs, retired_slab);
                    check(mx::get_cache_memory() == 0,
                          "11-layer glm rows cache == 0 after layer " + std::to_string(l));
                    check(glm::rows_slab_retire_flushes.load(std::memory_order_relaxed) ==
                              static_cast<uint64_t>(l + 1),
                          "11-layer glm rows paired latent+pools merged to 1 flush at layer " +
                              std::to_string(l));
                } else {
                    mx::eval(*layers[l].latent.storage(), *layers[l].pools.storage());
                    mx::synchronize();
                }
                const size_t resident = mx::get_active_memory() + mx::get_cache_memory();
                if (resident > out_peak_resident) {
                    out_peak_resident = resident;
                }
            }
            out_cache_after = mx::get_cache_memory();
            out_flushes = glm::rows_slab_retire_flushes.load(std::memory_order_relaxed);
            const size_t peak_active = mx::get_peak_memory();
            layers.clear();
            mx::synchronize();
            mx::clear_cache();
            return peak_active;
        };

        size_t baseline_cache = 0;
        size_t baseline_peak_resident = 0;
        uint64_t baseline_flushes = 0;
        const size_t baseline_peak_active =
            measure_layers(false, baseline_cache, baseline_peak_resident, baseline_flushes);

        size_t retired_cache = 0;
        size_t retired_peak_resident = 0;
        uint64_t retired_flushes = 0;
        const size_t retired_peak_active =
            measure_layers(true, retired_cache, retired_peak_resident, retired_flushes);

        const size_t old_slabs_bytes =
            static_cast<size_t>(mla_layers) *
            (static_cast<size_t>(past) * static_cast<size_t>(glm::rank) +
             static_cast<size_t>(past_pools) * static_cast<size_t>(glm::index_dim)) *
            sizeof(uint16_t);
        std::printf(
            "11-layer glm rows slab retirement: baseline_resident=%.2f MiB (%zu B) "
            "retired_resident=%.2f MiB (%zu B) baseline_active=%.2f MiB retired_active=%.2f MiB "
            "baseline_cache=%.2f MiB (%zu B) retired_cache=%.2f MiB (%zu B)\n",
            static_cast<double>(baseline_peak_resident) / (1024.0 * 1024.0), baseline_peak_resident,
            static_cast<double>(retired_peak_resident) / (1024.0 * 1024.0), retired_peak_resident,
            static_cast<double>(baseline_peak_active) / (1024.0 * 1024.0),
            static_cast<double>(retired_peak_active) / (1024.0 * 1024.0),
            static_cast<double>(baseline_cache) / (1024.0 * 1024.0), baseline_cache,
            static_cast<double>(retired_cache) / (1024.0 * 1024.0), retired_cache);
        check(baseline_flushes == 0u, "11-layer glm rows baseline flushes == 0");
        check(retired_flushes == static_cast<uint64_t>(mla_layers),
              "11-layer glm rows retired flushes == 11");
        check(retired_cache == 0u, "11-layer glm rows retired cache == 0");
        check(baseline_cache >= old_slabs_bytes,
              "11-layer glm rows baseline retains old slabs in cache");
        check(retired_peak_resident + old_slabs_bytes / 2u < baseline_peak_resident,
              "11-layer glm rows retired peak resident is lower than baseline");
    }
}

void run_checks() {
    check_rows_slab_retirement();
    for (int rows = 1; rows <= 4; ++rows) {
        for (int pools : {513, 4099, 50'000, 65'536}) {
            const auto tag = "rows=" + std::to_string(rows) + " pools=" + std::to_string(pools);
            auto in = inputs(rows, pools, 0x4c6f6e67u + rows * 131 + pools);
            check_selection("random " + tag, in, rows);
            // Few distinct bank rows: many exact score ties around the cutoff.
            auto tied = mx::take(in.bank, mx::remainder(mx::arange(pools, mx::int32), Array(97)), 0);
            mx::eval(tied);
            check_selection("tied " + tag, {in.q, in.weights, tied}, rows);
            if (pools == 50'000) {
                auto zeros = mx::zeros({pools, glm::index_dim}, mx::bfloat16);
                check_selection("zero " + tag, {in.q, in.weights, zeros}, rows);
                auto nan_rows = mx::expand_dims(mx::remainder(mx::arange(pools, mx::int32),
                                                              Array(1013)) == 0, 1);
                auto nans = mx::where(nan_rows, Array(std::numeric_limits<float>::quiet_NaN(),
                                                      mx::bfloat16), in.bank);
                mx::eval(nans);
                check_selection("NaN " + tag, {in.q, in.weights, nans}, rows);
            }
        }
    }
    for (bool bf16_bank : {true, false}) {
        for (int rows = 1; rows <= 4; ++rows) {
            auto in = inputs(rows, 50'000, 0x73656c65u + rows);
            auto bank = bf16_bank ? in.bank : mx::astype(in.bank, mx::float32);
            const int context = 200'000, past = context - rows;
            const auto before = glm::fast_select_counts;
            auto ids = glm::select_decode(in.q, in.weights, bank, past, rows, context);
            auto stock = glm::select(in.q, in.weights, mx::astype(bank, mx::float32), past, rows,
                                     context);
            const bool fast = glm::fast_select_counts.calls == before.calls + 1;
            check(fast && mx::array_equal(ids, stock).item<bool>(),
                  std::string("select_decode ") + (bf16_bank ? "BF16" : "FP32") +
                      " bank rows=" + std::to_string(rows) + " takes the fast route and matches");
        }
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Microseconds per call: `build` returns the outputs of `calls` operator calls, all
// evaluated together, median over iterations.
double time_us(const std::function<std::vector<Array>()>& build, int calls, int iters = 25) {
    for (int i = 0; i < 3; ++i) {
        mx::eval(build());
    }
    std::vector<double> samples;
    for (int i = 0; i < iters; ++i) {
        auto outputs = build();
        const auto start = std::chrono::steady_clock::now();
        mx::eval(outputs);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count() / calls);
    }
    return median(samples);
}

void bench_depth(int context) {
    constexpr int mla_layers = 11;
    const int pools = context / glm::pool_width;
    const int past = context - 1;
    std::vector<Array> q, weights, banks16, banks32, latents, queries;
    for (int layer = 0; layer < mla_layers; ++layer) {
        auto in = inputs(1, pools, 0x62656e63u + layer * 7 + context);
        q.push_back(in.q);
        weights.push_back(in.weights);
        banks16.push_back(in.bank);
        banks32.push_back(mx::astype(in.bank, mx::float32));
        latents.push_back(bf16(normal({context, glm::rank}, 0x6c6174u + layer, 0.5f)));
        queries.push_back(bf16(normal({1, glm::heads, glm::rank}, 0x717279u + layer, 0.5f)));
    }
    mx::eval(banks32);
    mx::eval(latents);
    mx::eval(queries);
    std::vector<Array> scores32, ids;
    for (int l = 0; l < mla_layers; ++l) {
        scores32.push_back(glm::decode_pool_scores(q[l], weights[l], banks32[l]));
        ids.push_back(glm::decode_pool_indices(scores32.back(), past, context));
    }
    mx::eval(scores32);
    mx::eval(ids);

    const auto per_layer = [&](auto&& op) {
        return [&, op] {
            std::vector<Array> out;
            for (int l = 0; l < mla_layers; ++l) out.push_back(op(l));
            return out;
        };
    };
    const double mb32 = pools * 128.0 * 4 / 1e6, mb16 = mb32 / 2;
    // Interleaved rounds against the shared machine's background load: median per variant.
    enum { score_rows32, score_rows16, score_heads32, score_heads16, idx_decode,
           stock_select, sdpa, chain_old, chain_new, variants };
    std::vector<std::function<std::vector<Array>()>> builds(variants);
    builds[score_rows32] = per_layer([&](int l) {
        return glm::decode_pool_scores(q[l], weights[l], banks32[l]); });
    builds[score_rows16] = per_layer([&](int l) {
        return glm::decode_pool_scores(q[l], weights[l], banks16[l]); });
    builds[score_heads32] = per_layer([&](int l) {
        return glm::decode_pool_scores_heads(q[l], weights[l], banks32[l]); });
    builds[score_heads16] = per_layer([&](int l) {
        return glm::decode_pool_scores_heads(q[l], weights[l], banks16[l]); });
    builds[idx_decode] = per_layer([&](int l) {
        return glm::decode_pool_indices(scores32[l], past, context); });
    builds[stock_select] = per_layer([&](int l) {
        return glm::select(q[l], weights[l], banks32[l], past, 1, context); });
    builds[sdpa] = per_layer([&](int l) {
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], ids[l]); });
    builds[chain_old] = per_layer([&](int l) {
        auto s = glm::decode_pool_scores(q[l], weights[l], banks32[l]);
        auto i = glm::decode_pool_indices(s, past, context);
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], i); });
    builds[chain_new] = per_layer([&](int l) {
        auto i = glm::fast_decode_select(q[l], weights[l], banks16[l], past, context, true);
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], i); });
    std::vector<std::vector<double>> rounds(variants);
    for (int round = 0; round < 5; ++round) {
        for (int v = 0; v < variants; ++v) {
            rounds[v].push_back(time_us(builds[v], mla_layers, v == stock_select ? 5 : 15));
        }
    }
    std::vector<double> t(variants);
    for (int v = 0; v < variants; ++v) t[v] = median(rounds[v]);
    const auto t_score32 = t[score_rows32], t_score16 = t[score_rows16];
    const auto t_heads32 = t[score_heads32], t_heads16 = t[score_heads16];
    const auto t_idx = t[idx_decode], t_stock = t[stock_select];
    const auto t_sdpa = t[sdpa], t_old = t[chain_old], t_new = t[chain_new];

    // Latent append: one decode row into a [context + 64, 512] buffer per layer.
    std::vector<glm::Rows> rows;
    for (int l = 0; l < mla_layers; ++l) {
        rows.emplace_back(context + 4096);
        rows.back().append(latents[l]);
        mx::eval(*rows.back().storage());
    }
    const auto row = bf16(normal({1, glm::rank}, 0x726f77u));
    mx::eval(row);
    std::vector<double> samples;
    for (int iter = 0; iter < 40; ++iter) {
        std::vector<Array> roots;
        for (auto& r : rows) {
            r.append(row);
            roots.push_back(r.active());
        }
        const auto start = std::chrono::steady_clock::now();
        mx::eval(roots);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count() /
                          mla_layers);
    }
    const auto t_append = median(samples);

    std::printf("\nL=%d pools=%d (per MLA layer, median; x11 for one decode token)\n",
                context, pools);
    std::printf("  pool scores FP32 bank   %8.1f us  %6.1f GB/s (%.1f MB)\n",
                t_score32, mb32 / t_score32 * 1e3, mb32);
    std::printf("  pool scores BF16 bank   %8.1f us  %6.1f GB/s (%.1f MB)  %+.1f%%\n",
                t_score16, mb16 / t_score16 * 1e3, mb16, (t_score32 / t_score16 - 1) * 100);
    std::printf("  head-tiled FP32 bank    %8.1f us  %6.1f GB/s  %+.1f%%\n",
                t_heads32, mb32 / t_heads32 * 1e3, (t_score32 / t_heads32 - 1) * 100);
    std::printf("  head-tiled BF16 bank    %8.1f us  %6.1f GB/s  %+.1f%%\n",
                t_heads16, mb16 / t_heads16 * 1e3, (t_score32 / t_heads16 - 1) * 100);
    std::printf("  top-512 decode kernel   %8.1f us\n", t_idx);
    std::printf("  stock argpartition sel. %8.1f us\n", t_stock);
    std::printf("  sparse MLA attention    %8.1f us\n", t_sdpa);
    std::printf("  latent append (1 row)   %8.1f us\n", t_append);
    std::printf("  chain before            %8.1f us  (x11 = %.3f ms/token)\n", t_old,
                t_old * 11 / 1e3);
    std::printf("  chain after             %8.1f us  (x11 = %.3f ms/token)  %+.1f%%\n", t_new,
                t_new * 11 / 1e3, (t_old / t_new - 1) * 100);
}

// Head-tiled scoring layouts at one decode row: staged or direct keys, pools per group.
void sweep_head_tiles(int context) {
    constexpr int mla_layers = 11;
    const int pools = context / glm::pool_width;
    std::vector<Array> q, weights, banks;
    for (int layer = 0; layer < mla_layers; ++layer) {
        auto in = inputs(1, pools, 0x73777000u + layer);
        q.push_back(in.q);
        weights.push_back(in.weights);
        banks.push_back(in.bank);
    }
    std::printf("\nhead-tiled scoring sweep, L=%d, BF16 bank, one row (us per layer)\n", context);
    for (int round = 0; round < 3; ++round) {
        std::printf("  round %d:", round);
        const auto rows_tiled = time_us([&] {
            std::vector<Array> out;
            for (int l = 0; l < mla_layers; ++l)
                out.push_back(glm::decode_pool_scores(q[l], weights[l], banks[l]));
            return out; }, mla_layers, 15);
        std::printf(" rows-tiled %.1f |", rows_tiled);
        for (int stage : {0, 1}) {
            for (int per_group : {8, 16, 32, 64}) {
                if (stage && per_group > 32) continue;
                const auto t = time_us([&] {
                    std::vector<Array> out;
                    for (int l = 0; l < mla_layers; ++l)
                        out.push_back(glm::decode_pool_scores_heads(q[l], weights[l], banks[l],
                                                                    stage, per_group));
                    return out; }, mla_layers, 15);
                std::printf(" s%d/P%d %.1f", stage, per_group, t);
            }
        }
        std::printf("\n");
    }
}

// One decode token's embedding: the mapped host table (host copy of 4,352 bytes, upload,
// dequantize) against the resident table (take + dequantize on the device). Each sample
// evaluates the embedding alone, so it includes one GPU round trip either way.
void bench_embed() {
    constexpr int vocabulary = glm::vocabulary, packed = 1024, groups = 64;
    std::vector<uint32_t> weight(size_t(vocabulary) * packed);
    std::vector<uint16_t> scales(size_t(vocabulary) * groups), biases(scales.size());
    std::mt19937 rng(7);
    for (auto& v : weight) v = rng();
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = 0x3c00u + (rng() & 0xffu);  // small positive BF16
        biases[i] = 0xbc00u + (rng() & 0xffu);
    }
    vf::glm_mmap_embed::Source source;
    source.weight = reinterpret_cast<const uint8_t*>(weight.data());
    source.scales = reinterpret_cast<const uint8_t*>(scales.data());
    source.biases = reinterpret_cast<const uint8_t*>(biases.data());
    const Array w(weight.begin(), {vocabulary, packed}, mx::uint32);
    const auto s = mx::view(Array(scales.begin(), {vocabulary, groups}, mx::uint16), mx::bfloat16);
    const auto b = mx::view(Array(biases.begin(), {vocabulary, groups}, mx::uint16), mx::bfloat16);
    mx::eval(w);
    mx::eval(s);
    mx::eval(b);
    const auto resident = [&](uint32_t id) {
        const Array ids(&id, {1}, mx::uint32);
        return mx::dequantize(mx::take(w, ids, 0), mx::take(s, ids, 0), mx::take(b, ids, 0), 64, 8);
    };
    bool equal = true;
    std::vector<double> mapped_us, resident_us, mapped_build_us, resident_build_us;
    for (int i = 0; i < 400; ++i) {
        const uint32_t id = rng() % vocabulary;
        for (int arm = 0; arm < 2; ++arm) {
            const auto start = std::chrono::steady_clock::now();
            auto x = arm ? resident(id)
                         : vf::glm_mmap_embed::lookup(source, std::span<const uint32_t>(&id, 1),
                                                      vocabulary);
            const auto built = std::chrono::steady_clock::now();
            mx::eval(x);
            const auto stop = std::chrono::steady_clock::now();
            (arm ? resident_build_us : mapped_build_us)
                .push_back(std::chrono::duration<double, std::micro>(built - start).count());
            (arm ? resident_us : mapped_us)
                .push_back(std::chrono::duration<double, std::micro>(stop - start).count());
            if (i < 16 && arm) {
                equal = equal && same_bits(x, vf::glm_mmap_embed::lookup(
                    source, std::span<const uint32_t>(&id, 1), vocabulary));
            }
        }
    }
    check(equal, "resident embedding == mapped embedding");
    std::printf("\ndecode token embedding (median of 400, us): mapped build %.1f total %.1f | "
                "resident build %.1f total %.1f\n",
                median(mapped_build_us), median(mapped_us), median(resident_build_us),
                median(resident_us));
}

}  // namespace

int bench_decode_refine() {
    struct ScopedOptEnv {
        const char* key;
        std::optional<std::string> prev;
        ScopedOptEnv(const char* k, const char* val) : key(k) {
            if (const char* p = std::getenv(k)) prev = p;
            if (val) setenv(k, val, 1);
            else unsetenv(k);
        }
        ~ScopedOptEnv() {
            if (prev) setenv(key, prev->c_str(), 1);
            else unsetenv(key);
        }
    };
    auto bit_eq = [](const Array& a, const Array& b) {
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
               ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    auto make_scores = [](int rows, int pools, std::string_view dist, uint32_t seed) {
        std::mt19937 rng(seed);
        if (dist == "heavy_tie") {
            // BF16 -4.0f (0xC080) background, 200 winners at -0.5f (0xBF00),
            // and 6000 tied pools at -1.0f (0xBF80) in the refined hot zone.
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0xC080u);
            for (int r = 0; r < rows; ++r) {
                const size_t base = static_cast<size_t>(r) * pools;
                for (int i = 0; i < 200; ++i) {
                    raw[base + static_cast<size_t>((i * 193 + r * 37) % pools)] = 0xBF00u;
                }
                int tied = 0;
                for (int p = pools - 1; p >= 0 && tied < 6000; --p) {
                    if (raw[base + static_cast<size_t>(p)] == 0xC080u) {
                        raw[base + static_cast<size_t>(p)] = 0xBF80u;
                        ++tied;
                    }
                }
            }
            auto a = mx::view(Array(raw.data(), {rows, pools}, mx::uint16), mx::bfloat16);
            mx::eval(a);
            return a;
        }
        std::vector<float> vals(static_cast<size_t>(rows) * pools);
        if (dist == "clustered_neg") {
            std::uniform_real_distribution<float> d(-8.0f, -2.0f);
            for (float& v : vals) v = d(rng);
        } else {
            std::uniform_real_distribution<float> d(-1000.0f, 1000.0f);
            for (float& v : vals) v = d(rng);
        }
        auto a = mx::astype(Array(vals.data(), {rows, pools}, mx::float32), mx::bfloat16);
        mx::eval(a);
        return a;
    };

    std::printf(
        "pools,rows,path,dist,seg_mode,segs_a,segs_b,med_a_us,med_b_us,speedup,"
        "peak_a_bytes,peak_b_bytes,delta_peak_bytes,ulp_ok\n");
    std::fflush(stdout);

    int bench_failures = 0;
    constexpr int kBlocks = 8;
    constexpr int kIters = 12;

    for (int pools : {50000, 262144}) {
        const int context = pools * glm::pool_width;
        for (int rows : {1, 2, 4, 8}) {
            const bool use_batch = (rows >= 4);
            const int lanes = use_batch ? 4 : 1;
            const int rpl = rows / lanes;
            const int past = context - rpl;
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < lanes; ++l) {
                bh[l * 4 + 0] = context - rpl;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            mx::eval(bounds);

            for (std::string_view dist : {"clustered_neg", "heavy_tie", "uniform"}) {
                const uint32_t seed =
                    0x53454C00u ^ static_cast<uint32_t>(pools) ^ (static_cast<uint32_t>(rows) << 4);
                Array scores = make_scores(rows, pools, dist, seed);
                mx::synchronize();

                auto run_once = [&]() {
                    return use_batch
                               ? glm::decode_pool_indices_batch(scores, bounds, lanes, rpl)
                               : glm::decode_pool_indices(scores, past, context);
                };

                // Stock 4-pass 8-bit baseline for 0-ULP verification.
                Array ref(0.f);
                {
                    ScopedOptEnv e_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "0");
                    ref = run_once();
                    mx::eval(ref);
                }

                for (int seg_mode : {0, 1}) {
                    const char* mode_str = seg_mode == 0 ? "0" : "1";
                    ScopedOptEnv e_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "1");
                    ScopedOptEnv e_seg("VESPERFORGE_GLM_DECODE_SELECT_SEG", "1");
                    ScopedOptEnv e_mode("VESPERFORGE_GLM_DECODE_SEG_MODE", mode_str);

                    int segs_a = 0;
                    int segs_b = 0;
                    Array out_a(0.f);
                    Array out_b(0.f);
                    {
                        ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "0");
                        segs_a = glm::decode_select_seg_count(pools, rows);
                        out_a = run_once();
                        mx::eval(out_a);
                    }
                    {
                        ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "1");
                        segs_b = glm::decode_select_seg_count(pools, rows);
                        out_b = run_once();
                        mx::eval(out_b);
                    }
                    const bool ulp_ok = bit_eq(out_a, ref) && bit_eq(out_b, ref);
                    if (!ulp_ok) {
                        ++bench_failures;
                    }
                    out_a = Array(0.f);
                    out_b = Array(0.f);

                    auto measure_peak = [&](const char* ref_val) {
                        ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", ref_val);
                        mx::synchronize();
                        mx::clear_cache();
                        mx::reset_peak_memory();
                        auto o = run_once();
                        mx::eval(o);
                        mx::synchronize();
                        return mx::get_peak_memory();
                    };
                    const size_t peak_a = measure_peak("0");
                    const size_t peak_b = measure_peak("1");
                    const int64_t delta_peak =
                        static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

                    // Warmup both arms before 8xABBA timing.
                    for (int w = 0; w < 3; ++w) {
                        for (const char* rv : {"0", "1"}) {
                            ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", rv);
                            auto o = run_once();
                            mx::eval(o);
                        }
                    }
                    mx::synchronize();

                    auto sample_us = [&](const char* ref_val) {
                        ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", ref_val);
                        std::vector<Array> outs;
                        outs.reserve(kIters);
                        mx::synchronize();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < kIters; ++it) {
                            outs.push_back(run_once());
                        }
                        mx::eval(outs);
                        mx::synchronize();
                        const auto t1 = std::chrono::steady_clock::now();
                        return std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
                    };

                    std::vector<double> samples_a;
                    std::vector<double> samples_b;
                    samples_a.reserve(kBlocks * 2);
                    samples_b.reserve(kBlocks * 2);
                    for (int blk = 0; blk < kBlocks; ++blk) {
                        samples_a.push_back(sample_us("0"));
                        samples_b.push_back(sample_us("1"));
                        samples_b.push_back(sample_us("1"));
                        samples_a.push_back(sample_us("0"));
                    }
                    auto median = [](std::vector<double>& v) {
                        std::sort(v.begin(), v.end());
                        const size_t n = v.size();
                        return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
                    };
                    const double med_a = median(samples_a);
                    const double med_b = median(samples_b);
                    const double speedup = med_a / med_b;

                    std::printf(
                        "%d,%d,%s,%.*s,%d,%d,%d,%.3f,%.3f,%.4f,%zu,%zu,%lld,%d\n",
                        pools, rows, use_batch ? "batch4" : "single",
                        static_cast<int>(dist.size()), dist.data(),
                        seg_mode, segs_a, segs_b, med_a, med_b, speedup,
                        peak_a, peak_b, static_cast<long long>(delta_peak),
                        ulp_ok ? 1 : 0);
                    std::fflush(stdout);
                }
            }
        }
    }
    return bench_failures ? 1 : 0;
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
    const bool bench_refine = argc > 1 && std::string_view(argv[1]) == "--bench-decode-refine";
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("SKIP needs a Metal GPU\n");
        return 0;
    }
    if (bench_refine) {
        return bench_decode_refine();
    }
    run_checks();

    // Fused 4-row pool compression 0-ULP, negative-zero, and guard checks.
    {
        struct ScopedEnv {
            const char* key;
            std::optional<std::string> prev;
            ScopedEnv(const char* k, const char* val) : key(k) {
                if (const char* p = std::getenv(k)) prev = p;
                if (val) setenv(k, val, 1);
                else unsetenv(k);
            }
            ~ScopedEnv() {
                if (prev) setenv(key, prev->c_str(), 1);
                else unsetenv(key);
            }
        };
        auto bit_eq = [](const Array& a, const Array& b) {
            auto ac = mx::contiguous(a);
            auto bc = mx::contiguous(b);
            mx::eval(ac, bc);
            mx::synchronize();
            return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
                   ac.nbytes() == bc.nbytes() &&
                   std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
        };
        auto check_pool = [&](bool ok, const char* label) {
            if (!ok) {
                std::printf("FAIL %s\n", label);
                ++failures;
            }
        };
        auto make_bf16 = [](const mx::Shape& shape, int seed) {
            size_t n = 1;
            for (int d : shape) n *= static_cast<size_t>(d);
            std::vector<float> buf(n);
            for (size_t i = 0; i < n; ++i) {
                const int idx = static_cast<int>(i % 257u) - 128;
                buf[i] = static_cast<float>(idx + (seed % 11)) * 0.015625f;
            }
            auto a = mx::astype(Array(buf.data(), shape, mx::float32), mx::bfloat16);
            mx::eval(a);
            return a;
        };
        for (int rows : {64, 256}) {
            auto keys = make_bf16({rows, vf::glm53::index_dim}, 1 + rows);
            auto gate = make_bf16({rows, vf::glm53::index_dim}, 3 + rows);
            auto ape = make_bf16({vf::glm53::pool_width, vf::glm53::index_dim}, 5 + rows);
            Array fused(0.0f), stock(0.0f);
            {
                ScopedEnv on("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "1");
                vf::glm53::pool_compress_fused_hits.store(0, std::memory_order_relaxed);
                fused = vf::glm53::compress_pools_4(keys, gate, ape);
                check_pool(vf::glm53::pool_compress_fused_hits.load(std::memory_order_relaxed) == 1,
                           "glm_pool_compress_hit_count");
            }
            {
                ScopedEnv off("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "0");
                vf::glm53::pool_compress_fused_hits.store(0, std::memory_order_relaxed);
                stock = vf::glm53::compress_pools_4(keys, gate, ape);
                check_pool(vf::glm53::pool_compress_fused_hits.load(std::memory_order_relaxed) == 0,
                           "glm_pool_compress_off_zero_hits");
            }
            check_pool(bit_eq(fused, stock), "glm_pool_compress_0ulp");
        }
        // Negative-zero input with zero ape.
        {
            std::vector<uint16_t> raw(16 * vf::glm53::index_dim, 0x8000u);
            auto kn0 = mx::view(Array(raw.data(), {16, vf::glm53::index_dim}, mx::uint16), mx::bfloat16);
            auto gn0 = mx::view(Array(raw.data(), {16, vf::glm53::index_dim}, mx::uint16), mx::bfloat16);
            auto az = mx::zeros({vf::glm53::pool_width, vf::glm53::index_dim}, mx::bfloat16);
            mx::eval(kn0, gn0, az);
            Array f0(0.0f), s0(0.0f);
            {
                ScopedEnv on("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "1");
                vf::glm53::pool_compress_fused_hits.store(0, std::memory_order_relaxed);
                f0 = vf::glm53::compress_pools_4(kn0, gn0, az);
                check_pool(vf::glm53::pool_compress_fused_hits.load(std::memory_order_relaxed) == 1,
                           "glm_pool_compress_neg0_hit");
            }
            {
                ScopedEnv off("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "0");
                s0 = vf::glm53::compress_pools_4(kn0, gn0, az);
            }
            check_pool(bit_eq(f0, s0), "glm_pool_compress_neg0_0ulp");
        }
        // Negative cases inside env=1: lazy non-contiguous transpose, strided slice, column slice, FP32 dtype.
        {
            ScopedEnv on("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "1");
            auto kt = mx::transpose(make_bf16({vf::glm53::index_dim, 16}, 17), {1, 0});
            auto k_strided = mx::slice(make_bf16({32, vf::glm53::index_dim}, 23),
                                       {0, 0}, {32, vf::glm53::index_dim}, {2, 1});
            auto k_col = mx::slice(make_bf16({16, vf::glm53::index_dim * 2}, 29),
                                   {0, 0}, {16, vf::glm53::index_dim}, {1, 1});
            auto g = make_bf16({16, vf::glm53::index_dim}, 19);
            auto ape = make_bf16({vf::glm53::pool_width, vf::glm53::index_dim}, 21);
            vf::glm53::pool_compress_fused_hits.store(0, std::memory_order_relaxed);
            auto o1 = vf::glm53::compress_pools_4(kt, g, ape);
            auto o2 = vf::glm53::compress_pools_4(mx::astype(g, mx::float32), mx::astype(g, mx::float32),
                                                  mx::astype(ape, mx::float32));
            auto o3 = vf::glm53::compress_pools_4(k_strided, g, ape);
            auto o4 = vf::glm53::compress_pools_4(k_col, g, ape);
            mx::eval(o1, o2, o3, o4);
            check_pool(vf::glm53::pool_compress_fused_hits.load(std::memory_order_relaxed) == 0,
                       "glm_pool_compress_negative_cases_zero_hits");
            Array r1(0.0f), r3(0.0f), r4(0.0f);
            {
                ScopedEnv off("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "0");
                r1 = vf::glm53::compress_pools_4(kt, g, ape);
                r3 = vf::glm53::compress_pools_4(k_strided, g, ape);
                r4 = vf::glm53::compress_pools_4(k_col, g, ape);
            }
            check_pool(bit_eq(o1, r1) && bit_eq(o3, r3) && bit_eq(o4, r4),
                       "glm_pool_compress_negative_cases_0ulp");
        }
        // Cross-batch remainder path in append_pools (5 rows + 7 rows = 12 rows -> 3 pools).
        {
            vf::Weights tw;
            tw.tensors.emplace("idx.k_norm.weight", make_bf16({vf::glm53::index_dim}, 31));
            tw.tensors.emplace("idx.k_norm.bias", make_bf16({vf::glm53::index_dim}, 37));
            tw.tensors.emplace("idx.index_kpool_compress_ape",
                               make_bf16({vf::glm53::pool_width, vf::glm53::index_dim}, 41));
            auto raw1 = make_bf16({5, vf::glm53::index_dim}, 43);
            auto gate1 = make_bf16({5, vf::glm53::index_dim}, 47);
            auto raw2 = make_bf16({7, vf::glm53::index_dim}, 53);
            auto gate2 = make_bf16({7, vf::glm53::index_dim}, 59);
            vf::glm53::Cache c_fused, c_stock;
            {
                ScopedEnv on("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "1");
                vf::glm53::pool_compress_fused_hits.store(0, std::memory_order_relaxed);
                vf::glm53::append_pools(tw, "idx", raw1, gate1, c_fused);
                vf::glm53::append_pools(tw, "idx", raw2, gate2, c_fused);
                check_pool(vf::glm53::pool_compress_fused_hits.load(std::memory_order_relaxed) == 2,
                           "glm_append_pools_remainder_hits");
            }
            {
                ScopedEnv off("VESPERFORGE_GLM_POOL_COMPRESS_FUSED", "0");
                vf::glm53::append_pools(tw, "idx", raw1, gate1, c_stock);
                vf::glm53::append_pools(tw, "idx", raw2, gate2, c_stock);
            }
            check_pool(bit_eq(c_fused.pools.active(), c_stock.pools.active()),
                       "glm_append_pools_remainder_0ulp");
        }
        // Fused 2D Rows::append growth (vf_glm_rows_grow_append) 0-ULP, special values,
        // non-contiguous/+4B offset views, <8 fallback, truncate rollback, zero tail,
        // CPU fallback, and >=64K per-layer immediate release checks.
        {
            auto prefix_parity = [&](const Array& old, int past, int capacity, bool expect_fused) {
                glm::rows_grow_fused_hits.store(0, std::memory_order_relaxed);
                auto actual = glm::rows_grow_prefix(old, past, capacity, -1);
                const auto hits = glm::rows_grow_fused_hits.load(std::memory_order_relaxed);
                auto expected = glm::rows_grow_prefix(old, past, capacity, 0);
                auto tail = mx::slice(actual, {past, 0}, {capacity, old.shape(1)});
                check_pool(hits == (expect_fused ? 1u : 0u) && bit_eq(actual, expected) &&
                               bit_eq(tail, mx::zeros(tail.shape(), tail.dtype())),
                           "glm_rows_grow_prefix_bit_parity_0ulp");
            };
            for (int dim : {8, 6}) {
                constexpr int old_rows = 12, past = 7, add = 3, capacity = 16;
                const int src_cols = dim + 2;  // col 2 -> +4B byte offset for BF16
                std::vector<uint16_t> raw(old_rows * src_cols, 0x3f80u);
                for (size_t i = 0; i < raw.size(); ++i) {
                    raw[i] = static_cast<uint16_t>(0x3c00u + ((i * 17u) & 0x03ffu));
                }
                raw[2] = 0x7fc7u;             // qNaN payload A
                raw[3] = 0x7f80u;             // +Inf
                raw[4] = 0xff80u;             // -Inf
                raw[5] = 0x8000u;             // -0.0
                raw[src_cols + 2] = 0x7fe1u;  // qNaN payload B
                auto base = mx::view(Array(raw.data(), {old_rows, src_cols}, mx::uint16),
                                     mx::bfloat16);
                auto old_off = mx::slice(base, {0, 2}, {old_rows, 2 + dim});
                auto old_strided = mx::slice(base, {0, 2}, {old_rows, 2 + dim}, {2, 1});
                auto add_t = mx::transpose(
                    mx::slice(mx::contiguous(mx::transpose(base, {1, 0})), {2, 0}, {2 + dim, add}),
                    {1, 0});
                mx::eval(old_off, old_strided, add_t);
                check_pool(old_off.offset() == 4, "glm_rows_grow_bf16_plus4b_offset");
                prefix_parity(old_off, past, capacity, true);
                prefix_parity(old_strided, 5, capacity, true);
                if (dim == 8) {
                    auto wide_base = mx::concatenate({base, base}, 1);
                    auto old_column_strided = mx::slice(wide_base, {0, 2}, {old_rows, 18}, {1, 2});
                    mx::eval(old_column_strided);
                    check_pool(old_column_strided.strides()[1] == 2, "glm_rows_grow_prefix_col_stride");
                    prefix_parity(old_column_strided, past, capacity, true);
                }
                prefix_parity(old_off, 0, capacity, true);

                Array fused(0.f), stock(0.f);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(old_off, add_t, past, capacity);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(old_off, add_t, past, capacity);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_bf16_special_noncontig_0ulp");
                auto tail = mx::slice(fused, {past + add, 0}, {capacity, dim});
                check_pool(bit_eq(tail, mx::zeros(tail.shape(), tail.dtype())),
                           "glm_rows_grow_bf16_zero_tail");

                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(old_strided, add_t, 5, capacity);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(old_strided, add_t, 5, capacity);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_bf16_strided_row_slice_0ulp");
            }
            for (int dim : {8, 5}) {
                constexpr int old_rows = 10, past = 6, add = 3, capacity = 16;
                const int src_cols = dim + 1;  // col 1 -> +4B byte offset for FP32
                std::vector<uint32_t> raw(old_rows * src_cols, 0x3f800000u);
                for (size_t i = 0; i < raw.size(); ++i) {
                    raw[i] = 0x3e800000u + static_cast<uint32_t>((i * 131u) & 0x000fffffu);
                }
                raw[1] = 0x7fc01234u;  // qNaN payload
                raw[2] = 0x7f800000u;  // +Inf
                raw[3] = 0xff800000u;  // -Inf
                raw[4] = 0x80000000u;  // -0.0
                auto base = mx::view(Array(raw.data(), {old_rows, src_cols}, mx::uint32),
                                     mx::float32);
                auto old_off = mx::slice(base, {0, 1}, {old_rows, 1 + dim});
                auto add_rows = mx::slice(base, {2, 1}, {2 + add, 1 + dim});
                mx::eval(old_off, add_rows);
                check_pool(old_off.offset() == 4, "glm_rows_grow_fp32_plus4b_offset");
                prefix_parity(old_off, past, capacity, true);

                Array fused(0.f), stock(0.f);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(old_off, add_rows, past, capacity);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(old_off, add_rows, past, capacity);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_fp32_special_0ulp");
            }
            // <8 elements fallback and no-old initial grow.
            {
                auto old_small = mx::ones({1, 4}, mx::bfloat16);
                auto add_small = mx::full({1, 4}, Array(2.0f), mx::bfloat16);
                mx::eval(old_small, add_small);
                prefix_parity(old_small, 1, 8, false);
                prefix_parity(old_small, 0, 8, false);
                Array fused(0.f), stock(0.f);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(old_small, add_small, 1, 8);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(old_small, add_small, 1, 8);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_lt8_fallback_0ulp");

                auto init_rows = make_bf16({16, 32}, 61);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(std::nullopt, init_rows, 0, 64);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(std::nullopt, init_rows, 0, 64);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_no_old_0ulp");
            }
            // CPU fallback path.
            {
                mx::set_default_device(mx::Device::cpu);
                auto old_cpu = mx::ones({8, 8}, mx::bfloat16);
                auto add_cpu = mx::full({4, 8}, Array(3.0f), mx::bfloat16);
                mx::eval(old_cpu, add_cpu);
                prefix_parity(old_cpu, 6, 16, false);
                Array fused(0.f), stock(0.f);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    fused = glm::rows_grow_append(old_cpu, add_cpu, 6, 16);
                    mx::eval(fused);
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    stock = glm::rows_grow_append(old_cpu, add_cpu, 6, 16);
                    mx::eval(stock);
                }
                check_pool(bit_eq(fused, stock), "glm_rows_grow_cpu_fallback_0ulp");
                mx::set_default_device(mx::Device::gpu);
            }
            // Rows::truncate rollback + growth + zero tail + FP32 promotion parity.
            {
                auto r1 = make_bf16({256, 16}, 67);
                auto r2 = make_bf16({128, 16}, 71);
                glm::Rows a(1024), b(1024);
                {
                    ScopedEnv on("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                    a.append(r1);
                    a.truncate(200);
                    a.append(r2);
                    (void)a.float32_active(true);
                    a.append(r2);
                    mx::eval(*a.storage());
                }
                {
                    ScopedEnv off("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                    b.append(r1);
                    b.truncate(200);
                    b.append(r2);
                    (void)b.float32_active(true);
                    b.append(r2);
                    mx::eval(*b.storage());
                }
                check_pool(bit_eq(*a.storage(), *b.storage()),
                           "glm_rows_truncate_promote_grow_0ulp");
            }
            auto check_auto_growth = [&](int past, int capacity, const char* label) {
                constexpr int dim = 16;
                auto run = [&](const char* mode) {
                    ScopedEnv env("VESPERFORGE_GLM_FUSED_KV_GROW", mode);
                    glm::Rows bank(capacity);
                    auto seed = make_bf16({past, dim}, 73);
                    std::weak_ptr old_weak = seed.data_shared_ptr();
                    bank.assign(std::move(seed), past, false);
                    auto rows = mx::negative(make_bf16({1, dim}, 79));
                    bank.append(rows);
                    mx::synchronize();
                    if (!mode) {
                        check_pool(rows.has_primitive() && old_weak.use_count() == 0 &&
                                       bank.storage()->shape(0) == capacity,
                                   label);
                    }
                    return *bank.storage();
                };
                auto actual = run(nullptr);
                check_pool(bit_eq(actual, run("0")), label);
            };
            for (const auto& [past, capacity] : {std::pair{256, 512}, {32768, 50000}, {65536, 131072}}) {
                check_auto_growth(past, capacity, "glm_rows_append_auto_decoupled_lazy_rows");
            }
            mx::set_default_device(mx::Device::cpu);
            check_auto_growth(256, 512, "glm_rows_append_auto_cpu_retires_old_slab");
            mx::set_default_device(mx::Device::gpu);

            for (int retained : {0, 100}) {
                constexpr const char* label = "glm_rows_append_truncate_zero_and_fp32_promote_auto";
                auto run = [&](const char* mode) {
                    ScopedEnv env("VESPERFORGE_GLM_FUSED_KV_GROW", mode);
                    glm::Rows bank(1024);
                    bank.append(make_bf16({256, 16}, 83));
                    check_pool(bank.storage()->shape(0) == 256, label);
                    bank.truncate(retained);
                    mx::eval(*bank.storage());
                    std::weak_ptr old_weak = bank.storage()->data_shared_ptr();
                    auto replaced_weak = old_weak;
                    if (retained != 0) {
                        (void)bank.float32_active(true);
                        mx::synchronize();
                        if (!mode) check_pool(old_weak.use_count() == 0, label);
                        replaced_weak = bank.storage()->data_shared_ptr();
                    }
                    auto rows = mx::negative(make_bf16({257, 16}, 89));
                    bank.append(rows);
                    mx::synchronize();
                    check_pool(bank.storage()->shape(0) == 512, label);
                    if (!mode) {
                        check_pool(rows.has_primitive() && replaced_weak.use_count() == 0 &&
                                       bank.size() == retained + 257 &&
                                       bank.storage()->dtype() == (retained ? mx::float32 : mx::bfloat16),
                                   label);
                    }
                    return *bank.storage();
                };
                auto actual = run(nullptr);
                check_pool(bit_eq(actual, run("0")), label);
            }

            // Forced mode evaluates each replacement immediately. Auto leaves the write lazy.
            auto measure_peak = [&](const char* mode, int past, int capacity) {
                ScopedEnv env("VESPERFORGE_GLM_FUSED_KV_GROW", mode);
                constexpr int layers = 8, dim = 64;
                std::vector<glm::Rows> banks;
                banks.reserve(layers);
                for (int i = 0; i < layers; ++i) {
                    banks.emplace_back(capacity);
                    auto seed = mx::contiguous(mx::full({past, dim}, Array(float(i + 1)),
                                                        mx::bfloat16));
                    mx::eval(seed);
                    banks.back().assign(std::move(seed), past, false);
                }
                auto row = mx::ones({1, dim}, mx::bfloat16);
                mx::eval(row);
                mx::synchronize();
                mx::reset_peak_memory();
                std::vector<Array> roots;
                for (auto& bank : banks) {
                    bank.append(row);
                    if (mode && mode[0] == '1') {
                        const auto& buf = *bank.storage();
                        check_pool(buf.is_available() && !buf.has_primitive(),
                                   "glm_rows_grow_64k_immediate_eval_invariant");
                    }
                    roots.push_back(*bank.storage());
                }
                mx::eval(roots);
                mx::synchronize();
                return mx::get_peak_memory();
            };
            for (const auto& [past, capacity] : {std::pair{32768, 50000}, {65536, 131072}}) {
                const auto peak_off = measure_peak("0", past, capacity);
                const auto peak_auto = measure_peak(nullptr, past, capacity);
                std::printf("GLM rows %d to %d peak bytes: auto=%zu off=%zu\n",
                            past, capacity, peak_auto, peak_off);
                check_pool(peak_auto < peak_off, "glm_rows_append_auto_layered_peak_drop");
                if (past == 65536) {
                    check_pool(measure_peak("1", past, capacity) < peak_off,
                               "glm_rows_grow_64k_layered_peak_drop");
                }
            }
        }
    }
    // Decode radix 2-pass packed_ushort4 + TG SRAM capture parity checks:
    // single + batch, capture_cap 3072/3073 tight boundary, +2B/+4B offsets,
    // +-0/+-Inf/multi-payload NaN tie-breaking, all-equal fallback, multi-word W=2, ENV=0 fallback.
    {
        struct ScopedEnv {
            const char* key;
            std::optional<std::string> prev;
            ScopedEnv(const char* k, const char* val) : key(k) {
                if (const char* p = std::getenv(k)) prev = p;
                setenv(k, val, 1);
            }
            ~ScopedEnv() {
                if (prev) setenv(key, prev->c_str(), 1);
                else unsetenv(key);
            }
        };
        auto eval_single = [](const Array& scores, int past, int context, const char* env_val) {
            ScopedEnv env("VESPERFORGE_GLM_DECODE_FAST_SELECT", env_val);
            auto out = glm::decode_pool_indices(scores, past, context);
            mx::eval(out);
            return out;
        };
        auto eval_batch = [](const Array& scores, const Array& bounds, int width, int rows_per_lane,
                             const char* env_val) {
            ScopedEnv env("VESPERFORGE_GLM_DECODE_FAST_SELECT", env_val);
            auto out = glm::decode_pool_indices_batch(scores, bounds, width, rows_per_lane);
            mx::eval(out);
            return out;
        };
        auto make_raw_bf16 = [](const std::vector<uint16_t>& raw, int rows, int cols) {
            auto a = mx::view(Array(raw.data(), {rows, cols}, mx::uint16), mx::bfloat16);
            mx::eval(a);
            return a;
        };

        // 1. capture_cap 3072 (capture=true) vs 3073 (capture=false) tight boundary, single + batch.
        for (int bucket_sz : {3072, 3073}) {
            constexpr int pools = 16384;
            constexpr int rows = 4;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0x3800u);  // low background
            for (int r = 0; r < rows; ++r) {
                const size_t base = static_cast<size_t>(r) * pools;
                // 200 strict high winners in a higher 11-bit bucket (0x4200 = 32.0).
                for (int i = 0; i < 200; ++i) {
                    raw[base + static_cast<size_t>((i * 73 + r * 19) % pools)] = 0x4200u;
                }
                // Fill exactly bucket_sz slots in the cutoff 11-bit bucket (0x4080..0x409f):
                // 100 strict-within-bucket (0x409f) and bucket_sz - 100 tied at 0x4080.
                int placed = 0;
                for (int p = pools - 1; p >= 0 && placed < bucket_sz; --p) {
                    if (raw[base + static_cast<size_t>(p)] == 0x3800u) {
                        raw[base + static_cast<size_t>(p)] = (placed < 100) ? 0x409fu : 0x4080u;
                        ++placed;
                    }
                }
            }
            auto scores = make_raw_bf16(raw, rows, pools);
            auto fast = eval_single(scores, past, context, "1");
            auto base = eval_single(scores, past, context, "0");
            check(mx::array_equal(fast, base).item<bool>(),
                  "decode_radix single capture_cap=" + std::to_string(bucket_sz) + " == ENV=0");

            // Same boundary in 4-lane batch (rows_per_lane=1).
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < 4; ++l) {
                bh[l * 4 + 0] = context - 1;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto bfast = eval_batch(scores, bounds, 4, 1, "1");
            auto bbase = eval_batch(scores, bounds, 4, 1, "0");
            check(mx::array_equal(bfast, bbase).item<bool>(),
                  "decode_radix batch capture_cap=" + std::to_string(bucket_sz) + " == ENV=0");
        }

        // 2. +2B and +4B unaligned row offsets (odd strides 16385/16386 + column slices).
        for (int pools : {16385, 16386}) {
            constexpr int rows = 4;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            auto scores = bf16(mx::random::normal({rows, pools}, mx::float32, 0.f, 1.f,
                                                  mx::random::key(0x586200u + pools)));
            mx::eval(scores);
            auto fast = eval_single(scores, past, context, "1");
            auto base = eval_single(scores, past, context, "0");
            check(mx::array_equal(fast, base).item<bool>(),
                  "decode_radix single unaligned stride pools=" + std::to_string(pools) + " == ENV=0");

            std::array<int32_t, 16> bh{};
            for (int l = 0; l < 4; ++l) {
                bh[l * 4 + 0] = context - 1;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto bfast = eval_batch(scores, bounds, 4, 1, "1");
            auto bbase = eval_batch(scores, bounds, 4, 1, "0");
            check(mx::array_equal(bfast, bbase).item<bool>(),
                  "decode_radix batch unaligned stride pools=" + std::to_string(pools) + " == ENV=0");
        }
        {
            constexpr int pools = 16384;
            constexpr int rows = 2;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            auto wide = bf16(mx::random::normal({rows, pools + 4}, mx::float32, 0.f, 1.f,
                                                mx::random::key(0x586299u)));
            mx::eval(wide);
            for (int col_off : {1, 2}) {  // +2B and +4B start offset
                auto sliced = mx::slice(wide, {0, col_off}, {rows, col_off + pools});
                auto fast = eval_single(sliced, past, context, "1");
                auto base = eval_single(sliced, past, context, "0");
                check(mx::array_equal(fast, base).item<bool>(),
                      "decode_radix single col_offset=" + std::to_string(col_off * 2) + "B == ENV=0");
            }
        }

        // 3. +-0.0, +-Inf, multi-payload NaN tie-breaking (single + batch).
        {
            constexpr int pools = 16384;
            constexpr int rows = 4;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0x7fc0u);
            const std::array<uint16_t, 6> nans{0x7fc0u, 0x7f81u, 0x7fffu, 0xffc0u, 0xff81u, 0xffffu};
            for (int p = 0; p < pools; ++p) {
                // Row 0: +Inf (100), +0.0/-0.0 alternating (800 -> cutoff tie!), -Inf, multi-NaNs.
                if (p % 163 == 0 && p < 16300) {
                    raw[0 * pools + p] = 0x7f80u;  // +Inf
                } else if (p % 19 == 0) {
                    raw[0 * pools + p] = (p & 1) ? 0x8000u : 0x0000u;  // -0.0 / +0.0 tie
                } else if (p % 7 == 0) {
                    raw[0 * pools + p] = 0xff80u;  // -Inf
                } else {
                    raw[0 * pools + p] = nans[static_cast<size_t>(p) % nans.size()];
                }
                // Row 1: only -Inf (700) and multi-payload NaNs (-Inf must beat all NaNs).
                raw[1 * pools + p] = (p % 23 == 0)
                                         ? 0xff80u
                                         : nans[static_cast<size_t>(p) % nans.size()];
                // Row 2: all multi-payload NaNs (must tie and pick lowest 0..511).
                raw[2 * pools + p] = nans[static_cast<size_t>(p * 5 + 3) % nans.size()];
                // Row 3: all equal negative finite (-3.5 = 0xc060) fallback.
                raw[3 * pools + p] = 0xc060u;
            }
            auto scores = make_raw_bf16(raw, rows, pools);
            auto fast = eval_single(scores, past, context, "1");
            auto base = eval_single(scores, past, context, "0");
            check(mx::array_equal(fast, base).item<bool>(),
                  "decode_radix single +-0/+-Inf/NaN/all-equal == ENV=0");

            std::array<int32_t, 16> bh{};
            for (int l = 0; l < 4; ++l) {
                bh[l * 4 + 0] = context - 1;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto bfast = eval_batch(scores, bounds, 4, 1, "1");
            auto bbase = eval_batch(scores, bounds, 4, 1, "0");
            check(mx::array_equal(bfast, bbase).item<bool>(),
                  "decode_radix batch +-0/+-Inf/NaN/all-equal == ENV=0");
        }

        // 4. Heterogeneous batch (short lane visible <= 512 + long lanes) and W=2 multi-word (65537).
        {
            constexpr int max_pools = 65537;  // triggers W=2 multi-word fallback on all-equal
            constexpr int lanes = 4;
            constexpr int rows_per_lane = 2;
            const std::array<int, lanes> lane_pools{300, 512, 16385, max_pools};
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < lanes; ++l) {
                const int ctx = lane_pools[l] * glm::pool_width;
                bh[l * 4 + 0] = ctx - rows_per_lane;
                bh[l * 4 + 1] = ctx;
                bh[l * 4 + 2] = lane_pools[l];
                bh[l * 4 + 3] = max_pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto rand_scores = bf16(mx::random::normal({lanes * rows_per_lane, max_pools},
                                                       mx::float32, 0.f, 1.f,
                                                       mx::random::key(0x586401u)));
            auto zero_scores = mx::zeros({lanes * rows_per_lane, max_pools}, mx::bfloat16);
            mx::eval(rand_scores, zero_scores);
            check(mx::array_equal(eval_batch(rand_scores, bounds, lanes, rows_per_lane, "1"),
                                  eval_batch(rand_scores, bounds, lanes, rows_per_lane, "0"))
                      .item<bool>(),
                  "decode_radix batch heterogeneous W=2 random == ENV=0");
            check(mx::array_equal(eval_batch(zero_scores, bounds, lanes, rows_per_lane, "1"),
                                  eval_batch(zero_scores, bounds, lanes, rows_per_lane, "0"))
                      .item<bool>(),
                  "decode_radix batch heterogeneous W=2 all-equal == ENV=0");
        }
    }
    // Multi-TG segmented decode radix parity checks:
    // 1M/200K single + batch, +2B/+4B unaligned strides/slices, ragged bounds with visible <= 512,
    // cap_slots 3584/3585 overflow fallback, all-equal/NaN/+-Inf/+-0.0, uint32 part_hist, ENV=0 fallback.
    {
        struct ScopedEnv {
            const char* key;
            std::optional<std::string> prev;
            ScopedEnv(const char* k, const char* val) : key(k) {
                if (const char* p = std::getenv(k)) prev = p;
                setenv(k, val, 1);
            }
            ~ScopedEnv() {
                if (prev) setenv(key, prev->c_str(), 1);
                else unsetenv(key);
            }
        };
        auto eval_single_seg = [](const Array& scores, int past, int context, const char* seg_val) {
            ScopedEnv env_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "1");
            ScopedEnv env_seg("VESPERFORGE_GLM_DECODE_SELECT_SEG", seg_val);
            auto out = glm::decode_pool_indices(scores, past, context);
            mx::eval(out);
            return out;
        };
        auto eval_batch_seg = [](const Array& scores, const Array& bounds, int width,
                                 int rows_per_lane, const char* seg_val) {
            ScopedEnv env_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "1");
            ScopedEnv env_seg("VESPERFORGE_GLM_DECODE_SELECT_SEG", seg_val);
            auto out = glm::decode_pool_indices_batch(scores, bounds, width, rows_per_lane);
            mx::eval(out);
            return out;
        };
        auto make_raw_bf16 = [](const std::vector<uint16_t>& raw, int rows, int cols) {
            auto a = mx::view(Array(raw.data(), {rows, cols}, mx::uint16), mx::bfloat16);
            mx::eval(a);
            return a;
        };

        // 1. 1M (262144) and 200K (50000) single + 1M batch (W=4 R=2 exercises uint32 part_hist).
        for (int pools : {50000, 262144}) {
            const int context = pools * glm::pool_width;
            const int past = context - 1;
            auto sc = bf16(mx::random::normal({1, pools}, mx::float32, 0.f, 1.f,
                                              mx::random::key(0x602100u + pools)));
            mx::eval(sc);
            check(mx::array_equal(eval_single_seg(sc, past, context, "1"),
                                  eval_single_seg(sc, past, context, "0"))
                      .item<bool>(),
                  "decode_radix_seg single pools=" + std::to_string(pools) + " == SEG=0");
        }
        {
            constexpr int pools = 262144;
            constexpr int lanes = 4;
            constexpr int rpl = 2;
            const int context = pools * glm::pool_width;
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < lanes; ++l) {
                bh[l * 4 + 0] = context - rpl;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto sc = bf16(mx::random::normal({lanes * rpl, pools}, mx::float32, 0.f, 1.f,
                                              mx::random::key(0x602199u)));
            mx::eval(sc);
            check(mx::array_equal(eval_batch_seg(sc, bounds, lanes, rpl, "1"),
                                  eval_batch_seg(sc, bounds, lanes, rpl, "0"))
                      .item<bool>(),
                  "decode_radix_seg batch 1M W4R2 (uint32 part_hist) == SEG=0");
        }

        // 2. +2B/+4B unaligned strides (odd pool counts) and column slices.
        for (int pools : {98305, 98306}) {
            constexpr int rows = 2;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            auto sc = bf16(mx::random::normal({rows, pools}, mx::float32, 0.f, 1.f,
                                              mx::random::key(0x602200u + pools)));
            mx::eval(sc);
            check(mx::array_equal(eval_single_seg(sc, past, context, "1"),
                                  eval_single_seg(sc, past, context, "0"))
                      .item<bool>(),
                  "decode_radix_seg single unaligned stride pools=" + std::to_string(pools) +
                      " == SEG=0");
        }
        {
            constexpr int pools = 50000;
            const int context = pools * glm::pool_width;
            const int past = context - 1;
            auto wide = bf16(mx::random::normal({1, pools + 4}, mx::float32, 0.f, 1.f,
                                                mx::random::key(0x602299u)));
            mx::eval(wide);
            for (int col_off : {1, 2}) {
                auto sliced = mx::slice(wide, {0, col_off}, {1, col_off + pools});
                check(mx::array_equal(eval_single_seg(sliced, past, context, "1"),
                                      eval_single_seg(sliced, past, context, "0"))
                          .item<bool>(),
                      "decode_radix_seg single col_offset=" + std::to_string(col_off * 2) +
                          "B == SEG=0");
            }
        }

        // 3. cap_slots tight boundary (3584 fast capture vs 3585 overflow fallback) + all-equal.
        for (int total_cands : {3584, 3585}) {
            constexpr int pools = 98304;
            constexpr int rows = 2;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0x3800u);
            for (int r = 0; r < rows; ++r) {
                const size_t base = static_cast<size_t>(r) * pools;
                for (int i = 0; i < 200; ++i) {
                    raw[base + static_cast<size_t>((i * 197 + r * 31) % pools)] = 0x4200u;
                }
                int placed = 0;
                const int bucket_sz = total_cands - 200;
                for (int p = pools - 1; p >= 0 && placed < bucket_sz; --p) {
                    if (raw[base + static_cast<size_t>(p)] == 0x3800u) {
                        raw[base + static_cast<size_t>(p)] = (placed < 100) ? 0x409fu : 0x4080u;
                        ++placed;
                    }
                }
            }
            auto sc = make_raw_bf16(raw, rows, pools);
            check(mx::array_equal(eval_single_seg(sc, past, context, "1"),
                                  eval_single_seg(sc, past, context, "0"))
                      .item<bool>(),
                  "decode_radix_seg single total_cands=" + std::to_string(total_cands) +
                      " == SEG=0");
        }

        // 4. Special BF16 values (+-0.0, +-Inf, multi-payload NaN, all-equal) at segmented scale.
        {
            constexpr int pools = 98304;
            constexpr int rows = 4;
            const int context = pools * glm::pool_width;
            const int past = context - rows;
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0x7fc0u);
            const std::array<uint16_t, 6> nans{0x7fc0u, 0x7f81u, 0x7fffu, 0xffc0u, 0xff81u, 0xffffu};
            for (int p = 0; p < pools; ++p) {
                if (p % 977 == 0 && p < 97700) {
                    raw[0 * pools + p] = 0x7f80u;  // +Inf
                } else if (p % 113 == 0) {
                    raw[0 * pools + p] = (p & 1) ? 0x8000u : 0x0000u;  // -0.0 / +0.0 tie
                } else if (p % 17 == 0) {
                    raw[0 * pools + p] = 0xff80u;  // -Inf
                } else {
                    raw[0 * pools + p] = nans[static_cast<size_t>(p) % nans.size()];
                }
                raw[1 * pools + p] = (p % 131 == 0)
                                         ? 0xff80u
                                         : nans[static_cast<size_t>(p) % nans.size()];
                raw[2 * pools + p] = nans[static_cast<size_t>(p * 7 + 1) % nans.size()];
                raw[3 * pools + p] = 0xc060u;
            }
            auto sc = make_raw_bf16(raw, rows, pools);
            check(mx::array_equal(eval_single_seg(sc, past, context, "1"),
                                  eval_single_seg(sc, past, context, "0"))
                      .item<bool>(),
                  "decode_radix_seg single +-0/+-Inf/NaN/all-equal == SEG=0");
        }

        // 5. Ragged batch mixing visible == 0, visible < 512, visible == 512, and long lane.
        {
            constexpr int max_pools = 98307;
            constexpr int lanes = 4;
            constexpr int rpl = 2;
            const std::array<int, lanes> lane_pools{1, 300, 512, max_pools};
            const std::array<int, lanes> lane_pasts{0, 300 * glm::pool_width - rpl,
                                                    512 * glm::pool_width - rpl,
                                                    max_pools * glm::pool_width - rpl};
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < lanes; ++l) {
                bh[l * 4 + 0] = lane_pasts[l];
                bh[l * 4 + 1] = lane_pools[l] * glm::pool_width;
                bh[l * 4 + 2] = lane_pools[l];
                bh[l * 4 + 3] = max_pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);
            auto rand_sc = bf16(mx::random::normal({lanes * rpl, max_pools}, mx::float32, 0.f, 1.f,
                                                   mx::random::key(0x602501u)));
            auto zero_sc = mx::zeros({lanes * rpl, max_pools}, mx::bfloat16);
            mx::eval(rand_sc, zero_sc);
            check(mx::array_equal(eval_batch_seg(rand_sc, bounds, lanes, rpl, "1"),
                                  eval_batch_seg(rand_sc, bounds, lanes, rpl, "0"))
                      .item<bool>(),
                  "decode_radix_seg batch ragged visible<=512 random == SEG=0");
            check(mx::array_equal(eval_batch_seg(zero_sc, bounds, lanes, rpl, "1"),
                                  eval_batch_seg(zero_sc, bounds, lanes, rpl, "0"))
                      .item<bool>(),
                  "decode_radix_seg batch ragged visible<=512 all-equal == SEG=0");
        }

        // 6. Single-stream visible <= 512 guard when pools >= 32768.
        {
            constexpr int pools = 50000;
            auto sc = bf16(mx::random::normal({1, pools}, mx::float32, 0.f, 1.f,
                                              mx::random::key(0x602601u)));
            mx::eval(sc);
            for (int past : {0, 3, 511 * glm::pool_width, 512 * glm::pool_width - 1}) {
                const int context = past + 1;
                check(mx::array_equal(eval_single_seg(sc, past, context, "1"),
                                      eval_single_seg(sc, past, context, "0"))
                          .item<bool>(),
                      "decode_radix_seg single visible<=512 past=" + std::to_string(past) +
                          " == SEG=0");
            }
        }
    }
    // Three-state VESPERFORGE_GLM_FUSED_KV_GROW and VESPERFORGE_GLM_DECODE_FAST_SELECT
    // gating plus adversarial clustered-score 0-ULP parity checks.
    {
        struct ScopedOptEnv {
            const char* key;
            std::optional<std::string> prev;
            ScopedOptEnv(const char* k, const char* val) : key(k) {
                if (const char* p = std::getenv(k)) prev = p;
                if (val) setenv(k, val, 1);
                else unsetenv(k);
            }
            ~ScopedOptEnv() {
                if (prev) setenv(key, prev->c_str(), 1);
                else unsetenv(key);
            }
        };
        auto bit_eq = [](const Array& a, const Array& b) {
            auto ac = mx::contiguous(a);
            auto bc = mx::contiguous(b);
            mx::eval(ac, bc);
            mx::synchronize();
            return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
                   ac.nbytes() == bc.nbytes() &&
                   std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
        };

        // 1. Rows::append three-state VESPERFORGE_GLM_FUSED_KV_GROW=0/1/unset checks.
        {
            {
                ScopedOptEnv unset_env("VESPERFORGE_GLM_FUSED_KV_GROW", nullptr);
                check(glm::fused_kv_grow_mode() == -1 && !glm::fused_kv_grow_active(65536) &&
                          !glm::fused_kv_grow_active(196608) && !glm::fused_kv_grow_active(200000) &&
                          !glm::fused_kv_grow_active(256000) && !glm::fused_kv_grow_active(262143) &&
                          glm::fused_kv_grow_active(262144) && glm::fused_kv_grow_active(327680),
                      "fused_kv_grow unset auto threshold at 262144");
            }
            {
                ScopedOptEnv off_env("VESPERFORGE_GLM_FUSED_KV_GROW", "0");
                check(glm::fused_kv_grow_mode() == 0 && !glm::fused_kv_grow_active(65536) &&
                          !glm::fused_kv_grow_active(262144) && !glm::fused_kv_grow_active(327680),
                      "fused_kv_grow=0 forces off");
            }
            {
                ScopedOptEnv on_env("VESPERFORGE_GLM_FUSED_KV_GROW", "1");
                check(glm::fused_kv_grow_mode() == 1 && glm::fused_kv_grow_active(256) &&
                          glm::fused_kv_grow_active(65536) && glm::fused_kv_grow_active(262144),
                      "fused_kv_grow=1 forces on");
            }

            struct GrowCase {
                const char* label;
                int past;
                int max_cap;
            };
            const std::array<GrowCase, 3> cases{{
                {"200k_below_262144", 131072, 200000},
                {"256k_exact_262144", 196608, 262144},
                {"320k_above_262144", 262144, 327680},
            }};
            constexpr int dim = 8;
            for (const auto& c : cases) {
                auto seed = mx::contiguous(mx::full({c.past, dim}, Array(1.25f), mx::bfloat16));
                auto row = mx::contiguous(mx::full({1, dim}, Array(-2.5f), mx::bfloat16));
                mx::eval(seed, row);

                auto run_mode = [&](const char* env_val, bool expect_fused, bool expect_eager) {
                    ScopedOptEnv env("VESPERFORGE_GLM_FUSED_KV_GROW", env_val);
                    glm::Rows bank(c.max_cap);
                    bank.assign(seed, c.past, false);
                    glm::rows_grow_fused_hits.store(0, std::memory_order_relaxed);
                    bank.append(row);
                    const uint64_t hits =
                        glm::rows_grow_fused_hits.load(std::memory_order_relaxed);
                    const auto& buf = *bank.storage();
                    const bool eager = buf.is_available() && !buf.has_primitive();
                    const std::string tag = std::string("rows_append_3state ") + c.label + " env=" +
                                            (env_val ? env_val : "unset");
                    check(hits == (expect_fused ? 1u : 0u), tag + " fused hit count");
                    check(eager == expect_eager, tag + " eager eval state");
                    Array out = *bank.storage();
                    mx::eval(out);
                    return out;
                };

                auto out_0 = run_mode("0", false, false);
                auto out_1 = run_mode("1", true, true);
                auto out_auto = run_mode(nullptr, true, false);
                check(bit_eq(out_1, out_0) && bit_eq(out_auto, out_0),
                      std::string("rows_append_3state ") + c.label + " 0-ULP parity");
            }
        }

        // 2. Three-state VESPERFORGE_GLM_DECODE_FAST_SELECT core gating and adversarial
        // clustered-score 0-ULP parity (single and 4-lane MTP verify batch).
        {
            {
                ScopedOptEnv unset_env("VESPERFORGE_GLM_DECODE_FAST_SELECT", nullptr);
                check(glm::decode_fast_select_mode() == -1 &&
                          glm::decode_fast_select_enabled_for_cores(16) &&
                          glm::decode_fast_select_enabled_for_cores(20) &&
                          glm::decode_fast_select_enabled_for_cores(32) &&
                          !glm::decode_fast_select_enabled_for_cores(33) &&
                          !glm::decode_fast_select_enabled_for_cores(80),
                      "decode_fast_select unset gates >32 GPU cores");
            }
            {
                ScopedOptEnv off_env("VESPERFORGE_GLM_DECODE_FAST_SELECT", "0");
                check(glm::decode_fast_select_mode() == 0 &&
                          !glm::decode_fast_select_enabled_for_cores(20) &&
                          !glm::decode_fast_select_enabled_for_cores(80),
                      "decode_fast_select=0 forces off on all GPUs");
            }
            {
                ScopedOptEnv on_env("VESPERFORGE_GLM_DECODE_FAST_SELECT", "1");
                check(glm::decode_fast_select_mode() == 1 &&
                          glm::decode_fast_select_enabled_for_cores(20) &&
                          glm::decode_fast_select_enabled_for_cores(80),
                      "decode_fast_select=1 forces on on all GPUs");
            }

            constexpr int pools = 50000;
            constexpr int lanes = 4;
            constexpr int rpl = 2;
            constexpr int total_rows = lanes * rpl;
            const int context = pools * glm::pool_width;
            const int past = context - total_rows;
            std::array<int32_t, 16> bh{};
            for (int l = 0; l < lanes; ++l) {
                bh[l * 4 + 0] = context - rpl;
                bh[l * 4 + 1] = context;
                bh[l * 4 + 2] = pools;
                bh[l * 4 + 3] = pools;
            }
            Array bounds(bh.data(), {16}, mx::int32);

            auto make_bf16_from_f32 = [&](const std::vector<float>& vals) {
                auto a = mx::astype(Array(vals.data(), {total_rows, pools}, mx::float32),
                                    mx::bfloat16);
                mx::eval(a);
                return a;
            };
            auto make_bf16_from_u16 = [&](const std::vector<uint16_t>& raw) {
                auto a = mx::view(Array(raw.data(), {total_rows, pools}, mx::uint16), mx::bfloat16);
                mx::eval(a);
                return a;
            };
            auto verify_3state = [&](const std::string& label, const Array& scores) {
                auto eval_s = [&](const char* env_val) {
                    ScopedOptEnv env("VESPERFORGE_GLM_DECODE_FAST_SELECT", env_val);
                    auto out = glm::decode_pool_indices(scores, past, context);
                    mx::eval(out);
                    return out;
                };
                auto eval_b = [&](const char* env_val) {
                    ScopedOptEnv env("VESPERFORGE_GLM_DECODE_FAST_SELECT", env_val);
                    auto out = glm::decode_pool_indices_batch(scores, bounds, lanes, rpl);
                    mx::eval(out);
                    return out;
                };
                auto s0 = eval_s("0");
                auto s1 = eval_s("1");
                auto su = eval_s(nullptr);
                check(bit_eq(s1, s0) && bit_eq(su, s0),
                      "decode_fast_select_3state single " + label + " 0-ULP");

                auto b0 = eval_b("0");
                auto b1 = eval_b("1");
                auto bu = eval_b(nullptr);
                check(bit_eq(b1, b0) && bit_eq(bu, b0),
                      "decode_fast_select_3state batch " + label + " 0-ULP");
            };

            std::mt19937 rng(0x62500c01u);
            // (a) Narrow clustered band [4.0f, 4.99f]
            {
                std::uniform_real_distribution<float> dist(4.0f, 4.99f);
                std::vector<float> vals(static_cast<size_t>(total_rows) * pools);
                for (float& v : vals) v = dist(rng);
                verify_3state("cluster_4_to_4.99", make_bf16_from_f32(vals));
            }
            // (b) Clustered band [2.0f, 32.0f]
            {
                std::uniform_real_distribution<float> dist(2.0f, 32.0f);
                std::vector<float> vals(static_cast<size_t>(total_rows) * pools);
                for (float& v : vals) v = dist(rng);
                verify_3state("cluster_2_to_32", make_bf16_from_f32(vals));
            }
            // (c) Massive exact BF16 ties > 3072 around the cutoff
            {
                std::vector<uint16_t> raw(static_cast<size_t>(total_rows) * pools, 0x3f80u);
                for (int r = 0; r < total_rows; ++r) {
                    const size_t base = static_cast<size_t>(r) * pools;
                    for (int i = 0; i < 200; ++i) {
                        raw[base + static_cast<size_t>((i * 193 + r * 37) % pools)] = 0x4180u;
                    }
                    int tied = 0;
                    for (int p = pools - 1; p >= 0 && tied < 6000; --p) {
                        if (raw[base + static_cast<size_t>(p)] == 0x3f80u) {
                            raw[base + static_cast<size_t>(p)] = 0x4090u;
                            ++tied;
                        }
                    }
                }
                verify_3state("massive_bf16_ties_gt3072", make_bf16_from_u16(raw));
            }
            // (d) All +0.0f
            {
                std::vector<uint16_t> raw(static_cast<size_t>(total_rows) * pools, 0x0000u);
                verify_3state("all_pos_zero", make_bf16_from_u16(raw));
            }
            // (e) Mixed qNaN / +-Inf / -0.0f / +0.0f with >3072 clustered zero ties
            {
                std::vector<uint16_t> raw(static_cast<size_t>(total_rows) * pools, 0x7fc0u);
                const std::array<uint16_t, 6> nans{0x7fc0u, 0x7f81u, 0x7fffu,
                                                   0xffc0u, 0xff81u, 0xffffu};
                for (int r = 0; r < total_rows; ++r) {
                    const size_t base = static_cast<size_t>(r) * pools;
                    for (int p = 0; p < pools; ++p) {
                        if ((p + r * 11) % 389 == 0 && p < 40000) {
                            raw[base + static_cast<size_t>(p)] = 0x7f80u;  // +Inf
                        } else if ((p + r * 7) % 9 == 0) {
                            raw[base + static_cast<size_t>(p)] =
                                ((p + r) & 1) ? 0x8000u : 0x0000u;  // -0.0 / +0.0 (>5000 ties)
                        } else if ((p + r * 3) % 13 == 0) {
                            raw[base + static_cast<size_t>(p)] = 0xff80u;  // -Inf
                        } else {
                            raw[base + static_cast<size_t>(p)] =
                                nans[static_cast<size_t>(p + r) % nans.size()];
                        }
                    }
                }
                verify_3state("mixed_qnan_inf_neg0", make_bf16_from_u16(raw));
            }
        }

        // 3. Refined decode high-bin bijection, 3-region boundaries, lo_bins=2/128
        // overflow fallbacks, and core-aware multi-row segmentation schedule checks.
        {
            // (a) Exhaustive 2^16 domain monotonicity, inverse range, and mirror identity.
            auto prefill_hi_bin_ref = [](uint32_t asc) -> uint32_t {
                if (asc < 0x3800u) return asc >> 7u;
                if (asc < 0x4400u) return 112u + ((asc - 0x3800u) >> 1u);
                return 1648u + ((asc - 0x4400u) >> 7u);
            };
            bool map_ok = (glm::decode_hi_bin_host(0x10000u) == 2048u);
            uint32_t prev_bin = 0u;
            for (uint32_t k = 0u; k <= 0xFFFFu && map_ok; ++k) {
                const uint32_t bin = glm::decode_hi_bin_host(k);
                uint32_t base = 0u;
                uint32_t rem_mask = 0u;
                uint32_t lo_bins = 0u;
                glm::decode_bin_range_host(bin, base, rem_mask, lo_bins);
                if (bin > 2023u || bin < prev_bin || rem_mask + 1u != lo_bins ||
                    (lo_bins != 2u && lo_bins != 128u) || k < base || k > base + rem_mask) {
                    map_ok = false;
                }
                const uint32_t asc = 0xFFFFu - k;
                if (bin != 2023u - prefill_hi_bin_ref(asc)) {
                    map_ok = false;
                }
                prev_bin = bin;
            }
            check(map_ok, "decode_hi_bin_exhaustive_65536_monotone_mirror");

            // (b) Segmentation schedule checks for narrow/wide GPU and legacy fallback.
            {
                ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "0");
                ScopedOptEnv e_mode("VESPERFORGE_GLM_DECODE_SEG_MODE", "0");
                check(glm::decode_select_seg_count(50000, 1) == 12 &&
                          glm::decode_select_seg_count(50000, 2) == 0 &&
                          glm::decode_select_seg_count(262144, 8) == 4 &&
                          glm::decode_select_seg_count(262144, 9) == 0,
                      "decode_select_seg_count legacy refine=0 mode=0");
            }
            {
                ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "1");
                ScopedOptEnv e_mode("VESPERFORGE_GLM_DECODE_SEG_MODE", "0");
                check(glm::decode_select_seg_count(50000, 1) == 12 &&
                          glm::decode_select_seg_count(50000, 2) == 0 &&
                          glm::decode_select_seg_count(50000, 4) == 0 &&
                          glm::decode_select_seg_count(50000, 8) == 0 &&
                          glm::decode_select_seg_count(262144, 1) == 16 &&
                          glm::decode_select_seg_count(262144, 8) == 4 &&
                          glm::decode_select_seg_count(262144, 9) == 0,
                      "decode_select_seg_count narrow refine=1 mode=0");
            }
            {
                ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "1");
                ScopedOptEnv e_mode("VESPERFORGE_GLM_DECODE_SEG_MODE", "1");
                check(glm::decode_select_seg_count(50000, 4) == 12 &&
                          glm::decode_select_seg_count(50000, 8) == 12 &&
                          glm::decode_select_seg_count(50000, 16) == 8 &&
                          glm::decode_select_seg_count(50000, 17) == 0 &&
                          glm::decode_select_seg_count(262144, 8) == 16 &&
                          glm::decode_select_seg_count(262144, 16) == 8,
                      "decode_select_seg_count wide refine=1 mode=1");
            }

            // (c) GPU 0-ULP checks across refined hot-zone boundaries, lo_bins=2 overflow,
            // lo_bins=128 cold-zone overflow, and heavy ties on single-TG and segmented paths.
            auto verify_refined = [&](const std::string& label, int pools, int lanes, int rpl,
                                      const std::vector<uint16_t>& raw) {
                const int total_rows = lanes * rpl;
                const int context = pools * glm::pool_width;
                const int past = context - total_rows;
                std::array<int32_t, 16> bh{};
                for (int l = 0; l < lanes; ++l) {
                    bh[l * 4 + 0] = context - rpl;
                    bh[l * 4 + 1] = context;
                    bh[l * 4 + 2] = pools;
                    bh[l * 4 + 3] = pools;
                }
                Array bounds(bh.data(), {16}, mx::int32);
                Array scores = mx::view(Array(raw.data(), {total_rows, pools}, mx::uint16),
                                        mx::bfloat16);
                mx::eval(scores, bounds);

                Array ref_s(0.f);
                Array ref_b(0.f);
                {
                    ScopedOptEnv e_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "0");
                    ref_s = glm::decode_pool_indices(scores, past, context);
                    ref_b = glm::decode_pool_indices_batch(scores, bounds, lanes, rpl);
                    mx::eval(ref_s, ref_b);
                }
                for (const char* seg_val : {"0", "1"}) {
                    for (const char* mode_val : {"0", "1"}) {
                        ScopedOptEnv e_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "1");
                        ScopedOptEnv e_seg("VESPERFORGE_GLM_DECODE_SELECT_SEG", seg_val);
                        ScopedOptEnv e_ref("VESPERFORGE_GLM_DECODE_REFINE_BIN", "1");
                        ScopedOptEnv e_mode("VESPERFORGE_GLM_DECODE_SEG_MODE", mode_val);
                        auto out_s = glm::decode_pool_indices(scores, past, context);
                        auto out_b = glm::decode_pool_indices_batch(scores, bounds, lanes, rpl);
                        mx::eval(out_s, out_b);
                        const std::string tag = label + " seg=" + seg_val + " mode=" + mode_val;
                        check(bit_eq(out_s, ref_s) && bit_eq(out_b, ref_b), tag + " 0-ULP");
                    }
                }
            };

            // Three-region boundary values: desc_key 0xBBFF/0xBC00/0xC7FF/0xC800 plus specials.
            // desc_key = 0x8000 | mag for negative finite BF16:
            // 0xBBFF -> BF16 0xBBFF, 0xBC00 -> BF16 0xBC00, 0xC7FF -> BF16 0xC7FF, 0xC800 -> BF16 0xC800.
            {
                constexpr int pools = 50000;
                constexpr int lanes = 4;
                constexpr int rpl = 2;
                const std::array<uint16_t, 12> boundary_vals{
                    0x7f80u, 0x0000u, 0x8000u, 0xbbfeu, 0xbbffu, 0xbc00u,
                    0xbc01u, 0xc7feu, 0xc7ffu, 0xc800u, 0xff80u, 0x7fc0u};
                std::vector<uint16_t> raw(static_cast<size_t>(lanes * rpl) * pools, 0xc801u);
                for (int r = 0; r < lanes * rpl; ++r) {
                    const size_t base = static_cast<size_t>(r) * pools;
                    for (int p = 0; p < pools; ++p) {
                        if (p % 73 == 0) {
                            raw[base + static_cast<size_t>(p)] =
                                boundary_vals[static_cast<size_t>(p / 73 + r) % boundary_vals.size()];
                        }
                    }
                }
                verify_refined("refine_3region_boundaries_50k", pools, lanes, rpl, raw);
            }

            // Hot-zone lo_bins=2 overflow (>3584 pools in bin for 0xBC10/0xBC11) at 50K and 16K.
            for (int pools : {16384, 50000}) {
                constexpr int lanes = 4;
                constexpr int rpl = 1;
                std::vector<uint16_t> raw(static_cast<size_t>(lanes * rpl) * pools, 0xc400u);
                for (int r = 0; r < lanes * rpl; ++r) {
                    const size_t base = static_cast<size_t>(r) * pools;
                    for (int i = 0; i < 180; ++i) {
                        raw[base + static_cast<size_t>((i * 67 + r * 13) % pools)] = 0xbc02u;
                    }
                    int placed = 0;
                    for (int p = pools - 1; p >= 0 && placed < 4500; --p) {
                        if (raw[base + static_cast<size_t>(p)] == 0xc400u) {
                            raw[base + static_cast<size_t>(p)] = (placed & 1) ? 0xbc11u : 0xbc10u;
                            ++placed;
                        }
                    }
                }
                verify_refined("refine_lo2_overflow_" + std::to_string(pools), pools, lanes, rpl,
                               raw);
            }

            // Cold-zone lo_bins=128 overflow (>3584 pools in [0xC800..0xC87F]) at 50K and 16K.
            for (int pools : {16384, 50000}) {
                constexpr int lanes = 4;
                constexpr int rpl = 1;
                std::vector<uint16_t> raw(static_cast<size_t>(lanes * rpl) * pools, 0xd000u);
                for (int r = 0; r < lanes * rpl; ++r) {
                    const size_t base = static_cast<size_t>(r) * pools;
                    for (int i = 0; i < 120; ++i) {
                        raw[base + static_cast<size_t>((i * 89 + r * 29) % pools)] = 0xc700u;
                    }
                    int placed = 0;
                    for (int p = pools - 1; p >= 0 && placed < 4500; --p) {
                        if (raw[base + static_cast<size_t>(p)] == 0xd000u) {
                            raw[base + static_cast<size_t>(p)] =
                                static_cast<uint16_t>(0xc800u + (placed & 0x7fu));
                            ++placed;
                        }
                    }
                }
                verify_refined("refine_lo128_overflow_" + std::to_string(pools), pools, lanes, rpl,
                               raw);
            }
        }

        // Prefill 2D tiled pool scoring 16-bit memcmp parity across row counts and pool depths.
        {
            mx::config::ScopedUpdate fp32_matmul(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
            auto tile8_stock_scores = [](const Array& q, const Array& w, const Array& bank_f32) {
                const int rows = q.shape(0);
                std::vector<Array> chunks;
                chunks.reserve(static_cast<size_t>((rows + 7) / 8));
                for (int start = 0; start < rows; start += 8) {
                    const int end = std::min(rows, start + 8);
                    auto qt = mx::slice(q, {start, 0, 0}, {end, glm::index_heads, glm::index_dim});
                    auto wt = mx::slice(w, {start, 0}, {end, glm::index_heads});
                    auto s = mx::astype(glm::pool_scores(qt, wt, bank_f32), mx::bfloat16);
                    mx::eval(s);
                    chunks.push_back(std::move(s));
                }
                return chunks.size() == 1 ? std::move(chunks.front())
                                          : mx::concatenate(std::move(chunks), 0);
            };
            const std::array<int, 7> row_counts{1, 7, 8, 32, 65, 256, 1024};
            const std::array<int, 5> pool_counts{512, 513, 4099, 16384, 50003};
            auto rand_bf16 = [](mx::Shape shape, uint64_t seed, float scale = 1.f) {
                return mx::astype(
                    mx::random::normal(std::move(shape), mx::float32, 0.f, scale,
                                       mx::random::key(seed)),
                    mx::bfloat16);
            };
            for (int pools : pool_counts) {
                auto bank_bf16 = rand_bf16({pools, glm::index_dim}, 0x70663100u + pools);
                auto bank_fp32 = mx::astype(bank_bf16, mx::float32);
                mx::eval(bank_bf16, bank_fp32);
                for (int rows : row_counts) {
                    const uint64_t seed = 0x70663200u + static_cast<uint64_t>(pools) * 31u +
                                          static_cast<uint64_t>(rows);
                    auto q = rand_bf16({rows, glm::index_heads, glm::index_dim}, seed);
                    auto w = rand_bf16({rows, glm::index_heads}, seed + 1u, 0.1f);
                    mx::eval(q, w);
                    auto got_bf16 = vf::glm_mla_prefill::pool_scores(q, w, bank_bf16);
                    auto got_fp32 = vf::glm_mla_prefill::pool_scores(q, w, bank_fp32);
                    auto ref = tile8_stock_scores(q, w, bank_fp32);
                    const std::string tag = "prefill_pool_scores R=" + std::to_string(rows) +
                                            " pools=" + std::to_string(pools);
                    check(bit_eq(got_bf16, ref) && bit_eq(got_fp32, ref) &&
                              bit_eq(got_bf16, got_fp32),
                          tag + " 16-bit memcmp == 0");
                }
            }
        }

        // Prefill radix pool selection parity on extreme ties, signed zero, qNaN and 1M context.
        {
            auto rand_bf16 = [](mx::Shape shape, uint64_t seed) {
                return mx::astype(
                    mx::random::normal(std::move(shape), mx::float32, 0.f, 1.f,
                                       mx::random::key(seed)),
                    mx::bfloat16);
            };
            auto check_prefill_idx = [&](const std::string& label, const Array& scores, int past,
                                         int context) {
                const int rows = scores.shape(0);
                auto got = glm::prefill_pool_indices(scores, past, context);
                auto expected = glm::select_from_scores(scores, past, rows, context);
                mx::eval(got, expected);
                check(mx::array_equal(got, expected).item<bool>(),
                      "prefill_pool_indices " + label + " array_equal");
            };
            for (int pools : {16384, 65537, 262144}) {
                const int context = pools * glm::pool_width;
                const int rows = 4;
                const int past = context - rows;
                const std::string ptag = "pools=" + std::to_string(pools);

                // Random normal BF16 scores at 64K, 256K and 1M context.
                {
                    auto s = rand_bf16({rows, pools}, 0x70693100u + pools);
                    mx::eval(s);
                    check_prefill_idx("random " + ptag, s, past, context);
                }
                // Extreme ties forcing overflow past the threadgroup capture capacity.
                {
                    std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0xc000u);
                    for (int r = 0; r < rows; ++r) {
                        const size_t base = static_cast<size_t>(r) * pools;
                        for (int i = 0; i < 200; ++i) {
                            raw[base + static_cast<size_t>((i * 79 + r * 17) % pools)] = 0x3f80u;
                        }
                        int placed = 0;
                        for (int p = pools - 1; p >= 0 && placed < 4200; --p) {
                            if (raw[base + static_cast<size_t>(p)] == 0xc000u) {
                                raw[base + static_cast<size_t>(p)] = 0x3f00u;
                                ++placed;
                            }
                        }
                    }
                    auto s = mx::view(Array(raw.data(), {rows, pools}, mx::uint16), mx::bfloat16);
                    mx::eval(s);
                    check_prefill_idx("extreme_ties " + ptag, s, past, context);
                }
                // Signed zeros (+0.0 and -0.0) tying around the top-512 cutoff.
                {
                    std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0xbf80u);
                    for (int r = 0; r < rows; ++r) {
                        const size_t base = static_cast<size_t>(r) * pools;
                        for (int i = 0; i < 128; ++i) {
                            raw[base + static_cast<size_t>((i * 53 + r * 11) % pools)] = 0x3f80u;
                        }
                        for (int p = 0; p < pools; p += 3) {
                            if (raw[base + static_cast<size_t>(p)] == 0xbf80u) {
                                raw[base + static_cast<size_t>(p)] = ((p + r) & 1) ? 0x8000u : 0x0000u;
                            }
                        }
                    }
                    auto s = mx::view(Array(raw.data(), {rows, pools}, mx::uint16), mx::bfloat16);
                    mx::eval(s);
                    check_prefill_idx("signed_zero " + ptag, s, past, context);
                }
                // qNaN and Inf values mixed with finite scores (qNaN always ranks last).
                {
                    std::vector<uint16_t> raw(static_cast<size_t>(rows) * pools, 0x7fc0u);
                    for (int r = 0; r < rows; ++r) {
                        const size_t base = static_cast<size_t>(r) * pools;
                        for (int i = 0; i < 1200; ++i) {
                            const size_t idx = static_cast<size_t>((i * 97 + r * 23) % pools);
                            raw[base + idx] = (i % 41 == 0)   ? 0x7f80u
                                              : (i % 43 == 0) ? 0xff80u
                                                              : static_cast<uint16_t>(0x3c00u + (i & 0x7fu));
                        }
                    }
                    auto s = mx::view(Array(raw.data(), {rows, pools}, mx::uint16), mx::bfloat16);
                    mx::eval(s);
                    check_prefill_idx("qnan_inf " + ptag, s, past, context);
                }
                // Predominantly qNaN row (< 512 finite scores) matches 2-pass radix fallback.
                {
                    std::vector<uint16_t> raw(static_cast<size_t>(pools), 0x7fc0u);
                    for (int i = 0; i < 100; ++i) {
                        raw[static_cast<size_t>((i * 97) % pools)] =
                            static_cast<uint16_t>(0x3c00u + (i & 0x3fu));
                    }
                    auto s = mx::view(Array(raw.data(), {1, pools}, mx::uint16), mx::bfloat16);
                    mx::eval(s);
                    auto got = glm::prefill_pool_indices(s, context - 1, context);
                    ScopedOptEnv e_fast("VESPERFORGE_GLM_DECODE_FAST_SELECT", "0");
                    auto ref_radix = glm::decode_pool_indices(s, context - 1, context);
                    mx::eval(got, ref_radix);
                    check(mx::array_equal(got, ref_radix).item<bool>(),
                          "prefill_pool_indices qnan_fill " + ptag + " array_equal");
                }
            }
            // Context past decode_max_radix_pools falls back cleanly to CAPTURE = false.
            {
                const int pools = glm::decode_max_radix_pools + 17;
                const int context = pools * glm::pool_width;
                auto s = rand_bf16({1, pools}, 0x70693900u);
                mx::eval(s);
                check_prefill_idx("above_radix_cap", s, context - 1, context);
            }
        }

        // Exact 0-ULP NAX prefill pool scoring and cutoff band rescoring parity.
        if (mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available()) {
            auto rand_bf16 = [](mx::Shape shape, uint64_t seed, float scale = 1.f) {
                return mx::astype(
                    mx::random::normal(std::move(shape), mx::float32, 0.f, scale,
                                       mx::random::key(seed)),
                    mx::bfloat16);
            };
            auto check_nax_exact = [&](const std::string& label, const Array& q, const Array& w,
                                       const Array& bank, int past, int context) {
                auto ref_scores = vf::glm_mla_prefill::pool_scores(q, w, bank);
                auto ref_ids = glm::prefill_pool_indices(ref_scores, past, context);
                auto got_ids = vf::glm_mla_prefill::nax_select_indices(q, w, bank, past, context);
                mx::eval(ref_ids, got_ids);
                check(mx::array_equal(got_ids, ref_ids).item<bool>(),
                      "nax_select_indices " + label + " 0-ULP");
            };

            // Regular sizes, tail slices, pools <= pool_budget, and non-multiples.
            for (int pools : {128, 512, 513, 1029, 4099, 16384}) {
                auto bank = rand_bf16({pools, glm::index_dim}, 0x71001000u + pools);
                mx::eval(bank);
                for (int rows : {1, 7, 16, 35, 65, 130}) {
                    const uint64_t seed = 0x71002000u + static_cast<uint64_t>(pools) * 37u +
                                          static_cast<uint64_t>(rows);
                    auto q = rand_bf16({rows, glm::index_heads, glm::index_dim}, seed);
                    auto w = rand_bf16({rows, glm::index_heads}, seed + 1u, 0.1f);
                    mx::eval(q, w);
                    const int context = pools * glm::pool_width + 2;
                    const int past_full = std::max(0, pools * glm::pool_width - rows);
                    check_nax_exact("full R=" + std::to_string(rows) + " P=" + std::to_string(pools),
                                    q, w, bank, past_full, context);
                    if (pools >= 513 && rows == 35) {
                        check_nax_exact("ramped P=" + std::to_string(pools),
                                        q, w, bank, 2040, context);
                    }
                }
            }

            // High-16-bit collisions and large tie bands (> 2048 candidates forcing exact fallback).
            {
                constexpr int rows = 18;
                constexpr int pools = 4096;
                constexpr int context = pools * glm::pool_width;
                std::vector<float> bank_host(static_cast<size_t>(pools) * glm::index_dim, 0.5f);
                for (int p = 0; p < pools; ++p) {
                    const float bump = (p % 17 == 0) ? 0.5078125f : ((p % 19 == 0) ? 0.4921875f : 0.5f);
                    bank_host[static_cast<size_t>(p) * glm::index_dim] = bump;
                }
                auto bank = mx::astype(Array(bank_host.data(), {pools, glm::index_dim}, mx::float32),
                                       mx::bfloat16);
                auto q = rand_bf16({rows, glm::index_heads, glm::index_dim}, 0x71003001u, 0.5f);
                auto w = rand_bf16({rows, glm::index_heads}, 0x71003002u, 0.1f);
                mx::eval(bank, q, w);
                check_nax_exact("ties_and_band_overflow", q, w, bank, context - rows, context);
            }

            // Severe cancellation across the ReLU boundary.
            {
                constexpr int rows = 20;
                constexpr int pools = 2053;
                constexpr int context = pools * glm::pool_width;
                std::vector<float> q_host(static_cast<size_t>(rows) * glm::index_heads * glm::index_dim);
                std::vector<float> b_host(static_cast<size_t>(pools) * glm::index_dim);
                for (int r = 0; r < rows; ++r) {
                    for (int h = 0; h < glm::index_heads; ++h) {
                        for (int d = 0; d < glm::index_dim; ++d) {
                            const size_t idx = (static_cast<size_t>(r) * glm::index_heads + h) * glm::index_dim + d;
                            q_host[idx] = (d < 64) ? 64.0f : -64.0f;
                            if (d == (r + h) % 64) q_host[idx] += 0.25f;
                        }
                    }
                }
                for (int p = 0; p < pools; ++p) {
                    for (int d = 0; d < glm::index_dim; ++d) {
                        const float eps = ((p + d) % 7 == 0) ? 0.0625f : -0.0625f;
                        b_host[static_cast<size_t>(p) * glm::index_dim + d] = 1.0f + eps;
                    }
                }
                auto q = mx::astype(Array(q_host.data(), {rows, glm::index_heads, glm::index_dim}, mx::float32),
                                    mx::bfloat16);
                auto bank = mx::astype(Array(b_host.data(), {pools, glm::index_dim}, mx::float32),
                                       mx::bfloat16);
                auto w = rand_bf16({rows, glm::index_heads}, 0x71004001u, 0.25f);
                mx::eval(q, bank, w);
                check_nax_exact("severe_cancellation_relu", q, w, bank, context - rows, context);
            }

            // Extreme scales, subnormals, overflow, negative weights, and NaN poisoning.
            {
                constexpr int rows = 8;
                constexpr int pools = 1024;
                constexpr int context = pools * glm::pool_width;
                auto base_q = rand_bf16({rows, glm::index_heads, glm::index_dim}, 0x71005001u, 1.f);
                auto base_w = rand_bf16({rows, glm::index_heads}, 0x71005002u, 0.1f);
                auto base_b = rand_bf16({pools, glm::index_dim}, 0x71005003u, 1.f);
                mx::eval(base_q, base_w, base_b);

                // All non-positive weights.
                auto neg_w = -mx::abs(base_w);
                mx::eval(neg_w);
                check_nax_exact("all_nonpos_weights", base_q, neg_w, base_b, context - rows, context);

                // NaN and Inf poisoning in bank and query.
                std::vector<float> b_poison(static_cast<size_t>(pools) * glm::index_dim, 0.25f);
                b_poison[13 * glm::index_dim + 5] = std::numeric_limits<float>::quiet_NaN();
                b_poison[77 * glm::index_dim + 9] = std::numeric_limits<float>::infinity();
                b_poison[129 * glm::index_dim + 3] = 1e-38f;
                b_poison[257 * glm::index_dim + 7] = 1e25f;
                auto bank_poison = mx::astype(Array(b_poison.data(), {pools, glm::index_dim}, mx::float32),
                                              mx::bfloat16);
                mx::eval(bank_poison);
                check_nax_exact("nan_inf_subnormal_extreme", base_q, base_w, bank_poison,
                                context - rows, context);

                // Tiny normal weights (2^-70) paired with 2^-62 query and 2^60 bank must trigger
                // exact fallback instead of flushing sg_norms to zero before multiplying by K_max.
                std::vector<float> q_ftz(static_cast<size_t>(rows) * glm::index_heads * glm::index_dim);
                std::vector<float> b_ftz(static_cast<size_t>(pools) * glm::index_dim);
                std::vector<float> w_ftz(static_cast<size_t>(rows) * glm::index_heads, 0x1.0p-70f);
                for (size_t i = 0; i < q_ftz.size(); ++i) {
                    const float sign = (i % 128 < 64) ? 1.0f : -1.0f;
                    q_ftz[i] = sign * 0x1.0p-62f * (1.0f + static_cast<float>((i * 13) % 7) * 0x1.0p-6f);
                }
                for (size_t i = 0; i < b_ftz.size(); ++i) {
                    b_ftz[i] = 0x1.0p60f * (1.0f + static_cast<float>((i * 17) % 11) * 0x1.0p-6f);
                }
                auto q_tiny = mx::astype(
                    Array(q_ftz.data(), {rows, glm::index_heads, glm::index_dim}, mx::float32),
                    mx::bfloat16);
                auto b_huge = mx::astype(
                    Array(b_ftz.data(), {pools, glm::index_dim}, mx::float32), mx::bfloat16);
                auto w_tiny = mx::astype(
                    Array(w_ftz.data(), {rows, glm::index_heads}, mx::float32), mx::bfloat16);
                mx::eval(q_tiny, b_huge, w_tiny);
                check_nax_exact("tiny_weight_ftz_fallback", q_tiny, w_tiny, b_huge,
                                context - rows, context);
            }

            // A/B env switch parity: VESPERFORGE_GLM_INDEXER_NAX=0 vs 1 on attend_sparse.
            {
                constexpr int rows = 48;
                constexpr int pools = 1024;
                constexpr int total = pools * glm::pool_width;
                constexpr int past = total - rows;
                auto q = rand_bf16({rows, glm::heads, glm::rank}, 0x71006001u, 0.5f);
                auto latent = rand_bf16({total, glm::rank}, 0x71006002u, 0.5f);
                auto iq = rand_bf16({rows, glm::index_heads, glm::index_dim}, 0x71006003u, 1.f);
                auto iw = rand_bf16({rows, glm::index_heads}, 0x71006004u, 0.1f);
                auto bank = rand_bf16({pools, glm::index_dim}, 0x71006005u, 1.f);
                mx::eval(q, latent, iq, iw, bank);

                Array out_off(0.0f);
                Array out_on(0.0f);
                {
                    ScopedOptEnv e_off("VESPERFORGE_GLM_INDEXER_NAX", "0");
                    const auto before = vf::glm_mla_prefill::counts.nax_select_calls;
                    out_off = glm::prefill_sparse_attention(q, latent, iq, iw, bank, past, false);
                    mx::eval(out_off);
                    check(vf::glm_mla_prefill::counts.nax_select_calls == before,
                          "VESPERFORGE_GLM_INDEXER_NAX=0 skips NAX path");
                }
                {
                    ScopedOptEnv e_on("VESPERFORGE_GLM_INDEXER_NAX", "1");
                    const auto before = vf::glm_mla_prefill::counts.nax_select_calls;
                    out_on = glm::prefill_sparse_attention(q, latent, iq, iw, bank, past, false);
                    mx::eval(out_on);
                    check(vf::glm_mla_prefill::counts.nax_select_calls > before,
                          "VESPERFORGE_GLM_INDEXER_NAX=1 uses NAX path");
                }
                check(bit_eq(out_off, out_on),
                      "VESPERFORGE_GLM_INDEXER_NAX=0 vs 1 attend_sparse 0-ULP");
            }
        }
    }
    if (argc > 1 && std::string_view(argv[1]) == "--sweep") {
        sweep_head_tiles(200'000);
        sweep_head_tiles(65'536);
    }
    if (bench) {
        for (int context : {65'536, 131'072, 200'000}) {
            bench_depth(context);
        }
        bench_embed();
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
