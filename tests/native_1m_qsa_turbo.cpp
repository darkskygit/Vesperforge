// QSA decode and prefill selection at 1M context: bitwise parity of the fused BF16 key
// route with the FP32 head-score route, and matched timings of both.
// Build with MLX 0.32.5. Prefill comparisons check external metallibs when present and
// standalone inline Metal kernels otherwise.
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_1m_qsa_turbo.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_1m_qsa_turbo
//   target/native_1m_qsa_turbo [--parity] [--bench] [--prefill] [--standalone]
#include "attention.hpp"
#include "flash_batch_qsa.hpp"
#include "qsa_block_keys.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mx = mlx::core;
namespace qsa = vf::qsa_singleton;
namespace keys = vf::qsa_block_keys;
namespace batch = vf::flash_batch_qsa;
namespace native = vf::qsa_native;
namespace reference = vf::omlx_qsa;

static void equal_ids(const mx::array& got, const mx::array& expected, const std::string& what) {
    if (got.dtype() != expected.dtype() || got.shape() != expected.shape()) {
        throw std::runtime_error(what + ": shape or dtype mismatch");
    }
    if (!mx::array_equal(got, expected).item<bool>()) {
        const auto a = mx::contiguous(got);
        const auto b = mx::contiguous(expected);
        mx::eval(a, b);
        size_t i = 0;
        while (i < a.size() && a.data<int32_t>()[i] == b.data<int32_t>()[i]) ++i;
        std::fprintf(stderr, "%s: first mismatch at %zu (%d vs %d)\n", what.c_str(), i,
                     a.data<int32_t>()[i], b.data<int32_t>()[i]);
        throw std::runtime_error(what + ": token ids differ");
    }
}

// Bank values: 0 random normal, 1 few distinct values (many tied scores), 2 all zero.
static mx::array make_bank(int blocks, int kind, uint64_t seed, mx::Dtype dtype = mx::bfloat16) {
    if (kind == 2) {
        return mx::zeros({blocks, 128}, dtype);
    }
    auto x = mx::random::normal({blocks, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
    if (kind == 1) {
        x = mx::round(mx::multiply(x, mx::array(0.75f)));
    }
    return mx::astype(x, dtype);
}

static mx::array make_queries(int rows, int kind, uint64_t seed, mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::random::normal({rows, 4, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
    if (kind == 1) {
        x = mx::round(x);
    }
    return mx::astype(x, dtype);
}

static mx::array fp32(const mx::array& bank) { return mx::astype(bank, mx::float32); }

static mx::array rows_of(const mx::array& q, int first, int count) {
    return mx::slice(q, {first, 0, 0}, {first + count, 4, 128});
}

static mx::array prefix(const mx::array& bank, int blocks) {
    return blocks == bank.shape(0) ? bank : mx::slice(bank, {0, 0}, {blocks, 128});
}

static std::optional<batch::Tokens> lane_tokens(const mx::array& q, std::span<const mx::array> banks,
                                               std::span<const int> blocks, std::span<const int> key_tokens,
                                               int rpl) {
    if (rpl == 2) return batch::pair_tokens(q, banks, blocks, key_tokens);
    std::vector<int> tails;
    tails.reserve(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) tails.push_back(key_tokens[i] - 4 * blocks[i]);
    if (auto fused = keys::tokens(q, banks, blocks, tails, 1)) {
        return batch::Tokens{std::move(fused->rows), std::move(fused->packed)};
    }
    return std::nullopt;
}

static int parity_cases = 0;

static void check_decode(int blocks, int kind) {
    const uint64_t seed = 1000 * blocks + kind;
    std::vector<mx::array> banks;
    for (int n = 0; n < 4; ++n) {
        banks.push_back(make_bank(blocks + n, kind, seed + n));
    }
    for (int tail = 0; tail < 4; ++tail) {
        auto q = make_queries(1, kind, seed + 10 + tail);
        auto expected = qsa::tokens(qsa::row_head_scores(q, fp32(banks[0])), 4 * blocks + tail);
        const std::array<mx::array, 1> bank{banks[0]};
        const std::array<int, 1> count{blocks}, tails{tail};
        auto got = keys::tokens(q, bank, count, tails, 1);
        if (!expected || !got) throw std::runtime_error("single-row selector declined");
        equal_ids(got->rows[0], *expected, "single row blocks=" + std::to_string(blocks));
        ++parity_cases;
    }
    for (int width = 1; width <= 4; ++width) {
        for (int rpl : {1, 2}) {
            if (width == 1 && rpl == 1) continue;
            auto q = make_queries(rpl * width, kind, seed + 30 + width * 2 + rpl);
            std::vector<int> counts, tokens;
            for (int n = 0; n < width; ++n) {
                for (int j = 0; j < rpl; ++j) {
                    counts.push_back(blocks + n - (rpl - 1 - j));
                    tokens.push_back(4 * counts.back() + (n + j + 3) % 4);
                }
            }
            std::vector<mx::array> got;
            if (width == 1) {
                auto pick = qsa::pair_tokens(q, banks.front(), {counts[0], counts[1]}, {tokens[0], tokens[1]});
                if (!pick) throw std::runtime_error("pair selector declined");
                got.assign(pick->begin(), pick->end());
            } else {
                auto pick = lane_tokens(q, std::span(banks).first(width), counts, tokens, rpl);
                if (!pick) throw std::runtime_error("batched selector declined");
                got = std::move(*pick);
            }
            for (int r = 0; r < rpl * width; ++r) {
                auto dots = qsa::row_head_scores(rows_of(q, r, 1), fp32(prefix(banks[r / rpl], counts[r])));
                auto expected = qsa::tokens(dots, tokens[r]);
                if (!expected) throw std::runtime_error("reference selector declined");
                equal_ids(got[r], *expected, "decode width=" + std::to_string(width) + " rpl=" +
                          std::to_string(rpl) + " row=" + std::to_string(r));
                ++parity_cases;
            }
        }
    }
}

using Clock = std::chrono::steady_clock;

struct Measurement {
    double ms;
    size_t peak;
};

template<class Build>
static Measurement measure(int iterations, Build&& build) {
    for (int i = 0; i < 3; ++i) mx::eval(build());
    mx::reset_peak_memory();
    const auto start = Clock::now();
    for (int i = 0; i < iterations; ++i) mx::eval(build());
    return {std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iterations,
            mx::get_peak_memory()};
}

static void report(const char* stage, int rows, int blocks, Measurement before, Measurement after) {
    std::printf("%s rows=%d blocks=%d: %.3f -> %.3f ms (%+.2f%% latency); "
                "peak active %.1f -> %.1f MB\n", stage, rows, blocks, before.ms, after.ms,
                100 * (after.ms - before.ms) / before.ms, before.peak / 1e6, after.peak / 1e6);
}

// NAX form of the prefill sheet: per head one 16 × TSN tile in a single FP32 accumulation over all 128 dimensions.
static constexpr auto prefill_nax_score_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    constexpr int D = 128;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int M = int(queries_shape[2]);
    const int N = int(bank_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * 16;
    const int n_off = (int(threadgroup_position_in_grid.x) * SG + int(sg)) * TSN;
    if (n_off >= N) {
        return;
    }
    const int rows = min(16, M - row0);
    const int cols = min(TSN, N - n_off);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, TSN, D, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    threadgroup float tiles[SG][4][16 * TSN];
    for (int h = 0; h < 4; ++h) {
        metal::tensor<device T, extents_t, metal::tensor_inline> q0(
            (device T*)queries + (size_t(h) * M + row0) * D, extents_t(D, rows), strides_t{1, D});
        metal::tensor<device T, extents_t, metal::tensor_inline> k0(
            (device T*)bank + size_t(n_off) * D, extents_t(D, cols), strides_t{1, D});
        using a_t = decltype(q0.template slice<D, 16>(0, 0));
        using b_t = decltype(k0.template slice<D, TSN>(0, 0));
        auto acc = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); i++) {
            acc[i] = 0.0f;
        }
        op.run(q0, k0, acc);
        metal::tensor<threadgroup float, extents_t, metal::tensor_inline> tile(
            tiles[sg][h], extents_t(TSN, 16), strides_t{1, TSN});
        acc.store(tile);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float div = divisor[0];
    const int offset = bounds[0];
    for (int i = int(lane); i < 16 * TSN; i += 32) {
        const int r = i / TSN;
        const int c = i % TSN;
        if (r >= rows || c >= cols) continue;
        const int m = row0 + r;
        const int n = n_off + c;
        float v[4];
        for (int h = 0; h < 4; ++h) v[h] = tiles[sg][h][r * TSN + c];
        float total = 0.0f;
        for (int h = 0; h < 4; ++h) total += max(v[h], 0.0f);
        out[size_t(m) * N + n] = n < (offset + m + 1) / 4
            ? metal::precise::divide(total, div) : as_type<float>(0xFF7FFFFFu);
    }
)metal";

static mx::array prefill_scores_nax(const mx::array& queries, const mx::array& bank, int offset) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_qsa_prefill_scores_nax", {"queries", "bank", "divisor", "bounds"}, {"out"}, prefill_nax_score_source,
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n", true);
    constexpr int tsn = 16, sg = 4;
    const int rows = queries.shape(2);
    const int blocks = bank.shape(0);
    const int32_t bound[] = {offset};
    const int groups = (blocks + tsn * sg - 1) / (tsn * sg);
    return kernel({queries, bank, keys::divisor(), mx::array(bound, {1}, mx::int32)}, {{1, rows, blocks}}, {mx::float32},
                  {groups * sg * 32, (rows + 15) / 16, 1}, {sg * 32, 1, 1},
                  {{"T", queries.dtype()}, {"TSN", tsn}, {"SG", sg}},
                  std::nullopt, false, {})[0];
}


static mx::array vendor_scores(const mx::array& q, const mx::array& bank, int offset) {
    return reference::qsa_indexer_scores(q, mx::reshape(bank, {1, 1, bank.shape(0), 128}), 4, offset, {});
}

static mx::array vendor_picks(const mx::array& scores) {
    return mx::astype(reference::qsa_topk_indices(scores, 512, {}), mx::int32);
}

static mx::array sheet_picks(const mx::array& scores, int offset) {
    return mx::reshape(keys::prefill_select(scores, offset, 0), {1, scores.shape(1), 512});
}

static int count_score_diffs(const mx::array& got, const mx::array& ref) {
    mx::eval(got, ref);
    int diffs = 0;
    const int rows = got.shape(1);
    const int blocks = got.shape(2);
    for (int start = 0; start < rows; start += 128) {
        const int stop = std::min(start + 128, rows);
        auto a = mx::view(mx::slice(got, {0, start, 0}, {1, stop, blocks}), mx::uint32);
        auto b = mx::view(mx::slice(ref, {0, start, 0}, {1, stop, blocks}), mx::uint32);
        diffs += mx::sum(mx::astype(mx::not_equal(a, b), mx::int32)).item<int>();
    }
    return diffs;
}

static void check_prefill(int rows, int blocks, int kind, mx::Dtype dtype, bool bench) {
    const int offset = 4 * blocks - rows - 3;
    const auto query = make_queries(rows, kind, 300 + kind, dtype);
    const auto q = mx::contiguous(mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0));
    const auto bank = make_bank(blocks, kind, 400 + kind, dtype);
    mx::eval(q, bank);
    {
        auto ref = vendor_scores(q, bank, offset);
        const int blocks = bank.shape(0);
        std::vector<mx::array> parts;
        for (int start = 0; start < rows; start += 64) {
            auto part = native::portable_picks(mx::slice(ref, {0, start, 0}, {1, std::min(start + 64, rows), blocks}));
            mx::eval(part);
            parts.push_back(std::move(part));
        }
        const auto want = mx::concatenate(parts, 1);
        auto steel = keys::prefill_scores(q, bank, offset);
        const int diff = count_score_diffs(steel, ref);
        std::printf("prefill rows=%d blocks=%d kind=%d dtype=%s: Steel score mismatches=%d/%zu",
                    rows, blocks, kind, dtype == mx::bfloat16 ? "bf16" : "fp16", diff, ref.size());
        if (diff != 0) throw std::runtime_error("Steel scores differ");
        equal_ids(vendor_picks(ref), want, "reference top-512");
        equal_ids(sheet_picks(steel, offset), want, "self-contained top-512");
        if (bench && mx::metal::is_nax_available()) {
            auto nax = prefill_scores_nax(q, bank, offset);
            const int nax_diffs = count_score_diffs(nax, ref);
            int id_diffs = mx::sum(mx::astype(mx::not_equal(sheet_picks(nax, offset), want), mx::int32)).item<int>();
            std::printf("; NAX score mismatches=%d/%zu, top-512 ID mismatches=%d", nax_diffs, ref.size(), id_diffs);
        }
        std::puts("; Steel top-512 0 mismatches");
    }
    if (!bench) return;

    mx::clear_cache();
    auto before = measure(10, [&] { return std::vector<mx::array>{vendor_picks(vendor_scores(q, bank, offset))}; });
    mx::clear_cache();
    auto after = measure(10, [&] { return std::vector<mx::array>{sheet_picks(vendor_scores(q, bank, offset), offset)}; });
    report("prefill vendor score + selection", rows, blocks, before, after);
    mx::clear_cache();
    auto steel = measure(10, [&] { return std::vector<mx::array>{sheet_picks(keys::prefill_scores(q, bank, offset), offset)}; });
    report("prefill standalone Steel + selection", rows, blocks, before, steel);
    if (mx::metal::is_nax_available()) {
        mx::clear_cache();
        auto nax = measure(10, [&] { return std::vector<mx::array>{sheet_picks(prefill_scores_nax(q, bank, offset), offset)}; });
        report("prefill experimental NAX score + selection", rows, blocks, before, nax);
    }
}

static void check_prefill_route(bool standalone) {
    constexpr int rows = 1024, blocks = 260000, heads = 16;
    const int offset = 4 * blocks - rows;
    const auto iq = standalone ? mx::zeros({rows, 4, 128}, mx::bfloat16) : make_queries(rows, 0, 85);
    const auto bank = standalone ? mx::zeros({blocks, 128}, mx::bfloat16) : make_bank(blocks, 0, 86);
    const auto q = mx::astype(mx::random::normal({rows, heads, 256}), mx::bfloat16);
    const auto k = mx::contiguous(mx::broadcast_to(mx::astype(mx::reshape(mx::remainder(mx::arange(4 * blocks),
        mx::array(17)), {1, 4 * blocks, 1}), mx::bfloat16), {2, 4 * blocks, 256}));
    mx::eval(q, k, iq, bank);
    if (reference::kernel_root().empty() != standalone) throw std::runtime_error("unexpected reference library");
    const int tile = native::score_tile_rows(blocks);
    if (tile >= rows) throw std::runtime_error("route check requires multiple tiles");
    mx::reset_peak_memory();
    const auto old_counts = native::counts;
    const auto route = native::route(q, k, k, iq, bank);
    if (route != native::Route::nax) throw std::runtime_error("NAX attention did not activate");
    auto actual = native::rows(q, k, k, iq, bank, offset, route);
    if (native::counts.native_score_flushes != old_counts.native_score_flushes ||
        native::counts.sheet_select_rows - old_counts.sheet_select_rows != rows) {
        throw std::runtime_error("prefill tiles did not all use the asynchronous selector");
    }
    mx::async_eval(actual);
    mx::eval(actual);
    const size_t peak = mx::get_peak_memory();
    std::vector<mx::array> control;
    for (int start = 0; start < rows; start += tile) {
        const int stop = std::min(start + tile, rows);
        const int m = stop - start;
        const int past = offset + start;
        auto qi = mx::expand_dims(mx::transpose(rows_of(iq, start, m), {1, 0, 2}), 0);
        auto query = mx::expand_dims(mx::transpose(mx::slice(q, {start, 0, 0}, {stop, heads, 256}), {1, 0, 2}), 0);
        mx::array ids(0);
        if (standalone) {
            auto ends = mx::reshape(mx::arange(past + 1, past + m + 1, mx::int32), {m, 1});
            auto count = mx::floor_divide(ends, mx::array(4));
            ids = count - 512 + mx::arange(512, mx::int32);
        } else {
            ids = mx::reshape(vendor_picks(vendor_scores(qi, bank, past)), {m, 512});
        }
        auto kv = mx::expand_dims(k, 0);
        auto out = mx::squeeze(native::nax_attention(query, kv, kv, mx::contiguous(ids), past), 0);
        mx::eval(out);
        control.push_back(std::move(out));
    }
    auto expected = mx::concatenate(control, 0);
    if (!mx::array_equal(mx::view(actual, mx::uint16), mx::view(expected, mx::uint16)).item<bool>()) {
        throw std::runtime_error("prefill attention output bits differ");
    }
    std::printf("prefill NAX attention rows=%d blocks=%d tile=%d standalone=%s: 0 ULP, "
                "0 tile flushes, peak active %.1f MB\n", rows, blocks, tile, standalone ? "yes" : "no", peak / 1e6);
}

static void bench_decode(int blocks, int width, int layers, int rpl) {
    std::vector<std::vector<mx::array>> banks(layers);
    for (int l = 0; l < layers; ++l) {
        for (int n = 0; n < width; ++n) {
            banks[l].push_back(make_bank(blocks + n, 0, 800 + l * width + n));
            mx::eval(banks[l].back());
        }
    }
    const auto query = make_queries(width * rpl, 0, 950 + rpl);
    mx::eval(query);
    std::vector<int> count, key_tokens;
    for (int n = 0; n < width; ++n) {
        for (int j = 0; j < rpl; ++j) {
            count.push_back(blocks + n - (rpl - 1 - j));
            key_tokens.push_back(4 * count.back() + (j + 3) % 4);
        }
    }
    Measurement before;
    {
        std::vector<std::vector<mx::array>> mirrors(layers);
        for (int l = 0; l < layers; ++l) {
            for (const auto& bank : banks[l]) {
                mirrors[l].push_back(fp32(bank));
                mx::eval(mirrors[l].back());
            }
        }
        before = measure(20, [&] {
            std::vector<mx::array> out;
            for (int l = 0; l < layers; ++l) {
                if (width == 1) {
                    if (rpl == 1) {
                        out.push_back(*qsa::tokens(qsa::row_head_scores(query, mirrors[l][0]), key_tokens[0]));
                    } else {
                        auto pair = *qsa::pair_tokens(query, mirrors[l][0], {count[0], count[1]},
                                                     {key_tokens[0], key_tokens[1]});
                        out.insert(out.end(), pair.begin(), pair.end());
                    }
                } else {
                    std::vector<mx::array> scores;
                    for (int n = 0; n < width; ++n) {
                        auto q = rows_of(query, n * rpl, rpl);
                        scores.push_back(rpl == 1 ? qsa::row_head_scores(q, mirrors[l][n])
                                                  : qsa::pair_head_scores(q, mirrors[l][n]));
                    }
                    auto pick = rpl == 1 ? batch::tokens(scores, key_tokens)
                                         : batch::pair_tokens(scores, count, key_tokens);
                    out.push_back(*pick->packed);
                }
            }
            return out;
        });
    }
    mx::clear_cache();
    auto after = measure(20, [&] {
        std::vector<mx::array> out;
        for (int l = 0; l < layers; ++l) {
            if (width == 1) {
                std::vector<int> tails;
                for (int r = 0; r < rpl; ++r) tails.push_back(key_tokens[r] - 4 * count[r]);
                out.push_back(keys::tokens(query, banks[l], count, tails, rpl)->packed);
            } else {
                out.push_back(*lane_tokens(query, banks[l], count, key_tokens, rpl)->packed);
            }
        }
        return out;
    });
    std::printf("decode W=%d rows/lane=%d layers=%d blocks=%d: %.3f -> %.3f ms (%+.2f%% latency); "
                "peak active %.1f -> %.1f MB\n", width, rpl, layers, blocks, before.ms, after.ms,
                100 * (after.ms - before.ms) / before.ms, before.peak / 1e6, after.peak / 1e6);
}

int main(int argc, char** argv) {
    bool parity = argc == 1, bench = false, prefill = false, standalone = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        parity |= arg == "--parity";
        bench |= arg == "--bench";
        prefill |= arg == "--prefill";
        standalone |= arg == "--standalone";
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(size_t{128} << 20);
        mx::set_memory_limit(size_t{5} << 30);
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        const auto info = mx::device_info();
        std::printf("GPU architecture=%s, TF32=%d\n", std::get<std::string>(info.at("architecture")).c_str(),
                    mx::config::get("MLX_ENABLE_TF32", 1));
        if ((parity || bench) && !keys::qualified()) {
            throw std::runtime_error("fused QSA keys did not qualify");
        }
        if (parity) {
            for (int blocks : {600, 65537, 131073, 260000, 262144}) {
                for (int kind : {0, 1, 2}) check_decode(blocks, kind);
                std::printf("decode parity blocks=%d (random, tied, flat; 1 row, pair, W=2..4, 2W=4..8): exact\n",
                            blocks);
            }
            std::printf("decode parity: %d token lists bit-identical\n", parity_cases);
        }
        if (bench) {
            for (int width : {1, 2, 3, 4}) {
                for (int rpl : {1, 2}) bench_decode(260000, width, width == 1 ? 10 : 3, rpl);
            }
            // Regression gate: 33 consecutive unseen block widths (260000..260032, as 128 output
            // tokens grow the QSA index bank) must execute with zero Metal shader recompilation.
            keys::prewarm();
            auto grow_bank = make_bank(260064, 0, 991);
            auto grow_q = make_queries(2, 0, 992);
            mx::eval(grow_bank, grow_q);
            const auto t_grow = Clock::now();
            for (int step = 0; step <= 32; ++step) {
                const int b = 260000 + step;
                auto view = mx::slice(grow_bank, {0, 0}, {b, 128});
                auto pick = qsa::pair_tokens(grow_q, view, {b - 1, b}, {4 * b - 1, 4 * b});
                if (!pick) throw std::runtime_error("growing-width pair_tokens declined");
                mx::eval((*pick)[0], (*pick)[1]);
            }
            const double grow_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_grow).count() / 33.0;
            std::printf("growing-width decode pair blocks=260000..260032 (33 unseen widths): %.3f ms/step\n", grow_ms);
            if (grow_ms > 5.0) {
                throw std::runtime_error("growing-width QSA decode hit unexpected JIT stall");
            }
        }
        if (prefill) {
            for (int blocks : {131072, 260000}) {
                for (int kind : {0, 1, 2}) check_prefill(1024, blocks, kind, mx::bfloat16, kind == 0);
            }
            check_prefill(200, 65537, 0, mx::float16, false);
        }
        if (prefill || standalone) check_prefill_route(standalone);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
