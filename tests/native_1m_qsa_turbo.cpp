// QSA decode and prefill selection at 1M context: bitwise parity of the fused BF16 key
// route with the FP32 head-score route, and matched timings of both.
// Build with MLX 0.32.5. Prefill comparisons check external metallibs when present and
// standalone inline Metal kernels otherwise.
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_1m_qsa_turbo.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_1m_qsa_turbo
//   target/native_1m_qsa_turbo [--parity] [--bench] [--prefill] [--standalone] [--tiled] [--tiled-bench] [--growth] [--mtp]
#include "attention.hpp"
#include "flash_batch_qsa.hpp"
#include "flash_mtp.hpp"
#include "ple.hpp"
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

// Bank values: 0 random normal, 1 few distinct values (many tied scores), 2 all zero,
// 3 all equal positive, 4 all NaN.
static mx::array make_bank(int blocks, int kind, uint64_t seed, mx::Dtype dtype = mx::bfloat16) {
    if (kind == 2) {
        return mx::zeros({blocks, 128}, dtype);
    }
    if (kind == 3) {
        return mx::full({blocks, 128}, 0.25f, dtype);
    }
    if (kind == 4) {
        return mx::full({blocks, 128}, std::numeric_limits<float>::quiet_NaN(), dtype);
    }
    auto x = mx::random::normal({blocks, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
    if (kind == 1) {
        x = mx::round(mx::multiply(x, mx::array(0.75f)));
    }
    return mx::astype(x, dtype);
}

static mx::array make_queries(int rows, int kind, uint64_t seed, mx::Dtype dtype = mx::bfloat16) {
    if (kind == 3 || kind == 4) {
        return mx::full({rows, 4, 128}, 0.25f, dtype);
    }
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

static void check_portable_match(const mx::array& q, const mx::array& bank, int tail,
                                 const mx::array& got, const std::string& what) {
    const int blocks = bank.shape(0);
    auto head = qsa::row_head_scores(q, fp32(bank));
    auto score = mx::reshape(mx::sum(mx::maximum(head, mx::array(0.0f)), 0) / qsa::divisor(), {1, blocks});
    auto picks = qsa::portable_picks(score, 512);
    auto tok = mx::reshape(mx::expand_dims(picks, -1) * 4 + mx::arange(4, mx::int32), {1, 2048});
    if (tail > 0) {
        tok = mx::concatenate({tok, mx::reshape(mx::arange(4 * blocks, 4 * blocks + tail, mx::int32), {1, tail})}, 1);
    }
    equal_ids(got, tok, what);
}

static void check_decode(int blocks, int kind) {
    const uint64_t seed = 1000 * blocks + kind;
    const bool at_cap = blocks + 3 > keys::decode_max_blocks;
    std::vector<mx::array> banks;
    for (int n = 0; n < 4; ++n) {
        banks.push_back(make_bank(at_cap ? blocks : blocks + n, kind, seed + n));
    }
    for (int tail = 0; tail < 4; ++tail) {
        auto q = make_queries(1, kind, seed + 10 + tail);
        auto expected = qsa::tokens(qsa::row_head_scores(q, fp32(banks[0])), 4 * blocks + tail);
        const std::array<mx::array, 1> bank{banks[0]};
        const std::array<int, 1> count{blocks}, tails{tail};
        auto got = keys::tokens(q, bank, count, tails, 1);
        if (!expected || !got) throw std::runtime_error("single-row selector declined");
        equal_ids(got->rows[0], *expected, "single row blocks=" + std::to_string(blocks));
        if (kind != 4) {
            check_portable_match(q, banks[0], tail, got->rows[0], "single row portable blocks=" + std::to_string(blocks));
        }
        ++parity_cases;
    }
    for (int width = 1; width <= 4; ++width) {
        for (int rpl : {1, 2}) {
            if (width == 1 && rpl == 1) continue;
            auto q = make_queries(rpl * width, kind, seed + 30 + width * 2 + rpl);
            std::vector<int> counts, tokens;
            for (int n = 0; n < width; ++n) {
                for (int j = 0; j < rpl; ++j) {
                    const int c = (at_cap ? blocks - n : blocks + n) - (rpl - 1 - j);
                    counts.push_back(c);
                    tokens.push_back(4 * c + (n + j + 3) % 4);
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
                auto lane_bank = prefix(banks[r / rpl], counts[r]);
                auto dots = qsa::row_head_scores(rows_of(q, r, 1), fp32(lane_bank));
                auto expected = qsa::tokens(dots, tokens[r]);
                if (!expected) throw std::runtime_error("reference selector declined");
                equal_ids(got[r], *expected, "decode width=" + std::to_string(width) + " rpl=" +
                          std::to_string(rpl) + " row=" + std::to_string(r));
                if (kind != 4) {
                    check_portable_match(rows_of(q, r, 1), lane_bank, tokens[r] - 4 * counts[r], got[r],
                                         "decode portable width=" + std::to_string(width));
                }
                ++parity_cases;
            }
        }
    }
}

static void check_heterogeneous_decode(std::span<const int> lane_blocks, int kind) {
    const uint64_t seed = 77777 + kind;
    const int width = static_cast<int>(lane_blocks.size());
    std::vector<mx::array> banks;
    for (int n = 0; n < width; ++n) {
        banks.push_back(make_bank(lane_blocks[n], kind, seed + n));
    }
    for (int rpl : {1, 2}) {
        auto q = make_queries(rpl * width, kind, seed + 20 + rpl);
        for (int tail_shift = 0; tail_shift < 4; ++tail_shift) {
            std::vector<int> counts, tokens;
            for (int n = 0; n < width; ++n) {
                for (int j = 0; j < rpl; ++j) {
                    counts.push_back(lane_blocks[n] - (rpl - 1 - j));
                    tokens.push_back(4 * counts.back() + (tail_shift + n + j) % 4);
                }
            }
            auto pick = lane_tokens(q, banks, counts, tokens, rpl);
            if (!pick) throw std::runtime_error("heterogeneous batched selector declined");
            for (int r = 0; r < rpl * width; ++r) {
                auto lane_bank = prefix(banks[r / rpl], counts[r]);
                auto dots = qsa::row_head_scores(rows_of(q, r, 1), fp32(lane_bank));
                auto expected = qsa::tokens(dots, tokens[r]);
                if (!expected) throw std::runtime_error("heterogeneous reference selector declined");
                equal_ids((*pick)[r], *expected, "hetero rpl=" + std::to_string(rpl) + " row=" + std::to_string(r));
                if (kind != 4) {
                    check_portable_match(rows_of(q, r, 1), lane_bank, tokens[r] - 4 * counts[r], (*pick)[r],
                                         "hetero portable rpl=" + std::to_string(rpl));
                }
                ++parity_cases;
            }
            if (rpl == 1) {
                // Also verify flash_batch_qsa::tokens on uint32 block_keys (shared Stage 2).
                std::vector<mx::array> key_rows;
                for (int n = 0; n < width; ++n) {
                    const std::array<mx::array, 1> single{banks[n]};
                    const std::array<int, 1> c{counts[n]};
                    key_rows.push_back(keys::launch(rows_of(q, n, 1), single, c, 1, 0));
                }
                auto batched_keys = batch::tokens(key_rows, tokens);
                if (!batched_keys) throw std::runtime_error("flash_batch_qsa block_keys selector declined");
                for (int r = 0; r < width; ++r) {
                    equal_ids((*batched_keys)[r], (*pick)[r], "batch block_keys row=" + std::to_string(r));
                    ++parity_cases;
                }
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

static mx::array stock_prefill_scores(const mx::array& q, const mx::array& bank, int offset,
                                      int first_block = 0, int width = -1) {
    const int M = q.shape(2);
    const int cols = width < 0 ? bank.shape(0) - first_block : width;
    auto bank_slice = (first_block == 0 && cols == bank.shape(0))
        ? bank
        : mx::slice(bank, {first_block, 0}, {first_block + cols, 128});
    auto qf = mx::astype(mx::squeeze(q, 0), mx::float32);
    auto kf = mx::transpose(mx::astype(bank_slice, mx::float32));
    auto head = mx::matmul(qf, kf);
    auto summed = mx::divide(mx::sum(mx::maximum(head, mx::array(0.0f)), 0, false), keys::divisor());
    auto complete = mx::floor_divide(
        mx::add(mx::reshape(mx::arange(M, mx::int32), {M, 1}), mx::array(offset + 1)),
        mx::array(4));
    auto visible = mx::less(mx::arange(first_block, first_block + cols, mx::int32), complete);
    const float masked = std::bit_cast<float>(0xFF7FFFFFu);
    return mx::reshape(mx::where(visible, summed, mx::array(masked)), {1, M, cols});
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

// Standalone reference scorer, kept here as a bit-for-bit control.
static constexpr auto baseline_prefill_score_source = R"metal(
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

static mx::array baseline_prefill_scores(const mx::array& queries, const mx::array& bank, int offset) {
    constexpr int row_tile = 64;
    static const auto kernel = mx::fast::metal_kernel(
        "vf_qsa_baseline_prefill_scores", {"queries", "bank", "divisor", "bounds"}, {"out"}, baseline_prefill_score_source,
        "#include <metal_simdgroup_matrix>\n", true);
    const int rows = queries.shape(2);
    const int blocks = bank.shape(0);
    const int32_t bound[] = {offset};
    return kernel({queries, bank, keys::divisor(), mx::array(bound, {1}, mx::int32)}, {{1, rows, blocks}}, {mx::float32},
                  {((blocks + 63) / 64) * 128, (rows + row_tile - 1) / row_tile, 1}, {128, 1, 1},
                  {{"T", queries.dtype()}, {"BM", row_tile}}, std::nullopt, false, {})[0];
}

// Compare against the actual portable partition, including cutoff ties.
static void check_tiled_prefill(int rows, int blocks, int kind, mx::Dtype dtype, int offset) {
    const auto query = make_queries(rows, kind, 300 + kind, dtype);
    const auto q = mx::contiguous(mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0));
    const auto bank = make_bank(blocks, kind, 400 + kind, dtype);
    const auto tiled = (offset + 1) / 4 >= 512
        ? keys::prefill_tiled_picks(q, bank, offset)
        : mx::reshape(mx::astype(native::picks(keys::prefill_scores(q, bank, offset), offset), mx::int32),
                      {rows, 512});
    mx::eval(tiled);
    const bool is_nax = keys::current_variant() == keys::Variant::nax;
    for (int band_start = 0; band_start < rows; band_start += 512) {
        const int band_end = std::min(rows, band_start + 512);
        const int band_rows = band_end - band_start;
        const auto q_band = mx::contiguous(mx::slice(q, {0, 0, band_start, 0}, {1, 4, band_end, 128}));
        std::vector<mx::array> pick_parts;
        for (int col = 0; col < blocks; col += keys::prefill_block_tile) {
            const int width = std::min(keys::prefill_block_tile, blocks - col);
            auto want = is_nax
                ? stock_prefill_scores(q_band, bank, offset + band_start, col, width)
                : baseline_prefill_scores(q_band, mx::slice(bank, {col, 0}, {col + width, 128}),
                                          offset + band_start - 4 * col);
            // When col > 0 in non-NAX baseline, compare directly against stock as well.
            if (!is_nax && col > 0) {
                want = stock_prefill_scores(q_band, bank, offset + band_start, col, width);
            }
            auto got = keys::prefill_scores_tile(q_band, bank, offset + band_start, col, width);
            if (count_score_diffs(got, want) != 0) throw std::runtime_error("tiled FP32 score bits differ");
            if (col == 0 && !is_nax) {
                auto stock_want = stock_prefill_scores(q_band, bank, offset + band_start, 0, width);
                if (count_score_diffs(got, stock_want) != 0) {
                    throw std::runtime_error("simdgroup score bits differ from stock");
                }
            }
        }
        for (int start = 0; start < band_rows; start += 64) {
            const int end = std::min(band_rows, start + 64);
            const auto q_sub = mx::contiguous(mx::slice(q_band, {0, 0, start, 0}, {1, 4, end, 128}));
            const auto control = stock_prefill_scores(q_sub, bank, offset + band_start + start);
            const auto want = mx::reshape(native::portable_picks(control), {end - start, 512});
            equal_ids(mx::slice(tiled, {band_start + start, 0}, {band_start + end, 512}),
                      want, "tiled top-512");
        }
    }
    std::printf("Tiled prefill %d x %d kind=%d dtype=%s offset=%d: score bits and IDs exact\n",
                rows, blocks, kind, dtype == mx::bfloat16 ? "bf16" : "fp16", offset);
}

static void check_prefill_score_parity_gate() {
    // Prefill score parity: 0 diff bits against stock mx::matmul across sub-chunks, full chunks,
    // cross-tile boundaries, row counts {2, 7, 31, 33, 1970, 3438, 4096}, and up to 262,144 blocks.
    const auto bank_1m = make_bank(262144, 0, 501, mx::bfloat16);
    const auto q_1m = make_queries(4096, 0, 502, mx::bfloat16);
    mx::eval(bank_1m, q_1m);
    const auto q_full = mx::contiguous(mx::expand_dims(mx::transpose(q_1m, {1, 0, 2}), 0));
    mx::eval(q_full);

    // M=8 sub-chunks and cross-tile boundaries up to 262,144 blocks.
    for (int blocks : {600, 32768, 32769, 65536, 131072, 262144}) {
        auto bank = prefix(bank_1m, blocks);
        for (int rows : {2, 7, 8, 31, 33}) {
            auto q = mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, rows, 128}));
            const int offset = 4 * blocks - rows - 3;
            for (int col = 0; col < blocks; col += keys::prefill_block_tile) {
                const int width = std::min(keys::prefill_block_tile, blocks - col);
                auto got = keys::prefill_scores_tile(q, bank, offset, col, width);
                auto ref = stock_prefill_scores(q, bank, offset, col, width);
                if (count_score_diffs(got, ref) != 0) {
                    throw std::runtime_error("prefill score parity: diff at small rows / 1M blocks");
                }
            }
            // Cross-tile boundary slice spanning 16384 boundary.
            if (blocks > 16400) {
                const int first = 16384 - 17;
                const int width = std::min(4096, blocks - first);
                auto got = keys::prefill_scores_tile(q, bank, offset, first, width);
                auto ref = stock_prefill_scores(q, bank, offset, first, width);
                if (count_score_diffs(got, ref) != 0) {
                    throw std::runtime_error("prefill score parity: cross-tile boundary score diff");
                }
            }
            if ((offset + 1) / 4 >= 512) {
                auto picks = keys::prefill_tiled_picks(q, bank, offset);
                auto ref_full = stock_prefill_scores(q, bank, offset);
                auto want = mx::reshape(native::portable_picks(ref_full), {rows, 512});
                equal_ids(picks, want, "prefill score parity: small rows 1M picks");
            }
        }
    }

    // Large row counts {1970, 3438, 4096} at 262,144 blocks: verify full tile score bits
    // and full tiled top-512 picks against stock mx::matmul.
    for (int rows : {1970, 3438, 4096}) {
        auto q = mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, rows, 128}));
        const int blocks = 262144;
        const int offset = 4 * blocks - rows - 3;
        auto picks = keys::prefill_tiled_picks(q, bank_1m, offset);
        mx::eval(picks);
        for (int col = 0; col < blocks; col += keys::prefill_block_tile) {
            const int width = std::min(keys::prefill_block_tile, blocks - col);
            auto tile_got = keys::prefill_scores_tile(q, bank_1m, offset, col, width);
            mx::eval(tile_got);
            for (int r0 = 0; r0 < rows; r0 += 512) {
                const int r1 = std::min(rows, r0 + 512);
                auto q_band = mx::contiguous(mx::slice(q, {0, 0, r0, 0}, {1, 4, r1, 128}));
                auto got_slice = mx::slice(tile_got, {0, r0, 0}, {1, r1, width});
                auto ref_slice = stock_prefill_scores(q_band, bank_1m, offset + r0, col, width);
                if (count_score_diffs(got_slice, ref_slice) != 0) {
                    throw std::runtime_error("prefill score parity: large rows 262144 score diff");
                }
            }
        }
        // Verify selected IDs on boundary bands against full stock top-512.
        for (int r0 : {0, rows / 2 - 16, rows - 32}) {
            const int r1 = std::min(rows, r0 + 32);
            auto q_band = mx::contiguous(mx::slice(q, {0, 0, r0, 0}, {1, 4, r1, 128}));
            auto ref_band = stock_prefill_scores(q_band, bank_1m, offset + r0);
            auto want = mx::reshape(native::portable_picks(ref_band), {r1 - r0, 512});
            equal_ids(mx::slice(picks, {r0, 0}, {r1, 512}), want, "prefill score parity: large rows 262144 picks");
        }
    }

    // Cross-band regression: M=1041 (crosses band_rows=512 and 1024 with non-16 tail row)
    // x visible=32785 (multi-tile merge) matches stock 0 ULP across every band and top-512 ID.
    {
        constexpr int rows = 1041;
        constexpr int blocks = 32785;
        const int offset = 4 * blocks - rows - 3;
        auto q = mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, rows, 128}));
        auto bank = prefix(bank_1m, blocks);
        for (int col = 0; col < blocks; col += keys::prefill_block_tile) {
            const int width = std::min(keys::prefill_block_tile, blocks - col);
            auto got_tile = keys::prefill_scores_tile(q, bank, offset, col, width);
            mx::eval(got_tile);
            for (int r0 = 0; r0 < rows; r0 += 521) {
                const int r1 = std::min(rows, r0 + 521);
                auto q_band = mx::contiguous(mx::slice(q, {0, 0, r0, 0}, {1, 4, r1, 128}));
                auto ref_slice = stock_prefill_scores(q_band, bank, offset + r0, col, width);
                if (count_score_diffs(mx::slice(got_tile, {0, r0, 0}, {1, r1, width}), ref_slice) != 0) {
                    throw std::runtime_error("prefill score parity: M=1041 x N=32785 score diff");
                }
            }
        }
        for (int band : {512, 1024}) {
            auto picks = keys::prefill_tiled_picks(q, bank, offset, {}, band);
            mx::eval(picks);
            for (int r0 = 0; r0 < rows; r0 += 256) {
                const int r1 = std::min(rows, r0 + 256);
                auto q_band = mx::contiguous(mx::slice(q, {0, 0, r0, 0}, {1, 4, r1, 128}));
                auto ref_band = stock_prefill_scores(q_band, bank, offset + r0);
                auto want = mx::reshape(native::portable_picks(ref_band), {r1 - r0, 512});
                equal_ids(mx::slice(picks, {r0, 0}, {r1, 512}), want,
                          "prefill score parity: M=1041 x N=32785 cross-band picks");
            }
        }
    }

    // NaN propagation parity for NAX (simdgroup prefill_score_source uses Metal max(v, 0.0f)).
    if (keys::current_variant() == keys::Variant::nax) {
        const int M = 33, N = 600, offset = 4 * N - M - 3;
        auto q_nan = mx::where(
            mx::reshape(mx::arange(4 * M * 128, mx::int32) == 2 * M * 128 + 17 * 128, {1, 4, M, 128}),
            mx::array(std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
            mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, M, 128})));
        auto bank = prefix(bank_1m, N);
        auto got = keys::prefill_scores(q_nan, bank, offset);
        auto ref = stock_prefill_scores(q_nan, bank, offset);
        if (count_score_diffs(got, ref) != 0) {
            throw std::runtime_error("prefill score parity: NaN propagation score diff");
        }
        auto all_nan_bank = make_bank(N, 4, 503, mx::bfloat16);
        auto got_all = keys::prefill_scores(mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, M, 128})),
                                            all_nan_bank, offset);
        auto ref_all = stock_prefill_scores(mx::contiguous(mx::slice(q_full, {0, 0, 0, 0}, {1, 4, M, 128})),
                                            all_nan_bank, offset);
        if (count_score_diffs(got_all, ref_all) != 0) {
            throw std::runtime_error("prefill score parity: all-NaN bank score diff");
        }
    }
    std::puts("prefill score parity (0 diff bits vs stock across M=2..4096, N=600..262144, cross-tile, NaN): exact");
}

static void check_prefill_self_consistency_gate() {
    // Self-consistency: row-slot invariance inside 16-row and 64-row tiles, tile cut invariance,
    // SLC band-width invariance, and batch-size invariance (M=8 vs M=64 vs M=2048).
    const int blocks = 65537;
    const auto bank = make_bank(blocks, 0, 601, mx::bfloat16);
    const auto q2048 = mx::contiguous(mx::expand_dims(
        mx::transpose(make_queries(2048, 0, 602, mx::bfloat16), {1, 0, 2}), 0));
    const auto target_row = mx::slice(q2048, {0, 0, 0, 0}, {1, 4, 1, 128});
    const int target_pos = 4 * blocks - 17;
    auto single = keys::prefill_scores(target_row, bank, target_pos);
    mx::eval(single, q2048, bank);

    for (int slot : {0, 1, 15, 16, 31, 63}) {
        const int M = std::max(slot + 1, 16);
        auto padded = mx::concatenate({
            mx::zeros({1, 4, slot, 128}, mx::bfloat16),
            target_row,
            mx::zeros({1, 4, M - slot - 1, 128}, mx::bfloat16),
        }, 2);
        auto sheet = keys::prefill_scores(padded, bank, target_pos - slot);
        auto got_row = mx::slice(sheet, {0, slot, 0}, {1, slot + 1, blocks});
        if (count_score_diffs(got_row, single) != 0) {
            throw std::runtime_error("prefill self-consistency: row slot invariance mismatch");
        }
    }

    // M=8 vs M=64[0:8] vs M=2048[0:8] across full 65537 blocks.
    const int off_2048 = 4 * blocks - 2048 - 3;
    auto s2048 = keys::prefill_scores(q2048, bank, off_2048);
    auto s64 = keys::prefill_scores(mx::contiguous(mx::slice(q2048, {0, 0, 0, 0}, {1, 4, 64, 128})),
                                    bank, off_2048);
    auto s8 = keys::prefill_scores(mx::contiguous(mx::slice(q2048, {0, 0, 0, 0}, {1, 4, 8, 128})),
                                   bank, off_2048);
    if (count_score_diffs(s8, mx::slice(s64, {0, 0, 0}, {1, 8, blocks})) != 0 ||
        count_score_diffs(s8, mx::slice(s2048, {0, 0, 0}, {1, 8, blocks})) != 0) {
        throw std::runtime_error("prefill self-consistency: width prefix invariance mismatch");
    }

    // Different tile cuts concatenate bit-exact to full sheet.
    const std::array<int, 4> cuts{0, 321, 16400, blocks};
    std::vector<mx::array> cut_parts;
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        cut_parts.push_back(keys::prefill_scores_tile(
            mx::contiguous(mx::slice(q2048, {0, 0, 0, 0}, {1, 4, 64, 128})),
            bank, off_2048, cuts[i], cuts[i + 1] - cuts[i]));
    }
    if (count_score_diffs(mx::concatenate(cut_parts, 2), s64) != 0) {
        throw std::runtime_error("prefill self-consistency: tile-cut concatenation mismatch");
    }

    // Different SLC band rows yield identical top-512 block IDs.
    const auto q1024 = mx::contiguous(mx::slice(q2048, {0, 0, 0, 0}, {1, 4, 1024, 128}));
    auto band_ref = keys::prefill_tiled_picks(q1024, bank, off_2048, {}, 512);
    for (int band : {16, 64, 256, 1024}) {
        equal_ids(keys::prefill_tiled_picks(q1024, bank, off_2048, {}, band),
                  band_ref, "prefill self-consistency: SLC band invariance");
    }
    std::puts("prefill self-consistency (slot 0/1/15/16/31/63, M=8/64/2048, tile-cuts, SLC bands): 0 diff bits");
}

static void check_prefill_dual_seed_threshold_gate() {
    struct ScopedEnv {
        const char* name;
        std::optional<std::string> original;

        ScopedEnv(const char* name, const char* value) : name(name) {
            if (const auto* prior = std::getenv(name)) original = prior;
            ::setenv(name, value, 1);
        }

        ~ScopedEnv() {
            if (original) ::setenv(name, original->c_str(), 1);
            else ::unsetenv(name);
        }
    };

    auto run_pair = [](const mx::array& q, const mx::array& bank, int offset, int band,
                       keys::Variant variant, int compact_cap, const std::string& label) {
        const auto run = [&](const char* threshold, const char* fast) {
            ScopedEnv enable_threshold("VESPERFORGE_QSA_PREFILL_THRESHOLD", threshold);
            ScopedEnv fast_finish("VESPERFORGE_QSA_FAST_FINISH", fast);
            auto picks = keys::prefill_tiled_picks(q, bank, offset, {}, band, variant, compact_cap);
            mx::eval(picks);
            return picks;
        };
        const auto ctrl = run("0", "0");
        equal_ids(run("1", "1"), ctrl, label);
        equal_ids(run("1", "0"), ctrl, label + " fast finish disabled");
    };

    std::vector<keys::Variant> variants{keys::Variant::simdgroup};
    if (mx::metal::is_nax_available()) variants.push_back(keys::Variant::nax);

    for (keys::Variant variant : variants) {
        const char* vname = variant == keys::Variant::nax ? "nax" : "simdgroup";
        // 1. Random distributions across boundary block counts (just past 32K, exact 3 tiles,
        //    non-multiple tail, 4 tiles + 1-block tail triggering tail-shift, and 8 tiles).
        for (int blocks : {32769, 49152, 50000, 65537, 131072}) {
            const int rows = 64;
            const int offset = 4 * blocks - rows - 3;
            auto bank = make_bank(blocks, 0, 7100 + blocks, mx::bfloat16);
            auto q = mx::contiguous(mx::expand_dims(
                mx::transpose(make_queries(rows, 0, 7200 + blocks, mx::bfloat16), {1, 0, 2}), 0));
            mx::eval(bank, q);
            run_pair(q, bank, offset, 64, variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed random ") + vname + " blocks=" + std::to_string(blocks));
        }

        // A one-block final tile pulls the previous tile into the tail seed.
        for (int rows : {64, 1024, 2048}) {
            const int blocks = 4 * keys::prefill_block_tile + 1;
            const auto bank = make_bank(blocks, 0, 7213, mx::bfloat16);
            const auto q = mx::contiguous(mx::expand_dims(
                mx::transpose(make_queries(rows, 0, 7214, mx::bfloat16), {1, 0, 2}), 0));
            mx::eval(bank, q);
            run_pair(q, bank, 4 * blocks - rows, keys::effective_prefill_slc_band_rows(),
                     variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed two-tile tail ") + vname + " rows=" + std::to_string(rows));
        }

        // 2. FP16 coverage on 4 tiles + partial tail.
        {
            const int blocks = 65537;
            const int rows = 64;
            const int offset = 4 * blocks - rows - 3;
            auto bank = make_bank(blocks, 0, 7301, mx::float16);
            auto q = mx::contiguous(mx::expand_dims(
                mx::transpose(make_queries(rows, 0, 7302, mx::float16), {1, 0, 2}), 0));
            mx::eval(bank, q);
            run_pair(q, bank, offset, 64, variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed fp16 ") + vname);
        }

        // 3. Strong Sink (tile 0 boosted), Strong Recency (tail boosted), and Middle-Dominated Overflow.
        {
            const int blocks = 65536;
            const int rows = 64;
            const int offset = 4 * blocks - rows - 3;
            auto base_bank = make_bank(blocks, 0, 7401, mx::bfloat16);
            auto q = mx::ones({1, 4, rows, 128}, mx::bfloat16);
            auto boost = mx::full({keys::prefill_block_tile, 128}, 2.0f, mx::bfloat16);
            mx::eval(base_bank, q, boost);

            // 3a. Strong Sink: tile 0 boosted.
            auto sink_bank = mx::concatenate({
                mx::slice(base_bank, {0, 0}, {keys::prefill_block_tile, 128}) + boost,
                mx::slice(base_bank, {keys::prefill_block_tile, 0}, {blocks, 128}),
            }, 0);
            mx::eval(sink_bank);
            run_pair(q, sink_bank, offset, 64, variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed strong-sink ") + vname);

            // 3b. Strong Recency: last tile boosted.
            const int tail0 = blocks - keys::prefill_block_tile;
            auto rec_bank = mx::concatenate({
                mx::slice(base_bank, {0, 0}, {tail0, 128}),
                mx::slice(base_bank, {tail0, 0}, {blocks, 128}) + boost,
            }, 0);
            mx::eval(rec_bank);
            run_pair(q, rec_bank, offset, 64, variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed strong-recency ") + vname);

            // 3c. Deliberate compact-buffer overflow fallback: middle tiles boosted + small compact_cap=32.
            auto mid_boost = mx::full({tail0 - keys::prefill_block_tile, 128}, 4.0f, mx::bfloat16);
            auto ov_bank = mx::concatenate({
                mx::slice(base_bank, {0, 0}, {keys::prefill_block_tile, 128}),
                mx::slice(base_bank, {keys::prefill_block_tile, 0}, {tail0, 128}) + mid_boost,
                mx::slice(base_bank, {tail0, 0}, {blocks, 128}),
            }, 0);
            mx::eval(ov_bank);
            run_pair(q, ov_bank, offset, 32, variant, 32,
                     std::string("dual-seed overflow-fallback ") + vname);

            // 3d. Mixed-TG partial overflow: rows=96, band=32, compact_cap=32 where ONLY
            //     row 5 (in TG 0 / band 0) and row 68 (in TG 0 / band 2) overflow, while
            //     sibling SGs in the same TG take the !simd_any(overflowing) early return.
            {
                const int m_rows = 96;
                const int m_off = 4 * blocks - m_rows - 3;
                // Middle tiles point along +e0, seed tiles along +e1, so rows aligned to +e0
                // overflow compact_cap=32 while rows aligned to +e1 stay at 0 middle hits.
                auto e0 = mx::concatenate({mx::full({1, 64}, 2.0f, mx::bfloat16),
                                           mx::zeros({1, 64}, mx::bfloat16)}, 1);
                auto e1 = mx::concatenate({mx::zeros({1, 64}, mx::bfloat16),
                                           mx::full({1, 64}, 2.0f, mx::bfloat16)}, 1);
                auto mix_bank = mx::concatenate({
                    mx::slice(base_bank, {0, 0}, {keys::prefill_block_tile, 128}) +
                        mx::broadcast_to(e1, {keys::prefill_block_tile, 128}),
                    mx::slice(base_bank, {keys::prefill_block_tile, 0}, {tail0, 128}) +
                        mx::broadcast_to(e0, {tail0 - keys::prefill_block_tile, 128}),
                    mx::slice(base_bank, {tail0, 0}, {blocks, 128}) +
                        mx::broadcast_to(e1, {blocks - tail0, 128}),
                }, 0);
                std::vector<float> q_host(size_t(4) * m_rows * 128, 0.0f);
                for (int h = 0; h < 4; ++h) {
                    for (int r = 0; r < m_rows; ++r) {
                        const bool ov = (r == 5 || r == 68);
                        const int col_start = ov ? 0 : 64;
                        for (int d = col_start; d < col_start + 64; ++d) {
                            q_host[(size_t(h) * m_rows + r) * 128 + d] = 1.0f;
                        }
                    }
                }
                auto mix_q = mx::astype(mx::array(q_host.data(), {1, 4, m_rows, 128}, mx::float32),
                                        mx::bfloat16);
                mx::eval(mix_bank, mix_q);
                run_pair(mix_q, mix_bank, m_off, 32, variant, 32,
                         std::string("dual-seed mixed-tg-partial-overflow ") + vname);
            }
        }

        // 4. All-tied scores (constant 0.0f) at both full-tail and early-row partial-tail offsets.
        {
            const int blocks = 49152;
            const int rows = 64;
            auto flat_bank = mx::zeros({blocks, 128}, mx::bfloat16);
            auto flat_q = mx::zeros({1, 4, rows, 128}, mx::bfloat16);
            mx::eval(flat_bank, flat_q);
            run_pair(flat_q, flat_bank, 4 * blocks - rows - 3, 64, variant,
                     keys::prefill_threshold_compact_cap,
                     std::string("dual-seed all-tied-full-tail ") + vname);
            // Early-row partial tail: row 0 sees only 32768 + 100 blocks (100 in tail < 512),
            // so tile 0 supplies 412 seed blocks and middle tiles trigger overflow fallback on ties.
            run_pair(flat_q, flat_bank, 4 * (32768 + 100) - 1, 32, variant, 64,
                     std::string("dual-seed all-tied-partial-tail-overflow ") + vname);
        }

        // 5. NaN entries in middle tile must outrank finite seeds identically to control.
        {
            const int blocks = 49152;
            const int rows = 32;
            const int offset = 4 * blocks - rows - 3;
            auto base_bank = make_bank(blocks, 0, 7501, mx::bfloat16);
            auto q = mx::contiguous(mx::expand_dims(
                mx::transpose(make_queries(rows, 0, 7502, mx::bfloat16), {1, 0, 2}), 0));
            auto nans = mx::full({16, 128}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
            auto nan_bank = mx::concatenate({
                mx::slice(base_bank, {0, 0}, {keys::prefill_block_tile + 128, 128}),
                nans,
                mx::slice(base_bank, {keys::prefill_block_tile + 144, 0}, {blocks, 128}),
            }, 0);
            mx::eval(q, nan_bank);
            run_pair(q, nan_bank, offset, 32, variant, keys::prefill_threshold_compact_cap,
                     std::string("dual-seed middle-nan ") + vname);
        }
        mx::clear_cache();
    }
    std::puts("PASS: prefill_dual_seed_threshold_gate (random, fp16, sink, recency, overflow, all-tied, nan: 0 ULP)");
}

static void check_prefill_near_tie_gate() {
    // Adversarial 1-ULP near-ties at the Top-512 cutoff on both single-tile (600)
    // and multi-tile (32784) widths.
    for (int blocks : {600, 32784}) {
        const int rows = 4;
        const int offset = 4 * blocks - rows;
        std::vector<uint16_t> q_raw(4 * rows * 128, 0);
        const uint16_t bf_one = 0x3F80u;
        const uint16_t bf_base = 0x3FC0u; // 1.5f: (1.5 + 2^-22) / sqrtf(128) is +1 ULP over 1.5 / sqrtf(128)
        const uint16_t bf_two = 0x4000u;
        const uint16_t bf_eps = 0x3480u;  // 2^-22
        for (int r = 0; r < rows; ++r) {
            q_raw[size_t(r) * 128 + 0] = bf_one;
            q_raw[size_t(r) * 128 + 1] = bf_eps;
        }
        auto q = mx::view(mx::array(q_raw.data(), {1, 4, rows, 128}, mx::uint16), mx::bfloat16);

        std::vector<uint16_t> b_raw(size_t(blocks) * 128, 0);
        for (int i = 0; i < 510; ++i) {
            b_raw[size_t(i) * 128 + 0] = bf_two;
        }
        // Blocks 510..514 sit at 1-ULP distance around the 512 cutoff.
        const int b_a = 510, b_b = 511, b_c = 512, b_d = 513, b_e = 514;
        for (int b : {b_a, b_b, b_c, b_d, b_e}) {
            b_raw[size_t(b) * 128 + 0] = bf_base;
        }
        // b_b and b_d have +1 ULP over b_a, b_c, b_e.
        b_raw[size_t(b_b) * 128 + 1] = bf_one;
        b_raw[size_t(b_d) * 128 + 1] = bf_one;
        auto bank = mx::view(mx::array(b_raw.data(), {blocks, 128}, mx::uint16), mx::bfloat16);
        mx::eval(q, bank);

        auto scores = keys::prefill_scores(q, bank, offset);
        auto score_bits = mx::view(scores, mx::uint32);
        mx::eval(score_bits);
        const uint32_t s_a = score_bits.data<uint32_t>()[b_a];
        const uint32_t s_b = score_bits.data<uint32_t>()[b_b];
        if (s_b != s_a + 1) {
            throw std::runtime_error("prefill near-tie: expected exact 1-ULP score difference");
        }
        auto got = keys::prefill_tiled_picks(q, bank, offset);
        auto ref = stock_prefill_scores(q, bank, offset);
        if (count_score_diffs(scores, ref) != 0) {
            throw std::runtime_error("prefill near-tie: score bits differ from stock");
        }
        auto want = mx::reshape(native::portable_picks(ref), {rows, 512});
        equal_ids(got, want, "prefill near-tie: 1-ULP picks");
    }
    std::puts("prefill near-tie (adversarial 1-ULP near-tie at Top-512 cutoff, N=600/32784): 100% match");
}

static void check_prefill_decode_parity_gate() {
    // Prefill vs decode parity: prefill NAX scores and picks match decode nax_score_source at 0 ULP.
    for (int blocks : {600, 32769}) {
        const int rows = 4;
        const int offset = 4 * blocks - rows;
        auto q3 = make_queries(rows, 0, 701 + blocks, mx::bfloat16);
        auto q4 = mx::contiguous(mx::expand_dims(mx::transpose(q3, {1, 0, 2}), 0));
        auto bank = make_bank(blocks, 0, 702 + blocks, mx::bfloat16);
        mx::eval(q3, q4, bank);

        std::vector<int> counts(rows);
        std::vector<int> tails(rows);
        for (int r = 0; r < rows; ++r) {
            const int vis_tokens = offset + r + 1;
            counts[r] = vis_tokens / 4;
            tails[r] = vis_tokens % 4;
        }
        const std::array<mx::array, 1> banks{bank};
        const int rpl = keys::wide_scores_available(bank) ? 4 : 2;
        auto pre_scores = keys::prefill_scores(q4, bank, offset);
        mx::eval(pre_scores);
        if (rpl == 4) {
            auto dec_scores = keys::launch(q3, banks, counts, 4, 1);
            mx::eval(dec_scores);
            for (int r = 0; r < rows; ++r) {
                auto row_head = mx::slice(dec_scores, {4 * r, 0, 0}, {4 * r + 4, 1, counts[r]});
                auto row_sum = mx::divide(mx::sum(mx::maximum(row_head, mx::array(0.0f)), 0, false), keys::divisor());
                auto pre_vis = mx::slice(pre_scores, {0, r, 0}, {1, r + 1, counts[r]});
                if (count_score_diffs(pre_vis, mx::reshape(row_sum, {1, 1, counts[r]})) != 0) {
                    throw std::runtime_error("prefill vs decode parity: score bits differ");
                }
            }
        } else {
            for (int pair = 0; pair < 2; ++pair) {
                auto dec_scores = keys::launch(rows_of(q3, pair * 2, 2), banks,
                                               std::span(counts).subspan(pair * 2, 2), 2, 1);
                mx::eval(dec_scores);
                for (int j = 0; j < 2; ++j) {
                    const int r = pair * 2 + j;
                    auto row_head = mx::slice(dec_scores, {4 * j, 0, 0}, {4 * j + 4, 1, counts[r]});
                    auto row_sum = mx::divide(mx::sum(mx::maximum(row_head, mx::array(0.0f)), 0, false), keys::divisor());
                    auto pre_vis = mx::slice(pre_scores, {0, r, 0}, {1, r + 1, counts[r]});
                    if (count_score_diffs(pre_vis, mx::reshape(row_sum, {1, 1, counts[r]})) != 0) {
                        throw std::runtime_error("prefill vs decode parity: pair score bits differ");
                    }
                }
            }
        }
        auto pre_picks = keys::prefill_tiled_picks(q4, bank, offset);
        mx::eval(pre_picks);
        if (rpl == 4) {
            auto dec_tok = keys::tokens(q3, banks, counts, tails, 4);
            if (!dec_tok) throw std::runtime_error("prefill vs decode parity: decode tokens declined");
            for (int r = 0; r < rows; ++r) {
                auto dec_blks = mx::floor_divide(mx::slice(dec_tok->rows[r], {0, 0}, {1, 2048}), mx::array(4));
                auto dec_512 = mx::take(mx::reshape(dec_blks, {2048}), mx::arange(0, 2048, 4, mx::int32));
                equal_ids(mx::slice(pre_picks, {r, 0}, {r + 1, 512}), mx::reshape(dec_512, {1, 512}),
                          "prefill vs decode parity: picks");
            }
        } else {
            for (int pair = 0; pair < 2; ++pair) {
                auto dec_tok = keys::tokens(rows_of(q3, pair * 2, 2), banks,
                                            std::span(counts).subspan(pair * 2, 2),
                                            std::span(tails).subspan(pair * 2, 2), 2);
                if (!dec_tok) throw std::runtime_error("prefill vs decode parity: decode pair tokens declined");
                for (int j = 0; j < 2; ++j) {
                    const int r = pair * 2 + j;
                    auto dec_blks = mx::floor_divide(mx::slice(dec_tok->rows[j], {0, 0}, {1, 2048}), mx::array(4));
                    auto dec_512 = mx::take(mx::reshape(dec_blks, {2048}), mx::arange(0, 2048, 4, mx::int32));
                    equal_ids(mx::slice(pre_picks, {r, 0}, {r + 1, 512}), mx::reshape(dec_512, {1, 512}),
                              "prefill vs decode parity: pair picks");
                }
            }
        }
    }
    std::puts("prefill vs decode parity (nax_score_source 0-ULP scores and picks): exact");
}

static void check_tiled_qualification_gate() {
    // Qualification check: tiled_prefill_qualified() performs bitwise FP32 score verification (not picks alone)
    // and isolates its cache by Variant.
    if (!native::tiled_prefill_qualified(mx::bfloat16) ||
        !native::tiled_prefill_qualified(mx::float16)) {
        throw std::runtime_error("tiled qualification: tiled_prefill_qualified failed");
    }
    auto scores_a = mx::reshape(mx::arange(600, mx::float32), {1, 1, 600});
    auto bits_b = mx::view(scores_a, mx::uint32);
    // Perturb the lowest score (block 0) by +1 ULP: top-512 picks are identical, score bits differ.
    auto delta = mx::where(mx::arange(600, mx::int32) == 0, mx::array(1u, mx::uint32), mx::array(0u, mx::uint32));
    auto scores_b = mx::view(mx::add(bits_b, mx::reshape(delta, {1, 1, 600})), mx::float32);
    mx::eval(scores_a, scores_b);
    equal_ids(native::portable_picks(scores_a), native::portable_picks(scores_b), "tiled qualification: identical picks");
    if (native::prefill_scores_bitwise_equal(scores_a, scores_b)) {
        throw std::runtime_error("tiled qualification: bitwise score check failed to detect 1-ULP drift");
    }
    if (mx::metal::is_nax_available()) {
        mx::config::ScopedUpdate tf32_off({{"MLX_ENABLE_TF32", 0}});
        if (!native::tiled_prefill_qualified(mx::bfloat16) ||
            !native::tiled_prefill_qualified(mx::float16)) {
            throw std::runtime_error("tiled qualification: tiled_prefill_qualified failed under TF32=0");
        }
    }
    std::puts("tiled qualification (bitwise check and variant cache isolation): exact");
}

static void check_tf32_fallback_gate() {
    if (!mx::metal::is_nax_available()) {
        return;
    }
    const bool initial_tf32 = mx::config::get("MLX_ENABLE_TF32", 1) != 0;
    const auto initial_variant = initial_tf32 ? keys::Variant::nax : keys::Variant::simdgroup;
    if (keys::current_variant() != initial_variant) {
        throw std::runtime_error("TF32 fallback: unexpected initial variant for MLX_ENABLE_TF32");
    }
    {
        mx::config::ScopedUpdate tf32_off({{"MLX_ENABLE_TF32", 0}});
        if (keys::current_variant() != keys::Variant::simdgroup) {
            throw std::runtime_error("TF32 fallback: TF32=0 did not switch current_variant to simdgroup");
        }
        for (const auto [rows, blocks] : std::array<std::pair<int, int>, 2>{{{64, 4096}, {65, 32769}}}) {
            const int offset = 4 * blocks - rows - 3;
            const auto q = mx::contiguous(mx::expand_dims(
                mx::transpose(make_queries(rows, 0, 801 + rows, mx::bfloat16), {1, 0, 2}), 0));
            const auto bank = make_bank(blocks, 0, 802 + blocks, mx::bfloat16);
            mx::eval(q, bank);
            auto got_scores = keys::prefill_scores(q, bank, offset);
            auto simd_scores = baseline_prefill_scores(q, bank, offset);
            auto stock = stock_prefill_scores(q, bank, offset);
            if (count_score_diffs(got_scores, simd_scores) != 0 ||
                count_score_diffs(got_scores, stock) != 0) {
                throw std::runtime_error("TF32 fallback: prefill_scores mismatch vs simdgroup/stock");
            }
            auto got_picks = keys::prefill_tiled_picks(q, bank, offset);
            auto want_picks = mx::reshape(native::portable_picks(stock), {rows, 512});
            equal_ids(got_picks, want_picks, "TF32 fallback: tiled picks");
        }
    }
    if (keys::current_variant() != initial_variant) {
        throw std::runtime_error("TF32 fallback: expected variant restore after ScopedUpdate");
    }
    std::puts("TF32 fallback (MLX_ENABLE_TF32=0 to simdgroup, 0 diff bits vs stock): exact");
}

static void bench_tiled_prefill(int rows, int blocks) {
    const auto q = mx::contiguous(mx::expand_dims(mx::transpose(make_queries(rows, 0, 300), {1, 0, 2}), 0));
    const auto bank = make_bank(blocks, 0, 400);
    const int offset = 4 * blocks - rows;
    mx::eval(q, bank);
    const auto tiled = [&] { return keys::prefill_tiled_picks(q, bank, offset); };
    const auto compare = [&](const char* description, const auto& control, bool verify_exact = true) {
        if (verify_exact) {
            equal_ids(mx::reshape(control(), {rows, 512}), tiled(), description);
        }
        for (int i = 0; i < 3; ++i) {
            mx::eval(control());
            mx::eval(tiled());
        }
        std::vector<double> old_ms, new_ms;
        size_t old_peak = 0, new_peak = 0;
        const auto sample = [](const auto& run, std::vector<double>& times, size_t& peak) {
            mx::reset_peak_memory();
            const auto start = Clock::now();
            mx::eval(run());
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            peak = std::max(peak, mx::get_peak_memory());
        };
        for (int i = 0; i < 9; ++i) {
            if (i % 2 == 0) sample(control, old_ms, old_peak);
            sample(tiled, new_ms, new_peak);
            if (i % 2 != 0) sample(control, old_ms, old_peak);
        }
        std::sort(old_ms.begin(), old_ms.end());
        std::sort(new_ms.begin(), new_ms.end());
        report(description, rows, blocks, {old_ms[4], old_peak}, {new_ms[4], new_peak});
    };
    const int band = std::min(rows, keys::effective_prefill_slc_band_rows());
    const std::string band_label = "Unbanded candidates vs SLC band=" + std::to_string(band);
    compare(band_label.c_str(), [&] {
        return keys::prefill_tiled_picks(q, bank, offset, {}, rows);
    });
    compare("Standalone score + KEEP=0", [&] {
        if (keys::current_variant() == keys::Variant::nax) {
            std::vector<mx::array> parts;
            for (int start = 0; start < rows; start += 512) {
                const int end = std::min(rows, start + 512);
                auto qb = mx::contiguous(mx::slice(q, {0, 0, start, 0}, {1, 4, end, 128}));
                parts.push_back(sheet_picks(stock_prefill_scores(qb, bank, offset + start), offset + start));
            }
            return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 1);
        }
        return sheet_picks(baseline_prefill_scores(q, bank, offset), offset);
    });
    if (!reference::kernel_root().empty()) {
        const bool same_math = keys::current_variant() == keys::Variant::simdgroup;
        compare("Reference score + KEEP=0", [&] { return sheet_picks(vendor_scores(q, bank, offset), offset); }, same_math);
        compare("Reference score + reference topk", [&] { return vendor_picks(vendor_scores(q, bank, offset)); }, same_math);
    }
    std::printf("largest FP32 score allocation: %zu -> %zu bytes (unbanded tile %zu)\n",
                size_t(rows) * blocks * sizeof(float),
                size_t(band) * keys::prefill_score_columns(blocks) * sizeof(float),
                size_t(rows) * keys::prefill_score_columns(blocks) * sizeof(float));
}

static void check_fused_ops() {
    int cases = 0;
    for (int rows : {1, 16, 513, 4096, 8192}) {
        for (int dim : {128, 256}) {
            const int heads = dim == 128 ? 4 : 16;
            const auto raw = mx::astype(
                mx::random::normal({rows, heads + 1, dim}, mx::float32, 0.0f, 1.5f,
                                   mx::random::key(11000u + rows + dim)),
                mx::bfloat16);
            const auto x_3d = mx::slice(raw, {0, 0, 0}, {rows, heads, dim});
            const auto x_2d = mx::contiguous(mx::reshape(
                mx::slice(raw, {0, 0, 0}, {rows, 1, dim}), {rows, dim}));
            mx::eval(raw, x_2d);
            for (const auto w_dtype : {mx::bfloat16, mx::float32}) {
                const auto weight = mx::astype(
                    mx::random::normal({dim}, mx::float32, 0.0f, 0.25f,
                                       mx::random::key(12000u + dim)),
                    w_dtype);
                mx::eval(weight);
                const auto got3 = vf::attention_detail::centered_norm_fused(x_3d, weight);
                const auto ref3 = vf::attention_detail::centered_norm_stock(x_3d, weight);
                const auto got2 = vf::attention_detail::centered_norm_fused(x_2d, weight);
                const auto ref2 = vf::attention_detail::centered_norm_stock(x_2d, weight);
                if (!mx::array_equal(mx::view(got3, mx::uint16), mx::view(ref3, mx::uint16)).item<bool>() ||
                    !mx::array_equal(mx::view(got2, mx::uint16), mx::view(ref2, mx::uint16)).item<bool>()) {
                    throw std::runtime_error("centered_norm 0-ULP mismatch");
                }
                cases += 2;
                for (bool yarn : {false, true}) {
                    const vf::attention_detail::RotaryEmbedding rot(yarn);
                    const auto pos = mx::reshape(
                        mx::arange(500, 500 + rows * 3, mx::int32), {rows, 3});
                    const auto [c, s] = vf::attention_detail::rope_cos_sin(pos, rot, mx::bfloat16);
                    const auto got_r0 = vf::attention_detail::centered_norm_rope_fused(
                        x_3d, weight, c, s, false);
                    const auto got_r1 = vf::attention_detail::centered_norm_rope_fused(
                        x_3d, weight, c, s, true);
                    const auto ref_r0 = vf::attention_detail::rope(ref3, pos, rot);
                    const auto ref_r1 = mx::contiguous(mx::transpose(ref_r0, {1, 0, 2}));
                    if (!mx::array_equal(mx::view(got_r0, mx::uint16), mx::view(ref_r0, mx::uint16)).item<bool>() ||
                        !mx::array_equal(mx::view(got_r1, mx::uint16), mx::view(ref_r1, mx::uint16)).item<bool>()) {
                        throw std::runtime_error("centered_norm_rope 0-ULP mismatch");
                    }
                    cases += 2;
                }
            }
        }
        if (rows >= 16) {
            for (int h : {2048, 2560}) {
                const auto x_ple = mx::astype(
                    mx::random::normal({rows, 4 * h}, mx::float32, 0.0f, 1.5f,
                                       mx::random::key(19000u + rows + h)),
                    mx::bfloat16);
                for (const auto w_dtype : {mx::bfloat16, mx::float32}) {
                    const auto w_ple = mx::astype(
                        mx::random::normal({4 * h}, mx::float32, 0.0f, 0.25f,
                                           mx::random::key(19500u + h)),
                        w_dtype);
                    mx::eval(x_ple, w_ple);
                    const auto got_ple = vf::ple_detail::grouped_rms(x_ple, w_ple);
                    const auto ref_ple = vf::ple_detail::grouped_rms_stock(x_ple, w_ple);
                    if (!mx::array_equal(mx::view(got_ple, mx::uint16), mx::view(ref_ple, mx::uint16)).item<bool>()) {
                        throw std::runtime_error("ple grouped_rms 0-ULP mismatch");
                    }
                    ++cases;
                }
            }
        }
        for (int q_heads : {16, 24}) {
            const auto out = mx::astype(
                mx::random::normal({rows, q_heads, 256}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(13000u + rows + q_heads)),
                mx::bfloat16);
            const auto q_proj = mx::astype(
                mx::random::normal({rows, q_heads, 512}, mx::float32, 0.0f, 5.0f,
                                   mx::random::key(14000u + rows + q_heads)),
                mx::bfloat16);
            const auto gate = mx::slice(q_proj, {0, 0, 256}, {rows, q_heads, 512});
            mx::eval(out, q_proj);
            const auto got = vf::attention_detail::qsa_out_gate_fused(out, gate, rows, q_heads);
            const auto ref = vf::attention_detail::qsa_out_gate_stock(out, gate, rows, q_heads);
            if (!mx::array_equal(mx::view(got, mx::uint16), mx::view(ref, mx::uint16)).item<bool>()) {
                throw std::runtime_error("qsa_out_gate 0-ULP mismatch");
            }
            ++cases;
        }
        for (int hv : {32, 48}) {
            const auto a = mx::astype(
                mx::random::normal({rows, hv}, mx::float32, 0.0f, 3.0f,
                                   mx::random::key(15000u + rows + hv)),
                mx::bfloat16);
            const auto b = mx::astype(
                mx::random::normal({rows, hv}, mx::float32, 0.0f, 5.0f,
                                   mx::random::key(16000u + rows + hv)),
                mx::bfloat16);
            const auto dt_bias = mx::astype(
                mx::random::normal({hv}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(17000u + hv)),
                mx::bfloat16);
            mx::eval(a, b, dt_bias);
            for (const auto rate_dtype : {mx::bfloat16, mx::float32}) {
                const auto rate_log = mx::astype(
                    mx::random::normal({hv}, mx::float32, 0.0f, 0.5f,
                                       mx::random::key(18000u + hv)),
                    rate_dtype);
                mx::eval(rate_log);
                const auto got = vf::attention_detail::gdn_decay_beta_fused(a, b, dt_bias, rate_log);
                const auto ref = vf::attention_detail::gdn_decay_beta_stock(a, b, dt_bias, rate_log);
                if (!mx::array_equal(mx::view(got[0], mx::uint32), mx::view(ref[0], mx::uint32)).item<bool>() ||
                    !mx::array_equal(mx::view(got[1], mx::uint16), mx::view(ref[1], mx::uint16)).item<bool>()) {
                    throw std::runtime_error("gdn_decay_beta 0-ULP mismatch");
                }
                ++cases;
            }
        }
    }
    std::printf("Fused S3 kernels 0-ULP parity: %d cases bit-identical\n", cases);
}

static void check_mtp_index_k() {
    const vf::flash_mtp::Layout layout{"mtp", "mtp.layers.0", "mtp.hyper_connection_mixer"};
    const auto attn = layout.attn();
    const auto prefix = attn + ".indexer.index_qk_proj";
    int cases = 0, mismatches = 0;
    for (int k : {2048, 2560}) {
        const auto dense = mx::astype(mx::random::normal({640, k}, mx::float32, 0.0f, 1.0f,
                                                       mx::random::key(k)), mx::bfloat16);
        for (int bits : {0, 4, 6, 8}) {
            for (int group : {32, 64, 128}) {
                if (bits == 0 && group != 64) continue;
                vf::Weights weights;
                weights.tensors.emplace(attn + ".k_proj.weight", mx::zeros({512, k}, mx::bfloat16));
                weights.tensors.emplace(attn + ".v_proj.weight", mx::zeros({512, k}, mx::bfloat16));
                if (bits == 0) {
                    weights.tensors.emplace(prefix + ".weight", dense);
                } else {
                    auto pack = mx::quantize(dense, group, bits);
                    weights.tensors.emplace(prefix + ".weight", pack[0]);
                    weights.tensors.emplace(prefix + ".scales", pack[1]);
                    weights.tensors.emplace(prefix + ".biases", pack[2]);
                    weights.overrides.emplace(prefix, vf::Quant{group, bits});
                    mx::eval(pack);
                }
                for (int rows : {1, 2, 4, 5, 7, 8, 16, 17, 24, 25, 26, 31, 32, 33, 63, 64, 65,
                                 127, 128, 129, 256, 384, 385, 511, 512, 768, 769, 1024, 4095, 4096}) {
                    const auto x = mx::astype(mx::random::normal({rows * k + 1}, mx::float32, 0.0f, 1.0f,
                                                                mx::random::key(rows)), mx::bfloat16);
                    const int alignments = (rows == 65 || rows == 1024) ? 2 : 1;
                    for (int skip = 0; skip < alignments; ++skip) {
                        auto mixed = mx::reshape(mx::slice(x, {skip}, {skip + rows * k}), {rows, k});
                        const auto full = weights.linear(mixed, prefix);
                        const auto want = mx::view(mx::slice(full, {0, 512}, {rows, 640}), mx::uint16);
                        const auto got = mx::view(vf::flash_mtp::cache_inputs(weights, layout, mixed).index_k,
                                                  mx::uint16);
                        if (!mx::array_equal(got, want).item<bool>()) {
                            std::fprintf(stderr, "MTP key differs k=%d bits=%d group=%d rows=%d skip=%d\n",
                                         k, bits, group, rows, skip);
                            ++mismatches;
                        }
                        ++cases;
                    }
                }
            }
        }
    }
    if (mismatches) throw std::runtime_error("MTP index key projection differs");
    std::printf("Flash MTP index key 0 ULP: %d cases (Q4/Q6/Q8/BF16)\n", cases);
}

static void bench_nax_prefill_sweep() {
    constexpr int rows = 2048;
    const auto q = mx::contiguous(mx::expand_dims(mx::transpose(make_queries(rows, 0, 310), {1, 0, 2}), 0));
    const auto bank_full = make_bank(262144, 0, 410);
    mx::eval(q, bank_full);
    auto run_bench = [](auto&& build) {
        for (int i = 0; i < 3; ++i) mx::eval(build());
        std::vector<double> times;
        for (int i = 0; i < 7; ++i) {
            const auto t0 = Clock::now();
            mx::eval(build());
            times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        std::sort(times.begin(), times.end());
        return times[3];
    };
    for (const int blocks : {4096, 50000, 131072, 262144}) {
        const auto bank = mx::contiguous(prefix(bank_full, blocks));
        const int offset = 4 * blocks - rows - 3;
        mx::eval(bank);
        const int cols = std::min(blocks, keys::prefill_block_tile);
        const double simd_tile = run_bench([&] {
            return keys::prefill_scores_tile(q, bank, offset, 0, cols, {}, keys::Variant::simdgroup);
        });
        const double nax_tile = run_bench([&] {
            return keys::prefill_scores_tile(q, bank, offset, 0, cols, {}, keys::Variant::nax);
        });
        const double simd_picks = run_bench([&] {
            return keys::prefill_tiled_picks(q, bank, offset, {}, keys::effective_prefill_slc_band_rows(),
                                             keys::Variant::simdgroup);
        });
        const double nax_picks = run_bench([&] {
            return keys::prefill_tiled_picks(q, bank, offset, {}, keys::effective_prefill_slc_band_rows(),
                                             keys::Variant::nax);
        });
        std::printf("M=%d N=%6d: score_tile(cols=%5d) simd=%.3f -> nax=%.3f ms (%.2fx); "
                    "tiled_picks simd=%.3f -> nax=%.3f ms (%.2fx)\n",
                    rows, blocks, cols, simd_tile, nax_tile, simd_tile / nax_tile,
                    simd_picks, nax_picks, simd_picks / nax_picks);
        if (blocks <= 50000) {
            const size_t prev_cache = mx::set_cache_limit(size_t{1} << 30);
            const double simd_full = run_bench([&] {
                return keys::prefill_scores(q, bank, offset, {}, keys::Variant::simdgroup);
            });
            const double nax_full = run_bench([&] {
                return keys::prefill_scores(q, bank, offset, {}, keys::Variant::nax);
            });
            mx::set_cache_limit(prev_cache);
            std::printf("M=%d N=%6d: full_score_sheet simd=%.3f -> nax=%.3f ms (%.2fx)\n",
                        rows, blocks, simd_full, nax_full, simd_full / nax_full);
        }
    }
}

static void check_prefill(int rows, int blocks, int kind, mx::Dtype dtype, bool bench) {
    const int offset = 4 * blocks - rows - 3;
    const auto query = make_queries(rows, kind, 300 + kind, dtype);
    const auto q = mx::contiguous(mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0));
    const auto bank = make_bank(blocks, kind, 400 + kind, dtype);
    mx::eval(q, bank);
    {
        const bool has_vendor = !reference::kernel_root().empty();
        auto ref = has_vendor ? vendor_scores(q, bank, offset) : stock_prefill_scores(q, bank, offset);
        auto stock_ref = stock_prefill_scores(q, bank, offset);
        std::vector<mx::array> parts;
        for (int start = 0; start < rows; start += 64) {
            auto part = native::portable_picks(mx::slice(stock_ref, {0, start, 0}, {1, std::min(start + 64, rows), blocks}));
            mx::eval(part);
            parts.push_back(std::move(part));
        }
        const auto want = mx::concatenate(parts, 1);
        auto active = keys::prefill_scores(q, bank, offset);
        const int diff = count_score_diffs(active, stock_ref);
        std::printf("prefill rows=%d blocks=%d kind=%d dtype=%s: active vs stock mismatches=%d/%zu",
                    rows, blocks, kind, dtype == mx::bfloat16 ? "bf16" : "fp16", diff, stock_ref.size());
        if (diff != 0) throw std::runtime_error("Active prefill scores differ from stock");
        if (has_vendor) {
            auto steel = keys::prefill_scores(q, bank, offset, {}, keys::Variant::simdgroup);
            if (count_score_diffs(steel, ref) != 0) throw std::runtime_error("Steel scores differ from vendor");
            equal_ids(vendor_picks(ref), sheet_picks(steel, offset), "reference top-512");
        }
        equal_ids(sheet_picks(active, offset), want, "self-contained top-512");
        if (bench && keys::current_variant() == keys::Variant::nax) {
            auto nax = keys::prefill_scores(q, bank, offset, {}, keys::Variant::nax);
            const int nax_diffs = count_score_diffs(nax, stock_ref);
            int id_diffs = mx::sum(mx::astype(mx::not_equal(sheet_picks(nax, offset), want), mx::int32)).item<int>();
            std::printf("; NAX vs stock mismatches=%d/%zu, top-512 ID mismatches=%d",
                        nax_diffs, stock_ref.size(), id_diffs);
            if (nax_diffs != 0 || id_diffs != 0) throw std::runtime_error("NAX prefill scores differ");
        }
        std::puts("; top-512 0 mismatches");
    }
    if (!bench) return;

    mx::clear_cache();
    if (!reference::kernel_root().empty()) {
        auto before = measure(10, [&] { return std::vector<mx::array>{vendor_picks(vendor_scores(q, bank, offset))}; });
        mx::clear_cache();
        auto after = measure(10, [&] { return std::vector<mx::array>{sheet_picks(vendor_scores(q, bank, offset), offset)}; });
        report("prefill vendor score + selection", rows, blocks, before, after);
    }
    mx::clear_cache();
    auto steel = measure(10, [&] { return std::vector<mx::array>{sheet_picks(keys::prefill_scores(q, bank, offset, {}, keys::Variant::simdgroup), offset)}; });
    if (mx::metal::is_nax_available()) {
        mx::clear_cache();
        auto nax = measure(10, [&] { return std::vector<mx::array>{sheet_picks(keys::prefill_scores(q, bank, offset, {}, keys::Variant::nax), offset)}; });
        report("prefill simdgroup vs NAX + selection", rows, blocks, steel, nax);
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
    const int tile = native::score_tile_rows(keys::prefill_block_tile);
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
            std::vector<mx::array> id_parts;
            for (int r0 = 0; r0 < m; r0 += 64) {
                const int r1 = std::min(m, r0 + 64);
                auto qb = mx::contiguous(mx::slice(qi, {0, 0, r0, 0}, {1, 4, r1, 128}));
                auto part = mx::reshape(native::portable_picks(stock_prefill_scores(qb, bank, past + r0)),
                                        {r1 - r0, 512});
                mx::eval(part);
                id_parts.push_back(std::move(part));
            }
            ids = id_parts.size() == 1 ? id_parts.front() : mx::concatenate(id_parts, 0);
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

static void check_decode_fast_select_gate() {
    struct ScopedFastEnv {
        explicit ScopedFastEnv(const char* val) {
            ::setenv("VESPERFORGE_QSA_DECODE_SELECT_FAST", val, 1);
        }
        ~ScopedFastEnv() { ::unsetenv("VESPERFORGE_QSA_DECODE_SELECT_FAST"); }
    };

    auto run_pair = [](const mx::array& key_mat, std::span<const int> blocks,
                       std::span<const int> tails, const std::string& label) {
        const int rows = static_cast<int>(blocks.size());
        const int slots = rows == 1 ? 2048 + tails[0] : keys::token_slots;
        mx::array fast_out(0), stock_out(0);
        {
            ScopedFastEnv on("1");
            auto got = keys::select_tokens(key_mat, blocks, tails, slots);
            if (!got) throw std::runtime_error(label + ": fast select_tokens declined");
            fast_out = std::move(*got);
            mx::eval(fast_out);
        }
        {
            ScopedFastEnv off("0");
            auto ref = keys::select_tokens(key_mat, blocks, tails, slots);
            if (!ref) throw std::runtime_error(label + ": stock select_tokens declined");
            stock_out = std::move(*ref);
            mx::eval(stock_out);
        }
        for (int r = 0; r < rows; ++r) {
            const int len = 2048 + tails[r];
            equal_ids(mx::slice(fast_out, {r, 0}, {r + 1, len}),
                      mx::slice(stock_out, {r, 0}, {r + 1, len}),
                      label + " row=" + std::to_string(r));
        }
    };

    // 1. Explicit high-index tie-breaking on single-TG (in-cap & overflow) and segmented (in-cap & overflow).
    for (const auto [blocks, ties] : std::array<std::pair<int, int>, 4>{
             {{2000, 1200}, {10000, 5000}, {150000, 1200}, {150000, 5000}}}) {
        std::vector<uint32_t> raw(static_cast<size_t>(blocks), 0x3F000000u);
        for (int i = 0; i < 500; ++i) raw[static_cast<size_t>(i)] = 0x41000000u;
        const int tie_start = blocks - ties;
        for (int i = tie_start; i < blocks; ++i) raw[static_cast<size_t>(i)] = 0x40800000u;
        auto km = mx::array(raw.data(), {1, blocks}, mx::uint32);
        mx::eval(km);
        for (int tail = 0; tail < 4; ++tail) {
            const std::array<int, 1> bvec{blocks}, tvec{tail};
            run_pair(km, bvec, tvec,
                     "decode-fast-tie b=" + std::to_string(blocks) + " ties=" + std::to_string(ties) +
                         " tail=" + std::to_string(tail));
            ScopedFastEnv on("1");
            auto got = *keys::select_tokens(km, bvec, tvec, 2048 + tail);
            mx::eval(got);
            const auto* ids = got.data<int32_t>();
            for (int i = 0; i < 500; ++i) {
                for (int c = 0; c < 4; ++c) {
                    if (ids[i * 4 + c] != i * 4 + c) {
                        throw std::runtime_error("decode-fast-tie: strict prefix mismatch");
                    }
                }
            }
            for (int i = 0; i < 12; ++i) {
                const int blk = blocks - 12 + i;
                for (int c = 0; c < 4; ++c) {
                    if (ids[(500 + i) * 4 + c] != blk * 4 + c) {
                        throw std::runtime_error("decode-fast-tie: high-index tie mismatch");
                    }
                }
            }
            for (int t = 0; t < tail; ++t) {
                if (ids[2048 + t] != blocks * 4 + t) {
                    throw std::runtime_error("decode-fast-tie: tail token mismatch");
                }
            }
        }
        mx::clear_cache();
    }

    // 2. Boundary block counts across single-TG and segmented regimes + ENV=0 parity.
    for (int blocks : {513, 32768, 32769, 65536, 131072, 131073, 262144}) {
        for (int rows : {1, 2, 4}) {
            auto score = mx::sum(
                mx::maximum(mx::random::normal({rows, 4, blocks}, mx::float32, 0.0f, 1.0f,
                                               mx::random::key(33000u + blocks + rows)),
                            mx::array(0.0f)),
                1);
            auto km = mx::view(score, mx::uint32);
            mx::eval(km);
            std::vector<int> bvec(rows, blocks);
            std::vector<int> tvec(rows);
            for (int r = 0; r < rows; ++r) tvec[r] = (blocks + r) % 4;
            run_pair(km, bvec, tvec,
                     "decode-fast-boundary b=" + std::to_string(blocks) + " r=" + std::to_string(rows));
        }
        mx::clear_cache();
    }

    // 3. +4B misaligned input slice (single-TG and segmented).
    for (const auto [blocks, rows] : std::array<std::pair<int, int>, 4>{
             {{513, 1}, {50000, 4}, {262144, 1}, {262144, 2}}}) {
        auto padded = mx::view(
            mx::sum(mx::maximum(mx::random::normal({rows, 4, blocks + 1}, mx::float32, 0.0f, 1.0f,
                                                   mx::random::key(44000u + blocks + rows)),
                                mx::array(0.0f)),
                    1),
            mx::uint32);
        mx::eval(padded);
        auto unaligned = mx::slice(padded, {0, 1}, {rows, blocks + 1});
        std::vector<int> bvec(rows, blocks);
        std::vector<int> tvec(rows, 3);
        run_pair(unaligned, bvec, tvec,
                 "decode-fast-align+4B b=" + std::to_string(blocks) + " r=" + std::to_string(rows));
        mx::clear_cache();
    }
    // 4. Extended multi-TG segmented decode gate: rows in {1, 2, 3, 4, 6, 8} x {50000, 131072, 262144},
    // ragged mixed lengths, all-equal keys, cutoff overflow (>3072), seg_len 65535/65536 boundary,
    // and VESPERFORGE_QSA_DECODE_SEG_EXTENDED=0 fallback.
    struct ScopedSegExtEnv {
        explicit ScopedSegExtEnv(const char* val) {
            ::setenv("VESPERFORGE_QSA_DECODE_SEG_EXTENDED", val, 1);
        }
        ~ScopedSegExtEnv() { ::unsetenv("VESPERFORGE_QSA_DECODE_SEG_EXTENDED"); }
    };
    {
        ScopedSegExtEnv on("1");
        if (keys::decode_select_num_segs(1, 32767, 18) != 1 || keys::decode_select_num_segs(1, 32768, 18) != 16 ||
            keys::decode_select_num_segs(2, 50000, 18) != 16 || keys::decode_select_num_segs(3, 50000, 18) != 8 ||
            keys::decode_select_num_segs(4, 50000, 18) != 8 || keys::decode_select_num_segs(6, 50000, 18) != 1 ||
            keys::decode_select_num_segs(6, 131072, 18) != 8 || keys::decode_select_num_segs(8, 262144, 18) != 8 ||
            keys::decode_select_num_segs(4, 524256, 18) != 8 || keys::decode_select_num_segs(4, 524257, 18) != 16 ||
            keys::decode_select_num_segs(8, 524288, 18) != 16 || keys::decode_select_num_segs(9, 262144, 18) != 1) {
            throw std::runtime_error("decode_select_num_segs policy mismatch with EXTENDED=1 (<=32 cores)");
        }
        // >32-core GPU expands narrow long-context decode to 32/16 segments when fast mode is forced.
        if (keys::decode_select_num_segs(1, 131072, 80) != 32 || keys::decode_select_num_segs(2, 262144, 80) != 32 ||
            keys::decode_select_num_segs(3, 262144, 80) != 16 || keys::decode_select_num_segs(4, 262144, 80) != 16 ||
            keys::decode_select_num_segs(2, 50000, 80) != 16 || keys::decode_select_num_segs(8, 262144, 80) != 8) {
            throw std::runtime_error("decode_select_num_segs policy mismatch with EXTENDED=1 (>32 cores)");
        }
    }
    {
        ScopedSegExtEnv off("0");
        if (keys::decode_select_num_segs(1, 50000, 18) != 1 || keys::decode_select_num_segs(4, 262144, 18) != 1 ||
            keys::decode_select_num_segs(8, 262144, 18) != 1 || keys::decode_select_num_segs(2, 262144, 18) != 16 ||
            keys::decode_select_num_segs(2, 262144, 80) != 16 || keys::decode_select_num_segs(4, 262144, 80) != 1) {
            throw std::runtime_error("decode_select_num_segs fallback mismatch with EXTENDED=0");
        }
    }
    {
        ::unsetenv("VESPERFORGE_QSA_DECODE_SEG_EXTENDED");
        // Auto mode: <=32 cores uses extended segmented policy; >32 cores keeps baseline gate.
        if (keys::decode_select_num_segs(1, 50000, 18) != 16 || keys::decode_select_num_segs(4, 262144, 18) != 8 ||
            keys::decode_select_num_segs(8, 262144, 18) != 8 ||
            keys::decode_select_num_segs(1, 50000, 80) != 1 || keys::decode_select_num_segs(4, 262144, 80) != 1 ||
            keys::decode_select_num_segs(8, 262144, 80) != 1 || keys::decode_select_num_segs(2, 262144, 80) != 16) {
            throw std::runtime_error("decode_select_num_segs auto core-count gate mismatch");
        }
    }

    for (int blocks : {50000, 131072, 262144}) {
        for (int rows : {1, 2, 3, 4, 6, 8}) {
            auto score = mx::sum(
                mx::maximum(mx::random::normal({rows, 4, blocks}, mx::float32, 0.0f, 1.0f,
                                               mx::random::key(55000u + blocks + rows * 7)),
                            mx::array(0.0f)),
                1);
            auto km = mx::view(score, mx::uint32);
            mx::eval(km);
            std::vector<int> bvec(rows, blocks);
            std::vector<int> tvec(rows);
            for (int r = 0; r < rows; ++r) tvec[r] = (blocks + r) % 4;
            {
                ScopedSegExtEnv on("1");
                run_pair(km, bvec, tvec,
                         "decode-seg-ext b=" + std::to_string(blocks) + " r=" + std::to_string(rows));
            }
            if (rows == 1 || rows == 4 || rows == 8) {
                ScopedSegExtEnv off("0");
                run_pair(km, bvec, tvec,
                         "decode-seg-ext-off b=" + std::to_string(blocks) + " r=" + std::to_string(rows));
            }
        }
        mx::clear_cache();
    }

    // Ragged mixed-length rows across 4, 6, and 8 rows.
    for (const std::vector<int>& bvec : std::vector<std::vector<int>>{
             {520, 50000, 131072, 262144},
             {520, 8192, 32768, 50000, 131072, 262144},
             {520, 8192, 32768, 50000, 65536, 131072, 200000, 262144}}) {
        const int rows = static_cast<int>(bvec.size());
        const int widest = *std::max_element(bvec.begin(), bvec.end());
        auto score = mx::sum(
            mx::maximum(mx::random::normal({rows, 4, widest}, mx::float32, 0.0f, 1.0f,
                                           mx::random::key(66000u + rows)),
                        mx::array(0.0f)),
            1);
        auto km = mx::view(score, mx::uint32);
        mx::eval(km);
        std::vector<int> tvec(rows);
        for (int r = 0; r < rows; ++r) tvec[r] = r % 4;
        ScopedSegExtEnv on("1");
        run_pair(km, bvec, tvec, "decode-seg-ext-ragged r=" + std::to_string(rows));
        mx::clear_cache();
    }

    // Cutoff overflow (bin_count > 3072) and all-equal keys on multi-row 8-seg paths.
    for (const auto [rows, blocks] : std::array<std::pair<int, int>, 4>{
             {{4, 50000}, {4, 262144}, {6, 131072}, {8, 262144}}}) {
        std::vector<uint32_t> raw(static_cast<size_t>(rows) * blocks, 0x3F000000u);
        for (int r = 0; r < rows; ++r) {
            uint32_t* row = raw.data() + static_cast<size_t>(r) * blocks;
            if (r == 0) {
                // All-equal keys (every block in one 11-bit bin).
                std::fill(row, row + blocks, 0x40400000u);
            } else {
                // 480 strict above + 5000 cutoff ties (> 3072 bin cap).
                for (int i = 0; i < 480; ++i) row[i] = 0x41000000u;
                for (int i = blocks - 5000; i < blocks; ++i) row[i] = 0x40800000u;
            }
        }
        auto km = mx::array(raw.data(), {rows, blocks}, mx::uint32);
        mx::eval(km);
        std::vector<int> bvec(rows, blocks);
        std::vector<int> tvec(rows);
        for (int r = 0; r < rows; ++r) tvec[r] = (r + 1) % 4;
        ScopedSegExtEnv on("1");
        run_pair(km, bvec, tvec,
                 "decode-seg-ext-overflow r=" + std::to_string(rows) + " b=" + std::to_string(blocks));
        mx::clear_cache();
    }

    // seg_len 65535/65536 ushort overflow boundary with all-equal keys (524256 uses 8 segs with
    // seg_len=65532 <= 65535; 524257 and 524288 promote to 16 segs with seg_len=32768 <= 65535).
    for (int blocks : {524256, 524257, 524288}) {
        for (int rows : {4, 8}) {
            auto km = mx::full({rows, blocks}, 0x40400000u, mx::uint32);
            mx::eval(km);
            std::vector<int> bvec(rows, blocks);
            std::vector<int> tvec(rows, 2);
            ScopedSegExtEnv on("1");
            run_pair(km, bvec, tvec,
                     "decode-seg-ext-ushort-boundary r=" + std::to_string(rows) +
                         " b=" + std::to_string(blocks));
        }
        mx::clear_cache();
    }

    // 5. Refined monotonic binning (qsa_fast_hi_bin) parity:
    //    - clustered [4.0, 4.99] and log-normal [2.0, 32.0] across select_fast_tg & select_fast_segmented (8/16/32)
    //    - coarse-zone boundaries (all +0.0f, mixed special keys, 0x3B000000 +/- 1, 0x49000000 +/- 1,
    //      0xBB000000 +/- 1, 0xC9000000 +/- 1) in both in-cap (<=3072) and overflow (>3072) regimes
    //    - tri-state VESPERFORGE_QSA_DECODE_SELECT_FAST=0/1/unset parity.
    {
        auto check_all_decode_paths = [&](const mx::array& km, std::span<const int> bvec,
                                          std::span<const int> tvec, const std::string& label) {
            const int rows = static_cast<int>(bvec.size());
            const int slots = rows == 1 ? 2048 + tvec[0] : keys::token_slots;
            mx::array stock_out(0);
            {
                ScopedFastEnv off("0");
                auto ref = keys::select_tokens(km, bvec, tvec, slots);
                if (!ref) throw std::runtime_error(label + ": stock select_tokens declined");
                stock_out = std::move(*ref);
                mx::eval(stock_out);
            }
            {
                ScopedFastEnv on("1");
                auto fast = keys::select_tokens(km, bvec, tvec, slots);
                if (!fast) throw std::runtime_error(label + ": FAST=1 select_tokens declined");
                mx::eval(*fast);
                for (int r = 0; r < rows; ++r) {
                    const int len = 2048 + tvec[r];
                    equal_ids(mx::slice(*fast, {r, 0}, {r + 1, len}),
                              mx::slice(stock_out, {r, 0}, {r + 1, len}),
                              label + " FAST=1 row=" + std::to_string(r));
                }
            }
            {
                ::unsetenv("VESPERFORGE_QSA_DECODE_SELECT_FAST");
                auto auto_out = keys::select_tokens(km, bvec, tvec, slots);
                if (!auto_out) throw std::runtime_error(label + ": FAST=unset select_tokens declined");
                mx::eval(*auto_out);
                for (int r = 0; r < rows; ++r) {
                    const int len = 2048 + tvec[r];
                    equal_ids(mx::slice(*auto_out, {r, 0}, {r + 1, len}),
                              mx::slice(stock_out, {r, 0}, {r + 1, len}),
                              label + " FAST=unset row=" + std::to_string(r));
                }
            }
            auto tg_out = keys::select_fast_tg(km, bvec, tvec, slots);
            mx::eval(tg_out);
            for (int r = 0; r < rows; ++r) {
                const int len = 2048 + tvec[r];
                equal_ids(mx::slice(tg_out, {r, 0}, {r + 1, len}),
                          mx::slice(stock_out, {r, 0}, {r + 1, len}),
                          label + " fast_tg row=" + std::to_string(r));
            }
            for (int segs : {8, 16, 32}) {
                auto seg_out = keys::select_fast_segmented(km, bvec, tvec, slots, segs);
                mx::eval(seg_out);
                for (int r = 0; r < rows; ++r) {
                    const int len = 2048 + tvec[r];
                    equal_ids(mx::slice(seg_out, {r, 0}, {r + 1, len}),
                              mx::slice(stock_out, {r, 0}, {r + 1, len}),
                              label + " seg=" + std::to_string(segs) + " row=" + std::to_string(r));
                }
            }
        };

        // 5a. Narrow cluster [4.0, 4.99] and log-normal [2.0, 32.0] at 50000 and 262144 blocks.
        for (int blocks : {50000, 262144}) {
            const int rows = 2;
            std::vector<uint32_t> raw(static_cast<size_t>(rows) * blocks);
            uint64_t rng = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(blocks);
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
            };
            for (int i = 0; i < blocks; ++i) {
                const float u0 = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                const float v0 = 4.0f + 0.99f * u0;
                raw[static_cast<size_t>(i)] = std::bit_cast<uint32_t>(v0);

                const float u1 = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                const float v1 = std::exp2(1.0f + 4.0f * u1); // [2.0, 32.0] log-uniform
                raw[static_cast<size_t>(blocks) + i] = std::bit_cast<uint32_t>(v1);
            }
            auto km = mx::array(raw.data(), {rows, blocks}, mx::uint32);
            mx::eval(km);
            const std::array<int, 2> bvec{blocks, blocks}, tvec{1, 3};
            check_all_decode_paths(km, bvec, tvec, "decode-hibin-clustered b=" + std::to_string(blocks));
            mx::clear_cache();
        }

        // 5b. Coarse-zone boundaries (in-cap <=3072 and overflow >3072) + all +0.0f + mixed special keys.
        for (int bin_fill : {1200, 4200}) {
            const int blocks = 10000;
            const std::array<uint32_t, 6> anchors{
                0x00000000u, // all +0.0f / low coarse zone
                0x3AFFFFFFu, // 0x3B000000 - 1 (coarse/hot boundary)
                0x3B000001u, // 0x3B000000 + 1 (hot lower edge)
                0x48FFFFFFu, // 0x49000000 - 1 (hot upper edge)
                0x49000001u, // 0x49000000 + 1 (high coarse boundary)
                0xC9000001u, // high-bit coarse zone
            };
            const int rows = static_cast<int>(anchors.size()) + 1;
            std::vector<uint32_t> raw(static_cast<size_t>(rows) * blocks, 0x00000000u);
            for (size_t r = 0; r < anchors.size(); ++r) {
                uint32_t* row = raw.data() + r * blocks;
                const uint32_t anchor = anchors[r];
                if (anchor == 0x00000000u) {
                    // Row 0: pure all +0.0f exact ties (bin_fill ignored for full tie test when bin_fill==4200).
                    if (bin_fill == 1200) {
                        for (int i = 0; i < 400; ++i) row[i] = 0x3B000000u;
                        for (int i = 0; i < bin_fill; ++i) row[1000 + i] = static_cast<uint32_t>(i & 0xFFu);
                    }
                } else {
                    for (int i = 0; i < 400; ++i) row[i] = 0xFFFFFFFFu;
                    for (int i = 0; i < bin_fill; ++i) {
                        const uint32_t delta = static_cast<uint32_t>((i * 17) & 0xFFFFu);
                        row[1000 + i] = (anchor >= delta) ? (anchor - delta) : anchor;
                    }
                }
            }
            // Extra row: mixed special decode keys (+0, subnormal, 1e-4, 4.5, 1e6, +Inf, qNaN=0xFFFFFFFF).
            {
                uint32_t* row = raw.data() + anchors.size() * blocks;
                const std::array<uint32_t, 7> specials{
                    0x00000000u,
                    std::bit_cast<uint32_t>(std::numeric_limits<float>::denorm_min()),
                    std::bit_cast<uint32_t>(1e-4f),
                    std::bit_cast<uint32_t>(4.5f),
                    std::bit_cast<uint32_t>(1e6f),
                    std::bit_cast<uint32_t>(std::numeric_limits<float>::infinity()),
                    0xFFFFFFFFu,
                };
                for (int i = 0; i < blocks; ++i) {
                    row[i] = specials[static_cast<size_t>(i % 7)];
                }
            }
            auto km = mx::array(raw.data(), {rows, blocks}, mx::uint32);
            mx::eval(km);
            std::vector<int> bvec(rows, blocks), tvec(rows, 2);
            check_all_decode_paths(km, bvec, tvec,
                                   "decode-hibin-coarse-fill=" + std::to_string(bin_fill));
            mx::clear_cache();
        }
    }

    std::puts("PASS: decode_fast_select_gate (single-TG, segmented 8/16/32, extended 1..8 rows, ragged, clustered/coarse hi-bin in-cap+overflow, tri-state FAST=0/1/unset, ushort boundary, tails=0..3, +4B align): 0 ULP");
}

static void check_prefill_fast_select_gate() {
    struct ScopedEnv {
        const char* key;
        explicit ScopedEnv(const char* k, const char* v) : key(k) { ::setenv(key, v, 1); }
        ~ScopedEnv() { ::unsetenv(key); }
    };

    auto run_select_pair = [](const mx::array& scores, int offset, const std::string& label) {
        const int width = scores.shape(2);
        mx::array fast_out(0), stock_out(0);
        {
            ScopedEnv on("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "1");
            fast_out = keys::prefill_select(scores, offset, keys::blocks_per_thread(width));
            mx::eval(fast_out);
        }
        {
            ScopedEnv off("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "0");
            stock_out = keys::prefill_select(scores, offset, keys::blocks_per_thread(width));
            mx::eval(stock_out);
        }
        equal_ids(fast_out, stock_out, label);
    };

    // 1. Cutoff bin capture boundary (bin_count = 3072 in-cap vs 3073 overflow) on prefill_select_fast.
    for (int bin_count : {3072, 3073}) {
        const int width = 8192;
        std::vector<float> raw(static_cast<size_t>(2) * width, 0.25f);
        for (int r = 0; r < 2; ++r) {
            float* row = raw.data() + static_cast<size_t>(r) * width;
            // 400 strict winners in a higher 11-bit bin.
            for (int i = 0; i < 400; ++i) row[i] = 16.0f + static_cast<float>(i) * 1e-3f;
            // Exactly bin_count items in the cutoff 11-bit bin (all equal on row 0, varying low bits on row 1).
            for (int i = 0; i < bin_count; ++i) {
                row[1000 + i] = (r == 0) ? 4.0f : (4.0f + static_cast<float>(i & 255) * 1e-5f);
            }
        }
        auto scores = mx::array(raw.data(), {1, 2, width}, mx::float32);
        mx::eval(scores);
        run_select_pair(scores, 4 * width - 1,
                        "prefill-fast-bincap=" + std::to_string(bin_count));
        mx::clear_cache();
    }

    // 2. Special floats: qNaN, +Inf, -Inf, +0.0f, -0.0f, +/-subnormal, and high-index tie breaking.
    {
        const int width = 5000;
        std::vector<float> raw(static_cast<size_t>(width), -std::numeric_limits<float>::infinity());
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        const float psub = std::numeric_limits<float>::denorm_min();
        const float nsub = -std::numeric_limits<float>::denorm_min();
        // 10 qNaN, 10 +Inf, 10 +subnormal, 600 alternating +0.0f / -0.0f ties, 10 -subnormal, rest -Inf.
        for (int i = 0; i < 10; ++i) raw[static_cast<size_t>(100 + i * 7)] = qnan;
        for (int i = 0; i < 10; ++i) raw[static_cast<size_t>(200 + i * 7)] = pinf;
        for (int i = 0; i < 10; ++i) raw[static_cast<size_t>(300 + i * 7)] = psub;
        for (int i = 0; i < 600; ++i) raw[static_cast<size_t>(1000 + i * 5)] = (i & 1) ? -0.0f : +0.0f;
        for (int i = 0; i < 10; ++i) raw[static_cast<size_t>(4500 + i * 3)] = nsub;
        raw[0] = ninf;
        auto scores = mx::array(raw.data(), {1, 1, width}, mx::float32);
        mx::eval(scores);
        run_select_pair(scores, 4 * width - 1, "prefill-fast-special-floats");
        // Also verify prefill_select_fast directly on n == 512 short row.
        auto short_scores = mx::slice(scores, {0, 0, 0}, {1, 1, 512});
        mx::eval(short_scores);
        auto short_got = keys::prefill_select_fast(short_scores, 4 * 512 - 1);
        mx::eval(short_got);
        const auto* ids = short_got.data<int32_t>();
        for (int i = 0; i < 512; ++i) {
            if (ids[i] != i) throw std::runtime_error("prefill-fast-short-512 mismatch");
        }
        mx::clear_cache();
    }

    // 3. +4B misaligned FP32 score slice on prefill_select_fast and +2B BF16 slice on PrefillSelectBanded.
    {
        const int rows = 4;
        const int width = 6000;
        auto padded = mx::random::normal({1, rows, width + 1}, mx::float32, 0.0f, 1.0f,
                                         mx::random::key(71001u));
        mx::eval(padded);
        auto unaligned_scores = mx::slice(padded, {0, 0, 1}, {1, rows, width + 1});
        run_select_pair(unaligned_scores, 4 * width - rows, "prefill-fast-align+4B");

        // +2B BF16 offset slice on bank and queries for PrefillSelectBanded.
        const int b_rows = 300;
        const int vis = 5000;
        auto q_pad = make_queries(b_rows + 1, 0, 71002u, mx::bfloat16);
        auto q_4d = mx::expand_dims(mx::transpose(q_pad, {1, 0, 2}), 0);
        auto q_slice = mx::slice(q_4d, {0, 0, 1, 0}, {1, 4, b_rows + 1, 128});
        auto bank_pad = make_bank(vis + 1, 0, 71003u, mx::bfloat16);
        auto bank_slice = mx::slice(bank_pad, {1, 0}, {vis + 1, 128});
        mx::eval(q_slice, bank_slice);
        mx::array fast_banded(0), stock_banded(0);
        {
            ScopedEnv on("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "1");
            fast_banded = keys::prefill_tiled_picks(q_slice, bank_slice, 4 * vis - b_rows, {}, 128);
            mx::eval(fast_banded);
        }
        {
            ScopedEnv off("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "0");
            stock_banded = keys::prefill_tiled_picks(q_slice, bank_slice, 4 * vis - b_rows, {}, 128);
            mx::eval(stock_banded);
        }
        equal_ids(fast_banded, stock_banded, "prefill-banded-align+2B");
        mx::clear_cache();
    }

    // 4. PrefillCandidates short-row (n <= 512 including n == 0) + PrefillSelectBanded peak shaving
    //    + cross-parity with VESPERFORGE_QSA_FAST_FINISH=0/1 on long dual-seed windows.
    {
        const int vis = 32768;
        const int rows = 2048;
        auto bank = make_bank(vis, 0, 71004u, mx::bfloat16);
        auto q = mx::contiguous(mx::expand_dims(mx::transpose(make_queries(rows, 0, 71005u, mx::bfloat16), {1, 0, 2}), 0));
        mx::eval(bank, q);
        const int offset = 4 * vis - rows;
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t base_before = mx::get_active_memory();
        mx::array stock_out(0);
        {
            ScopedEnv off("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "0");
            stock_out = keys::prefill_tiled_picks(q, bank, offset);
            mx::eval(stock_out);
            mx::synchronize();
        }
        const size_t stock_peak = mx::get_peak_memory() - base_before;

        mx::clear_cache();
        mx::reset_peak_memory();
        const size_t fast_before = mx::get_active_memory();
        mx::array fast_out(0);
        {
            ScopedEnv on("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "1");
            fast_out = keys::prefill_tiled_picks(q, bank, offset);
            mx::eval(fast_out);
            mx::synchronize();
        }
        const size_t fast_peak = mx::get_peak_memory() - fast_before;
        equal_ids(fast_out, stock_out, "prefill-banded-32768-peak");
        if (fast_peak * 2 >= stock_peak) {
            throw std::runtime_error("PrefillSelectBanded did not shave >=50% peak at rows=2048, vis=32768");
        }
        mx::clear_cache();
    }

    // 5. Cross-parity: VESPERFORGE_QSA_FAST_FINISH=0/1 x VESPERFORGE_QSA_PREFILL_FAST_SELECT=0/1
    //    on 50000 blocks (dual-seed + PrefillCandidates short tail row n <= 512).
    {
        const int vis = 50000;
        const int rows = 64;
        auto bank = make_bank(vis, 1, 71006u, mx::bfloat16);
        auto q = mx::contiguous(mx::expand_dims(mx::transpose(make_queries(rows, 1, 71007u, mx::bfloat16), {1, 0, 2}), 0));
        mx::eval(bank, q);
        const int offset = 4 * vis - rows;
        mx::array ref(0);
        {
            ScopedEnv f0("VESPERFORGE_QSA_FAST_FINISH", "0");
            ScopedEnv s0("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "0");
            ref = keys::prefill_tiled_picks(q, bank, offset);
            mx::eval(ref);
        }
        for (const char* ff : {"0", "1"}) {
            ScopedEnv f("VESPERFORGE_QSA_FAST_FINISH", ff);
            ScopedEnv s("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "1");
            auto got = keys::prefill_tiled_picks(q, bank, offset);
            mx::eval(got);
            equal_ids(got, ref, std::string("prefill-fast-cross-finish=") + ff);
        }
        // Direct PrefillCandidates short-tile check (n == 0, 1, 511, 512).
        const auto gpu = mx::to_stream({});
        const auto variant = keys::current_variant();
        const int short_offset = 4 * 512 - 1;
        mx::array c_fast(0), c_stock(0);
        {
            c_fast = mx::array({rows, keys::prefill_topk}, mx::uint64,
                               std::make_shared<keys::PrefillCandidates>(gpu, short_offset, 600, 64, variant, 512, true),
                               {q, bank});
            c_stock = mx::array({rows, keys::prefill_topk}, mx::uint64,
                                std::make_shared<keys::PrefillCandidates>(gpu, short_offset, 600, 64, variant, 512, false),
                                {q, bank});
            mx::eval(c_fast, c_stock);
        }
        if (!mx::array_equal(c_fast, c_stock).item<bool>()) {
            throw std::runtime_error("prefill-cands-short-tile mismatch");
        }
        mx::clear_cache();
    }

    // 6. Refined monotonic binning (qsa_fast_hi_bin) parity on prefill_select_fast & PrefillSelectBanded:
    //    clustered [4.0, 4.99], log-normal [2.0, 32.0], all +0.0f, all negative [-10, -0.1],
    //    mixed [-Inf, -0.0, +0.0, subnormal, 1e-4, 4.5, 1e6, +Inf, qNaN], and
    //    0xBB000000 +/- 1, 0xC9000000 +/- 1 boundaries in both in-cap (<=3072) and overflow (>3072).
    {
        // 6a. Clustered [4.0, 4.99] and log-normal [2.0, 32.0] on prefill_select_fast (width=32768).
        {
            const int width = 32768;
            const int rows = 4;
            std::vector<float> raw(static_cast<size_t>(rows) * width);
            uint64_t rng = 0x517cc1b727220a95ULL;
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
            };
            for (int i = 0; i < width; ++i) {
                const float u = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
                raw[static_cast<size_t>(0) * width + i] = 4.0f + 0.99f * u;
                raw[static_cast<size_t>(1) * width + i] = std::exp2(1.0f + 4.0f * u); // [2.0, 32.0]
                raw[static_cast<size_t>(2) * width + i] = -10.0f + 9.9f * u;          // all negative [-10, -0.1]
                raw[static_cast<size_t>(3) * width + i] = 0.0f;                       // all +0.0f exact ties
            }
            auto scores = mx::array(raw.data(), {1, rows, width}, mx::float32);
            mx::eval(scores);
            run_select_pair(scores, 4 * width - 1, "prefill-hibin-clustered-neg-zero");
            mx::clear_cache();
        }

        // 6b. Coarse/hot boundary anchors (0xBB000000 +/- 1, 0xC9000000 +/- 1, negative coarse, mixed special)
        //     across both in-cap (1200 <= 3072) and overflow (4200 > 3072).
        for (int bin_fill : {1200, 4200}) {
            const int width = 10000;
            // Ordered prefill keys -> float: for >= 0x80000000, float bits = key & 0x7FFFFFFF.
            const std::array<float, 6> anchors{
                std::bit_cast<float>(0x3AFFFFFFu), // qsa_prefill_key = 0xBAFFFFFF (0xBB000000 - 1)
                std::bit_cast<float>(0x3B000001u), // qsa_prefill_key = 0xBB000001 (0xBB000000 + 1)
                std::bit_cast<float>(0x48FFFFFFu), // qsa_prefill_key = 0xC8FFFFFF (0xC9000000 - 1)
                std::bit_cast<float>(0x49000001u), // qsa_prefill_key = 0xC9000001 (0xC9000000 + 1)
                -2.5f,                             // negative coarse zone (< 0x80000000)
                1e-4f,                             // small positive coarse zone [0x80000000, 0xBB000000)
            };
            const int rows = static_cast<int>(anchors.size()) + 1;
            std::vector<float> raw(static_cast<size_t>(rows) * width, -100.0f);
            for (size_t r = 0; r < anchors.size(); ++r) {
                float* row = raw.data() + r * width;
                for (int i = 0; i < 400; ++i) row[i] = std::numeric_limits<float>::infinity();
                const uint32_t abits = std::bit_cast<uint32_t>(anchors[r]);
                for (int i = 0; i < bin_fill; ++i) {
                    const uint32_t delta = static_cast<uint32_t>((i * 13) & 0x3FFu);
                    if (anchors[r] >= 0.0f) {
                        row[1000 + i] = std::bit_cast<float>(abits >= delta ? abits - delta : abits);
                    } else {
                        row[1000 + i] = -10.0f + 9.9f * static_cast<float>(i % 1024) / 1024.0f;
                    }
                }
            }
            // Extra row: mixed [-Inf, -0.0, +0.0, subnormal, 1e-4, 4.5, 1e6, +Inf, qNaN].
            {
                float* row = raw.data() + anchors.size() * width;
                const std::array<float, 9> specials{
                    -std::numeric_limits<float>::infinity(),
                    -0.0f,
                    +0.0f,
                    std::numeric_limits<float>::denorm_min(),
                    1e-4f,
                    4.5f,
                    1e6f,
                    std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN(),
                };
                for (int i = 0; i < width; ++i) {
                    row[i] = specials[static_cast<size_t>(i % 9)];
                }
            }
            auto scores = mx::array(raw.data(), {1, rows, width}, mx::float32);
            mx::eval(scores);
            run_select_pair(scores, 4 * width - 1,
                            "prefill-hibin-boundaries-fill=" + std::to_string(bin_fill));
            mx::clear_cache();
        }
    }

    // 7. prewarm() covers new prefill fast select pipelines cleanly.
    {
        ScopedEnv on("VESPERFORGE_QSA_PREFILL_FAST_SELECT", "1");
        keys::prewarm();
    }

    std::puts("PASS: prefill_fast_select_gate (bin_count=3072/3073, clustered/neg/zero/coarse hi-bin in-cap+overflow, special floats, short rows, +2B/+4B align, banded peak shave, FAST_FINISH=0/1 cross-parity, prewarm): 0 ULP");
}

int main(int argc, char** argv) {
    bool parity = argc == 1, bench = false, bench_sweep = false, prefill = false, standalone = false;
    bool tiled = false, tiled_bench = false, growth = false, mtp = false, fused = false;
    bool band_parity = false, dual_seed = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        parity |= arg == "--parity";
        bench |= arg == "--bench";
        bench_sweep |= arg == "--bench-sweep";
        prefill |= arg == "--prefill";
        standalone |= arg == "--standalone";
        tiled |= arg == "--tiled";
        tiled_bench |= arg == "--tiled-bench";
        growth |= arg == "--growth";
        mtp |= arg == "--mtp";
        fused |= arg == "--fused";
        band_parity |= arg == "--band-parity";
        dual_seed |= arg == "--dual-seed";
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(size_t{128} << 20);
        mx::set_memory_limit(size_t{5} << 30);
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        const auto info = mx::device_info();
        std::printf("GPU architecture=%s, TF32=%d\n", std::get<std::string>(info.at("architecture")).c_str(),
                    mx::config::get("MLX_ENABLE_TF32", 1));
        if ((parity || bench || bench_sweep || growth) && !keys::qualified()) {
            throw std::runtime_error("fused QSA keys did not qualify");
        }
        if (parity) {
            for (int blocks : {600, 16384, 16385, 32768, 32769, 33280, 33281, 65537, 131073, 260000, 262144,
                               262145, 262147, 524288}) {
                for (int kind : {0, 1, 2, 3, 4}) check_decode(blocks, kind);
                mx::clear_cache();
                std::printf("decode parity blocks=%d (random, tied, flat, eq+, NaN; 1 row, pair, W=2..4, 2W=4..8): exact\n",
                            blocks);
            }
            const std::array<int, 4> hetero{520, 8192, 16385, 262147};
            for (int kind : {0, 1, 2, 3, 4}) check_heterogeneous_decode(hetero, kind);
            mx::clear_cache();
            std::printf("heterogeneous W=4 {520, 8192, 16385, 262147} parity (random..NaN, rpl=1,2, batch block_keys): exact\n");
            // Above 2M tokens (> 524,288 blocks) returns nullopt safely.
            {
                auto over_bank = mx::zeros({524289, 128}, mx::bfloat16);
                auto over_q = mx::zeros({1, 4, 128}, mx::bfloat16);
                const std::array<mx::array, 1> ob{over_bank};
                const std::array<int, 1> oc{524289}, ot{0};
                if (keys::tokens(over_q, ob, oc, ot, 1).has_value()) {
                    throw std::runtime_error("524,289 blocks should return nullopt");
                }
            }
            std::printf("decode parity: %d token lists bit-identical\n", parity_cases);
            check_decode_fast_select_gate();
            check_prefill_fast_select_gate();
        }
        if (bench || bench_sweep || growth) {
            keys::prewarm();
            batch::prewarm(true);
        }
        if (bench) {
            for (int width : {1, 2, 3, 4}) {
                for (int rpl : {1, 2}) bench_decode(260000, width, width == 1 ? 10 : 3, rpl);
            }
        }
        if (bench_sweep) {
            for (int blocks : {2048, 4096, 8192, 16384, 32768, 50000, 62500, 262144}) {
                for (int width : {1, 4}) {
                    for (int rpl : {1, 2}) {
                        bench_decode(blocks, width, width == 1 ? 10 : 3, rpl);
                    }
                }
                mx::clear_cache();
            }
        }
        if (bench || growth) {
            // Regression gate: consecutive unseen block widths (including 32->33 tile crossing)
            // must execute with zero Metal shader recompilation.
            auto grow_bank = make_bank(262160, 0, 991);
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
            const auto t_cross = Clock::now();
            for (int b = 262140; b <= 262150; ++b) {
                auto view = mx::slice(grow_bank, {0, 0}, {b, 128});
                auto pick = qsa::pair_tokens(grow_q, view, {b - 1, b}, {4 * b - 1, 4 * b});
                if (!pick) throw std::runtime_error("tile-crossing pair_tokens declined");
                mx::eval((*pick)[0], (*pick)[1]);
            }
            const double cross_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cross).count() / 11.0;
            std::printf("growing-width tile-crossing blocks=262140..262150 (32->33 tiles): %.3f ms/step\n", cross_ms);
            if (cross_ms > 5.0) {
                throw std::runtime_error("tile-crossing QSA decode hit unexpected JIT stall");
            }
        }
        if (mtp) check_mtp_index_k();
        if (band_parity) {
            std::printf("QSA score band rows=%d\n", keys::effective_prefill_slc_band_rows());
            mx::set_cache_limit(0);
            for (int rows : {255, 256, 257, 513}) {
                check_tiled_prefill(rows, 4096, 0, mx::bfloat16, 8192);
                mx::synchronize();
                mx::clear_cache();
            }
        }
        if (dual_seed) {
            check_prefill_dual_seed_threshold_gate();
            check_prefill_self_consistency_gate();
            check_prefill_near_tie_gate();
            if (!parity) check_prefill_fast_select_gate();
        }
        if (tiled) {
            check_prefill_dual_seed_threshold_gate();
            if (!parity && !dual_seed) check_prefill_fast_select_gate();
            for (int blocks : {600, 4096, 32768, 32769, 65536, 131072, 260000, 262145}) {
                for (int rows : {1, 64, 1024}) {
                    for (int kind : {0, 1, 2}) {
                        check_tiled_prefill(rows, blocks, kind, mx::bfloat16,
                                           std::max(4 * 512 - 1, 4 * blocks - rows - 3));
                    }
                }
            }
            for (int blocks : {65536, 130000}) {
                for (int rows : {1, 64, 513, 1024, 4096, 8192}) {
                    check_tiled_prefill(rows, blocks, 0, mx::bfloat16,
                                        std::max(4 * 512 - 1, 4 * blocks - rows - 3));
                }
            }
            check_tiled_prefill(64, 600, 2, mx::bfloat16, 4 * 511 - 1);
            check_tiled_prefill(65, 32769, 1, mx::bfloat16, 4 * 32769 - 50);
            check_tiled_prefill(200, 65537, 0, mx::float16, 4 * 65537 - 201);
            check_tiled_prefill(64, 262145, 1, mx::bfloat16, 4 * 262145 - 8);
            check_prefill_score_parity_gate();
            check_prefill_self_consistency_gate();
            check_prefill_near_tie_gate();
            check_prefill_decode_parity_gate();
            check_tiled_qualification_gate();
            check_tf32_fallback_gate();
        }
        if (tiled_bench) {
            if (mx::metal::is_nax_available()) bench_nax_prefill_sweep();
            bench_tiled_prefill(1024, 260000);
            bench_tiled_prefill(4096, 130000);
            bench_tiled_prefill(8192, 65536);
        }
        if (fused || tiled || parity) check_fused_ops();
        if (prefill) {
            for (int blocks : {131072, 260000}) {
                for (int kind : {0, 1, 2}) check_prefill(1024, blocks, kind, mx::bfloat16, kind == 0);
            }
            check_prefill(200, 65537, 0, mx::float16, false);
        }
        if ((prefill || standalone) && mx::metal::is_nax_available()) {
            check_prefill_route(standalone || reference::kernel_root().empty());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
