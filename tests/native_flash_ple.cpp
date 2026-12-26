// Checks on synthetic PLE tensors (GPU):
//   - Q4_g32 (oQ4e-mtp PLE spec, BF16 & FP16), Q8_g32 (BF16 & FP16)
//   - Q4_g64 / Q8_g64 geometry-mismatch fallback, mixed bit-width/dtype fallback,
//     non-row-contiguous fallback, missing-scales fallback, unevaluated-shard eval-once,
//     non-zero-offset sliced shards
//   - Uninitialized PleCache first-call verify, EOS history reset, duplicate shard/row pair
//   - Simulated verify_flash_mtp2 accept & reject rollback + subsequent token decode (0-ULP)
//   - FP16 to BF16 rounding on the CPU against the GPU cast for all 65,536 FP16 bit patterns
//   - Streamed affine rows with FP16 or BF16 groups (2, 3, 4, 5, 6 and 8 bits, groups of 32,
//     64 and 128 that divide widths 128 and 160): CPU decode rounding, GPU prefill cast and
//     resident rows agree (0-ULP)
//   - 128-step two-row & one-row PLE prepare + key/value_proj microbenchmark
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_flash_ple.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -o target/native_flash_ple
// target/native_flash_ple [--bench]

#include "flash_batch_attention.hpp"
#include "ple.hpp"
#include "session_transaction.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace ple_detail = vf::ple_detail;
namespace tx = vf::transaction;
using vf::Array;
using vf::PleCache;
using vf::Quant;
using vf::Weights;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

uint64_t bitwise_mismatches(const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return ~uint64_t{0};
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    const size_t nbytes = a.nbytes();
    if (nbytes == 0) {
        return 0;
    }
    const auto* ap = a.data<uint8_t>();
    const auto* bp = b.data<uint8_t>();
    if (std::memcmp(ap, bp, nbytes) == 0) {
        return 0;
    }
    uint64_t diff = 0;
    const size_t item = a.itemsize();
    for (size_t off = 0; off < nbytes; off += item) {
        diff += std::memcmp(ap + off, bp + off, item) != 0;
    }
    return diff;
}

bool same_bits(const Array& actual, const Array& expected) {
    return bitwise_mismatches(actual, expected) == 0;
}

Array random_bf16(mx::Shape shape, uint64_t seed, float scale = 0.25f) {
    auto arr = mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
    mx::eval(arr);
    return arr;
}

struct PleLayerConfig {
    int bits = 4;
    int group_size = 32;
    int shard_rows = 8;
    mx::Dtype scales_dtype = mx::bfloat16;
    bool eval_shards = true;
    int slice_offset = 0;
};

void populate_ple_weights(Weights& w, const std::string& layer_prefix,
                          const PleLayerConfig& cfg, uint64_t seed) {
    const std::string ple_prefix = layer_prefix + ".ple.";
    const std::string emb_prefix = ple_prefix + "ple_embedding";
    const std::string shard_prefix = emb_prefix + ".ngram_embedding.shards.";

    const int64_t head_vocab = static_cast<int64_t>(cfg.shard_rows) * 8;
    std::array<int64_t, 3> mults{6364136223846793005LL, 1442695040888963407LL, 2685821657736338717LL};
    std::array<int64_t, ple_detail::heads> sizes{};
    std::array<int64_t, ple_detail::heads> offsets{};
    sizes.fill(head_vocab);
    for (int h = 0; h < ple_detail::heads; ++h) {
        offsets[h] = static_cast<int64_t>(h) * head_vocab;
    }

    auto put_i64 = [&](const std::string& name, const int64_t* ptr, int len) {
        Array arr(ptr, {len}, mx::int64);
        mx::eval(arr);
        w.tensors.insert_or_assign(name, std::move(arr));
    };
    put_i64(emb_prefix + ".layer_multipliers", mults.data(), 3);
    put_i64(emb_prefix + ".ngram_heads_vocab_sizes", sizes.data(), ple_detail::heads);
    put_i64(emb_prefix + ".ngram_heads_offsets", offsets.data(), ple_detail::heads);

    const int packed_cols = ple_detail::head_width * cfg.bits / 32;
    const int group_cols = ple_detail::head_width / cfg.group_size;

    w.defaults = {cfg.group_size, cfg.bits};
    for (int shard = 0; shard < ple_detail::shards; ++shard) {
        const auto key = shard_prefix + std::to_string(shard);
        const int total_rows = cfg.shard_rows + cfg.slice_offset;
        auto raw_w = mx::random::bits({total_rows, packed_cols}, 4,
                                      mx::random::key(seed + uint64_t(shard) * 3 + 1));
        auto raw_s = mx::astype(
            mx::random::uniform(Array(0.01f), Array(0.15f), {total_rows, group_cols},
                                mx::float32, mx::random::key(seed + uint64_t(shard) * 3 + 2)),
            cfg.scales_dtype);
        auto raw_b = mx::astype(
            mx::random::uniform(Array(-0.1f), Array(0.1f), {total_rows, group_cols},
                                mx::float32, mx::random::key(seed + uint64_t(shard) * 3 + 3)),
            cfg.scales_dtype);

        Array weight = cfg.slice_offset > 0
            ? mx::slice(raw_w, {cfg.slice_offset, 0}, {total_rows, packed_cols})
            : std::move(raw_w);
        Array scales = cfg.slice_offset > 0
            ? mx::slice(raw_s, {cfg.slice_offset, 0}, {total_rows, group_cols})
            : std::move(raw_s);
        Array biases = cfg.slice_offset > 0
            ? mx::slice(raw_b, {cfg.slice_offset, 0}, {total_rows, group_cols})
            : std::move(raw_b);

        if (cfg.eval_shards) {
            mx::eval(weight, scales, biases);
        }
        w.tensors.insert_or_assign(key + ".weight", std::move(weight));
        w.tensors.insert_or_assign(key + ".scales", std::move(scales));
        w.tensors.insert_or_assign(key + ".biases", std::move(biases));
        w.overrides.insert_or_assign(key, Quant{cfg.group_size, cfg.bits});
    }

    auto insert_proj = [&](const std::string& name, int out_dim, int in_dim, uint64_t pseed) {
        const int pcols = in_dim * cfg.bits / 32;
        const int gcols = in_dim / cfg.group_size;
        auto pw = mx::random::bits({out_dim, pcols}, 4, mx::random::key(pseed));
        auto ps = mx::astype(
            mx::random::uniform(Array(0.01f), Array(0.1f), {out_dim, gcols},
                                mx::float32, mx::random::key(pseed + 1)),
            mx::bfloat16);
        auto pb = mx::astype(
            mx::random::uniform(Array(-0.05f), Array(0.05f), {out_dim, gcols},
                                mx::float32, mx::random::key(pseed + 2)),
            mx::bfloat16);
        mx::eval(pw, ps, pb);
        w.tensors.insert_or_assign(name + ".weight", std::move(pw));
        w.tensors.insert_or_assign(name + ".scales", std::move(ps));
        w.tensors.insert_or_assign(name + ".biases", std::move(pb));
        w.overrides.insert_or_assign(name, Quant{cfg.group_size, cfg.bits});
    };

    insert_proj(ple_prefix + "key_proj", ple_detail::channels, ple_detail::hidden_size, seed + 1000);
    insert_proj(ple_prefix + "value_proj", ple_detail::hidden_size, ple_detail::hidden_size, seed + 2000);
    w.tensors.insert_or_assign(ple_prefix + "norm_key.weight",
                               random_bf16({ple_detail::channels}, seed + 3000));
    w.tensors.insert_or_assign(ple_prefix + "norm_query.weight",
                               random_bf16({ple_detail::channels}, seed + 3001));
    w.tensors.insert_or_assign(ple_prefix + "norm_conv.weight",
                               random_bf16({ple_detail::channels}, seed + 3002));
    w.tensors.insert_or_assign(ple_prefix + "conv1d.weight",
                               random_bf16({ple_detail::channels, 4, 1}, seed + 3003));
}

// Reference row-by-row embeddings using stock decoding=false path.
Array reference_pair_embeddings(const Weights& w, const std::string& ple_prefix,
                                std::span<const uint32_t> pair, uint32_t eos,
                                PleCache& ref_cache) {
    auto s0 = ple_detail::prepare(w, ple_prefix, pair.subspan(0, 1), eos, ref_cache, {}, false);
    ref_cache.token_history = s0.token_history;
    auto s1 = ple_detail::prepare(w, ple_prefix, pair.subspan(1, 1), eos, ref_cache, {}, false);
    ref_cache.token_history = s1.token_history;
    return mx::concatenate({s0.embedded, s1.embedded}, 0);
}

void test_dense_host_rows() {
    using namespace vf::ple_detail;
    constexpr int rows = 8;
    constexpr int width = 160;
    constexpr uint32_t eos = 248044;
    const std::array<uint32_t, 2> tokens{0, 63};
    const std::string prefix = "dense.shards.";
    HashTables table{{{1, 1, 1}, {}, {}}, rows};
    for (int head = 0; head < heads; ++head) {
        table.sizes[head] = shards * rows / heads;
        table.offsets[head] = head * table.sizes[head];
    }
    for (const auto dtype : {mx::bfloat16, mx::float16}) {
        Weights weights;
        std::vector<Array> reference;
        for (int shard = 0; shard < shards; ++shard) {
            Array raw(mx::allocator::malloc(rows * width * sizeof(uint16_t)), {rows, width}, dtype);
            auto* values = raw.data<uint16_t>();
            for (int i = 0; i < rows * width; ++i) {
                values[i] = static_cast<uint16_t>(0x3000 + shard * rows + i / width + i % width);
            }
            reference.push_back(mx::astype(raw, mx::bfloat16));
            weights.tensors.insert_or_assign(prefix + std::to_string(shard) + ".weight", std::move(raw));
        }
        const auto all = mx::concatenate(reference, 0);
        std::optional<HostShardCache> cached;
        for (size_t count : {1u, 2u}) {
            const auto input = std::span(tokens).first(count);
            auto history = std::array<uint32_t, 2>{0, 0};
            auto expected_history = history;
            std::vector<int32_t> ids;
            for (auto token : input) {
                hash_token(token, eos, table, expected_history, [&](int32_t shard, int32_t row) {
                    ids.push_back(shard * rows + row);
                });
            }
            auto expected = mx::reshape(mx::take(all, Array(ids.begin(), {int(ids.size())}), 0),
                                        {int(count), heads * width});
            auto actual = host_packed_rows(weights, prefix, input, eos, table, history, cached);
            check(actual && same_bits(*actual, expected) && expected_history == history,
                  "dense host packed rows match the GPU cast");
        }
    }
}

void test_quant_spec_and_parity(const char* label, const PleLayerConfig& cfg, uint64_t seed) {
    Weights w;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";
    const std::string emb_prefix = ple_prefix + "ple_embedding";
    populate_ple_weights(w, layer, cfg, seed);

    constexpr uint32_t eos = 248044;
    PleCache fast_cache;
    PleCache ref_cache;

    // Uninitialized PleCache: can_pack_pair must work when packed_row_enabled(), and prepare initializes hash_tables.
    const bool expect_host = ple_detail::packed_row_enabled();
    const uint64_t host_before = ple_detail::host_packed_decode_calls;
    check(ple_detail::can_pack_pair(w, emb_prefix, fast_cache) == expect_host, label);

    // 1) First 2-token step starting from uninitialized cache (eos, eos).
    const std::array<uint32_t, 2> pair0{101, 202};
    auto fast0 = ple_detail::prepare(w, ple_prefix, pair0, eos, fast_cache, {}, true);
    fast_cache.token_history = fast0.token_history;
    auto ref0 = reference_pair_embeddings(w, ple_prefix, pair0, eos, ref_cache);
    check(ple_detail::host_packed_decode_calls == host_before + (expect_host ? 1 : 0), label);
    check(fast_cache.token_history == ref_cache.token_history, label);
    check(same_bits(fast0.embedded, ref0), label);

    // 2) Single-token decode step (tokens.size() == 1).
    const std::array<uint32_t, 1> single0{303};
    auto fast_s = ple_detail::prepare(w, ple_prefix, single0, eos, fast_cache, {}, true);
    fast_cache.token_history = fast_s.token_history;
    auto ref_s = ple_detail::prepare(w, ple_prefix, single0, eos, ref_cache, {}, false);
    ref_cache.token_history = ref_s.token_history;
    check(ple_detail::host_packed_decode_calls == host_before + (expect_host ? 2 : 0), label);
    check(fast_cache.token_history == ref_cache.token_history, label);
    check(same_bits(fast_s.embedded, ref_s.embedded), label);

    // 3) EOS history reset cases: [tok, eos], [eos, tok], [eos, eos], [tokA, tokB].
    for (const auto& pair : {
             std::array<uint32_t, 2>{404, eos},
             std::array<uint32_t, 2>{eos, 505},
             std::array<uint32_t, 2>{eos, eos},
             std::array<uint32_t, 2>{606, 707},
         }) {
        auto fast = ple_detail::prepare(w, ple_prefix, pair, eos, fast_cache, {}, true);
        fast_cache.token_history = fast.token_history;
        auto ref = reference_pair_embeddings(w, ple_prefix, pair, eos, ref_cache);
        check(fast_cache.token_history == ref_cache.token_history, label);
        check(same_bits(fast.embedded, ref), label);
    }

    // 4) Duplicate shard & duplicate row within the same 2-token step:
    //    Set history={999, 999} and feed {999, 999} so both tokens hash identically to the same rows.
    fast_cache.token_history = {999, 999};
    ref_cache.token_history = {999, 999};
    const std::array<uint32_t, 2> dup_pair{999, 999};
    auto fast_dup = ple_detail::prepare(w, ple_prefix, dup_pair, eos, fast_cache, {}, true);
    auto ref_dup = reference_pair_embeddings(w, ple_prefix, dup_pair, eos, ref_cache);
    check(fast_dup.token_history == ref_cache.token_history, label);
    check(same_bits(fast_dup.embedded, ref_dup), label);
    // Also verify row 0 and row 1 of fast_dup are bitwise identical.
    auto row0 = mx::slice(fast_dup.embedded, {0, 0}, {1, ple_detail::heads * ple_detail::head_width});
    auto row1 = mx::slice(fast_dup.embedded, {1, 0}, {2, ple_detail::heads * ple_detail::head_width});
    check(same_bits(row0, row1), label);

    std::printf("PASS %s\n", label);
}

void test_fallbacks() {
    constexpr uint32_t eos = 248044;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";
    const std::string emb_prefix = ple_prefix + "ple_embedding";
    const std::string shard_prefix = emb_prefix + ".ngram_embedding.shards.";

    // 1) Mixed bit width fallback: shard 64 is Q8_g32 while others are Q4_g32.
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 700);
        const auto k64 = shard_prefix + "64";
        w.tensors.insert_or_assign(k64 + ".weight",
                                   mx::random::bits({8, ple_detail::head_width * 8 / 32}, 4, mx::random::key(701)));
        w.overrides.insert_or_assign(k64, Quant{32, 8});
        mx::eval(w.get(k64 + ".weight"));

        PleCache cache;
        PleCache ref_cache;
        const uint64_t before = ple_detail::host_packed_decode_calls;
        check(!ple_detail::can_pack_pair(w, emb_prefix, cache), "mixed bits should disable pack_pair");
        const std::array<uint32_t, 2> pair{11, 22};
        auto got = ple_detail::prepare(w, ple_prefix, pair, eos, cache, {}, true);
        auto ref = ple_detail::prepare(w, ple_prefix, pair, eos, ref_cache, {}, false);
        check(ple_detail::host_packed_decode_calls == before, "mixed bits must not use host_packed_rows");
        check(got.token_history == ref.token_history, "mixed bits history");
        check(same_bits(got.embedded, ref.embedded), "mixed bits 0-ULP fallback");
    }

    // 2) Mixed scales dtype fallback: shard 10 uses float16 instead of bfloat16.
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 800);
        const auto k10 = shard_prefix + "10";
        w.tensors.insert_or_assign(k10 + ".scales", mx::astype(w.get(k10 + ".scales"), mx::float16));
        w.tensors.insert_or_assign(k10 + ".biases", mx::astype(w.get(k10 + ".biases"), mx::float16));
        mx::eval(w.get(k10 + ".scales"), w.get(k10 + ".biases"));

        PleCache cache;
        check(!ple_detail::can_pack_pair(w, emb_prefix, cache), "mixed dtype should disable pack_pair");
    }

    // 3) Non-row-contiguous view fallback: transpose a shard weight array.
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 900);
        const auto k3 = shard_prefix + "3";
        const int packed_cols = ple_detail::head_width * 4 / 32;
        auto transposed = mx::transpose(mx::random::bits({packed_cols, 8}, 4, mx::random::key(901)));
        mx::eval(transposed);
        w.tensors.insert_or_assign(k3 + ".weight", std::move(transposed));

        PleCache cache;
        PleCache ref_cache;
        const uint64_t before = ple_detail::host_packed_decode_calls;
        check(!ple_detail::can_pack_pair(w, emb_prefix, cache), "non-row-contiguous should disable pack_pair");
        const std::array<uint32_t, 1> single{42};
        auto got = ple_detail::prepare(w, ple_prefix, single, eos, cache, {}, true);
        auto ref = ple_detail::prepare(w, ple_prefix, single, eos, ref_cache, {}, false);
        check(ple_detail::host_packed_decode_calls == before, "non-row-contiguous must not use host_packed_rows");
        check(same_bits(got.embedded, ref.embedded), "non-row-contiguous 0-ULP fallback");
    }

    // 4) Missing .scales (unquantized BF16) fallback.
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 1000);
        const auto k0 = shard_prefix + "0";
        w.tensors.erase(k0 + ".scales");
        w.tensors.erase(k0 + ".biases");
        w.tensors.insert_or_assign(k0 + ".weight", random_bf16({8, ple_detail::head_width}, 1001));

        PleCache cache;
        check(!ple_detail::can_pack_pair(w, emb_prefix, cache), "missing scales should disable pack_pair");
    }

    // 5) Geometry mismatch fallback (Q4_g64 / Q8_g64 against head_width=160 where 160 % 64 != 0).
    for (int bits : {4, 8}) {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{bits, 32, 8, mx::bfloat16, true, 0}, 1100 + bits);
        for (int shard = 0; shard < ple_detail::shards; ++shard) {
            const auto key = shard_prefix + std::to_string(shard);
            w.overrides.insert_or_assign(key, Quant{64, bits});
        }
        PleCache cache;
        check(!ple_detail::can_pack_pair(w, emb_prefix, cache),
              "group_size=64 geometry mismatch (5*64 != 160) should safely disable pack_pair");
    }

    std::printf("PASS fallbacks (mixed bits/dtype, non-row-contiguous, unquantized, g64 mismatch)\n");
}

// Simulate verify_flash_mtp2 (including uninitialized PleCache, accept, reject+rollback,
// and next-token continuation) against plain one-token ple() reference.
void test_verify_flash_mtp2_simulation() {
    Weights w;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";
    const std::string emb_prefix = ple_prefix + "ple_embedding";
    populate_ple_weights(w, layer, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 4242);

    constexpr uint32_t eos = 248044;
    PleCache fast_state;
    PleCache ref_state;

    // Mimic text.cpp:1746-1775 + text.cpp:1901-1903.
    auto run_verify_pair = [&](const Array& x2, const std::array<uint32_t, 2>& ids, bool accept,
                               const Array& x_after_reject, uint32_t next_tok) {
        if (!fast_state.hash_tables) {
            fast_state.hash_tables = ple_detail::read_hash_tables(w, emb_prefix);
            fast_state.token_history = {eos, eos};
        }
        const auto history = fast_state.token_history;
        ple_detail::Step first{Array(0.0f), history};
        ple_detail::Step second{Array(0.0f), history};
        const bool expect_host = ple_detail::packed_row_enabled();
        check(ple_detail::can_pack_pair(w, emb_prefix, fast_state) == expect_host,
              "verify sim can_pack_pair");
        auto both = ple_detail::prepare(w, ple_prefix, ids, eos, fast_state, {}, true);
        first.token_history = {history[1], ids[0]};
        second.token_history = both.token_history;
        fast_state.token_history = history;

        const auto keys = w.linear(both.embedded, ple_prefix + "key_proj", true);
        const auto values = w.linear(both.embedded, ple_prefix + "value_proj", true);
        auto row_of = [](const Array& a, int r) {
            return mx::slice(a, {r, 0}, {r + 1, a.shape(1)});
        };
        auto out0 = ple_detail::apply(w, ple_prefix, row_of(x2, 0), row_of(keys, 0),
                                      row_of(values, 0), fast_state, first.token_history);
        auto mark_after_first = tx::capture(fast_state);
        auto out1 = ple_detail::apply(w, ple_prefix, row_of(x2, 1), row_of(keys, 1),
                                      row_of(values, 1), fast_state, second.token_history);
        auto fast_out2 = x2 + mx::concatenate({out0, out1}, 0);

        // Plain reference: 1-token decode of ids[0], then ids[1].
        auto ref_x0 = row_of(x2, 0);
        auto ref_out0 = ref_x0 + vf::ple(w, layer, ref_x0, {&ids[0], 1}, eos, ref_state, {}, false);
        auto ref_mark = tx::capture(ref_state);
        auto ref_x1 = row_of(x2, 1);
        auto ref_out1 = ref_x1 + vf::ple(w, layer, ref_x1, {&ids[1], 1}, eos, ref_state, {}, false);
        auto ref_out2 = mx::concatenate({ref_out0, ref_out1}, 0);

        check(same_bits(fast_out2, ref_out2), "verify_flash_mtp2 sim 2-row output 0-ULP");

        if (!accept) {
            tx::restore(fast_state, mark_after_first);
            tx::restore(ref_state, ref_mark);
            check(fast_state.token_history == ref_state.token_history, "reject token_history");
            if (fast_state.conv_tail && ref_state.conv_tail) {
                check(same_bits(*fast_state.conv_tail, *ref_state.conv_tail), "reject conv_tail");
            }
            // Continue with next single token on both states!
            auto fast_next = x_after_reject + vf::ple(w, layer, x_after_reject, {&next_tok, 1}, eos, fast_state, {}, true);
            auto ref_next = x_after_reject + vf::ple(w, layer, x_after_reject, {&next_tok, 1}, eos, ref_state, {}, false);
            check(same_bits(fast_next, ref_next), "post-reject next token 0-ULP");
        }
        check(fast_state.token_history == ref_state.token_history, "post-step token_history");
        check(same_bits(*fast_state.conv_tail, *ref_state.conv_tail), "post-step conv_tail");
    };

    // Step 1: First verify call on completely uninitialized PleCache, ACCEPTED.
    run_verify_pair(random_bf16({2, ple_detail::channels}, 5001), {10, 20}, true,
                    Array(0.0f), 0);
    // Step 2: Verify REJECT + rollback + next token continuation.
    run_verify_pair(random_bf16({2, ple_detail::channels}, 5002), {30, 999}, false,
                    random_bf16({1, ple_detail::channels}, 5003), 40);
    // Step 3: Verify with EOS as tok0, REJECT + rollback + next token continuation.
    run_verify_pair(random_bf16({2, ple_detail::channels}, 5004), {eos, 777}, false,
                    random_bf16({1, ple_detail::channels}, 5005), 50);
    // Step 4: Verify with EOS as draft1, ACCEPTED + another verify pair.
    run_verify_pair(random_bf16({2, ple_detail::channels}, 5006), {60, eos}, true,
                    Array(0.0f), 0);
    run_verify_pair(random_bf16({2, ple_detail::channels}, 5007), {70, 80}, true,
                    Array(0.0f), 0);

    std::printf("PASS verify_flash_mtp2 accept/reject/EOS simulation (0-ULP)\n");
}

void test_f16_to_bf16_matches_gpu_cast() {
    std::vector<uint16_t> patterns(1 << 16);
    std::iota(patterns.begin(), patterns.end(), uint16_t{0});
    Array halves(reinterpret_cast<const mx::float16_t*>(patterns.data()), {1 << 16}, mx::float16);
    auto gpu = mx::astype(halves, mx::bfloat16, mx::Device::gpu);
    mx::eval(gpu);
    const auto* cast = gpu.data<uint16_t>();
    uint64_t diff = 0;
    for (const auto half : patterns) {
        diff += ple_detail::f16_to_bf16_rne(half) != cast[half];
    }
    check(diff == 0, "f16_to_bf16_rne differs from the GPU cast");
    std::printf("%s FP16 to BF16 rounding, %zu bit patterns, %llu differ\n", diff == 0 ? "PASS" : "FAIL",
                patterns.size(),
                static_cast<unsigned long long>(diff));
}

// One PLE layer whose rows a memory table hands out in the disk layout, beside the resident
// tensors that the loader would build from the same bytes.
struct StreamedLayer {
    int width = 0;
    int rows = 0;
    std::array<size_t, 3> row_bytes{};
    std::array<std::vector<uint8_t>, 3> bytes;
    std::string shard_prefix;
    ple_detail::HashTables hash{};
    ple_detail::MappedSource source;
};

bool streamed_pack(const void* tables, const ple_detail::Hash* hash, const uint32_t* tokens,
                   size_t count, uint32_t eos, uint32_t* history_two, uint8_t* weight,
                   uint8_t* scales, uint8_t* biases) {
    const auto& layer = *static_cast<const StreamedLayer*>(tables);
    const ple_detail::HashTables tables_with_rows{*hash, layer.rows};
    std::array<uint32_t, 2> history{history_two[0], history_two[1]};
    std::array<uint8_t*, 3> out{weight, scales, biases};
    size_t slot = 0;
    for (size_t i = 0; i < count; ++i) {
        ple_detail::hash_token(tokens[i], eos, tables_with_rows, history, [&](int32_t shard, int32_t row) {
            const size_t global = size_t(shard) * layer.rows + size_t(row);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(out[c] + slot * layer.row_bytes[c],
                            layer.bytes[c].data() + global * layer.row_bytes[c], layer.row_bytes[c]);
            }
            ++slot;
        });
    }
    history_two[0] = history[0];
    history_two[1] = history[1];
    return true;
}

void add_streamed_layer(Weights& w, StreamedLayer& layer, const std::string& layer_prefix, int width,
                        int group_size, int bits, bool f16_scales, uint32_t seed) {
    constexpr int rows = 8;
    const auto emb_prefix = layer_prefix + ".ple.ple_embedding";
    layer.width = width;
    layer.rows = rows;
    layer.shard_prefix = emb_prefix + ".ngram_embedding.shards.";
    const int packed_cols = width * bits / 32;
    const int groups = width / group_size;
    layer.row_bytes = {size_t(packed_cols) * 4, size_t(groups) * 2, size_t(groups) * 2};
    std::mt19937 rng(seed);
    for (int c = 0; c < 3; ++c) {
        layer.bytes[c].resize(size_t(ple_detail::shards) * rows * layer.row_bytes[c]);
        for (size_t i = 0; i < layer.bytes[c].size(); i += 2) {
            auto value = static_cast<uint16_t>(rng());
            // Keep groups finite. Random mantissas exercise every rounding case.
            if (c > 0 && (value & 0x7c00) == 0x7c00) {
                value &= 0xbfff;
            }
            if (c > 0 && !f16_scales) {
                value = ple_detail::f16_to_bf16_rne(value);
            }
            std::memcpy(layer.bytes[c].data() + i, &value, 2);
        }
    }

    std::array<int64_t, 3> multipliers{6364136223846793005LL, 1442695040888963407LL, 2685821657736338717LL};
    std::array<int64_t, ple_detail::heads> sizes{};
    std::array<int64_t, ple_detail::heads> offsets{};
    for (int h = 0; h < ple_detail::heads; ++h) {
        sizes[h] = rows * ple_detail::shards / ple_detail::heads;
        offsets[h] = h * sizes[h];
    }
    w.tensors.insert_or_assign(emb_prefix + ".layer_multipliers", Array(multipliers.begin(), {3}, mx::int64));
    w.tensors.insert_or_assign(emb_prefix + ".ngram_heads_vocab_sizes",
                               Array(sizes.begin(), {ple_detail::heads}, mx::int64));
    w.tensors.insert_or_assign(emb_prefix + ".ngram_heads_offsets",
                               Array(offsets.begin(), {ple_detail::heads}, mx::int64));
    const auto group_dtype = f16_scales ? mx::float16 : mx::bfloat16;
    for (int shard = 0; shard < ple_detail::shards; ++shard) {
        const auto key = layer.shard_prefix + std::to_string(shard);
        const auto part = [&](int c, mx::Dtype dtype, int columns) {
            const auto* data = layer.bytes[c].data() + size_t(shard) * rows * layer.row_bytes[c];
            Array raw(mx::allocator::malloc(size_t(rows) * layer.row_bytes[c]), {rows, columns}, dtype);
            std::memcpy(raw.data<uint8_t>(), data, raw.nbytes());
            // The resident loader casts FP16 groups to BF16 on the GPU.
            return vf::ingest_tensor(std::move(raw));
        };
        w.tensors.insert_or_assign(key + ".weight", part(0, mx::uint32, packed_cols));
        w.tensors.insert_or_assign(key + ".scales", part(1, group_dtype, groups));
        w.tensors.insert_or_assign(key + ".biases", part(2, group_dtype, groups));
        w.overrides.insert_or_assign(key, Quant{group_size, bits});
    }
    layer.hash = ple_detail::read_hash_tables(w, emb_prefix, rows);
    layer.source = ple_detail::MappedSource{&layer, size_t(rows), streamed_pack, width, group_size, bits,
                                            nullptr, std::nullopt, f16_scales};
}

// Streams `tokens` once whole and once as a 2-token decode step from the same history, and
// checks both against the resident rows.
void check_streamed_rows(const Weights& w, const StreamedLayer& layer, std::span<const uint32_t> tokens,
                         const char* label) {
    constexpr uint32_t eos = 248044;
    const std::array<uint32_t, 2> start{eos, 31};
    auto resident_history = start;
    auto resident = ple_detail::embeddings(w, layer.shard_prefix, tokens, eos, layer.hash, resident_history);
    auto bulk_history = start;
    auto bulk = ple_detail::mapped_embeddings(layer.source, tokens, eos, layer.hash, bulk_history);
    auto pair_history = start;
    auto pair = ple_detail::mapped_embeddings(layer.source, tokens.first(2), eos, layer.hash, pair_history);
    auto one_history = start;
    auto one = ple_detail::mapped_embeddings(layer.source, tokens.first(1), eos, layer.hash, one_history);
    const int width = ple_detail::heads * layer.width;
    const auto bulk_pair = mx::slice(bulk, {0, 0}, {2, width});
    const auto resident_pair = mx::slice(resident, {0, 0}, {2, width});
    const auto resident_one = mx::slice(resident, {0, 0}, {1, width});
    const auto diff = bitwise_mismatches(bulk, resident) + bitwise_mismatches(pair, bulk_pair) +
                      bitwise_mismatches(pair, resident_pair) + bitwise_mismatches(one, resident_one);
    check(bulk.dtype() == mx::bfloat16 && pair.dtype() == mx::bfloat16, label);
    check(diff == 0, label);
    check(bulk_history == resident_history && pair_history == std::array<uint32_t, 2>{tokens[0], tokens[1]},
          label);
    std::printf("%s %s, %llu values differ\n", diff == 0 ? "PASS" : "FAIL", label,
                static_cast<unsigned long long>(diff));
}

struct TwoStagePrefetchSim {
    const StreamedLayer* layer = nullptr;
    struct Entry {
        std::vector<uint32_t> tokens;
        std::array<uint32_t, 2> history;
        std::vector<uint64_t> row_keys;
    };
    std::vector<Entry> inflight;
    std::vector<uint64_t> cached_keys;
    uint64_t launches = 0;
    uint64_t hits = 0;
    uint64_t fallback_misses = 0;
};

void sim_prefetch_rows(const void* tables, const ple_detail::Hash* hash, const uint32_t* tokens,
                       size_t count, uint32_t eos, const uint32_t* history_two) {
    auto* sim = const_cast<TwoStagePrefetchSim*>(static_cast<const TwoStagePrefetchSim*>(tables));
    const ple_detail::HashTables tables_with_rows{*hash, sim->layer->rows};
    std::array<uint32_t, 2> history{history_two[0], history_two[1]};
    std::vector<uint64_t> keys;
    keys.reserve(count * ple_detail::heads);
    for (size_t i = 0; i < count; ++i) {
        ple_detail::hash_token(tokens[i], eos, tables_with_rows, history, [&](int32_t shard, int32_t row) {
            keys.push_back((uint64_t(shard) << 32) | uint32_t(row));
        });
    }
    ++sim->launches;
    sim->inflight.push_back({std::vector<uint32_t>(tokens, tokens + count),
                             {history_two[0], history_two[1]}, std::move(keys)});
}

bool sim_pack_rows(const void* tables, const ple_detail::Hash* hash, const uint32_t* tokens,
                   size_t count, uint32_t eos, uint32_t* history_two, uint8_t* weight,
                   uint8_t* scales, uint8_t* biases) {
    auto* sim = const_cast<TwoStagePrefetchSim*>(static_cast<const TwoStagePrefetchSim*>(tables));
    const ple_detail::HashTables tables_with_rows{*hash, sim->layer->rows};
    std::array<uint32_t, 2> history{history_two[0], history_two[1]};
    std::vector<uint64_t> needed;
    needed.reserve(count * ple_detail::heads);
    for (size_t i = 0; i < count; ++i) {
        ple_detail::hash_token(tokens[i], eos, tables_with_rows, history, [&](int32_t shard, int32_t row) {
            needed.push_back((uint64_t(shard) << 32) | uint32_t(row));
        });
    }
    bool merged = false;
    for (const auto& entry : sim->inflight) {
        for (uint64_t k : entry.row_keys) {
            if (std::find(needed.begin(), needed.end(), k) != needed.end()) {
                merged = true;
            }
            sim->cached_keys.push_back(k);
        }
    }
    sim->inflight.clear();
    if (merged) {
        ++sim->hits;
    }
    for (uint64_t k : needed) {
        if (std::find(sim->cached_keys.begin(), sim->cached_keys.end(), k) == sim->cached_keys.end()) {
            ++sim->fallback_misses;
        }
    }
    return streamed_pack(sim->layer, hash, tokens, count, eos, history_two, weight, scales, biases);
}

void test_two_stage_prefetch_and_fallback() {
    Weights w;
    StreamedLayer layer;
    add_streamed_layer(w, layer, "language_model.model.layers.1", 128, 32, 4, true, 515);

    TwoStagePrefetchSim sim;
    sim.layer = &layer;
    auto src = layer.source;
    src.tables = &sim;
    src.pack = sim_pack_rows;
    src.prefetch = sim_prefetch_rows;

    constexpr uint32_t eos = 248044;
    PleCache cache;
    cache.hash_tables = layer.hash;
    cache.token_history = {eos, 41};
    PleCache ref_cache;
    ref_cache.hash_tables = layer.hash;
    ref_cache.token_history = {eos, 41};

    // 1) Two-stage prefetch: Stage 1 [tok0=101], Stage 2 [draft1=202], prepare [101, 202].
    const std::array<uint32_t, 2> pair{101, 202};
    ple_detail::prefetch_at(w, "language_model.model.layers.1", {&pair[0], 1}, eos, cache, src,
                            cache.token_history);
    ple_detail::prefetch_at(w, "language_model.model.layers.1", {&pair[1], 1}, eos, cache, src,
                            {cache.token_history[1], pair[0]});
    check(sim.launches == 2, "two-stage prefetch should launch both tokens");

    auto got = ple_detail::prepare(w, "language_model.model.layers.1.ple.", pair, eos, cache, src, true);
    cache.token_history = got.token_history;
    auto ref = ple_detail::prepare(w, "language_model.model.layers.1.ple.", pair, eos, ref_cache,
                                   layer.source, true);
    ref_cache.token_history = ref.token_history;
    check(sim.hits == 1 && sim.fallback_misses == 0, "two-stage prefetch should satisfy full pair");
    check(got.token_history == ref.token_history, "two-stage prefetch history");
    check(same_bits(got.embedded, ref.embedded), "two-stage prefetch 0-ULP");

    // 2) Token mismatch fallback: prefetch [303, 404], consume [303, 505].
    const uint32_t tok0 = 303;
    const uint32_t draft_stale = 404;
    const std::array<uint32_t, 2> actual{303, 505};
    ple_detail::prefetch_at(w, "language_model.model.layers.1", {&tok0, 1}, eos, cache, src,
                            cache.token_history);
    ple_detail::prefetch_at(w, "language_model.model.layers.1", {&draft_stale, 1}, eos, cache, src,
                            {cache.token_history[1], tok0});
    auto fallback_got = ple_detail::prepare(w, "language_model.model.layers.1.ple.", actual, eos, cache,
                                            src, true);
    cache.token_history = fallback_got.token_history;
    auto fallback_ref = ple_detail::prepare(w, "language_model.model.layers.1.ple.", actual, eos,
                                            ref_cache, layer.source, true);
    ref_cache.token_history = fallback_ref.token_history;
    check(sim.hits == 2 && sim.fallback_misses > 0, "token mismatch falls back for missed rows");
    check(fallback_got.token_history == fallback_ref.token_history, "mismatch fallback history");
    check(same_bits(fallback_got.embedded, fallback_ref.embedded), "mismatch fallback 0-ULP");

    // 3) Early prefetch env switch check.
    setenv("VESPERFORGE_PLE_PREFETCH_EARLY", "0", 1);
    check(!ple_detail::early_prefetch_enabled(), "VESPERFORGE_PLE_PREFETCH_EARLY=0 disables");
    unsetenv("VESPERFORGE_PLE_PREFETCH_EARLY");
    check(ple_detail::early_prefetch_enabled(), "unset VESPERFORGE_PLE_PREFETCH_EARLY enables");
    std::printf("PASS two-stage PLE prefetch and token-change fallback (0-ULP)\n");
}

void test_streamed_affine_groups() {
    const std::array<uint32_t, 3> tokens{101, 248044, 7};
    for (const int width : {128, 160}) {
        for (const int group_size : {32, 64, 128}) {
            if (width % group_size != 0) {
                continue;
            }
            for (const int bits : {2, 3, 4, 5, 6, 8}) {
                Weights w;
                StreamedLayer layer;
                add_streamed_layer(w, layer, "language_model.model.layers.0", width, group_size, bits, true,
                                   uint32_t(width * 1000 + group_size * 10 + bits));
                const auto label = "streamed FP16 groups width " + std::to_string(width) + " g" +
                                   std::to_string(group_size) + " " + std::to_string(bits) +
                                   "-bit: 2-token CPU rounding, 3-token GPU cast and resident rows";
                check_streamed_rows(w, layer, tokens, label.c_str());
            }
        }
    }
}

// One model whose layers stream FP16 and BF16 groups side by side.
void test_streamed_layers_with_mixed_group_dtypes() {
    Weights w;
    StreamedLayer f16_layer;
    StreamedLayer bf16_layer;
    add_streamed_layer(w, f16_layer, "language_model.model.layers.1", 128, 32, 8, true, 77);
    add_streamed_layer(w, bf16_layer, "language_model.model.layers.2", 128, 32, 8, false, 78);
    const std::array<uint32_t, 5> tokens{248044, 19, 23, 19, 23};
    check_streamed_rows(w, f16_layer, tokens, "two layers: FP16 groups layer");
    check_streamed_rows(w, bf16_layer, tokens, "two layers: BF16 groups layer");
}

// Legacy 2-row path in native/ple.hpp + text.cpp (2x packed_singleton + concat).
Array legacy_pair_prepare(const Weights& w, const std::string& ple_prefix,
                          std::span<const uint32_t> ids, uint32_t eos, PleCache& cache) {
    const std::string emb_prefix = ple_prefix + "ple_embedding";
    const std::string shard_prefix = emb_prefix + ".ngram_embedding.shards.";
    if (!cache.hash_tables) {
        cache.hash_tables = ple_detail::read_hash_tables(w, emb_prefix);
        cache.token_history = {eos, eos};
    }
    const auto& tables = *cache.hash_tables;
    auto one_row = [&](uint32_t token) {
        std::array<std::vector<ple_detail::ShardRow>, ple_detail::shards> buckets;
        const auto previous = cache.token_history[1];
        const auto older = previous == eos ? eos : cache.token_history[0];
        const uint64_t bigram = (token * static_cast<uint64_t>(tables.multipliers[0])) ^
                                (previous * static_cast<uint64_t>(tables.multipliers[1]));
        const uint64_t trigram = bigram ^
                                 (older * static_cast<uint64_t>(tables.multipliers[2]));
        for (int head = 0; head < ple_detail::heads; ++head) {
            const auto mixed = std::bit_cast<int64_t>(head < ple_detail::heads_per_order ? bigram : trigram);
            const auto size = tables.sizes[head];
            const auto remainder = mixed % size;
            const auto index = tables.offsets[head] + remainder + (remainder < 0 ? size : 0);
            buckets[index / tables.shard_rows].push_back(
                {static_cast<int32_t>(index % tables.shard_rows), head});
        }
        cache.token_history = {previous, token};
        auto out = ple_detail::packed_singleton(w, shard_prefix, buckets);
        if (!out) throw std::runtime_error("legacy packed_singleton failed");
        return *out;
    };
    auto r0 = one_row(ids[0]);
    auto r1 = one_row(ids[1]);
    return mx::concatenate({std::move(r0), std::move(r1)}, 0);
}

void run_bench() {
    Weights w;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";
    populate_ple_weights(w, layer, PleLayerConfig{4, 32, 64, mx::bfloat16, true, 0}, 9001);

    constexpr uint32_t eos = 248044;
    constexpr int steps = 128;
    std::vector<std::array<uint32_t, 2>> pairs(steps);
    for (int i = 0; i < steps; ++i) {
        pairs[i] = {static_cast<uint32_t>(100 + i * 7), static_cast<uint32_t>(101 + i * 7)};
    }

    PleCache legacy_cache;
    PleCache stock_cache;
    PleCache host_cache;

    // Warm caches before timing.
    legacy_pair_prepare(w, ple_prefix, pairs[0], eos, legacy_cache);
    ple_detail::prepare(w, ple_prefix, pairs[0], eos, stock_cache, {}, false);
    ple_detail::prepare(w, ple_prefix, pairs[0], eos, host_cache, {}, true);

    auto run_legacy_kv = [&] {
        for (int i = 0; i < steps; ++i) {
            auto emb = legacy_pair_prepare(w, ple_prefix, pairs[i], eos, legacy_cache);
            auto k = w.linear(emb, ple_prefix + "key_proj", true);
            auto v = w.linear(emb, ple_prefix + "value_proj", true);
            mx::eval(k, v);
        }
    };
    auto run_stock_kv = [&] {
        for (int i = 0; i < steps; ++i) {
            auto step = ple_detail::prepare(w, ple_prefix, pairs[i], eos, stock_cache, {}, false);
            stock_cache.token_history = step.token_history;
            auto k = w.linear(step.embedded, ple_prefix + "key_proj", true);
            auto v = w.linear(step.embedded, ple_prefix + "value_proj", true);
            mx::eval(k, v);
        }
    };
    auto run_host_kv = [&] {
        for (int i = 0; i < steps; ++i) {
            auto step = ple_detail::prepare(w, ple_prefix, pairs[i], eos, host_cache, {}, true);
            host_cache.token_history = step.token_history;
            auto k = w.linear(step.embedded, ple_prefix + "key_proj", true);
            auto v = w.linear(step.embedded, ple_prefix + "value_proj", true);
            mx::eval(k, v);
        }
    };
    auto run_legacy_prep = [&] {
        for (int i = 0; i < steps; ++i) {
            mx::eval(legacy_pair_prepare(w, ple_prefix, pairs[i], eos, legacy_cache));
        }
    };
    auto run_host_prep = [&] {
        for (int i = 0; i < steps; ++i) {
            auto step = ple_detail::prepare(w, ple_prefix, pairs[i], eos, host_cache, {}, true);
            host_cache.token_history = step.token_history;
            mx::eval(step.embedded);
        }
    };

    // Interleaved A/B/C rounds to cancel host drift.
    for (int r = 0; r < 3; ++r) {
        run_legacy_kv();
        run_stock_kv();
        run_host_kv();
        run_legacy_prep();
        run_host_prep();
    }
    std::vector<double> legacy_kv_s, stock_kv_s, host_kv_s, legacy_p_s, host_p_s;
    for (int r = 0; r < 9; ++r) {
        auto time_one = [](auto&& f) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        };
        legacy_kv_s.push_back(time_one(run_legacy_kv));
        stock_kv_s.push_back(time_one(run_stock_kv));
        host_kv_s.push_back(time_one(run_host_kv));
        legacy_p_s.push_back(time_one(run_legacy_prep));
        host_p_s.push_back(time_one(run_host_prep));
    }
    auto median = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double legacy_ms = median(legacy_kv_s);
    const double stock_take_ms = median(stock_kv_s);
    const double host_ms = median(host_kv_s);
    const double legacy_prep_ms = median(legacy_p_s);
    const double host_prep_ms = median(host_p_s);

    std::printf("\n== Benchmark: 128 steps x 2-row PLE prepare + key_proj + value_proj (Q4_g32 BF16, GPU) ==\n");
    std::printf("  legacy 2x packed_singleton : %7.3f ms / 128 steps (%.4f ms/step)\n",
                legacy_ms, legacy_ms / steps);
    std::printf("  stock 2-row mx::take       : %7.3f ms / 128 steps (%.4f ms/step)\n",
                stock_take_ms, stock_take_ms / steps);
    std::printf("  new host_packed_rows       : %7.3f ms / 128 steps (%.4f ms/step)\n",
                host_ms, host_ms / steps);
    std::printf("  speedup vs legacy          : %.2fx\n", legacy_ms / host_ms);
    std::printf("  speedup vs stock take      : %.2fx\n", stock_take_ms / host_ms);
    std::printf("== Benchmark: 128 steps x 2-row PLE prepare-only (Q4_g32 BF16, GPU) ==\n");
    std::printf("  legacy 2x packed_singleton : %7.3f ms / 128 steps (%.4f ms/step)\n",
                legacy_prep_ms, legacy_prep_ms / steps);
    std::printf("  new host_packed_rows       : %7.3f ms / 128 steps (%.4f ms/step)\n",
                host_prep_ms, host_prep_ms / steps);
    std::printf("  prepare-only speedup       : %.2fx\n", legacy_prep_ms / host_prep_ms);
}

Array make_extreme_bf16_rows(int rows, int cols, uint64_t seed) {
    auto base = random_bf16({rows, cols}, seed, 2.0f);
    auto u16 = mx::contiguous(mx::view(base, mx::uint16));
    mx::eval(u16);
    std::vector<uint16_t> buf(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
    auto fill_row = [&](int r, uint16_t val) {
        if (r < rows) {
            std::fill(buf.begin() + size_t(r) * cols, buf.begin() + size_t(r + 1) * cols, val);
        }
    };
    fill_row(1, 0x0000u);  // +0.0
    fill_row(2, 0x8000u);  // -0.0
    fill_row(3, 0x7f80u);  // +inf
    fill_row(4, 0xff80u);  // -inf
    fill_row(5, 0x7fc0u);  // qNaN
    fill_row(6, 0x0001u);  // smallest subnormal
    fill_row(7, 0x461cu);  // large finite (~10000.0)
    Array out(buf.data(), {rows, cols}, mx::uint16);
    auto bf = mx::view(out, mx::bfloat16);
    mx::eval(bf);
    return bf;
}

bool exact_memcmp_equal(const Array& a_in, const Array& b_in) {
    if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
        return false;
    }
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    mx::synchronize();
    return a.nbytes() == b.nbytes() &&
           (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
}

void test_prefill_fuse_parity_and_guards() {
    std::printf("\n== PLE prefill fusion (0-ULP, qNaN pool poison, lazy-view guards, peak mem) ==\n");
    const std::string prefix = "layer.ple.";
    const std::array<uint32_t, 2> hist_tokens{11u, 22u};

    auto make_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto put = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, uint64_t s) {
            auto arr = mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.25f, mx::random::key(s)), dt);
            mx::eval(arr);
            w.tensors.insert_or_assign(prefix + name, std::move(arr));
        };
        put("norm_key.weight", {c}, w_dtype, seed + 1);
        put("norm_query.weight", {c}, w_dtype, seed + 2);
        put("norm_conv.weight", {c}, w_dtype, seed + 3);
        put("conv1d.weight", {c, 4, 1}, mx::bfloat16, seed + 4);
        return w;
    };

    // 1. Strict 0-ULP memcmp == 0 across H in {2048, 2560}, weight dtypes {bf16, f32},
    //    add_residual in {false, true}, isolating extreme values to one input at a time
    //    (hidden-only, key-only, values-only, and all-three) so NaN in one input cannot mask another.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        const int rows = 32;
        for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
            auto w = make_weights(h, w_dtype, 7000u + uint64_t(h) + (w_dtype == mx::float32 ? 17u : 0u));
            auto finite_h = random_bf16({rows, c}, 7050u + h, 1.0f);
            auto finite_k = random_bf16({rows, c}, 7060u + h, 1.0f);
            auto finite_v = random_bf16({rows, h}, 7070u + h, 1.0f);
            auto ext_h = make_extreme_bf16_rows(rows, c, 7100u + h);
            auto ext_k = make_extreme_bf16_rows(rows, c, 7200u + h);
            auto ext_v = make_extreme_bf16_rows(rows, h, 7300u + h);
            auto init_tail = random_bf16({ple_detail::conv_history, c}, 7400u + h, 0.4f);

            const std::array<std::tuple<const Array*, const Array*, const Array*>, 4> cases{{
                {&ext_h, &finite_k, &finite_v},
                {&finite_h, &ext_k, &finite_v},
                {&finite_h, &finite_k, &ext_v},
                {&ext_h, &ext_k, &ext_v},
            }};
            for (const auto& [hp, kp, vp] : cases) {
                for (bool add_res : {false, true}) {
                    for (bool with_tail : {false, true}) {
                        PleCache ref_cache;
                        PleCache got_cache;
                        if (with_tail) {
                            ref_cache.conv_tail = init_tail;
                            got_cache.conv_tail = init_tail;
                        }
                        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
                        const uint64_t before_off = ple_detail::prefill_fuse_calls;
                        auto ref = ple_detail::apply(w, prefix, *hp, *kp, *vp,
                                                     ref_cache, hist_tokens, add_res);
                        mx::eval(ref, *ref_cache.conv_tail);
                        check(ple_detail::prefill_fuse_calls == before_off,
                              "VESPERFORGE_PLE_PREFILL_FUSE=0 keeps prefill_fuse_calls == 0");

                        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
                        const uint64_t before_on = ple_detail::prefill_fuse_calls;
                        auto got = ple_detail::apply(w, prefix, *hp, *kp, *vp,
                                                     got_cache, hist_tokens, add_res);
                        mx::eval(got, *got_cache.conv_tail);
                        check(ple_detail::prefill_fuse_calls == before_on + 1,
                              "GPU default hits fused PLE prefill kernel");
                        check(exact_memcmp_equal(got, ref),
                              "PLE prefill fused output matches eager at 0-ULP memcmp==0");
                        check(got_cache.conv_tail && ref_cache.conv_tail &&
                                  exact_memcmp_equal(*got_cache.conv_tail, *ref_cache.conv_tail),
                              "PLE prefill fused conv_tail matches eager at 0-ULP memcmp==0");
                    }
                }
            }
        }
    }

    // 1b. Single-row broadcast key_proj / values fallback parity (must not OOB-read in fused kernel).
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        const int rows = 24;
        auto w = make_weights(h, mx::bfloat16, 7450u);
        auto hidden = random_bf16({rows, c}, 7451u, 1.0f);
        auto key_full = random_bf16({rows, c}, 7452u, 1.0f);
        auto val_full = random_bf16({rows, h}, 7453u, 1.0f);
        auto key_1 = random_bf16({1, c}, 7454u, 1.0f);
        auto val_1 = random_bf16({1, h}, 7455u, 1.0f);

        auto check_bcast_fallback = [&](const Array& k_in, const Array& v_in, const char* label) {
            setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
            PleCache rc;
            auto ref = ple_detail::apply(w, prefix, hidden, k_in, v_in, rc, hist_tokens, true);
            mx::eval(ref, *rc.conv_tail);
            unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
            PleCache gc;
            const uint64_t before = ple_detail::prefill_fuse_calls;
            auto got = ple_detail::apply(w, prefix, hidden, k_in, v_in, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == before, label);
            check(exact_memcmp_equal(got, ref), label);
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                  label);
        };
        check_bcast_fallback(key_1, val_full, "broadcast 1-row key_proj falls back at 0-ULP");
        check_bcast_fallback(key_full, val_1, "broadcast 1-row values falls back at 0-ULP");
    }

    // 2. CPU device guard: prefill_fuse_calls must stay 0 on CPU.
    {
        auto w = make_weights(2048, mx::bfloat16, 7500u);
        const int c = 2048 * ple_detail::streams;
        auto hidden = random_bf16({16, c}, 7501u);
        auto key_proj = random_bf16({16, c}, 7502u);
        auto values = random_bf16({16, 2048}, 7503u);
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
        mx::set_default_device(mx::Device::cpu);
        PleCache cpu_cache;
        const uint64_t before_cpu = ple_detail::prefill_fuse_calls;
        auto out_cpu = ple_detail::apply(w, prefix, hidden, key_proj, values, cpu_cache, hist_tokens, true);
        mx::eval(out_cpu, *cpu_cache.conv_tail);
        check(ple_detail::prefill_fuse_calls == before_cpu,
              "CPU device keeps prefill_fuse_calls == 0");
        mx::set_default_device(mx::Device::gpu);
    }

    // 3. True qNaN buffer pool poisoning reuse test for both out and conv_tail (no clear_cache before candidate).
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        const int rows = 32;
        auto w = make_weights(h, mx::bfloat16, 7600u);
        auto hidden = random_bf16({rows, c}, 7601u, 1.5f);
        auto key_proj = random_bf16({rows, c}, 7602u, 1.5f);
        auto values = random_bf16({rows, h}, 7603u, 1.0f);

        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
        PleCache ref_cache;
        auto ref = ple_detail::apply(w, prefix, hidden, key_proj, values, ref_cache, hist_tokens, true);
        mx::eval(ref, *ref_cache.conv_tail);
        mx::synchronize();
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");

        // Warm qualification probe first so pool reuse is not perturbed by one-time probe.
        {
            PleCache warm_cache;
            auto warm = ple_detail::apply(w, prefix, hidden, key_proj, values, warm_cache, hist_tokens, true);
            mx::eval(warm, *warm_cache.conv_tail);
            mx::synchronize();
        }

        mx::synchronize();
        mx::clear_cache();
        const void* poisoned_a = nullptr;
        const void* poisoned_b = nullptr;
        const void* poisoned_ta = nullptr;
        const void* poisoned_tb = nullptr;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            auto pa = mx::view(mx::full({rows, c}, qnan_scalar, mx::uint16), mx::bfloat16);
            auto pb = mx::view(mx::full({rows, c}, qnan_scalar, mx::uint16), mx::bfloat16);
            auto ta = mx::view(mx::full({ple_detail::conv_history, c}, qnan_scalar, mx::uint16),
                               mx::bfloat16);
            auto tb = mx::view(mx::full({ple_detail::conv_history, c}, qnan_scalar, mx::uint16),
                               mx::bfloat16);
            mx::eval(pa, pb, ta, tb);
            mx::synchronize();
            poisoned_a = pa.data<void>();
            poisoned_b = pb.data<void>();
            poisoned_ta = ta.data<void>();
            poisoned_tb = tb.data<void>();
        }
        // Do NOT clear_cache here, candidate must reuse poisoned buffers from MLX's pool.
        PleCache got_cache;
        const uint64_t before_poison = ple_detail::prefill_fuse_calls;
        auto got = ple_detail::apply(w, prefix, hidden, key_proj, values, got_cache, hist_tokens, true);
        mx::eval(got, *got_cache.conv_tail);
        mx::synchronize();
        check(ple_detail::prefill_fuse_calls == before_poison + 1,
              "qNaN pool poisoning candidate hits fused PLE prefill kernel");
        check(poisoned_a != nullptr && poisoned_b != nullptr &&
                  (got.data<void>() == poisoned_a || got.data<void>() == poisoned_b),
              "qNaN buffer pool poisoning reused exact poisoned output buffer");
        check(got_cache.conv_tail && poisoned_ta != nullptr && poisoned_tb != nullptr &&
                  (got_cache.conv_tail->data<void>() == poisoned_ta ||
                   got_cache.conv_tail->data<void>() == poisoned_tb),
              "qNaN buffer pool poisoning reused exact poisoned conv_tail buffer");
        check(exact_memcmp_equal(got, ref),
              "qNaN poisoned output buffer matches eager at 0-ULP memcmp==0");
        check(got_cache.conv_tail && ref_cache.conv_tail &&
                  exact_memcmp_equal(*got_cache.conv_tail, *ref_cache.conv_tail),
              "qNaN poisoned conv_tail matches eager at 0-ULP memcmp==0");
    }

    // 4. Lazy unevaluated view, 2B alignment, compound-op and hc_write graph guards.
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        const int rows = 24;
        auto w = make_weights(h, mx::bfloat16, 7700u);
        auto raw_h = random_bf16({rows + 2, c + 4}, 7701u, 1.0f);
        auto base_1d = random_bf16({rows * c + 1}, 7702u, 1.0f);
        auto key_proj = random_bf16({rows, c}, 7703u, 1.0f);
        auto values = random_bf16({rows, h}, 7704u, 1.0f);
        auto f32_col_major = mx::random::normal({c, rows}, mx::float32, 0.0f, 1.0f, mx::random::key(7705u));
        auto f32_1xc = mx::random::normal({1, c}, mx::float32, 0.0f, 1.0f, mx::random::key(7706u));
        mx::eval(f32_col_major, f32_1xc);

        auto check_lazy_guard = [&](auto make_hidden, bool expect_hit, const char* label) {
            auto ref_in = make_hidden();
            auto cand_in = make_hidden();
            check(cand_in.status() == Array::unscheduled, label);

            setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
            PleCache rc;
            auto ref = ple_detail::apply(w, prefix, ref_in, key_proj, values, rc, hist_tokens, true);
            mx::eval(ref, *rc.conv_tail);
            unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");

            PleCache gc;
            const uint64_t before = ple_detail::prefill_fuse_calls;
            auto got = ple_detail::apply(w, prefix, cand_in, key_proj, values, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == before + (expect_hit ? 1u : 0u), label);
            check(exact_memcmp_equal(got, ref), label);
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                  label);
        };

        // 4a. Unevaluated offset Slice must be rejected.
        check_lazy_guard([&] { return mx::slice(raw_h, {1, 0}, {rows + 1, c}); }, false,
                         "unevaluated offset Slice rejected at 0-ULP");

        // 4b. mx::copy(lazy_slice) must be recursively rejected.
        check_lazy_guard([&] { return mx::copy(mx::slice(raw_h, {1, 0}, {rows + 1, c})); }, false,
                         "mx::copy(lazy_slice) recursively rejected at 0-ULP");

        // 4c. Unevaluated AsStrided(offset=1) must be rejected.
        check_lazy_guard([&] { return mx::as_strided(base_1d, {rows, c}, {c, 1}, 1); }, false,
                         "unevaluated AsStrided(offset=1) rejected at 0-ULP");

        // 4d. Unevaluated astype(transpose(f32_col_major), bfloat16) must be rejected.
        check_lazy_guard([&] { return mx::astype(mx::transpose(f32_col_major), mx::bfloat16); },
                         false, "unevaluated astype(transpose(f32_col_major)) rejected at 0-ULP");

        // 4e. Unevaluated astype(broadcast_to(f32_1xC, {rows, c}), bfloat16) must be rejected.
        check_lazy_guard(
            [&] { return mx::astype(mx::broadcast_to(f32_1xc, {rows, c}), mx::bfloat16); }, false,
            "unevaluated astype(broadcast_to(f32_1xC)) rejected at 0-ULP");

        // 4f. Unevaluated add(as_strided(..., offset=1), zeros) must be rejected.
        check_lazy_guard(
            [&] {
                return mx::add(mx::as_strided(base_1d, {rows, c}, {c, 1}, 1),
                               mx::zeros({rows, c}, mx::bfloat16));
            },
            false, "unevaluated add(as_strided(offset=1), zeros) rejected at 0-ULP");

        // 4g. Evaluated row-contiguous 2B-offset slice (ptr % 8 == 2) is safely accepted via packed_vec.
        {
            auto odd_slice = mx::reshape(mx::slice(base_1d, {1}, {rows * c + 1}), {rows, c});
            mx::eval(odd_slice);
            check(odd_slice.flags().row_contiguous &&
                      (reinterpret_cast<uintptr_t>(odd_slice.data<void>()) % 8u) == 2u,
                  "evaluated 2B-offset slice is row_contiguous with ptr % 8 == 2");
            setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
            PleCache odd_rc;
            auto odd_ref = ple_detail::apply(w, prefix, odd_slice, key_proj, values, odd_rc, hist_tokens, true);
            mx::eval(odd_ref, *odd_rc.conv_tail);
            unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
            PleCache odd_gc;
            const uint64_t before = ple_detail::prefill_fuse_calls;
            auto odd_got = ple_detail::apply(w, prefix, odd_slice, key_proj, values, odd_gc, hist_tokens, true);
            mx::eval(odd_got, *odd_gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == before + 1,
                  "evaluated 2B-offset row_contiguous slice hits packed fused PLE kernel");
            check(exact_memcmp_equal(odd_got, odd_ref),
                  "evaluated 2B-offset slice fused output matches eager at 0-ULP");
            check(odd_gc.conv_tail && odd_rc.conv_tail &&
                      exact_memcmp_equal(*odd_gc.conv_tail, *odd_rc.conv_tail),
                  "evaluated 2B-offset slice conv_tail matches eager at 0-ULP");
        }

        // 4h. Independent aligned source wrapped in mx::copy(add(aligned, zeros)) must be accepted.
        auto aligned_h = random_bf16({rows, c}, 7707u, 1.0f);
        check_lazy_guard(
            [&] { return mx::copy(mx::add(aligned_h, mx::zeros({rows, c}, mx::bfloat16))); }, true,
            "mx::copy(fresh aligned add) accepted at 0-ULP");

        // 4i. hc_write isomorphic residual graph must hit the fused kernel at 0-ULP.
        auto hc_branch = random_bf16({rows, h}, 7708u, 1.0f);
        auto hc_inj = random_bf16({rows, ple_detail::streams}, 7709u, 1.0f);
        check_lazy_guard(
            [&] {
                auto upd = mx::expand_dims(hc_branch, 1) * mx::expand_dims(hc_inj, 2);
                return mx::add(aligned_h, mx::reshape(upd, {rows, c}));
            },
            true, "hc_write isomorphic residual graph hits fused kernel at 0-ULP");

        // 4j. Bare broadcast Reshape without an aligned Add partner must be rejected.
        check_lazy_guard(
            [&] {
                auto bcast = mx::broadcast_to(
                    mx::ones({1, ple_detail::streams, h}, mx::bfloat16),
                    {rows, ple_detail::streams, h});
                return mx::reshape(bcast * mx::ones({1, 1, 1}, mx::bfloat16), {rows, c});
            },
            false, "bare broadcast Reshape rejected at 0-ULP");

        // 4k. mx::full keeps the packed layout of a 2B-offset view and repeats a 1-row tensor.
        auto row_1xc = random_bf16({1, c}, 7710u, 1.0f);
        check_lazy_guard(
            [&] {
                auto odd_2b_view = mx::reshape(mx::slice(base_1d, {1}, {rows * c + 1}), {rows, c});
                return mx::full({rows, c}, odd_2b_view, mx::bfloat16);
            },
            true, "mx::full over packed 2B-offset view hits fused kernel at 0-ULP");
        check_lazy_guard(
            [&] { return mx::full({rows, c}, row_1xc, mx::bfloat16); }, false,
            "mx::full over 1-row tensor rejected at 0-ULP");

        // 4l. A row range of an hc_write residual must hit.
        auto tall_h = random_bf16({rows + 2, c}, 7711u, 1.0f);
        auto tall_branch = random_bf16({rows + 2, h}, 7712u, 1.0f);
        auto tall_inj = random_bf16({rows + 2, ple_detail::streams}, 7713u, 1.0f);
        check_lazy_guard(
            [&] {
                auto upd = mx::expand_dims(tall_branch, 1) * mx::expand_dims(tall_inj, 2);
                auto residual = mx::add(tall_h, mx::reshape(upd, {rows + 2, c}));
                return mx::slice(residual, {1, 0}, {rows + 1, c});
            },
            true, "row range of hc_write residual hits fused kernel at 0-ULP");

        // 4m. AddMM with an empty inner axis keeps the layout of a transposed bias.
        auto col_major = random_bf16({c, rows}, 7714u, 1.0f);
        const auto make_empty_addmm = [&] {
            return mx::addmm(mx::transpose(col_major), mx::zeros({rows, 0}, mx::bfloat16),
                             mx::zeros({0, c}, mx::bfloat16), 1.0f, 2.0f);
        };
        auto empty_addmm = make_empty_addmm();
        mx::eval(empty_addmm);
        check(empty_addmm.flags().contiguous && !empty_addmm.flags().row_contiguous,
              "AddMM with an empty inner axis evaluates to a dense transposed layout");
        check_lazy_guard(make_empty_addmm, false,
                         "AddMM with an empty inner axis and transposed bias rejected at 0-ULP");
    }

    // 5. Multi-row Prefill peak transient memory hard assertion (H in {2048, 2560}, M in {2048, 4096},
    //    drop >= 128 MiB) with call-count and 0-ULP memcmp parity assertions.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        for (int m : {2048, 4096}) {
            auto w = make_weights(h, mx::bfloat16, 7800u + uint64_t(h) + uint64_t(m));
            auto hidden = random_bf16({m, c}, 7801u + uint64_t(h) + uint64_t(m), 1.0f);
            auto key_proj = random_bf16({m, c}, 7802u + uint64_t(h) + uint64_t(m), 1.0f);
            auto values = random_bf16({m, h}, 7803u + uint64_t(h) + uint64_t(m), 1.0f);

            auto measure_peak_delta = [&](bool fused, Array& out_save, Array& tail_save) {
                if (fused) {
                    unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
                } else {
                    setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
                }
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
                const size_t before = mx::get_active_memory();
                const uint64_t c_before = ple_detail::prefill_fuse_calls;
                PleCache pc;
                auto out = ple_detail::apply(w, prefix, hidden, key_proj, values, pc, hist_tokens, true);
                mx::eval(out, *pc.conv_tail);
                mx::synchronize();
                check(ple_detail::prefill_fuse_calls == c_before + (fused ? 1u : 0u),
                      "peak-memory run matches expected prefill_fuse_calls count");
                const size_t peak = mx::get_peak_memory();
                out_save = std::move(out);
                tail_save = std::move(*pc.conv_tail);
                return peak > before ? double(peak - before) / (1024.0 * 1024.0) : 0.0;
            };

            Array ref_out(0.0f);
            Array ref_tail(0.0f);
            Array fused_out(0.0f);
            Array fused_tail(0.0f);
            const double eager_mib = measure_peak_delta(false, ref_out, ref_tail);
            const double fused_mib = measure_peak_delta(true, fused_out, fused_tail);
            const double saved_mib = eager_mib - fused_mib;
            std::printf("  [PeakMem H=%d M=%d] eager=%.1f MiB, fused=%.1f MiB, saved=%.1f MiB\n",
                        h, m, eager_mib, fused_mib, saved_mib);
            check(saved_mib >= 128.0, "PLE prefill fusion saves >= 128 MiB peak transient memory");
            check(exact_memcmp_equal(fused_out, ref_out),
                  "peak-memory run output matches eager at 0-ULP memcmp==0");
            check(exact_memcmp_equal(fused_tail, ref_tail),
                  "peak-memory run conv_tail matches eager at 0-ULP memcmp==0");
        }
    }
    unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
}

void test_short_token_fuse_parity_and_guards() {
    std::printf("\n== PLE short-token fusion (rows 1..15, 0-ULP, extreme bits, qNaN pool, stride-2 slice) ==\n");
    const std::string prefix = "layer.ple.";
    const std::array<uint32_t, 2> hist_tokens{31u, 42u};

    auto make_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto put = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, uint64_t s) {
            auto arr = mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.25f, mx::random::key(s)), dt);
            mx::eval(arr);
            w.tensors.insert_or_assign(prefix + name, std::move(arr));
        };
        put("norm_key.weight", {c}, w_dtype, seed + 1);
        put("norm_query.weight", {c}, w_dtype, seed + 2);
        put("norm_conv.weight", {c}, w_dtype, seed + 3);
        put("conv1d.weight", {c, 4, 1}, mx::bfloat16, seed + 4);
        return w;
    };

    // 1. Strict 0-ULP memcmp == 0 across H in {2048, 2560}, rows in {1, 2, 4, 8, 9, 15},
    //    weight dtypes in {bf16, f32}, add_residual in {false, true}, with and without initial tail.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
            auto w = make_weights(h, w_dtype, 8100u + uint64_t(h) + (w_dtype == mx::float32 ? 19u : 0u));
            auto init_tail = random_bf16({ple_detail::conv_history, c}, 8200u + h, 0.4f);
            for (int rows : {1, 2, 4, 8, 9, 15}) {
                auto hid = random_bf16({rows, c}, 8300u + uint64_t(h) + uint64_t(rows * 7), 1.2f);
                auto kp = random_bf16({rows, c}, 8400u + uint64_t(h) + uint64_t(rows * 7), 1.2f);
                auto val = random_bf16({rows, h}, 8500u + uint64_t(h) + uint64_t(rows * 7), 1.0f);
                for (bool add_res : {false, true}) {
                    for (bool with_tail : {false, true}) {
                        PleCache rc;
                        PleCache gc;
                        if (with_tail) {
                            rc.conv_tail = init_tail;
                            gc.conv_tail = init_tail;
                        }
                        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
                        const uint64_t off_before = ple_detail::prefill_fuse_calls;
                        auto ref = ple_detail::apply(w, prefix, hid, kp, val, rc, hist_tokens, add_res);
                        mx::eval(ref, *rc.conv_tail);
                        check(ple_detail::prefill_fuse_calls == off_before,
                              "short-token PLE fuse disabled keeps prefill_fuse_calls == 0");

                        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
                        const uint64_t on_before = ple_detail::prefill_fuse_calls;
                        auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, add_res);
                        mx::eval(got, *gc.conv_tail);
                        check(ple_detail::prefill_fuse_calls == on_before + 1,
                              "short-token PLE default hits fused kernel");
                        check(exact_memcmp_equal(got, ref),
                              "short-token PLE output matches eager at 0-ULP memcmp==0");
                        check(gc.conv_tail && rc.conv_tail &&
                                  exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                              "short-token PLE conv_tail matches eager at 0-ULP memcmp==0");
                    }
                }
            }
        }
    }

    // 2. In-place uint16_t extreme bit patterns (0x7f7f, 0x8000, 0x0001) isolated in row 0.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        auto w = make_weights(h, mx::bfloat16, 8600u + uint64_t(h));
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 8610u + h, 0.5f);
        for (int rows : {1, 4}) {
            auto hid = random_bf16({rows, c}, 8620u + uint64_t(h + rows), 1.0f);
            auto kp = random_bf16({rows, c}, 8630u + uint64_t(h + rows), 1.0f);
            auto val = random_bf16({rows, h}, 8640u + uint64_t(h + rows), 1.0f);
            auto hid_u16 = mx::contiguous(mx::view(hid, mx::uint16));
            mx::eval(hid_u16);
            mx::synchronize();
            std::vector<uint16_t> raw(hid_u16.data<uint16_t>(), hid_u16.data<uint16_t>() + hid_u16.size());
            raw[0] = 0x7f7fu;
            raw[1] = 0x8000u;
            raw[2] = 0x0001u;
            Array hid_ext = mx::view(Array(raw.data(), {rows, c}, mx::uint16), mx::bfloat16);
            mx::eval(hid_ext);
            mx::synchronize();
            const auto* bits = reinterpret_cast<const uint16_t*>(hid_ext.data<void>());
            check(bits[0] == 0x7f7fu && bits[1] == 0x8000u && bits[2] == 0x0001u,
                  "short-token PLE extreme input bit patterns preserved after eval");

            PleCache rc;
            PleCache gc;
            rc.conv_tail = init_tail;
            gc.conv_tail = init_tail;
            setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
            auto ref = ple_detail::apply(w, prefix, hid_ext, kp, val, rc, hist_tokens, true);
            mx::eval(ref, *rc.conv_tail);
            unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
            const uint64_t before = ple_detail::prefill_fuse_calls;
            auto got = ple_detail::apply(w, prefix, hid_ext, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == before + 1,
                  "short-token PLE extreme bits hit fused kernel");
            check(exact_memcmp_equal(got, ref),
                  "short-token PLE extreme bits output matches eager at 0-ULP memcmp==0");
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                  "short-token PLE extreme bits conv_tail matches eager at 0-ULP memcmp==0");
        }
    }

    // 3. Physical qNaN buffer pool poisoning reuse test for rows == 1 (out and conv_tail).
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        constexpr int rows = 1;
        auto w = make_weights(h, mx::bfloat16, 8700u);
        auto hid = random_bf16({rows, c}, 8701u, 1.5f);
        auto kp = random_bf16({rows, c}, 8702u, 1.5f);
        auto val = random_bf16({rows, h}, 8703u, 1.0f);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 8704u, 0.5f);

        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
        PleCache rc;
        rc.conv_tail = init_tail;
        auto ref = ple_detail::apply(w, prefix, hid, kp, val, rc, hist_tokens, true);
        mx::eval(ref, *rc.conv_tail);
        mx::synchronize();
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");

        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<const void*> poisoned;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            auto pa = mx::view(mx::full({rows, c}, qnan_scalar, mx::uint16), mx::bfloat16);
            auto pb = mx::view(mx::full({rows, c}, qnan_scalar, mx::uint16), mx::bfloat16);
            auto ta = mx::view(mx::full({ple_detail::conv_history, c}, qnan_scalar, mx::uint16),
                               mx::bfloat16);
            auto tb = mx::view(mx::full({ple_detail::conv_history, c}, qnan_scalar, mx::uint16),
                               mx::bfloat16);
            mx::eval(pa, pb, ta, tb);
            mx::synchronize();
            poisoned.insert(pa.data<void>());
            poisoned.insert(pb.data<void>());
            poisoned.insert(ta.data<void>());
            poisoned.insert(tb.data<void>());
        }
        PleCache gc;
        gc.conv_tail = init_tail;
        const uint64_t before = ple_detail::prefill_fuse_calls;
        auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, true);
        mx::eval(got, *gc.conv_tail);
        mx::synchronize();
        check(ple_detail::prefill_fuse_calls == before + 1,
              "short-token rows=1 qNaN poison run hits fused kernel");
        check(poisoned.contains(got.data<void>()),
              "short-token rows=1 output reused poisoned qNaN pool buffer");
        check(gc.conv_tail && poisoned.contains(gc.conv_tail->data<void>()),
              "short-token rows=1 conv_tail reused poisoned qNaN pool buffer");
        check(exact_memcmp_equal(got, ref),
              "short-token rows=1 qNaN poisoned output matches eager at 0-ULP memcmp==0");
        check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
              "short-token rows=1 qNaN poisoned conv_tail matches eager at 0-ULP memcmp==0");
    }

    // 4. True column-stride {1, 2} lazy slice guard and independent contiguous reference parity.
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        constexpr int rows = 4;
        auto w = make_weights(h, mx::bfloat16, 8800u);
        auto wide = random_bf16({rows, c * 2}, 8801u, 1.0f);
        auto kp = random_bf16({rows, c}, 8802u, 1.0f);
        auto val = random_bf16({rows, h}, 8803u, 1.0f);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 8804u, 0.5f);

        auto lazy_strided = mx::slice(wide, {0, 0}, {rows, c * 2}, {1, 2});
        check(!lazy_strided.is_available(), "short-token stride-2 slice is lazy before apply");
        auto ref_contig = mx::contiguous(mx::copy(mx::slice(wide, {0, 0}, {rows, c * 2}, {1, 2})));
        mx::eval(ref_contig);

        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
        PleCache rc;
        rc.conv_tail = init_tail;
        auto ref = ple_detail::apply(w, prefix, ref_contig, kp, val, rc, hist_tokens, true);
        mx::eval(ref, *rc.conv_tail);
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");

        PleCache gc;
        gc.conv_tail = init_tail;
        const uint64_t before = ple_detail::prefill_fuse_calls;
        auto got = ple_detail::apply(w, prefix, lazy_strided, kp, val, gc, hist_tokens, true);
        mx::eval(got, *gc.conv_tail, lazy_strided);
        check(!lazy_strided.flags().row_contiguous && lazy_strided.strides()[1] == 2,
              "short-token stride-2 slice keeps non-contiguous column stride 2");
        check(ple_detail::prefill_fuse_calls == before,
              "short-token stride-2 slice rejected by fused alignment guard");
        check(exact_memcmp_equal(got, ref),
              "short-token stride-2 slice fallback output matches contiguous reference at 0-ULP");
        check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
              "short-token stride-2 slice fallback conv_tail matches contiguous reference at 0-ULP");
    }

    // 5. hc_write lazy residual graph hits fused kernel at 0-ULP for rows in {1, 4}.
    for (int rows : {1, 4}) {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        auto w = make_weights(h, mx::bfloat16, 8850u + uint64_t(rows));
        auto aligned_h = random_bf16({rows, c}, 8851u + uint64_t(rows), 1.0f);
        auto hc_branch = random_bf16({rows, h}, 8852u + uint64_t(rows), 1.0f);
        auto hc_inj = random_bf16({rows, ple_detail::streams}, 8853u + uint64_t(rows), 1.0f);
        auto kp = random_bf16({rows, c}, 8854u + uint64_t(rows), 1.0f);
        auto val = random_bf16({rows, h}, 8855u + uint64_t(rows), 1.0f);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 8856u + uint64_t(rows), 0.5f);

        auto build_hc = [&]() {
            auto upd = mx::expand_dims(hc_branch, 1) * mx::expand_dims(hc_inj, 2);
            return mx::add(aligned_h, mx::reshape(upd, {rows, c}));
        };

        auto ref_hc = build_hc();
        setenv("VESPERFORGE_PLE_PREFILL_FUSE", "0", 1);
        PleCache rc;
        rc.conv_tail = init_tail;
        auto ref = ple_detail::apply(w, prefix, ref_hc, kp, val, rc, hist_tokens, true);
        mx::eval(ref, *rc.conv_tail);
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");

        auto lazy_hc = build_hc();
        check(!lazy_hc.is_available(), "short-token hc_write residual graph is lazy before apply");
        PleCache gc;
        gc.conv_tail = init_tail;
        const uint64_t before = ple_detail::prefill_fuse_calls;
        auto got = ple_detail::apply(w, prefix, lazy_hc, kp, val, gc, hist_tokens, true);
        mx::eval(got, *gc.conv_tail);
        check(ple_detail::prefill_fuse_calls == before + 1,
              "short-token hc_write lazy residual graph hits fused kernel");
        check(exact_memcmp_equal(got, ref),
              "short-token hc_write lazy residual output matches eager at 0-ULP memcmp==0");
        check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
              "short-token hc_write lazy residual conv_tail matches eager at 0-ULP memcmp==0");
    }

    // 6. CPU device guard for rows == 1.
    {
        auto w = make_weights(2048, mx::bfloat16, 8900u);
        const int c = 2048 * ple_detail::streams;
        auto hid = random_bf16({1, c}, 8901u);
        auto kp = random_bf16({1, c}, 8902u);
        auto val = random_bf16({1, 2048}, 8903u);
        unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
        mx::set_default_device(mx::Device::cpu);
        PleCache cpu_cache;
        const uint64_t before_cpu = ple_detail::prefill_fuse_calls;
        auto out_cpu = ple_detail::apply(w, prefix, hid, kp, val, cpu_cache, hist_tokens, true);
        mx::eval(out_cpu, *cpu_cache.conv_tail);
        check(ple_detail::prefill_fuse_calls == before_cpu,
              "short-token rows=1 on CPU keeps prefill_fuse_calls == 0");
        mx::set_default_device(mx::Device::gpu);
    }
    unsetenv("VESPERFORGE_PLE_PREFILL_FUSE");
}

void test_slice_safe_and_single_pass_guards() {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(key.c_str(), prev->c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    const std::string prefix = "language_model.model.layers.0.ple.";
    const std::array<uint32_t, 2> hist_tokens{248044, 17};
    auto exact_memcmp_equal = [](const Array& a_in, const Array& b_in) {
        auto a = mx::contiguous(a_in);
        auto b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        return a.shape() == b.shape() && a.dtype() == b.dtype() &&
               std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };
    auto make_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto put = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, uint64_t s) {
            auto arr = mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.25f, mx::random::key(s)), dt);
            mx::eval(arr);
            w.tensors.insert_or_assign(prefix + name, std::move(arr));
        };
        put("norm_key.weight", {c}, w_dtype, seed + 1);
        put("norm_query.weight", {c}, w_dtype, seed + 2);
        put("norm_conv.weight", {c}, w_dtype, seed + 3);
        put("conv1d.weight", {c, 4, 1}, mx::bfloat16, seed + 4);
        return w;
    };

    // (a) Raw uint16_t BF16 extremes + offset-1 row-contiguous Slice + unaligned row slice parity.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        auto w = make_weights(h, mx::bfloat16, 9100u + uint64_t(h));
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 9110u + uint64_t(h), 0.5f);
        auto wide_hid = random_bf16({1, c + 3}, 9120u + uint64_t(h), 1.0f);
        auto wide_kp = random_bf16({1, c + 3}, 9121u + uint64_t(h), 1.0f);
        auto wide_val = random_bf16({1, h + 3}, 9122u + uint64_t(h), 1.0f);

        auto u16 = mx::contiguous(mx::view(wide_hid, mx::uint16));
        mx::eval(u16);
        mx::synchronize();
        std::vector<uint16_t> raw(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
        static constexpr uint16_t kExtremes[] = {
            0x7f7fu, 0xff7fu, 0x8000u, 0x0001u, 0x8001u, 0x7fc0u
        };
        for (size_t i = 0; i < 6; ++i) {
            raw[1 + i] = kExtremes[i];
        }
        Array wide_hid_ext = mx::view(Array(raw.data(), {1, c + 3}, mx::uint16), mx::bfloat16);
        mx::eval(wide_hid_ext);
        mx::synchronize();

        auto make_hid_off1 = [&] { return mx::slice(wide_hid_ext, {0, 1}, {1, 1 + c}); };
        auto make_kp_off1 = [&] { return mx::slice(wide_kp, {0, 1}, {1, 1 + c}); };
        auto make_val_off1 = [&] { return mx::slice(wide_val, {0, 1}, {1, 1 + h}); };

        PleCache rc;
        rc.conv_tail = init_tail;
        Array ref(0.0f);
        {
            ScopedEnv off("VESPERFORGE_PLE_PREFILL_FUSE", "0");
            ref = ple_detail::apply(w, prefix, make_hid_off1(), make_kp_off1(), make_val_off1(),
                                    rc, hist_tokens, true);
            mx::eval(ref, *rc.conv_tail);
        }

        PleCache gc;
        gc.conv_tail = init_tail;
        {
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
            auto cand_hid = make_hid_off1();
            auto cand_kp = make_kp_off1();
            auto cand_val = make_val_off1();
            check(!cand_hid.is_available() && cand_hid.status() == Array::unscheduled,
                  "offset-1 PLE slice is lazy immediately before fused apply");
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            auto got = ple_detail::apply(w, prefix, cand_hid, cand_kp, cand_val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before + 1,
                  "offset-1 row-contiguous slice hits single-pass PLE kernel");
            check(exact_memcmp_equal(got, ref), "offset-1 slice single-pass PLE output memcmp==0");
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                  "offset-1 slice single-pass PLE conv_tail memcmp==0");
        }
    }

    // (b) 8-block qNaN buffer pool poisoning reuse assertion for single-pass PLE (rows=2).
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        constexpr int rows = 2;
        auto w = make_weights(h, mx::bfloat16, 9200u);
        auto hid = random_bf16({rows, c}, 9201u, 1.2f);
        auto kp = random_bf16({rows, c}, 9202u, 1.2f);
        auto val = random_bf16({rows, h}, 9203u, 1.0f);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 9204u, 0.5f);

        PleCache rc;
        rc.conv_tail = init_tail;
        Array ref(0.0f);
        {
            ScopedEnv off("VESPERFORGE_PLE_PREFILL_FUSE", "0");
            ref = ple_detail::apply(w, prefix, hid, kp, val, rc, hist_tokens, true);
            mx::eval(ref, *rc.conv_tail);
            mx::synchronize();
        }

        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<const void*> poisoned;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            std::vector<Array> pool;
            for (int i = 0; i < 8; ++i) {
                pool.push_back(mx::view(mx::full({rows, c}, qnan_scalar, mx::uint16), mx::bfloat16));
                pool.push_back(mx::view(mx::full({ple_detail::conv_history, c}, qnan_scalar, mx::uint16),
                                        mx::bfloat16));
            }
            mx::eval(pool);
            mx::synchronize();
            for (const auto& arr : pool) {
                poisoned.insert(arr.data<void>());
            }
        }
        PleCache gc;
        gc.conv_tail = init_tail;
        ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
        ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
        const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
        auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, true);
        mx::eval(got, *gc.conv_tail);
        mx::synchronize();
        check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before + 1,
              "8-block qNaN pool test hits single-pass PLE kernel");
        check(poisoned.contains(got.data<void>()),
              "single-pass PLE output reused 8-block poisoned qNaN pool buffer");
        check(gc.conv_tail && poisoned.contains(gc.conv_tail->data<void>()),
              "single-pass PLE conv_tail reused 8-block poisoned qNaN pool buffer");
        check(exact_memcmp_equal(got, ref), "single-pass PLE qNaN poisoned output memcmp==0");
        check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
              "single-pass PLE qNaN poisoned conv_tail memcmp==0");
    }

    // (c) Unevaluated lazy strided (stride=2), negative-step, and multi-row column slices fall back with 0 hits.
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        constexpr int rows = 2;
        auto w = make_weights(h, mx::bfloat16, 9300u);
        auto wide = random_bf16({rows, c * 2}, 9301u, 1.0f);
        auto base = random_bf16({rows, c}, 9302u, 1.0f);
        auto padded = random_bf16({rows, c + 3}, 9306u, 1.0f);
        auto kp = random_bf16({rows, c}, 9303u, 1.0f);
        auto val = random_bf16({rows, h}, 9304u, 1.0f);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 9305u, 0.5f);

        auto check_lazy_reject = [&](const char* label, auto make_lazy) {
            auto ref_contig = mx::contiguous(mx::copy(make_lazy()));
            mx::eval(ref_contig);
            PleCache rc;
            rc.conv_tail = init_tail;
            Array ref(0.0f);
            {
                ScopedEnv off("VESPERFORGE_PLE_PREFILL_FUSE", "0");
                ref = ple_detail::apply(w, prefix, ref_contig, kp, val, rc, hist_tokens, true);
                mx::eval(ref, *rc.conv_tail);
            }
            auto cand = make_lazy();
            check(!cand.is_available() && cand.status() == Array::unscheduled && cand.shape(0) == rows,
                  label);
            PleCache gc;
            gc.conv_tail = init_tail;
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
            const uint64_t fuse_before = ple_detail::prefill_fuse_calls;
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            auto got = ple_detail::apply(w, prefix, cand, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == fuse_before, label);
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before, label);
            check(exact_memcmp_equal(got, ref), label);
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail), label);
        };

        check_lazy_reject("stride2", [&] { return mx::slice(wide, {0, 0}, {rows, c * 2}, {1, 2}); });
        check_lazy_reject("negstep", [&] { return mx::slice(base, {rows - 1, 0}, {-rows - 1, c}, {-1, 1}); });
        check_lazy_reject("multirow_col_slice", [&] { return mx::slice(padded, {0, 0}, {rows, c}); });
    }

    // (c2) Real normalize_qwen_weights [C, 4, 1] layout (strides [4, 1, 4]) and rows=3 vs rows=4 boundary.
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        auto w = make_weights(h, mx::bfloat16, 9350u);
        auto cw_pt = random_bf16({c, 1, 4}, 9351u, 0.25f);
        auto cw_norm = mx::contiguous(mx::transpose(cw_pt, {0, 2, 1}));
        mx::eval(cw_norm);
        check(cw_norm.shape() == mx::Shape{c, 4, 1} && cw_norm.strides(0) == 4 && cw_norm.strides(1) == 1,
              "transposed PyTorch conv1d.weight has expected [C, 4, 1] layout");
        w.tensors.insert_or_assign(prefix + "conv1d.weight", cw_norm);
        auto init_tail = random_bf16({ple_detail::conv_history, c}, 9352u, 0.5f);

        for (int rows : {2, 3, 4, 16}) {
            auto hid = random_bf16({rows, c}, 9360u + uint64_t(rows), 1.0f);
            auto kp = random_bf16({rows, c}, 9370u + uint64_t(rows), 1.0f);
            auto val = random_bf16({rows, h}, 9380u + uint64_t(rows), 1.0f);

            PleCache rc;
            rc.conv_tail = init_tail;
            Array ref(0.0f);
            {
                ScopedEnv off("VESPERFORGE_PLE_PREFILL_FUSE", "0");
                ref = ple_detail::apply(w, prefix, hid, kp, val, rc, hist_tokens, true);
                mx::eval(ref, *rc.conv_tail);
            }
            PleCache gc;
            gc.conv_tail = init_tail;
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
            const uint64_t fuse_before = ple_detail::prefill_fuse_calls;
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::prefill_fuse_calls == fuse_before + 1,
                  "normalized [C,4,1] conv1d weight hits fused PLE path");
            const uint64_t expect_sp = rows <= 3 ? 1u : 0u;
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before + expect_sp,
                  "rows <= 3 hits single-pass PLE and rows >= 4 uses two-pass PLE");
            check(exact_memcmp_equal(got, ref), "normalized [C,4,1] PLE output memcmp==0");
            check(gc.conv_tail && rc.conv_tail && exact_memcmp_equal(*gc.conv_tail, *rc.conv_tail),
                  "normalized [C,4,1] PLE conv_tail memcmp==0");
        }
    }

    // (d) ScopedEnv toggle =0, CPU device, and invalid dtype single-factor negative guards.
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        auto w = make_weights(h, mx::bfloat16, 9400u);
        auto hid = random_bf16({1, c}, 9401u);
        auto kp = random_bf16({1, c}, 9402u);
        auto val = random_bf16({1, h}, 9403u);

        {
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv off_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "0");
            PleCache gc;
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            const uint64_t fuse_before = ple_detail::prefill_fuse_calls;
            auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before,
                  "VESPERFORGE_PLE_SHORT_SINGLE_PASS=0 skips single-pass kernel");
            check(ple_detail::prefill_fuse_calls == fuse_before + 1,
                  "VESPERFORGE_PLE_SHORT_SINGLE_PASS=0 falls back to two-pass fused kernel");
        }
        {
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
            mx::set_default_device(mx::Device::cpu);
            PleCache gc;
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            auto got = ple_detail::apply(w, prefix, hid, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before,
                  "CPU device skips single-pass PLE kernel");
            mx::set_default_device(mx::Device::gpu);
        }
        {
            ScopedEnv on_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "1");
            ScopedEnv on_sp("VESPERFORGE_PLE_SHORT_SINGLE_PASS", "1");
            auto hid_f32 = mx::astype(hid, mx::float32);
            mx::eval(hid_f32);
            PleCache gc;
            const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
            const uint64_t fuse_before = ple_detail::prefill_fuse_calls;
            auto got = ple_detail::apply(w, prefix, hid_f32, kp, val, gc, hist_tokens, true);
            mx::eval(got, *gc.conv_tail);
            check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) == sp_before &&
                  ple_detail::prefill_fuse_calls == fuse_before,
                  "invalid float32 dtype skips fused PLE kernels");
        }
    }
    std::printf("PASS slice-safe and single-pass PLE guards\n");
}

void test_batch_ple_project_parity_and_guards() {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(key.c_str(), prev->c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device d) : prev(mx::default_device()) {
            mx::set_default_device(d);
        }
        ~ScopedDefaultDevice() { mx::set_default_device(prev); }
    };

    constexpr uint32_t eos = 248044;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";

    auto make_apply_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto put = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, uint64_t s) {
            auto arr = mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.25f, mx::random::key(s)), dt);
            mx::eval(arr);
            w.tensors.insert_or_assign(ple_prefix + name, std::move(arr));
        };
        put("norm_key.weight", {c}, w_dtype, seed + 1);
        put("norm_query.weight", {c}, w_dtype, seed + 2);
        put("norm_conv.weight", {c}, w_dtype, seed + 3);
        put("conv1d.weight", {c, 4, 1}, mx::bfloat16, seed + 4);
        return w;
    };

    // 1. Production flash_batch_attention::ple_project across W in {1, 2, 3, 4}, mixed empty and
    //    non-empty conv_tail, distinct EOS/history boundaries, resident and streamed MappedSource.
    for (bool use_mapped : {false, true}) {
        Weights w;
        StreamedLayer streamed;
        ple_detail::MappedSource source{};
        if (use_mapped) {
            populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 10100);
            add_streamed_layer(w, streamed, layer, 160, 32, 4, true, 10101);
            source = streamed.source;
        } else {
            populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 10200);
        }

        for (int width : {1, 2, 3, 4}) {
            const int c = ple_detail::channels;
            auto x = random_bf16({width, c}, 10300u + uint64_t(width) + (use_mapped ? 50u : 0u), 1.2f);
            std::array<uint32_t, 4> tokens{101u, eos, 303u, 404u};
            std::array<PleCache, 4> ref_caches;
            std::array<PleCache, 4> got_caches;
            std::array<vf::flash_batch_attention::Lane, 4> ref_lanes{};
            std::array<vf::flash_batch_attention::Lane, 4> got_lanes{};
            for (int n = 0; n < width; ++n) {
                ref_caches[n].hash_tables = ple_detail::read_hash_tables(
                    w, ple_prefix + "ple_embedding", source.shard_rows);
                got_caches[n].hash_tables = ref_caches[n].hash_tables;
                const std::array<uint32_t, 2> init_hist = (n == 0)
                    ? std::array<uint32_t, 2>{eos, eos}
                    : ((n == 1) ? std::array<uint32_t, 2>{eos, 55u}
                                : std::array<uint32_t, 2>{uint32_t(70 + n), uint32_t(80 + n)});
                ref_caches[n].token_history = init_hist;
                got_caches[n].token_history = init_hist;
                // Mix empty conv_tail (even lanes) and populated conv_tail (odd lanes).
                if ((n % 2) == 1) {
                    auto tail = random_bf16({ple_detail::conv_history, c},
                                            10400u + uint64_t(width * 10 + n), 0.5f);
                    ref_caches[n].conv_tail = tail;
                    got_caches[n].conv_tail = tail;
                }
                ref_lanes[n] = {nullptr, &ref_caches[n], n};
                got_lanes[n] = {nullptr, &got_caches[n], n};
            }

            Array ref_out(0.0f);
            {
                ScopedEnv off("VESPERFORGE_PLE_BATCH_SINGLE_PASS", "0");
                const uint64_t bp_before = ple_detail::batch_prepare_calls.load(std::memory_order_relaxed);
                const uint64_t ba_before = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
                ref_out = vf::flash_batch_attention::ple_project(
                    w, layer, x, {tokens.data(), static_cast<size_t>(width)}, eos,
                    {ref_lanes.data(), static_cast<size_t>(width)}, source, true);
                mx::eval(ref_out);
                for (int n = 0; n < width; ++n) mx::eval(*ref_caches[n].conv_tail);
                check(ple_detail::batch_prepare_calls.load(std::memory_order_relaxed) == bp_before &&
                          ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_before,
                      "VESPERFORGE_PLE_BATCH_SINGLE_PASS=0 skips batched PLE path");
            }

            {
                ScopedEnv on("VESPERFORGE_PLE_BATCH_SINGLE_PASS", "1");
                const uint64_t bp_before = ple_detail::batch_prepare_calls.load(std::memory_order_relaxed);
                const uint64_t ba_before = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
                const uint64_t pf_before = ple_detail::prefill_fuse_calls;
                const uint64_t sp_before = ple_detail::short_single_pass_calls.load(std::memory_order_relaxed);
                auto got_out = vf::flash_batch_attention::ple_project(
                    w, layer, x, {tokens.data(), static_cast<size_t>(width)}, eos,
                    {got_lanes.data(), static_cast<size_t>(width)}, source, true);
                mx::eval(got_out);
                for (int n = 0; n < width; ++n) mx::eval(*got_caches[n].conv_tail);
                const uint64_t expect_batch = width >= 2 ? 1u : 0u;
                check(ple_detail::batch_prepare_calls.load(std::memory_order_relaxed) == bp_before + expect_batch,
                      "ple_project batch_prepare_calls exact increment");
                check(ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_before + expect_batch,
                      "ple_project batch_single_pass_calls exact increment");
                check(ple_detail::prefill_fuse_calls == pf_before + static_cast<uint64_t>(width),
                      "ple_project prefill_fuse_calls increments by W");
                check(ple_detail::short_single_pass_calls.load(std::memory_order_relaxed) ==
                          sp_before + static_cast<uint64_t>(width),
                      "ple_project short_single_pass_calls increments by W");
                check(exact_memcmp_equal(got_out, ref_out),
                      "ple_project batched output matches baseline at 0-ULP memcmp==0");
                for (int n = 0; n < width; ++n) {
                    check(got_caches[n].token_history == ref_caches[n].token_history,
                          "ple_project lane token_history matches baseline");
                    check(got_caches[n].conv_tail && ref_caches[n].conv_tail &&
                              exact_memcmp_equal(*got_caches[n].conv_tail, *ref_caches[n].conv_tail),
                          "ple_project lane conv_tail matches baseline at 0-ULP memcmp==0");
                }
            }
        }
    }
    std::printf("PASS batch ple_project parity (W=1..4, resident+mapped, mixed tails, EOS, 0-ULP)\n");

    // 2. apply_batch_single_pass across H in {2048, 2560}, W in {2, 3, 4}, nk/nq/nc in {bf16, f32},
    //    add_residual in {false, true}, with row-isolated special values (qNaN isolated from +/-Inf,
    //    subnormal 0x0001, +/-0.0, finite) so no lane masks another.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
            auto w = make_apply_weights(h, w_dtype, 10500u + uint64_t(h) + (w_dtype == mx::float32 ? 23u : 0u));
            for (int width : {2, 3, 4}) {
                auto hid = random_bf16({width, c}, 10600u + uint64_t(h + width), 1.3f);
                auto kp = random_bf16({width, c}, 10610u + uint64_t(h + width), 1.3f);
                auto val = random_bf16({width, h}, 10620u + uint64_t(h + width), 1.1f);
                // Row-isolated special values on W == 4:
                // lane 0: qNaN (0x7fc0), lane 1: +Inf/-Inf, lane 2: subnormal 0x0001 & +/-0.0, lane 3: finite.
                if (width == 4) {
                    auto u16 = mx::contiguous(mx::view(hid, mx::uint16));
                    mx::eval(u16);
                    mx::synchronize();
                    std::vector<uint16_t> raw(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
                    raw[0 * c + 0] = 0x7fc0u;  // lane 0: qNaN
                    raw[1 * c + 0] = 0x7f80u;  // lane 1: +Inf
                    raw[1 * c + 1] = 0xff80u;  // lane 1: -Inf
                    raw[2 * c + 0] = 0x0001u;  // lane 2: true BF16 subnormal
                    raw[2 * c + 1] = 0x8000u;  // lane 2: -0.0
                    raw[2 * c + 2] = 0x0000u;  // lane 2: +0.0
                    hid = mx::view(Array(raw.data(), {width, c}, mx::uint16), mx::bfloat16);
                    mx::eval(hid);
                }

                for (bool add_res : {false, true}) {
                    std::array<PleCache, 4> rc, gc;
                    std::array<PleCache*, 4> g_ptrs{};
                    std::array<std::array<uint32_t, 2>, 4> hists{};
                    for (int n = 0; n < width; ++n) {
                        hists[n] = {uint32_t(10 + n), uint32_t(20 + n)};
                        if (n != 0) {
                            auto t = random_bf16({ple_detail::conv_history, c},
                                                 10650u + uint64_t(h + width * 7 + n), 0.4f);
                            rc[n].conv_tail = t;
                            gc[n].conv_tail = t;
                        }
                        g_ptrs[n] = &gc[n];
                    }
                    std::vector<Array> ref_rows;
                    for (int n = 0; n < width; ++n) {
                        auto h_row = mx::slice(hid, {n, 0}, {n + 1, c});
                        auto k_row = mx::slice(kp, {n, 0}, {n + 1, c});
                        auto v_row = mx::slice(val, {n, 0}, {n + 1, h});
                        ref_rows.push_back(ple_detail::apply(w, ple_prefix, h_row, k_row, v_row,
                                                             rc[n], hists[n], add_res));
                    }
                    auto ref = mx::concatenate(std::move(ref_rows), 0);
                    mx::eval(ref);
                    for (int n = 0; n < width; ++n) mx::eval(*rc[n].conv_tail);

                    ScopedEnv on("VESPERFORGE_PLE_BATCH_SINGLE_PASS", "1");
                    const uint64_t ba_before = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
                    auto got = ple_detail::apply_batch_single_pass(
                        w, ple_prefix, hid, kp, val,
                        std::span<PleCache* const>(g_ptrs.data(), width),
                        std::span<const std::array<uint32_t, 2>>(hists.data(), width), add_res);
                    check(got.has_value(), "apply_batch_single_pass succeeds on qualified GPU inputs");
                    mx::eval(*got);
                    for (int n = 0; n < width; ++n) mx::eval(*gc[n].conv_tail);
                    check(ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_before + 1,
                          "apply_batch_single_pass increments batch_single_pass_calls by 1");
                    check(exact_memcmp_equal(*got, ref),
                          "apply_batch_single_pass matches per-lane apply at 0-ULP memcmp==0");
                    for (int n = 0; n < width; ++n) {
                        check(gc[n].token_history == rc[n].token_history,
                              "apply_batch_single_pass updates token_history");
                        check(gc[n].conv_tail && rc[n].conv_tail &&
                                  exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                              "apply_batch_single_pass conv_tail matches per-lane at 0-ULP");
                    }
                }
            }
        }
    }
    std::printf("PASS apply_batch_single_pass (H=2048/2560, W=2..4, bf16/f32, row-isolated qNaN/Inf/subnormal, 0-ULP)\n");

    // 3. 4B non-16B-aligned evaluated slice (offset=2 BF16 = 4B) hits batched kernel safely at 0-ULP.
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        constexpr int width = 3;
        auto w = make_apply_weights(h, mx::bfloat16, 10700u);
        auto raw_h = random_bf16({width * c + 2}, 10701u, 1.0f);
        auto raw_k = random_bf16({width * c + 2}, 10702u, 1.0f);
        auto raw_v = random_bf16({width * h + 2}, 10703u, 1.0f);
        auto hid_4b = mx::reshape(mx::slice(raw_h, {2}, {width * c + 2}), {width, c});
        auto kp_4b = mx::reshape(mx::slice(raw_k, {2}, {width * c + 2}), {width, c});
        auto val_4b = mx::reshape(mx::slice(raw_v, {2}, {width * h + 2}), {width, h});
        mx::eval(hid_4b, kp_4b, val_4b);
        check((reinterpret_cast<uintptr_t>(hid_4b.data<void>()) % 16u) == 4u,
              "4B-offset slice has ptr % 16 == 4");

        std::array<PleCache, width> rc, gc;
        std::array<PleCache*, width> g_ptrs{};
        std::array<std::array<uint32_t, 2>, width> hists{{{1u, 2u}, {3u, 4u}, {5u, 6u}}};
        for (int n = 0; n < width; ++n) {
            auto raw_t = random_bf16({ple_detail::conv_history * c + 2}, 10710u + uint64_t(n), 0.4f);
            auto t_4b = mx::reshape(mx::slice(raw_t, {2}, {ple_detail::conv_history * c + 2}),
                                    {ple_detail::conv_history, c});
            mx::eval(t_4b);
            rc[n].conv_tail = t_4b;
            gc[n].conv_tail = t_4b;
            g_ptrs[n] = &gc[n];
        }

        std::vector<Array> ref_rows;
        for (int n = 0; n < width; ++n) {
            ref_rows.push_back(ple_detail::apply(
                w, ple_prefix, mx::slice(hid_4b, {n, 0}, {n + 1, c}),
                mx::slice(kp_4b, {n, 0}, {n + 1, c}), mx::slice(val_4b, {n, 0}, {n + 1, h}),
                rc[n], hists[n], false));
        }
        auto ref = mx::concatenate(std::move(ref_rows), 0);
        mx::eval(ref);

        ScopedEnv on("VESPERFORGE_PLE_BATCH_SINGLE_PASS", "1");
        const uint64_t ba_before = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
        auto got = ple_detail::apply_batch_single_pass(
            w, ple_prefix, hid_4b, kp_4b, val_4b, g_ptrs, hists, false);
        check(got.has_value(), "4B-offset slice hits apply_batch_single_pass");
        mx::eval(*got);
        check(ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_before + 1,
              "4B-offset slice increments batch_single_pass_calls");
        check(exact_memcmp_equal(*got, ref), "4B-offset slice output matches at 0-ULP memcmp==0");
        for (int n = 0; n < width; ++n) {
            check(exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                  "4B-offset slice conv_tail matches at 0-ULP memcmp==0");
        }
    }
    std::printf("PASS batch PLE 4B non-16B-aligned slice view (0-ULP)\n");

    // 4. Negative fallback guards: empty lanes, non-default dtype (float32), aliased PleCache*,
    //    and ScopedDefaultDevice(cpu).
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 10800);
        const int c = ple_detail::channels;
        const int h = ple_detail::hidden_size;

        // 4a. Empty lanes (W=0).
        auto empty_x = mx::zeros({0, c}, mx::bfloat16);
        auto empty_out = vf::flash_batch_attention::ple_project(
            w, layer, empty_x, {}, eos, {}, {}, true);
        check(empty_out.shape() == empty_x.shape(), "empty W=0 ple_project returns empty tensor");

        // 4b. Non-default float32 hidden dtype skips batched kernel.
        auto hid_f32 = mx::astype(random_bf16({2, c}, 10801u), mx::float32);
        auto kp = random_bf16({2, c}, 10802u);
        auto val = random_bf16({2, h}, 10803u);
        mx::eval(hid_f32);
        std::array<PleCache, 2> c_f32;
        std::array<PleCache*, 2> p_f32{&c_f32[0], &c_f32[1]};
        std::array<std::array<uint32_t, 2>, 2> h2{{{1u, 2u}, {3u, 4u}}};
        const uint64_t ba_before = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
        auto f32_res = ple_detail::apply_batch_single_pass(
            w, ple_prefix, hid_f32, kp, val, p_f32, h2, false);
        check(!f32_res.has_value() &&
                  ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_before,
              "float32 hidden skips apply_batch_single_pass");

        // 4c. Aliased PleCache* rejected.
        std::array<PleCache*, 2> p_alias{&c_f32[0], &c_f32[0]};
        auto hid_bf16 = random_bf16({2, c}, 10804u);
        auto alias_res = ple_detail::apply_batch_single_pass(
            w, ple_prefix, hid_bf16, kp, val, p_alias, h2, false);
        check(!alias_res.has_value(), "aliased PleCache* rejected by apply_batch_single_pass");

        // 4d. ScopedDefaultDevice(cpu) fallback via production ple_project.
        {
            ScopedDefaultDevice cpu_guard(mx::Device::cpu);
            std::array<PleCache, 2> cpu_caches;
            std::array<vf::flash_batch_attention::Lane, 2> cpu_lanes{
                vf::flash_batch_attention::Lane{nullptr, &cpu_caches[0], 0},
                vf::flash_batch_attention::Lane{nullptr, &cpu_caches[1], 1},
            };
            std::array<uint32_t, 2> toks{11u, 22u};
            const uint64_t bp_cpu = ple_detail::batch_prepare_calls.load(std::memory_order_relaxed);
            const uint64_t ba_cpu = ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed);
            auto cpu_out = vf::flash_batch_attention::ple_project(
                w, layer, hid_bf16, toks, eos, cpu_lanes, {}, true);
            mx::eval(cpu_out);
            check(ple_detail::batch_prepare_calls.load(std::memory_order_relaxed) == bp_cpu &&
                      ple_detail::batch_single_pass_calls.load(std::memory_order_relaxed) == ba_cpu,
                  "ScopedDefaultDevice(cpu) skips batched PLE path");
            check(cpu_out.shape() == hid_bf16.shape(), "CPU fallback returns expected shape");
        }
    }
    std::printf("PASS batch PLE negative guards (empty W=0, f32 dtype, aliased cache, CPU fallback)\n");
}

void test_verify_batch_ple_parity_and_guards() {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(key.c_str(), prev->c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device d) : prev(mx::default_device()) {
            mx::set_default_device(d);
        }
        ~ScopedDefaultDevice() { mx::set_default_device(prev); }
    };

    constexpr uint32_t eos = 248044;
    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";

    auto make_apply_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto put = [&](const std::string& name, const mx::Shape& shape, mx::Dtype dt, uint64_t s) {
            auto arr = mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.25f, mx::random::key(s)), dt);
            mx::eval(arr);
            w.tensors.insert_or_assign(ple_prefix + name, std::move(arr));
        };
        put("norm_key.weight", {c}, w_dtype, seed + 1);
        put("norm_query.weight", {c}, w_dtype, seed + 2);
        put("norm_conv.weight", {c}, w_dtype, seed + 3);
        put("conv1d.weight", {c, 4, 1}, mx::bfloat16, seed + 4);
        return w;
    };

    // 1. prepare_verify_batch + apply_verify_batch_single_pass across resident & streamed
    //    MappedSource, W in {2, 3, 4}, R in {2, 3, 4}, mixed empty/non-empty tails, EOS boundaries,
    //    intermediate PleMark snapshots, and post-rollback continuation (0-ULP).
    for (bool use_mapped : {false, true}) {
        Weights w;
        StreamedLayer streamed;
        ple_detail::MappedSource source{};
        if (use_mapped) {
            populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 30100);
            add_streamed_layer(w, streamed, layer, 160, 32, 4, true, 30101);
            source = streamed.source;
        } else {
            populate_ple_weights(w, layer, PleLayerConfig{4, 32, 8, mx::bfloat16, true, 0}, 30200);
        }

        const int c = ple_detail::channels;
        for (int width : {2, 3, 4}) {
            for (int rpl : {2, 3, 4}) {
                const int total_rows = width * rpl;
                auto x = random_bf16({total_rows, c},
                                     30300u + uint64_t(width * 10 + rpl) + (use_mapped ? 100u : 0u), 1.2f);
                std::vector<uint32_t> tokens(static_cast<size_t>(total_rows));
                for (int idx = 0; idx < total_rows; ++idx) {
                    tokens[static_cast<size_t>(idx)] =
                        (idx % 5 == 1) ? eos : static_cast<uint32_t>(100 + idx * 17);
                }

                std::array<PleCache, 4> ref_caches, got_caches;
                std::array<PleCache*, 4> got_ptrs{};
                for (int n = 0; n < width; ++n) {
                    ref_caches[n].hash_tables = ple_detail::read_hash_tables(
                        w, ple_prefix + "ple_embedding", source.shard_rows);
                    got_caches[n].hash_tables = ref_caches[n].hash_tables;
                    const std::array<uint32_t, 2> init_hist = (n == 0)
                        ? std::array<uint32_t, 2>{eos, eos}
                        : std::array<uint32_t, 2>{uint32_t(50 + n), uint32_t(60 + n)};
                    ref_caches[n].token_history = init_hist;
                    got_caches[n].token_history = init_hist;
                    if ((n % 2) == 1) {
                        auto tail = random_bf16({ple_detail::conv_history, c},
                                                30400u + uint64_t(width * 16 + rpl * 4 + n), 0.5f);
                        ref_caches[n].conv_tail = tail;
                        got_caches[n].conv_tail = tail;
                    }
                    got_ptrs[n] = &got_caches[n];
                }

                // Reference: serial per-token prepare + per-row apply + mark capture.
                std::vector<Array> ref_embs;
                std::array<std::array<std::array<uint32_t, 2>, 4>, 4> ref_hists{};
                for (int n = 0; n < width; ++n) {
                    const auto saved_h = ref_caches[n].token_history;
                    for (int r = 0; r < rpl; ++r) {
                        auto step = ple_detail::prepare(
                            w, ple_prefix, {&tokens[size_t(n * rpl + r)], 1}, eos, ref_caches[n],
                            source, false);
                        ref_hists[n][r] = step.token_history;
                        ref_caches[n].token_history = step.token_history;
                        ref_embs.push_back(std::move(step.embedded));
                    }
                    ref_caches[n].token_history = saved_h;
                }
                auto ref_all = mx::concatenate(std::move(ref_embs), 0);
                auto ref_keys = w.linear(ref_all, ple_prefix + "key_proj", true);
                auto ref_vals = w.linear(ref_all, ple_prefix + "value_proj", true);
                std::vector<Array> ref_outs;
                std::vector<tx::PleMark> ref_marks(static_cast<size_t>(width * (rpl - 1)));
                for (int n = 0; n < width; ++n) {
                    for (int r = 0; r < rpl; ++r) {
                        const int gr = n * rpl + r;
                        ref_outs.push_back(ple_detail::apply(
                            w, ple_prefix, mx::slice(x, {gr, 0}, {gr + 1, c}),
                            mx::slice(ref_keys, {gr, 0}, {gr + 1, c}),
                            mx::slice(ref_vals, {gr, 0}, {gr + 1, ple_detail::hidden_size}),
                            ref_caches[n], ref_hists[n][r], false));
                        if (r + 1 < rpl) {
                            ref_marks[static_cast<size_t>(n * (rpl - 1) + r)] = tx::capture(ref_caches[n]);
                        }
                    }
                }
                auto ref_out = x + mx::concatenate(std::move(ref_outs), 0);
                mx::eval(ref_out, ref_all);

                // Batched verify path.
                ScopedEnv on("VESPERFORGE_PLE_VERIFY_BATCH", "1");
                const uint64_t vp_before = ple_detail::verify_batch_prepare_calls.load(std::memory_order_relaxed);
                const uint64_t va_before = ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed);
                auto bstep = ple_detail::prepare_verify_batch(
                    w, ple_prefix, tokens, rpl, eos,
                    std::span<PleCache* const>(got_ptrs.data(), width), source);
                check(bstep.has_value(), "prepare_verify_batch succeeds");
                check(ple_detail::verify_batch_prepare_calls.load(std::memory_order_relaxed) == vp_before + 1,
                      "prepare_verify_batch increments verify_batch_prepare_calls");
                check(exact_memcmp_equal(bstep->embedded, ref_all),
                      "prepare_verify_batch embedded matches reference at 0-ULP");

                auto got_keys = w.linear(bstep->embedded, ple_prefix + "key_proj", true);
                auto got_vals = w.linear(bstep->embedded, ple_prefix + "value_proj", true);
                std::vector<tx::PleMark> got_marks(static_cast<size_t>(width * (rpl - 1)));
                auto got_out = ple_detail::apply_verify_batch_single_pass(
                    w, ple_prefix, x, got_keys, got_vals,
                    std::span<PleCache* const>(got_ptrs.data(), width), rpl,
                    bstep->token_histories, true,
                    [&](int lane, int r, const PleCache& cache) {
                        got_marks[static_cast<size_t>(lane * (rpl - 1) + r)] = tx::capture(cache);
                    });
                check(got_out.has_value(), "apply_verify_batch_single_pass succeeds");
                check(ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed) == va_before + 1,
                      "apply_verify_batch_single_pass increments verify_batch_single_pass_calls");
                mx::eval(*got_out);
                check(exact_memcmp_equal(*got_out, ref_out),
                      "apply_verify_batch_single_pass output matches reference at 0-ULP");

                for (int n = 0; n < width; ++n) {
                    check(got_caches[n].token_history == ref_caches[n].token_history,
                          "verify batch final token_history matches reference");
                    check(got_caches[n].conv_tail && ref_caches[n].conv_tail &&
                              exact_memcmp_equal(*got_caches[n].conv_tail, *ref_caches[n].conv_tail),
                          "verify batch final conv_tail matches reference at 0-ULP");
                    for (int r = 0; r + 1 < rpl; ++r) {
                        const auto& gm = got_marks[static_cast<size_t>(n * (rpl - 1) + r)];
                        const auto& rm = ref_marks[static_cast<size_t>(n * (rpl - 1) + r)];
                        check(gm.token_history == rm.token_history,
                              "verify batch intermediate PleMark token_history matches");
                        check(gm.conv_tail && rm.conv_tail &&
                                  exact_memcmp_equal(*gm.conv_tail, *rm.conv_tail),
                              "verify batch intermediate PleMark conv_tail matches at 0-ULP");
                    }
                }

                // Rollback lane 0 to row 0 mark and run a subsequent 1-token step (0-ULP).
                tx::restore(got_caches[0], got_marks[0]);
                tx::restore(ref_caches[0], ref_marks[0]);
                auto x_next = random_bf16({1, c}, 30500u + uint64_t(width * 10 + rpl), 1.0f);
                const uint32_t next_tok = 777u;
                auto got_next = vf::ple(w, layer, x_next, {&next_tok, 1}, eos, got_caches[0], source, true, true);
                auto ref_next = vf::ple(w, layer, x_next, {&next_tok, 1}, eos, ref_caches[0], source, false, true);
                check(exact_memcmp_equal(got_next, ref_next),
                      "post-rollback continuation after verify batch matches at 0-ULP");
            }
        }
    }
    std::printf("PASS verify batch PLE full parity + rollback (W=2..4, R=2..4, resident+mapped, 0-ULP)\n");

    // 2. Row-isolated special values (qNaN, +/-Inf, subnormal 0x0001, +/-0.0, finite) across
    //    H in {2048, 2560}, nk/nq/nc in {bf16, f32}, add_residual in {false, true}, W=4, R=4.
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        constexpr int width = 4;
        constexpr int rpl = 4;
        constexpr int total_rows = width * rpl;
        for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
            auto w = make_apply_weights(h, w_dtype, 31000u + uint64_t(h) + (w_dtype == mx::float32 ? 29u : 0u));
            auto hid = random_bf16({total_rows, c}, 31100u + uint64_t(h), 1.3f);
            auto kp = random_bf16({total_rows, c}, 31110u + uint64_t(h), 1.3f);
            auto val = random_bf16({total_rows, h}, 31120u + uint64_t(h), 1.1f);
            {
                auto u16 = mx::contiguous(mx::view(hid, mx::uint16));
                mx::eval(u16);
                mx::synchronize();
                std::vector<uint16_t> raw(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
                raw[size_t(0 * rpl + 0) * c + 0] = 0x7fc0u;  // lane 0, r=0: qNaN
                raw[size_t(1 * rpl + 1) * c + 0] = 0x7f80u;  // lane 1, r=1: +Inf
                raw[size_t(1 * rpl + 1) * c + 1] = 0xff80u;  // lane 1, r=1: -Inf
                raw[size_t(2 * rpl + 2) * c + 0] = 0x0001u;  // lane 2, r=2: BF16 subnormal
                raw[size_t(2 * rpl + 2) * c + 1] = 0x8000u;  // lane 2, r=2: -0.0
                raw[size_t(2 * rpl + 2) * c + 2] = 0x0000u;  // lane 2, r=2: +0.0
                // lane 3: purely finite
                hid = mx::view(Array(raw.data(), {total_rows, c}, mx::uint16), mx::bfloat16);
                mx::eval(hid);
            }
            for (bool add_res : {false, true}) {
                std::array<PleCache, width> rc, gc;
                std::array<PleCache*, width> g_ptrs{};
                std::array<std::array<std::array<uint32_t, 2>, 4>, 4> hists{};
                for (int n = 0; n < width; ++n) {
                    for (int r = 0; r < rpl; ++r) {
                        hists[n][r] = {uint32_t(10 + n * 4 + r), uint32_t(20 + n * 4 + r)};
                    }
                    if (n != 0) {
                        auto t = random_bf16({ple_detail::conv_history, c},
                                             31150u + uint64_t(h + n), 0.4f);
                        rc[n].conv_tail = t;
                        gc[n].conv_tail = t;
                    }
                    g_ptrs[n] = &gc[n];
                }
                std::vector<Array> ref_rows;
                for (int n = 0; n < width; ++n) {
                    for (int r = 0; r < rpl; ++r) {
                        const int gr = n * rpl + r;
                        ref_rows.push_back(ple_detail::apply(
                            w, ple_prefix, mx::slice(hid, {gr, 0}, {gr + 1, c}),
                            mx::slice(kp, {gr, 0}, {gr + 1, c}),
                            mx::slice(val, {gr, 0}, {gr + 1, h}),
                            rc[n], hists[n][r], add_res));
                    }
                }
                auto ref = mx::concatenate(std::move(ref_rows), 0);
                mx::eval(ref);
                for (int n = 0; n < width; ++n) mx::eval(*rc[n].conv_tail);

                ScopedEnv on("VESPERFORGE_PLE_VERIFY_BATCH", "1");
                auto got = ple_detail::apply_verify_batch_single_pass(
                    w, ple_prefix, hid, kp, val, g_ptrs, rpl, hists, add_res,
                    [](int, int, const PleCache&) {});
                check(got.has_value(), "row-isolated special values hits verify batch kernel");
                mx::eval(*got);
                check(exact_memcmp_equal(*got, ref),
                      "row-isolated special values verify batch output memcmp==0");
                for (int n = 0; n < width; ++n) {
                    check(gc[n].conv_tail && rc[n].conv_tail &&
                              exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                          "row-isolated special values verify batch conv_tail memcmp==0");
                }
            }
        }
    }

    // 2b. 8-block qNaN buffer pool poisoning reuse for verify batch (W=4, R=4).
    {
        const int h = 2048;
        const int c = h * ple_detail::streams;
        constexpr int width = 4;
        constexpr int rpl = 4;
        constexpr int total_rows = width * rpl;
        auto w = make_apply_weights(h, mx::bfloat16, 31200u);
        auto hid = random_bf16({total_rows, c}, 31201u, 1.2f);
        auto kp = random_bf16({total_rows, c}, 31202u, 1.2f);
        auto val = random_bf16({total_rows, h}, 31203u, 1.0f);
        std::array<PleCache, width> rc, gc;
        std::array<PleCache*, width> g_ptrs{};
        std::array<std::array<std::array<uint32_t, 2>, 4>, 4> hists{};
        for (int n = 0; n < width; ++n) {
            auto t = random_bf16({ple_detail::conv_history, c}, 31210u + uint64_t(n), 0.5f);
            rc[n].conv_tail = t;
            gc[n].conv_tail = t;
            g_ptrs[n] = &gc[n];
            for (int r = 0; r < rpl; ++r) hists[n][r] = {uint32_t(n), uint32_t(r)};
        }
        std::vector<Array> ref_rows;
        for (int n = 0; n < width; ++n) {
            for (int r = 0; r < rpl; ++r) {
                const int gr = n * rpl + r;
                ref_rows.push_back(ple_detail::apply(
                    w, ple_prefix, mx::slice(hid, {gr, 0}, {gr + 1, c}),
                    mx::slice(kp, {gr, 0}, {gr + 1, c}),
                    mx::slice(val, {gr, 0}, {gr + 1, h}),
                    rc[n], hists[n][r], true));
            }
        }
        auto ref = mx::concatenate(std::move(ref_rows), 0);
        mx::eval(ref);
        for (int n = 0; n < width; ++n) mx::eval(*rc[n].conv_tail);
        mx::synchronize();

        mx::clear_cache();
        std::unordered_set<const void*> poisoned;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            std::vector<Array> pool;
            for (int i = 0; i < 8; ++i) {
                pool.push_back(mx::view(mx::full({total_rows, c}, qnan_scalar, mx::uint16), mx::bfloat16));
                pool.push_back(mx::view(mx::full({ple_detail::conv_history + rpl - 1, c}, qnan_scalar,
                                                 mx::uint16),
                                        mx::bfloat16));
            }
            mx::eval(pool);
            mx::synchronize();
            for (const auto& arr : pool) {
                poisoned.insert(arr.data<void>());
            }
        }

        ScopedEnv on("VESPERFORGE_PLE_VERIFY_BATCH", "1");
        auto got = ple_detail::apply_verify_batch_single_pass(
            w, ple_prefix, hid, kp, val, g_ptrs, rpl, hists, true,
            [](int, int, const PleCache&) {});
        check(got.has_value(), "qNaN pool test hits verify batch kernel");
        mx::eval(*got);
        for (int n = 0; n < width; ++n) mx::eval(*gc[n].conv_tail);
        mx::synchronize();
        check(poisoned.contains(got->data<void>()),
              "verify batch output reused 8-block poisoned qNaN pool buffer");
        check(exact_memcmp_equal(*got, ref), "verify batch qNaN poisoned output memcmp==0");
        for (int n = 0; n < width; ++n) {
            check(exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                  "verify batch qNaN poisoned conv_tail memcmp==0");
        }
    }
    std::printf("PASS verify batch PLE row-isolated qNaN/Inf/subnormal + 8-block qNaN pool (0-ULP)\n");

    // 3. True 4B 1D slice view (offset == 4u && uintptr_t % 16u == 4u) hits verify batch safely at 0-ULP.
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        constexpr int width = 3;
        constexpr int rpl = 4;
        constexpr int total_rows = width * rpl;
        auto w = make_apply_weights(h, mx::bfloat16, 31300u);
        auto raw_h = random_bf16({total_rows * c + 2}, 31301u, 1.0f);
        auto raw_k = random_bf16({total_rows * c + 2}, 31302u, 1.0f);
        auto raw_v = random_bf16({total_rows * h + 2}, 31303u, 1.0f);
        auto hid_4b = mx::reshape(mx::slice(raw_h, {2}, {total_rows * c + 2}), {total_rows, c});
        auto kp_4b = mx::reshape(mx::slice(raw_k, {2}, {total_rows * c + 2}), {total_rows, c});
        auto val_4b = mx::reshape(mx::slice(raw_v, {2}, {total_rows * h + 2}), {total_rows, h});
        mx::eval(hid_4b, kp_4b, val_4b);
        const size_t byte_offset =
            static_cast<size_t>(reinterpret_cast<const uint8_t*>(hid_4b.data<void>()) -
                                reinterpret_cast<const uint8_t*>(raw_h.data<void>()));
        check(byte_offset == 4u && (reinterpret_cast<uintptr_t>(hid_4b.data<void>()) % 16u) == 4u,
              "true 4B 1D slice has offset==4u && uintptr_t%16u==4u");

        std::array<PleCache, width> rc, gc;
        std::array<PleCache*, width> g_ptrs{};
        std::array<std::array<std::array<uint32_t, 2>, 4>, 4> hists{};
        for (int n = 0; n < width; ++n) {
            auto raw_t = random_bf16({ple_detail::conv_history * c + 2}, 31310u + uint64_t(n), 0.4f);
            auto t_4b = mx::reshape(mx::slice(raw_t, {2}, {ple_detail::conv_history * c + 2}),
                                    {ple_detail::conv_history, c});
            mx::eval(t_4b);
            check((reinterpret_cast<uintptr_t>(t_4b.data<void>()) % 16u) == 4u,
                  "4B 1D slice conv_tail has uintptr_t%16u==4u");
            rc[n].conv_tail = t_4b;
            gc[n].conv_tail = t_4b;
            g_ptrs[n] = &gc[n];
            for (int r = 0; r < rpl; ++r) hists[n][r] = {uint32_t(10 + n), uint32_t(20 + r)};
        }

        std::vector<Array> ref_rows;
        for (int n = 0; n < width; ++n) {
            for (int r = 0; r < rpl; ++r) {
                const int gr = n * rpl + r;
                ref_rows.push_back(ple_detail::apply(
                    w, ple_prefix, mx::slice(hid_4b, {gr, 0}, {gr + 1, c}),
                    mx::slice(kp_4b, {gr, 0}, {gr + 1, c}),
                    mx::slice(val_4b, {gr, 0}, {gr + 1, h}),
                    rc[n], hists[n][r], true));
            }
        }
        auto ref = mx::concatenate(std::move(ref_rows), 0);
        mx::eval(ref);

        ScopedEnv on("VESPERFORGE_PLE_VERIFY_BATCH", "1");
        const uint64_t va_before = ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed);
        auto got = ple_detail::apply_verify_batch_single_pass(
            w, ple_prefix, hid_4b, kp_4b, val_4b, g_ptrs, rpl, hists, true,
            [](int, int, const PleCache&) {});
        check(got.has_value(), "4B-offset 1D slice hits apply_verify_batch_single_pass");
        mx::eval(*got);
        check(ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed) == va_before + 1,
              "4B-offset 1D slice increments verify_batch_single_pass_calls");
        check(exact_memcmp_equal(*got, ref), "4B-offset 1D slice verify batch output memcmp==0");
        for (int n = 0; n < width; ++n) {
            check(exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                  "4B-offset 1D slice verify batch conv_tail memcmp==0");
        }
    }
    std::printf("PASS verify batch PLE 4B 1D slice view (offset==4u && ptr%%16==4u, 0-ULP)\n");

    // 4. Negative guards: ENV=0, CPU device, prewarm qualification, invalid dtype, aliased cache, bad R/W.
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        auto w = make_apply_weights(h, mx::bfloat16, 31400u);
        auto hid = random_bf16({4, c}, 31401u);
        auto kp = random_bf16({4, c}, 31402u);
        auto val = random_bf16({4, h}, 31403u);
        std::array<PleCache, 2> caches;
        std::array<PleCache*, 2> ptrs{&caches[0], &caches[1]};
        std::array<std::array<std::array<uint32_t, 2>, 4>, 4> hists{};

        // 4a. Prewarm qualification succeeds for both H=2048/2560 and bf16/f32 without touching telemetry.
        {
            const uint64_t va_before = ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed);
            check(ple_detail::verify_batch_single_pass_qualified(2048, mx::bfloat16),
                  "prewarm verify_batch_single_pass_qualified(2048, bf16)");
            check(ple_detail::verify_batch_single_pass_qualified(2048, mx::float32),
                  "prewarm verify_batch_single_pass_qualified(2048, f32)");
            check(ple_detail::verify_batch_single_pass_qualified(2560, mx::bfloat16),
                  "prewarm verify_batch_single_pass_qualified(2560, bf16)");
            check(ple_detail::verify_batch_single_pass_qualified(2560, mx::float32),
                  "prewarm verify_batch_single_pass_qualified(2560, f32)");
            check(ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed) == va_before,
                  "prewarm qualification does not increment verify_batch_single_pass_calls");
        }

        // 4b. VESPERFORGE_PLE_VERIFY_BATCH=0 disables verify batch.
        {
            ScopedEnv off("VESPERFORGE_PLE_VERIFY_BATCH", "0");
            const uint64_t va_before = ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed);
            auto res = ple_detail::apply_verify_batch_single_pass(
                w, ple_prefix, hid, kp, val, ptrs, 2, hists, true, [](int, int, const PleCache&) {});
            check(!res.has_value() &&
                      ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed) == va_before,
                  "VESPERFORGE_PLE_VERIFY_BATCH=0 skips verify batch kernel");
        }

        // 4c. ScopedDefaultDevice(cpu) skips verify batch.
        {
            ScopedDefaultDevice cpu_guard(mx::Device::cpu);
            const uint64_t va_before = ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed);
            auto res = ple_detail::apply_verify_batch_single_pass(
                w, ple_prefix, hid, kp, val, ptrs, 2, hists, true, [](int, int, const PleCache&) {});
            check(!res.has_value() &&
                      ple_detail::verify_batch_single_pass_calls.load(std::memory_order_relaxed) == va_before,
                  "ScopedDefaultDevice(cpu) skips verify batch kernel");
        }

        // 4d. float32 hidden, aliased PleCache*, and out-of-range R rejected.
        {
            auto hid_f32 = mx::astype(hid, mx::float32);
            mx::eval(hid_f32);
            check(!ple_detail::apply_verify_batch_single_pass(
                       w, ple_prefix, hid_f32, kp, val, ptrs, 2, hists, true,
                       [](int, int, const PleCache&) {})
                       .has_value(),
                  "float32 hidden skips verify batch kernel");
            std::array<PleCache*, 2> alias_ptrs{&caches[0], &caches[0]};
            check(!ple_detail::apply_verify_batch_single_pass(
                       w, ple_prefix, hid, kp, val, alias_ptrs, 2, hists, true,
                       [](int, int, const PleCache&) {})
                       .has_value(),
                  "aliased PleCache* rejected by verify batch kernel");
            check(!ple_detail::apply_verify_batch_single_pass(
                       w, ple_prefix, hid, kp, val, ptrs, 1, hists, true,
                       [](int, int, const PleCache&) {})
                       .has_value(),
                  "R=1 rejected by verify batch kernel");
        }
    }
    std::printf("PASS verify batch PLE negative guards (ENV=0, CPU, prewarm, f32, alias, bad R)\n");
}

void run_bench_verify() {
    constexpr int layers = 48;
    constexpr uint32_t eos = 248044;
    constexpr int h = ple_detail::hidden_size;
    constexpr int c = ple_detail::channels;

    Weights w;
    const std::string layer0 = "language_model.model.layers.0";
    const std::string ple_prefix = layer0 + ".ple.";
    populate_ple_weights(w, layer0, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 40001);

    for (int l = 1; l < layers; ++l) {
        const std::string lp = "language_model.model.layers." + std::to_string(l) + ".ple.";
        w.tensors.insert_or_assign(lp + "norm_key.weight", random_bf16({c}, 41000u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "norm_query.weight", random_bf16({c}, 41001u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "norm_conv.weight", random_bf16({c}, 41002u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "conv1d.weight", random_bf16({c, 4, 1}, 41003u + uint64_t(l) * 4));
    }

    std::printf("\n== Benchmark: 48L H=2560 Verify PLE (prepare + apply + marks + residual) 8-round ABBA ==\n");
    for (int rpl : {2, 4}) {
        for (int width : {2, 3, 4}) {
            const int total_rows = width * rpl;
            auto x_init = random_bf16({total_rows, c}, 42000u + uint64_t(width * 10 + rpl), 1.0f);
            auto keys = random_bf16({total_rows, c}, 42010u + uint64_t(width * 10 + rpl), 1.0f);
            auto vals = random_bf16({total_rows, h}, 42020u + uint64_t(width * 10 + rpl), 1.0f);
            std::vector<uint32_t> toks(static_cast<size_t>(total_rows));
            for (int i = 0; i < total_rows; ++i) toks[static_cast<size_t>(i)] = static_cast<uint32_t>(101 + i * 13);

            std::vector<std::array<PleCache, 4>> caches_a(layers), caches_b(layers);
            for (int l = 0; l < layers; ++l) {
                for (int n = 0; n < width; ++n) {
                    auto tail = random_bf16({ple_detail::conv_history, c},
                                            43000u + uint64_t(l * 8 + n), 0.4f);
                    caches_a[l][n].conv_tail = tail;
                    caches_b[l][n].conv_tail = tail;
                }
            }

            auto run_48l = [&](bool batched, std::vector<std::array<PleCache, 4>>& caches) {
                setenv("VESPERFORGE_PLE_VERIFY_BATCH", batched ? "1" : "0", 1);
                std::vector<Array> evals;
                evals.reserve(layers * 2);
                std::vector<tx::PleMark> marks(static_cast<size_t>(layers * width * (rpl - 1)));
                Array last_out(0.0f);
                for (int l = 0; l < layers; ++l) {
                    const std::string lp = "language_model.model.layers." + std::to_string(l) + ".ple.";
                    std::array<PleCache*, 4> ptrs{};
                    for (int n = 0; n < width; ++n) ptrs[n] = &caches[l][n];
                    if (batched) {
                        auto bstep = ple_detail::prepare_verify_batch(
                            w, ple_prefix, toks, rpl, eos,
                            std::span<PleCache* const>(ptrs.data(), width), {});
                        auto fused = ple_detail::apply_verify_batch_single_pass(
                            w, lp, x_init, keys, vals,
                            std::span<PleCache* const>(ptrs.data(), width), rpl,
                            bstep->token_histories, true,
                            [&](int lane, int r, const PleCache& cache) {
                                marks[static_cast<size_t>((l * width + lane) * (rpl - 1) + r)] =
                                    tx::capture(cache);
                            });
                        evals.push_back(std::move(bstep->embedded));
                        last_out = std::move(*fused);
                        evals.push_back(last_out);
                    } else {
                        std::array<std::array<std::array<uint32_t, 2>, 4>, 4> hists{};
                        std::vector<Array> embs;
                        embs.reserve(static_cast<size_t>(width * (rpl / 2)));
                        for (int n = 0; n < width; ++n) {
                            const auto saved = caches[l][n].token_history;
                            for (int r = 0; r < rpl; r += 2) {
                                auto both = ple_detail::prepare(
                                    w, ple_prefix, {&toks[size_t(n * rpl + r)], 2}, eos,
                                    caches[l][n], {}, true);
                                hists[n][r] = {caches[l][n].token_history[1], toks[size_t(n * rpl + r)]};
                                hists[n][r + 1] = both.token_history;
                                caches[l][n].token_history = both.token_history;
                                embs.push_back(std::move(both.embedded));
                            }
                            caches[l][n].token_history = saved;
                        }
                        evals.push_back(embs.size() == 1 ? std::move(embs.front())
                                                         : mx::concatenate(std::move(embs), 0));
                        std::vector<Array> outs;
                        outs.reserve(static_cast<size_t>(total_rows));
                        for (int n = 0; n < width; ++n) {
                            for (int r = 0; r < rpl; ++r) {
                                const int gr = n * rpl + r;
                                outs.push_back(ple_detail::apply(
                                    w, lp, mx::slice(x_init, {gr, 0}, {gr + 1, c}),
                                    mx::slice(keys, {gr, 0}, {gr + 1, c}),
                                    mx::slice(vals, {gr, 0}, {gr + 1, h}),
                                    caches[l][n], hists[n][r], false));
                                if (r + 1 < rpl) {
                                    marks[static_cast<size_t>((l * width + n) * (rpl - 1) + r)] =
                                        tx::capture(caches[l][n]);
                                }
                            }
                        }
                        last_out = x_init + mx::concatenate(std::move(outs), 0);
                        evals.push_back(last_out);
                    }
                }
                mx::eval(evals);
                mx::synchronize();
                return last_out;
            };

            // Warmup & 0-ULP check.
            {
                auto warm_a = run_48l(false, caches_a);
                auto warm_b = run_48l(true, caches_b);
                check(exact_memcmp_equal(warm_b, warm_a), "bench 48L verify 0-ULP parity");
            }
            mx::synchronize();
            mx::reset_peak_memory();
            (void)run_48l(false, caches_a);
            const size_t peak_a = mx::get_peak_memory();
            mx::synchronize();
            mx::reset_peak_memory();
            (void)run_48l(true, caches_b);
            const size_t peak_b = mx::get_peak_memory();

            auto time_ms = [&](bool batched, std::vector<std::array<PleCache, 4>>& caches) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)run_48l(batched, caches);
                return std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            };

            std::vector<double> a_ms, b_ms;
            for (int r = 0; r < 8; ++r) {
                a_ms.push_back(time_ms(false, caches_a));
                b_ms.push_back(time_ms(true, caches_b));
                b_ms.push_back(time_ms(true, caches_b));
                a_ms.push_back(time_ms(false, caches_a));
            }
            auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
            };
            const double med_a = median(a_ms);
            const double med_b = median(b_ms);
            const double gain_pct = (med_a - med_b) / med_a * 100.0;
            const double speedup = med_a / med_b;
            std::printf("  W=%d R=%d 48L verify PLE: base=%.3f ms, batch=%.3f ms, saved=%.3f ms (%+.2f%%, %.2fx), peak_delta=%lld B (base=%.2f MiB, batch=%.2f MiB)\n",
                        width, rpl, med_a, med_b, med_a - med_b, gain_pct, speedup,
                        static_cast<long long>(peak_b) - static_cast<long long>(peak_a),
                        double(peak_a) / (1024.0 * 1024.0), double(peak_b) / (1024.0 * 1024.0));
        }
    }
    unsetenv("VESPERFORGE_PLE_VERIFY_BATCH");
}

void run_bench_batch() {
    constexpr int layers = 40;
    constexpr uint32_t eos = 248044;
    constexpr int h = ple_detail::hidden_size;
    constexpr int c = ple_detail::channels;

    Weights w;
    const std::string layer0 = "language_model.model.layers.0";
    const std::string ple_prefix = layer0 + ".ple.";
    populate_ple_weights(w, layer0, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 20001);

    // Pre-generate 40 layers of lightweight norm/conv weights sharing the same shard table.
    for (int l = 1; l < layers; ++l) {
        const std::string lp = "language_model.model.layers." + std::to_string(l) + ".ple.";
        w.tensors.insert_or_assign(lp + "norm_key.weight", random_bf16({c}, 21000u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "norm_query.weight", random_bf16({c}, 21001u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "norm_conv.weight", random_bf16({c}, 21002u + uint64_t(l) * 4));
        w.tensors.insert_or_assign(lp + "conv1d.weight", random_bf16({c, 4, 1}, 21003u + uint64_t(l) * 4));
    }

    std::printf("\n== Benchmark: 40L H=2560 ple_project (prepare + apply isolated & full) 8-round ABBA ==\n");
    for (int width : {1, 2, 3, 4}) {
        auto x = random_bf16({width, c}, 22000u + uint64_t(width), 1.0f);
        auto keys = random_bf16({width, c}, 22010u + uint64_t(width), 1.0f);
        auto vals = random_bf16({width, h}, 22020u + uint64_t(width), 1.0f);
        std::array<uint32_t, 4> toks{101u, 202u, 303u, 404u};

        std::vector<std::array<PleCache, 4>> caches_a(layers), caches_b(layers);
        for (int l = 0; l < layers; ++l) {
            for (int n = 0; n < width; ++n) {
                auto tail = random_bf16({ple_detail::conv_history, c}, 23000u + uint64_t(l * 8 + n), 0.4f);
                caches_a[l][n].conv_tail = tail;
                caches_b[l][n].conv_tail = tail;
            }
        }

        auto run_prepare_apply_40l = [&](bool batched, std::vector<std::array<PleCache, 4>>& caches) {
            setenv("VESPERFORGE_PLE_BATCH_SINGLE_PASS", batched ? "1" : "0", 1);
            std::vector<Array> evals;
            evals.reserve(layers * 2);
            Array last_out(0.0f);
            for (int l = 0; l < layers; ++l) {
                const std::string lp = "language_model.model.layers." + std::to_string(l) + ".ple.";
                std::array<PleCache*, 4> ptrs{};
                for (int n = 0; n < width; ++n) {
                    ptrs[n] = &caches[l][n];
                }
                if (batched && width >= 2) {
                    auto bstep = ple_detail::prepare_batch(
                        w, ple_prefix, {toks.data(), static_cast<size_t>(width)}, eos,
                        {ptrs.data(), static_cast<size_t>(width)}, {});
                    auto fused = ple_detail::apply_batch_single_pass(
                        w, lp, x, keys, vals, {ptrs.data(), static_cast<size_t>(width)},
                        {bstep->token_histories.data(), static_cast<size_t>(width)}, false);
                    evals.push_back(std::move(bstep->embedded));
                    last_out = std::move(*fused);
                    evals.push_back(last_out);
                } else {
                    std::array<ple_detail::Step, 4> steps{
                        ple_detail::Step{Array(0.0f), {}}, ple_detail::Step{Array(0.0f), {}},
                        ple_detail::Step{Array(0.0f), {}}, ple_detail::Step{Array(0.0f), {}},
                    };
                    std::vector<Array> embs;
                    embs.reserve(static_cast<size_t>(width));
                    for (int n = 0; n < width; ++n) {
                        steps[n] = ple_detail::prepare(w, ple_prefix, {&toks[n], 1}, eos,
                                                       caches[l][n], {}, true);
                        embs.push_back(steps[n].embedded);
                    }
                    auto emb = mx::concatenate(std::move(embs), 0);
                    evals.push_back(std::move(emb));
                    std::vector<Array> outs;
                    outs.reserve(static_cast<size_t>(width));
                    for (int n = 0; n < width; ++n) {
                        outs.push_back(ple_detail::apply(
                            w, lp, mx::slice(x, {n, 0}, {n + 1, c}),
                            mx::slice(keys, {n, 0}, {n + 1, c}),
                            mx::slice(vals, {n, 0}, {n + 1, h}),
                            caches[l][n], steps[n].token_history, false));
                    }
                    last_out = mx::concatenate(std::move(outs), 0);
                    evals.push_back(last_out);
                }
            }
            mx::eval(evals);
            mx::synchronize();
            return last_out;
        };

        // Warmup & 0-ULP check.
        {
            auto warm_a = run_prepare_apply_40l(false, caches_a);
            auto warm_b = run_prepare_apply_40l(true, caches_b);
            check(exact_memcmp_equal(warm_b, warm_a), "bench 40L 0-ULP parity");
        }
        mx::synchronize();
        const size_t mem_a = mx::get_active_memory();
        {
            (void)run_prepare_apply_40l(true, caches_b);
        }
        mx::synchronize();
        const size_t mem_b = mx::get_active_memory();

        auto time_ms = [&](bool batched, std::vector<std::array<PleCache, 4>>& caches) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)run_prepare_apply_40l(batched, caches);
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        };

        // 8-round ABBA (16 A + 16 B samples).
        std::vector<double> a_ms, b_ms;
        for (int r = 0; r < 8; ++r) {
            a_ms.push_back(time_ms(false, caches_a));
            b_ms.push_back(time_ms(true, caches_b));
            b_ms.push_back(time_ms(true, caches_b));
            a_ms.push_back(time_ms(false, caches_a));
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        };
        const double med_a = median(a_ms);
        const double med_b = median(b_ms);
        const double gain_pct = (med_a - med_b) / med_a * 100.0;
        const double speedup = med_a / med_b;
        std::printf("  W=%d 40L prepare+apply: base=%.3f ms, batch=%.3f ms, saved=%.3f ms (%+.2f%%, %.2fx), active_mem_delta=%lld B\n",
                    width, med_a, med_b, med_a - med_b, gain_pct, speedup,
                    static_cast<long long>(mem_b) - static_cast<long long>(mem_a));
    }
    unsetenv("VESPERFORGE_PLE_BATCH_SINGLE_PASS");
}

void test_cohort_ple_parity_and_guards() {
    struct ScopedEnv {
        std::string key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* old = std::getenv(k)) prev = std::string(old);
            setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (prev) setenv(key.c_str(), prev->c_str(), 1);
            else unsetenv(key.c_str());
        }
    };
    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDefaultDevice() { mx::set_default_device(prev); }
    };

    const std::string layer = "language_model.model.layers.0";
    const std::string ple_prefix = layer + ".ple.";
    constexpr uint32_t eos = 248044;

    auto make_apply_weights = [&](int h, mx::Dtype w_dtype, uint64_t seed) {
        const int c = h * ple_detail::streams;
        Weights w;
        auto mk = [&](mx::Shape s, uint64_t sd, mx::Dtype dt) {
            auto a = mx::astype(mx::random::normal(s, mx::float32, 0.0f, 0.25f, mx::random::key(sd)), dt);
            mx::eval(a);
            return a;
        };
        w.tensors.insert_or_assign(ple_prefix + "norm_key.weight", mk({c}, seed + 1, w_dtype));
        w.tensors.insert_or_assign(ple_prefix + "norm_query.weight", mk({c}, seed + 2, w_dtype));
        w.tensors.insert_or_assign(ple_prefix + "norm_conv.weight", mk({c}, seed + 3, w_dtype));
        w.tensors.insert_or_assign(ple_prefix + "conv1d.weight", mk({c, 4, 1}, seed + 4, mx::bfloat16));
        return w;
    };

    // 1. Heterogeneous lane lengths {1, 19, 64, 129} across W in {2, 3, 4}, H in {2048, 2560},
    //    norm weight dtypes {bf16, f32}, mixed empty/non-empty histories, both add_residual flags,
    //    plus second-chunk continuation consuming zero-copy sliced conv_tail.
    const std::array<int, 4> het_rows{1, 19, 64, 129};
    for (int h : {2048, 2560}) {
        const int c = h * ple_detail::streams;
        for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
            auto w = make_apply_weights(h, w_dtype, 51000u + uint64_t(h) + (w_dtype == mx::float32 ? 31u : 0u));
            for (int width : {2, 3, 4}) {
                int total_rows = 0;
                for (int n = 0; n < width; ++n) total_rows += het_rows[static_cast<size_t>(n)];
                for (bool add_res : {false, true}) {
                    std::array<PleCache, 4> rc, gc;
                    std::array<PleCache*, 4> g_ptrs{};
                    std::array<std::array<uint32_t, 2>, 4> hists{};
                    for (int n = 0; n < width; ++n) {
                        // Mixed has_hist = {false, true, false, true}
                        if (n % 2 == 1) {
                            auto tail = random_bf16({ple_detail::conv_history, c},
                                                    51100u + uint64_t(h + width * 16 + n), 0.4f);
                            rc[n].conv_tail = tail;
                            gc[n].conv_tail = tail;
                        }
                        g_ptrs[n] = &gc[n];
                        hists[n] = {uint32_t(100 + n), uint32_t(200 + n)};
                    }

                    for (int chunk = 0; chunk < 2; ++chunk) {
                        const uint64_t cseed = 51200u + uint64_t(h + width * 32 + chunk * 97 + (add_res ? 7 : 0));
                        auto hid = random_bf16({total_rows, c}, cseed + 1, 1.0f);
                        auto kp = random_bf16({total_rows, c}, cseed + 2, 1.0f);
                        auto val = random_bf16({total_rows, h}, cseed + 3, 1.0f);

                        std::vector<Array> ref_parts;
                        int off = 0;
                        for (int n = 0; n < width; ++n) {
                            const int nr = het_rows[static_cast<size_t>(n)];
                            ref_parts.push_back(ple_detail::apply(
                                w, ple_prefix,
                                mx::slice(hid, {off, 0}, {off + nr, c}),
                                mx::slice(kp, {off, 0}, {off + nr, c}),
                                mx::slice(val, {off, 0}, {off + nr, h}),
                                rc[n], hists[n], false));
                            off += nr;
                        }
                        auto ref = add_res ? (hid + mx::concatenate(std::move(ref_parts), 0))
                                           : mx::concatenate(std::move(ref_parts), 0);
                        mx::eval(ref);

                        ScopedEnv on("VESPERFORGE_FLASH_PLE_COHORT", "1");
                        const uint64_t calls_before = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
                        auto got = ple_detail::apply_cohort_fused(
                            w, ple_prefix, hid, kp, val,
                            std::span<const int>(het_rows.data(), static_cast<size_t>(width)),
                            std::span<PleCache* const>(g_ptrs.data(), static_cast<size_t>(width)),
                            std::span<const std::array<uint32_t, 2>>(hists.data(), static_cast<size_t>(width)),
                            add_res);
                        check(got.has_value(), "apply_cohort_fused hits on heterogeneous grid");
                        check(ple_detail::cohort_fused_calls.load(std::memory_order_relaxed) == calls_before + 1,
                              "apply_cohort_fused increments cohort_fused_calls");
                        check(exact_memcmp_equal(*got, ref), "apply_cohort_fused output memcmp==0");
                        for (int n = 0; n < width; ++n) {
                            check(gc[n].conv_tail && rc[n].conv_tail &&
                                      exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                                  "apply_cohort_fused conv_tail memcmp==0");
                            check(gc[n].token_history == rc[n].token_history,
                                  "apply_cohort_fused token_history");
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS cohort PLE heterogeneous grid W=2..4 H=2048/2560 bf16/f32 2-chunk (0-ULP)\n");

    // 2. prepare_cohort parity for both resident weights and MappedSource streamed weights.
    {
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 52000u);
        std::array<std::vector<uint32_t>, 4> tok_vecs = {{
            {101u},
            {202u, eos, 303u, 404u, 505u},
            {606u, 707u, 808u, 909u, 1010u, 1111u, 1212u, 1313u, 1414u, 1515u},
            {eos, eos, 1616u, 1717u},
        }};
        std::array<std::span<const uint32_t>, 4> spans{};
        std::array<PleCache, 4> rc, gc;
        std::array<PleCache*, 4> g_ptrs{};
        for (int n = 0; n < 4; ++n) {
            spans[n] = tok_vecs[n];
            g_ptrs[n] = &gc[n];
        }
        std::vector<Array> ref_embs;
        for (int n = 0; n < 4; ++n) {
            auto s = ple_detail::prepare(w, ple_prefix, spans[n], eos, rc[n], {}, false);
            rc[n].token_history = s.token_history;
            ref_embs.push_back(std::move(s.embedded));
        }
        auto ref_emb = mx::concatenate(std::move(ref_embs), 0);
        auto got_step = ple_detail::prepare_cohort(w, ple_prefix, spans, eos, g_ptrs, {});
        check(got_step.has_value(), "prepare_cohort resident succeeds");
        check(exact_memcmp_equal(got_step->embedded, ref_emb), "prepare_cohort resident memcmp==0");
        for (int n = 0; n < 4; ++n) {
            check(got_step->token_histories[n] == rc[n].token_history,
                  "prepare_cohort resident token_history");
        }

        // Streamed MappedSource parity (both f16_scales=true and false).
        for (bool f16_s : {false, true}) {
            Weights ws;
            StreamedLayer sl;
            add_streamed_layer(ws, sl, layer, 160, 32, 4, f16_s, f16_s ? 52101u : 52102u);
            std::array<PleCache, 4> src_rc, src_gc;
            std::array<PleCache*, 4> src_ptrs{};
            for (int n = 0; n < 4; ++n) src_ptrs[n] = &src_gc[n];
            std::vector<Array> sref_embs;
            for (int n = 0; n < 4; ++n) {
                auto s = ple_detail::prepare(ws, ple_prefix, spans[n], eos, src_rc[n], sl.source, false);
                src_rc[n].token_history = s.token_history;
                sref_embs.push_back(std::move(s.embedded));
            }
            auto sref = mx::concatenate(std::move(sref_embs), 0);
            auto sgot = ple_detail::prepare_cohort(ws, ple_prefix, spans, eos, src_ptrs, sl.source);
            check(sgot.has_value(), "prepare_cohort mapped succeeds");
            check(exact_memcmp_equal(sgot->embedded, sref), "prepare_cohort mapped memcmp==0");
            for (int n = 0; n < 4; ++n) {
                check(sgot->token_histories[n] == src_rc[n].token_history,
                      "prepare_cohort mapped token_history");
            }
        }
    }
    std::printf("PASS prepare_cohort resident + MappedSource parity (0-ULP)\n");

    // 3. True 4B 1D flat slice (offset == 4u && uintptr_t % 16 == 4u) for hidden, key_proj,
    //    values, and conv_tails.
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        const std::array<int, 4> rows{1, 19, 64, 129};
        const int total_rows = 1 + 19 + 64 + 129;
        auto w = make_apply_weights(h, mx::bfloat16, 53000u);

        auto raw_h = random_bf16({total_rows * c + 2}, 53001u, 1.0f);
        auto raw_k = random_bf16({total_rows * c + 2}, 53002u, 1.0f);
        auto raw_v = random_bf16({total_rows * h + 2}, 53003u, 1.0f);
        auto hid_4b = mx::reshape(mx::slice(raw_h, {2}, {total_rows * c + 2}), {total_rows, c});
        auto kp_4b = mx::reshape(mx::slice(raw_k, {2}, {total_rows * c + 2}), {total_rows, c});
        auto val_4b = mx::reshape(mx::slice(raw_v, {2}, {total_rows * h + 2}), {total_rows, h});
        mx::eval(hid_4b, kp_4b, val_4b);
        const size_t byte_off =
            static_cast<size_t>(reinterpret_cast<const uint8_t*>(hid_4b.data<void>()) -
                                reinterpret_cast<const uint8_t*>(raw_h.data<void>()));
        check(byte_off == 4u && (reinterpret_cast<uintptr_t>(hid_4b.data<void>()) % 16u) == 4u,
              "cohort 4B 1D slice has offset==4u && ptr%16==4u");

        std::array<PleCache, 4> rc, gc;
        std::array<PleCache*, 4> g_ptrs{};
        std::array<std::array<uint32_t, 2>, 4> hists{};
        for (int n = 0; n < 4; ++n) {
            auto raw_t = random_bf16({ple_detail::conv_history * c + 2}, 53010u + uint64_t(n), 0.4f);
            auto t_4b = mx::reshape(mx::slice(raw_t, {2}, {ple_detail::conv_history * c + 2}),
                                    {ple_detail::conv_history, c});
            mx::eval(t_4b);
            check((reinterpret_cast<uintptr_t>(t_4b.data<void>()) % 16u) == 4u,
                  "cohort 4B 1D slice conv_tail has ptr%16==4u");
            rc[n].conv_tail = t_4b;
            gc[n].conv_tail = t_4b;
            g_ptrs[n] = &gc[n];
            hists[n] = {uint32_t(10 + n), uint32_t(20 + n)};
        }

        std::vector<Array> ref_parts;
        int off = 0;
        for (int n = 0; n < 4; ++n) {
            ref_parts.push_back(ple_detail::apply(
                w, ple_prefix,
                mx::slice(hid_4b, {off, 0}, {off + rows[static_cast<size_t>(n)], c}),
                mx::slice(kp_4b, {off, 0}, {off + rows[static_cast<size_t>(n)], c}),
                mx::slice(val_4b, {off, 0}, {off + rows[static_cast<size_t>(n)], h}),
                rc[n], hists[n], false));
            off += rows[static_cast<size_t>(n)];
        }
        auto ref = hid_4b + mx::concatenate(std::move(ref_parts), 0);
        mx::eval(ref);

        ScopedEnv on("VESPERFORGE_FLASH_PLE_COHORT", "1");
        auto got = ple_detail::apply_cohort_fused(w, ple_prefix, hid_4b, kp_4b, val_4b,
                                                  rows, g_ptrs, hists, true);
        check(got.has_value(), "4B 1D slice hits apply_cohort_fused");
        check(exact_memcmp_equal(*got, ref), "4B 1D slice cohort output memcmp==0");
        for (int n = 0; n < 4; ++n) {
            check(exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                  "4B 1D slice cohort conv_tail memcmp==0");
        }
    }
    std::printf("PASS cohort PLE 4B 1D slice view (offset==4u && ptr%%16==4u, 0-ULP)\n");

    // 4. Cross-lane qNaN / +/-Inf / -0.0f / subnormal isolation in Lane 1.
    //    Lane 0 has has_hist=false (exercises dummy normed binding) while Lane 1 has qNaN/Inf
    //    in both hidden and conv_tail.
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        const std::array<int, 4> rows{5, 13, 21, 17};
        const int total_rows = 5 + 13 + 21 + 17;
        auto w = make_apply_weights(h, mx::bfloat16, 54000u);
        auto hid_clean = random_bf16({total_rows, c}, 54001u, 1.0f);
        auto kp_clean = random_bf16({total_rows, c}, 54002u, 1.0f);
        auto val_clean = random_bf16({total_rows, h}, 54003u, 1.0f);

        // Poison Lane 1 rows [5, 18) in hidden and Lane 1 conv_tail.
        auto hid_poison = mx::contiguous(hid_clean);
        mx::eval(hid_poison);
        {
            auto* hp = hid_poison.data<uint16_t>();
            const std::array<uint16_t, 5> specials{0x7fc0u, 0x7f80u, 0xff80u, 0x8000u, 0x0001u};
            for (int r = 5; r < 18; ++r) {
                for (int col = 0; col < c; ++col) {
                    hp[static_cast<size_t>(r) * static_cast<size_t>(c) + static_cast<size_t>(col)] =
                        specials[static_cast<size_t>((r + col) % 5)];
                }
            }
        }
        auto tail1_poison = random_bf16({ple_detail::conv_history, c}, 54011u, 0.4f);
        mx::eval(tail1_poison);
        {
            auto* tp = tail1_poison.data<uint16_t>();
            for (size_t idx = 0; idx < static_cast<size_t>(ple_detail::conv_history) * static_cast<size_t>(c); ++idx) {
                tp[idx] = (idx % 2 == 0) ? uint16_t{0x7fc0u} : uint16_t{0x7f80u};
            }
        }

        std::array<PleCache, 4> clean_c, poison_c;
        std::array<PleCache*, 4> clean_ptrs{}, poison_ptrs{};
        std::array<std::array<uint32_t, 2>, 4> hists{};
        for (int n = 0; n < 4; ++n) {
            // Lane 0: empty history; Lanes 1..3: non-empty histories.
            if (n >= 1) {
                auto tail = random_bf16({ple_detail::conv_history, c}, 54020u + uint64_t(n), 0.4f);
                clean_c[n].conv_tail = tail;
                poison_c[n].conv_tail = (n == 1) ? tail1_poison : tail;
            }
            clean_ptrs[n] = &clean_c[n];
            poison_ptrs[n] = &poison_c[n];
            hists[n] = {uint32_t(30 + n), uint32_t(40 + n)};
        }

        ScopedEnv on("VESPERFORGE_FLASH_PLE_COHORT", "1");
        auto out_clean = ple_detail::apply_cohort_fused(
            w, ple_prefix, hid_clean, kp_clean, val_clean, rows, clean_ptrs, hists, true);
        auto out_poison = ple_detail::apply_cohort_fused(
            w, ple_prefix, hid_poison, kp_clean, val_clean, rows, poison_ptrs, hists, true);
        check(out_clean.has_value() && out_poison.has_value(), "qNaN isolation hits cohort kernel");
        int off = 0;
        for (int n = 0; n < 4; ++n) {
            const int nr = rows[static_cast<size_t>(n)];
            if (n != 1) {
                auto lc = mx::slice(*out_clean, {off, 0}, {off + nr, c});
                auto lp = mx::slice(*out_poison, {off, 0}, {off + nr, c});
                check(exact_memcmp_equal(lp, lc), "Lane 1 qNaN/Inf does not contaminate neighbor out_x");
                check(exact_memcmp_equal(*poison_c[n].conv_tail, *clean_c[n].conv_tail),
                      "Lane 1 qNaN/Inf does not contaminate neighbor conv_tail");
            }
            off += nr;
        }
    }
    std::printf("PASS cohort PLE cross-lane qNaN/Inf/-0.0/subnormal isolation (0-ULP)\n");

    // 5. Negative guards & prewarm qualification (ENV=0, CPU, prewarm zero counter leak,
    //    48L counter increment +48, float32/alias/W=1 rejection).
    {
        const int h = 2560;
        const int c = h * ple_detail::streams;
        auto w = make_apply_weights(h, mx::bfloat16, 55000u);
        auto hid = random_bf16({16, c}, 55001u);
        auto kp = random_bf16({16, c}, 55002u);
        auto val = random_bf16({16, h}, 55003u);
        std::array<int, 2> rows{8, 8};
        std::array<PleCache, 2> caches;
        std::array<PleCache*, 2> ptrs{&caches[0], &caches[1]};
        std::array<std::array<uint32_t, 2>, 2> hists{};

        // 5a. Prewarm qualification succeeds without touching telemetry.
        {
            const uint64_t before = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
            check(ple_detail::cohort_fused_qualified(2048, mx::bfloat16),
                  "prewarm cohort_fused_qualified(2048, bf16)");
            check(ple_detail::cohort_fused_qualified(2048, mx::float32),
                  "prewarm cohort_fused_qualified(2048, f32)");
            check(ple_detail::cohort_fused_qualified(2560, mx::bfloat16),
                  "prewarm cohort_fused_qualified(2560, bf16)");
            check(ple_detail::cohort_fused_qualified(2560, mx::float32),
                  "prewarm cohort_fused_qualified(2560, f32)");
            check(ple_detail::cohort_fused_calls.load(std::memory_order_relaxed) == before,
                  "prewarm cohort_fused_qualified does not increment cohort_fused_calls");
        }

        // 5b. VESPERFORGE_FLASH_PLE_COHORT=0 disables cohort path.
        {
            ScopedEnv off("VESPERFORGE_FLASH_PLE_COHORT", "0");
            const uint64_t before = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
            auto res = ple_detail::apply_cohort_fused(w, ple_prefix, hid, kp, val, rows, ptrs, hists, true);
            check(!res.has_value() &&
                      ple_detail::cohort_fused_calls.load(std::memory_order_relaxed) == before,
                  "VESPERFORGE_FLASH_PLE_COHORT=0 skips cohort kernel");
        }

        // 5c. ScopedDefaultDevice(cpu) disables cohort path.
        {
            ScopedDefaultDevice cpu_guard(mx::Device::cpu);
            const uint64_t before = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
            auto res = ple_detail::apply_cohort_fused(w, ple_prefix, hid, kp, val, rows, ptrs, hists, true);
            check(!res.has_value() &&
                      ple_detail::cohort_fused_calls.load(std::memory_order_relaxed) == before,
                  "ScopedDefaultDevice(cpu) skips cohort kernel");
        }

        // 5d. float32 hidden, aliased PleCache*, W=1 rejected.
        {
            auto hid_f32 = mx::astype(hid, mx::float32);
            mx::eval(hid_f32);
            check(!ple_detail::apply_cohort_fused(w, ple_prefix, hid_f32, kp, val, rows, ptrs, hists, true)
                       .has_value(),
                  "float32 hidden skips cohort kernel");
            std::array<PleCache*, 2> alias_ptrs{&caches[0], &caches[0]};
            check(!ple_detail::apply_cohort_fused(w, ple_prefix, hid, kp, val, rows, alias_ptrs, hists, true)
                       .has_value(),
                  "aliased PleCache* rejected by cohort kernel");
            std::array<int, 1> rows1{16};
            std::array<PleCache*, 1> ptrs1{&caches[0]};
            std::array<std::array<uint32_t, 2>, 1> hists1{};
            check(!ple_detail::apply_cohort_fused(w, ple_prefix, hid, kp, val, rows1, ptrs1, hists1, true)
                       .has_value(),
                  "W=1 rejected by cohort kernel");
        }
    }
    std::printf("PASS cohort PLE negative guards (ENV=0, CPU, prewarm, f32, alias, W=1)\n");

    // 6. Peak memory gate at 4x1024, 4*H=10240 (80 MiB activation): peak_on + 64 MiB <= peak_off,
    //    and 0-ULP parity on full ple_cohort (prepare + linear + apply_cohort_fused).
    {
        constexpr int h = 2560;
        constexpr int c = h * ple_detail::streams;
        constexpr int width = 4;
        constexpr int rows_per_lane = 1024;
        constexpr int total_rows = width * rows_per_lane;
        Weights w;
        populate_ple_weights(w, layer, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 56000u);
        auto x = random_bf16({total_rows, c}, 56001u, 1.0f);
        std::array<std::vector<uint32_t>, width> tok_vecs;
        std::array<std::span<const uint32_t>, width> tok_spans{};
        for (int n = 0; n < width; ++n) {
            tok_vecs[n].resize(rows_per_lane);
            for (int r = 0; r < rows_per_lane; ++r) {
                tok_vecs[n][static_cast<size_t>(r)] = static_cast<uint32_t>(100 + n * 10000 + r);
            }
            tok_spans[n] = tok_vecs[n];
        }

        auto run_stock = [&](std::array<PleCache, width>& caches, int iters) {
            Array cur = x;
            for (int it = 0; it < iters; ++it) {
                std::vector<Array> additions;
                additions.reserve(width);
                for (int n = 0; n < width; ++n) {
                    auto view_x = mx::slice(cur, {n * rows_per_lane, 0}, {(n + 1) * rows_per_lane, c});
                    additions.push_back(vf::ple(w, layer, view_x, tok_spans[n], eos, caches[n], {}, false, false));
                }
                cur = cur + mx::concatenate(std::move(additions), 0);
                mx::eval(cur);
                for (int n = 0; n < width; ++n) mx::eval(*caches[n].conv_tail);
            }
            mx::synchronize();
            return cur;
        };
        auto run_cohort = [&](std::array<PleCache, width>& caches, int iters) {
            Array cur = x;
            for (int it = 0; it < iters; ++it) {
                std::array<PleCache*, width> ptrs{};
                for (int n = 0; n < width; ++n) ptrs[n] = &caches[n];
                auto out = vf::ple_cohort(w, layer, cur, tok_spans, eos, ptrs, {}, true);
                check(out.has_value(), "ple_cohort 4x1024 returns value");
                cur = std::move(*out);
                mx::eval(cur);
                for (int n = 0; n < width; ++n) mx::eval(*caches[n].conv_tail);
            }
            mx::synchronize();
            return cur;
        };

        // Warmup + 0-ULP check (2-layer steady state).
        {
            std::array<PleCache, width> rc, gc;
            auto ref = run_stock(rc, 2);
            auto got = run_cohort(gc, 2);
            check(exact_memcmp_equal(got, ref), "ple_cohort 4x1024 full pipeline 0-ULP memcmp==0");
            for (int n = 0; n < width; ++n) {
                check(exact_memcmp_equal(*gc[n].conv_tail, *rc[n].conv_tail),
                      "ple_cohort 4x1024 conv_tail 0-ULP memcmp==0");
                check(gc[n].token_history == rc[n].token_history, "ple_cohort 4x1024 token_history");
            }
        }

        // Peak memory gate on 4x1024, 4*H=10240 (80 MiB activation):
        // compare per-lane apply(..., false) + x + concat vs apply_cohort_fused(..., true).
        auto kp = random_bf16({total_rows, c}, 56002u, 1.0f);
        auto val = random_bf16({total_rows, h}, 56003u, 1.0f);
        std::array<int, width> lane_rows{rows_per_lane, rows_per_lane, rows_per_lane, rows_per_lane};
        std::array<std::array<uint32_t, 2>, width> hists{
            std::array<uint32_t, 2>{1u, 2u}, std::array<uint32_t, 2>{3u, 4u},
            std::array<uint32_t, 2>{5u, 6u}, std::array<uint32_t, 2>{7u, 8u},
        };
        auto measure_apply_peak = [&](bool cohort_on) {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t before = mx::get_active_memory();
            std::array<PleCache, width> cs;
            if (cohort_on) {
                std::array<PleCache*, width> ptrs{&cs[0], &cs[1], &cs[2], &cs[3]};
                auto out = ple_detail::apply_cohort_fused(w, ple_prefix, x, kp, val, lane_rows,
                                                          ptrs, hists, true);
                check(out.has_value(), "peak gate hits apply_cohort_fused");
                mx::eval(*out);
                for (int n = 0; n < width; ++n) mx::eval(*cs[n].conv_tail);
            } else {
                std::vector<Array> additions;
                additions.reserve(width);
                for (int n = 0; n < width; ++n) {
                    const int off = n * rows_per_lane;
                    additions.push_back(ple_detail::apply(
                        w, ple_prefix,
                        mx::slice(x, {off, 0}, {off + rows_per_lane, c}),
                        mx::slice(kp, {off, 0}, {off + rows_per_lane, c}),
                        mx::slice(val, {off, 0}, {off + rows_per_lane, h}),
                        cs[n], hists[n], false));
                }
                auto out = x + mx::concatenate(std::move(additions), 0);
                mx::eval(out);
                for (int n = 0; n < width; ++n) mx::eval(*cs[n].conv_tail);
            }
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            return peak > before ? (peak - before) : size_t{0};
        };
        const size_t peak_off = measure_apply_peak(false);
        const size_t peak_on = measure_apply_peak(true);

        const double off_mib = double(peak_off) / (1024.0 * 1024.0);
        const double on_mib = double(peak_on) / (1024.0 * 1024.0);
        const double delta_mib = on_mib - off_mib;
        std::printf("  4x1024 4*H=10240 apply transient peak: off=%.2f MiB, on=%.2f MiB, delta=%+.2f MiB\n",
                    off_mib, on_mib, delta_mib);
        check(peak_on + (64ull << 20) <= peak_off,
              "4x1024 cohort PLE peak memory reduces by at least 64 MiB");
    }
    std::printf("PASS cohort PLE 4x1024 peak memory gate (delta <= -64 MiB) + 0-ULP\n");
}

void run_bench_cohort() {
    constexpr int layers = 48;
    constexpr uint32_t eos = 248044;
    constexpr int c = ple_detail::channels;
    constexpr int width = 4;
    constexpr int rows_per_lane = 1024;
    constexpr int total_rows = width * rows_per_lane;

    Weights w;
    const std::string layer0 = "language_model.model.layers.0";
    populate_ple_weights(w, layer0, PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 60001u);

    auto x_init = random_bf16({total_rows, c}, 60100u, 1.0f);
    std::array<std::vector<uint32_t>, width> tok_vecs;
    std::array<std::span<const uint32_t>, width> tok_spans{};
    for (int n = 0; n < width; ++n) {
        tok_vecs[n].resize(rows_per_lane);
        for (int r = 0; r < rows_per_lane; ++r) {
            tok_vecs[n][static_cast<size_t>(r)] = static_cast<uint32_t>(101 + n * 10000 + r * 3);
        }
        tok_spans[n] = tok_vecs[n];
    }

    std::printf("\n== Benchmark: 48L 4x1024 H=2560 (4*H=10240) Cohort PLE 8-round ABBA ==\n");

    auto run_48l = [&](bool cohort_on, std::vector<std::array<PleCache, width>>& caches) {
        setenv("VESPERFORGE_FLASH_PLE_COHORT", cohort_on ? "1" : "0", 1);
        Array x = x_init;
        for (int l = 0; l < layers; ++l) {
            if (cohort_on) {
                std::array<PleCache*, width> ptrs{};
                for (int n = 0; n < width; ++n) ptrs[n] = &caches[static_cast<size_t>(l)][n];
                auto out = vf::ple_cohort(w, layer0, x, tok_spans, eos, ptrs, {}, true);
                x = std::move(*out);
            } else {
                std::vector<Array> additions;
                additions.reserve(width);
                for (int n = 0; n < width; ++n) {
                    auto view_x = mx::slice(x, {n * rows_per_lane, 0}, {(n + 1) * rows_per_lane, c});
                    additions.push_back(vf::ple(w, layer0, view_x, tok_spans[n], eos,
                                                caches[static_cast<size_t>(l)][n], {}, false, false));
                }
                x = x + mx::concatenate(std::move(additions), 0);
            }
            mx::eval(x);
            for (int n = 0; n < width; ++n) {
                if (caches[static_cast<size_t>(l)][n].conv_tail) {
                    mx::eval(*caches[static_cast<size_t>(l)][n].conv_tail);
                }
            }
        }
        mx::synchronize();
        return x;
    };

    auto make_caches = [&]() {
        std::vector<std::array<PleCache, width>> caches(layers);
        for (int l = 0; l < layers; ++l) {
            for (int n = 0; n < width; ++n) {
                caches[static_cast<size_t>(l)][n].conv_tail =
                    random_bf16({ple_detail::conv_history, c}, 61000u + uint64_t(l * 8 + n), 0.4f);
            }
        }
        return caches;
    };

    // Warmup + 0-ULP parity + 48L counter check.
    {
        auto caches_a = make_caches();
        auto caches_b = make_caches();
        auto warm_a = run_48l(false, caches_a);
        const uint64_t calls_before = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
        auto warm_b = run_48l(true, caches_b);
        const uint64_t calls_after = ple_detail::cohort_fused_calls.load(std::memory_order_relaxed);
        check(calls_after == calls_before + layers, "48L cohort PLE increments cohort_fused_calls by +48");
        check(exact_memcmp_equal(warm_b, warm_a), "bench 48L 4x1024 cohort PLE 0-ULP parity");
    }

    // Peak memory measurement across 48L.
    mx::synchronize();
    mx::clear_cache();
    mx::reset_peak_memory();
    {
        auto caches_a = make_caches();
        (void)run_48l(false, caches_a);
    }
    const size_t peak_a = mx::get_peak_memory();

    mx::synchronize();
    mx::clear_cache();
    mx::reset_peak_memory();
    {
        auto caches_b = make_caches();
        (void)run_48l(true, caches_b);
    }
    const size_t peak_b = mx::get_peak_memory();

    auto caches_a = make_caches();
    auto caches_b = make_caches();
    auto time_ms = [&](bool cohort_on, std::vector<std::array<PleCache, width>>& caches) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)run_48l(cohort_on, caches);
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    };

    // 8-round ABBA (16 A + 16 B samples).
    std::vector<double> a_ms, b_ms;
    for (int r = 0; r < 8; ++r) {
        a_ms.push_back(time_ms(false, caches_a));
        b_ms.push_back(time_ms(true, caches_b));
        b_ms.push_back(time_ms(true, caches_b));
        a_ms.push_back(time_ms(false, caches_a));
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    const double med_a = median(a_ms);
    const double med_b = median(b_ms);
    const double gain_pct = (med_a - med_b) / med_a * 100.0;
    const double speedup = med_a / med_b;
    const double peak_a_mib = double(peak_a) / (1024.0 * 1024.0);
    const double peak_b_mib = double(peak_b) / (1024.0 * 1024.0);
    std::printf("  4x1024 48L cohort PLE: base=%.3f ms, cohort=%.3f ms, saved=%.3f ms (%+.2f%%, %.2fx), peak_delta=%+.2f MiB (base=%.2f MiB, cohort=%.2f MiB)\n",
                med_a, med_b, med_a - med_b, gain_pct, speedup,
                peak_b_mib - peak_a_mib, peak_a_mib, peak_b_mib);
    check(peak_b + (64ull << 20) <= peak_a,
          "48L 4x1024 cohort PLE peak memory reduces by at least 64 MiB");
    unsetenv("VESPERFORGE_FLASH_PLE_COHORT");
}

}  // namespace

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::gpu);
    bool bench = false;
    bool bench_batch = false;
    bool bench_verify = false;
    bool bench_cohort = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
        if (std::string_view(argv[i]) == "--bench-batch") bench_batch = true;
        if (std::string_view(argv[i]) == "--bench-verify") bench_verify = true;
        if (std::string_view(argv[i]) == "--bench-cohort") bench_cohort = true;
    }

    test_quant_spec_and_parity("Q4_g32 BF16 (oQ4e-mtp PLE spec)",
                               PleLayerConfig{4, 32, 16, mx::bfloat16, true, 0}, 101);
    test_quant_spec_and_parity("Q4_g32 FP16",
                               PleLayerConfig{4, 32, 16, mx::float16, true, 0}, 202);
    test_quant_spec_and_parity("Q8_g32 BF16",
                               PleLayerConfig{8, 32, 16, mx::bfloat16, true, 0}, 303);
    test_quant_spec_and_parity("Q8_g32 FP16",
                               PleLayerConfig{8, 32, 16, mx::float16, true, 0}, 304);
    test_quant_spec_and_parity("Q4_g32 BF16 unevaluated shards (eval-once)",
                               PleLayerConfig{4, 32, 16, mx::bfloat16, false, 0}, 404);
    test_quant_spec_and_parity("Q4_g32 BF16 sliced shards (non-zero offset)",
                               PleLayerConfig{4, 32, 16, mx::bfloat16, true, 5}, 505);
    test_dense_host_rows();
    test_fallbacks();
    test_verify_flash_mtp2_simulation();
    test_f16_to_bf16_matches_gpu_cast();
    test_streamed_affine_groups();
    test_streamed_layers_with_mixed_group_dtypes();
    test_two_stage_prefetch_and_fallback();
    test_prefill_fuse_parity_and_guards();
    test_short_token_fuse_parity_and_guards();
    test_slice_safe_and_single_pass_guards();
    test_batch_ple_project_parity_and_guards();
    test_verify_batch_ple_parity_and_guards();
    test_cohort_ple_parity_and_guards();

    if (bench) {
        run_bench();
    }
    if (bench_batch) {
        run_bench_batch();
    }
    if (bench_verify) {
        run_bench_verify();
    }
    if (bench_cohort) {
        run_bench_cohort();
    }

    if (failures > 0) {
        std::printf("\nFAILED (%d checks)\n", failures);
        return 1;
    }
    std::printf("\nALL PASS\n");
    return 0;
}
