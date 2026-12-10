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

}  // namespace

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::gpu);
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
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

    if (bench) {
        run_bench();
    }

    if (failures > 0) {
        std::printf("\nFAILED (%d checks)\n", failures);
        return 1;
    }
    std::printf("\nALL PASS\n");
    return 0;
}
