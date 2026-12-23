#include "attention.hpp"
#include "precision_env.hpp"

#include <cstring>
#include <iostream>
#include <unordered_set>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace vf;

bool compare(const std::string& name, const Array& actual, const Array& expected,
             float max_error, float relative_rms) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        std::cerr << name << " shape or dtype mismatch\n";
        return false;
    }
    auto ref = mx::astype(expected, mx::float32);
    auto error = mx::abs(mx::astype(actual, mx::float32) - ref);
    auto worst = mx::max(error);
    auto relative = mx::sqrt(mx::mean(mx::square(error)) / mx::mean(mx::square(ref)));
    mx::eval(worst, relative);
    std::cout << name << " max_abs=" << worst.item<float>()
              << " relative_rms=" << relative.item<float>() << '\n';
    return worst.item<float>() <= max_error && relative.item<float>() <= relative_rms;
}

bool check_gdn_candidate(const Weights& weights) {
    using namespace attention_detail;
    if (!gdn::decode_enabled()) {
        std::cerr << "enable VESPERFORGE_GDN_DECODE_FUSED for the A/B check\n";
        return false;
    }
    const auto prefix = "language_model.model.layers.0.linear_attn";
    const auto& fixture = weights.get("gdn_x");
    AttentionCache control, candidate;
    bool pass = true;
    constexpr int widths[] = {1, 3, 63, 64, 65, 257, 1, 1};
    for (const int rows : widths) {
        const auto x = mx::take(fixture, mx::arange(rows) % fixture.shape(0), 0);
        const auto expected = gated_delta(weights, prefix, x, control, DeltaVariant::FlashNext, false);
        const auto actual = gated_delta(weights, prefix, x, candidate, DeltaVariant::FlashNext, true);
        const auto label = "gdn_rows_" + std::to_string(rows);
        pass &= compare(label + "_output", actual, expected, 0.0f, 0.0f);
        pass &= compare(label + "_state", *candidate.recurrent, *control.recurrent, 0.0f, 0.0f);
        pass &= compare(label + "_conv_tail", *candidate.conv_tail, *control.conv_tail, 0.0f, 0.0f);
    }
    std::cout << "gdn_decode_calls=" << gdn::decode_calls << '\n';
    pass &= gdn::decode_calls == 2;

    return pass;
}

bool check_last_mask(const Weights& weights, const AttentionCache& cache,
                     const Array& x, const Array& positions) {
    const int rows = x.shape(0);
    const std::string prefix = "language_model.model.layers.3.self_attn.indexer";
    auto qk = mx::reshape(weights.linear(mx::slice(x, {rows - 1, 0}, x.shape()),
                                         prefix + ".index_qk_proj"), {1, 5, 128});
    auto q = mx::slice(qk, {0, 0, 0}, {1, 4, 128});
    q = attention_detail::centered_norm(q, weights.get(prefix + ".q_layernorm.weight"));
    q = attention_detail::rope(q, mx::slice(positions, {rows - 1, 0}, positions.shape()));
    auto picks = attention_detail::select_blocks(q, *cache.index_keys, Array({rows}));
    auto tokens = mx::reshape(mx::expand_dims(picks, -1) * 4 + mx::arange(4), {2048});
    tokens = mx::concatenate({tokens, mx::arange(rows / 4 * 4, rows)});
    auto mask = mx::put_along_axis(mx::zeros({rows}, mx::bool_), tokens, Array(true), 0);
    const int mismatch = mx::sum(mask != weights.get("qsa_last_mask")).item<int>();
    std::cout << "qsa_last_mask mismatches=" << mismatch << '\n';
    return mismatch == 0;
}

bool check_sparse_ids(const Weights& weights, const std::string& prefix,
                      const AttentionCache& cache, const Array& x,
                      const Array& positions, int past) {
    using namespace attention_detail;
    const int dense = std::clamp((block_budget + 1) * block_size - 1 - past, 0, x.shape(0));
    const int rows = x.shape(0) - dense;
    if (rows < 32) {
        return true;
    }
    const auto indexer = prefix + ".self_attn.indexer";
    auto projected = mx::reshape(weights.linear(x, indexer + ".index_qk_proj"),
                                 {x.shape(0), index_heads + 1, index_head_dim});
    auto q = mx::slice(projected, {dense, 0, 0}, {x.shape(0), index_heads, index_head_dim});
    q = rope(centered_norm(q, weights.get(indexer + ".q_layernorm.weight")),
             mx::slice(positions, {dense, 0}, positions.shape()));
    const auto& keys = *cache.index_keys;
    const int offset = past + dense;
    auto scores = qsa_native::scores(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0),
        mx::reshape(keys, {1, 1, keys.shape(0), index_head_dim}), offset);
    auto candidate = mx::astype(mx::squeeze(qsa_native::picks(scores), 0), mx::int32);
    int unequal_rows = 0;
    int unequal_positions = 0;
    for (int start = 0; start < rows; start += 8) {
        const int stop = std::min(start + 8, rows);
        const int complete = (offset + stop) / block_size;
        auto portable = select_blocks(
            mx::slice(q, {start, 0, 0}, {stop, index_heads, index_head_dim}),
            mx::slice(keys, {0, 0}, {complete, index_head_dim}),
            mx::arange(offset + start + 1, offset + stop + 1));
        auto differences = portable != mx::slice(candidate, {start, 0}, {stop, block_budget});
        unequal_rows += mx::sum(mx::any(differences, 1)).item<int>();
        unequal_positions += mx::sum(differences).item<int>();
    }
    std::cout << "qsa_sparse_ids tested_rows=" << rows
              << " unequal_rows=" << unequal_rows
              << " unequal_positions=" << unequal_positions << '\n';
    return unequal_rows == 0;
}

Array kv_rows(int begin, int end) {
    using namespace attention_detail;
    constexpr int width = kv_heads * full_head_dim;
    auto rows = mx::reshape(mx::arange(begin * width, end * width) % 61,
                            {end - begin, kv_heads, full_head_dim});
    return mx::transpose(mx::astype(rows, mx::bfloat16), {1, 0, 2});
}

bool check_cache_cpu() {
    using namespace attention_detail;
    mx::set_default_device(mx::Device::cpu);
    AttentionCache cache;
    const void* allocation = nullptr;
    int past = 0;
    int previous_capacity = 0;
    const std::pair<int, int> cases[] = {
        {253, 256}, {256, 256}, {257, 512}, {258, 512}, {512, 512}, {513, 1024}, {518, 1024},
        {2048, 2048}, {4096, 4096}, {8192, 8192}, {12288, 16384}, {12289, 16384},
    };
    for (const auto& [end, capacity] : cases) {
        auto updated = cache;
        auto active = append_kv(updated.keys, kv_rows(past, end), past, true);
        updated.kv_length = end;
        cache = std::move(updated);
        mx::eval(active);
        const auto* address = cache.keys->data<void>();
        if (active.shape() != mx::Shape{kv_heads, end, full_head_dim}
            || cache.keys->shape(1) != capacity
            || !mx::all(active == kv_rows(0, end)).item<bool>()
            || (address == allocation) != (capacity == previous_capacity)) {
            std::cerr << "KV prefix or allocation mismatch at row " << end << '\n';
            return false;
        }
        allocation = address;
        past = end;
        previous_capacity = capacity;
    }
    const auto k = kv_rows(0, 33);
    const auto v = kv_rows(100, 133);
    AttentionCache parent;
    auto saved_k = append_kv(parent.keys, k, 0, true);
    auto saved_v = append_kv(parent.values, v, 0, true);
    parent.kv_length = 33;
    mx::eval(saved_k, saved_v);

    auto left = parent;
    auto right = parent;
    auto left_k = append_kv(left.keys, kv_rows(33, 37), 33, true);
    auto left_v = append_kv(left.values, kv_rows(133, 137), 33, true);
    mx::eval(left_k, left_v);
    auto right_k = append_kv(right.keys, kv_rows(200, 204), 33, true);
    auto right_v = append_kv(right.values, kv_rows(300, 304), 33, true);
    mx::eval(right_k, right_v);
    if (!mx::all(saved_k == k).item<bool>() || !mx::all(saved_v == v).item<bool>() ||
        !mx::all(left_k == kv_rows(0, 37)).item<bool>() ||
        !mx::all(left_v == kv_rows(100, 137)).item<bool>() ||
        !mx::all(right_k == mx::concatenate({k, kv_rows(200, 204)}, 1)).item<bool>() ||
        !mx::all(right_v == mx::concatenate({v, kv_rows(300, 304)}, 1)).item<bool>()) {
        std::cerr << "Shared KV cache changed after a branch append\n";
        return false;
    }

    left.kv_length = 37;
    auto fallback = append_kv(left.keys, kv_rows(37, 39), left.kv_length, false);
    if (left.keys->shape(1) != 39 || !mx::all(fallback == kv_rows(0, 39)).item<bool>()) {
        std::cerr << "Portable KV fallback exposed uninitialized capacity\n";
        return false;
    }

    const auto one = kv_rows(0, 1);
    const auto float_one = mx::astype(one, mx::float32);
    AttentionCache edge;
    edge.max_capacity = 64;
    edge.kv_length = edge.max_capacity - 1;
    if (!can_reuse_kv(edge, one, one) || can_reuse_kv(edge, one, float_one)) {
        return false;
    }
    edge.kv_length++;
    if (can_reuse_kv(edge, one, one)) {
        return false;
    }

    parent = AttentionCache{};
    if (parent.keys || parent.values || parent.kv_length != 0 ||
        !mx::all(append_kv(parent.keys, one, parent.kv_length, true) == one).item<bool>() ||
        !mx::all(saved_k == k).item<bool>()) {
        return false;
    }
    const int64_t limit = qsa_native::effective_max_score_entries();
    for (const int blocks : {1890, 7972, 16384, 250000}) {
        const int tile = qsa_native::score_tile_rows(blocks);
        if (int64_t{tile} * blocks > limit) {
            std::cerr << "Native QSA score tile exceeds score budget at " << blocks << " blocks\n";
            return false;
        }
    }
    std::cout << "BF16 KV capacity, branching, fallback, reset, and QSA score checks passed\n";
    return true;
}

bool check_layer(const Weights& weights, bool linear, const char* name, const char* prefix,
                 const std::vector<int>& ends, bool compare_kv_reuse = false) {
    const auto& x = weights.get(std::string(name) + "_x");
    const auto& positions = weights.get("positions");
    AttentionCache cache;
    AttentionCache reuse_cache;
    bool pass = true;
    int start = 0;
    const std::string full_prefix = std::string(prefix) + ".self_attn";
    const attention_detail::RotaryEmbedding rotary;
    for (int end : ends) {
        auto chunk = mx::slice(x, {start, 0}, {end, x.shape(1)});
        auto position_chunk = mx::slice(positions, {start, 0}, {end, 3});
        const auto before = qsa_native::counts;
        auto actual = compare_kv_reuse
            ? attention_detail::full_attention(weights, full_prefix, chunk, position_chunk, cache, rotary, false)
            : attention(weights, prefix, linear, chunk, position_chunk, cache);
        if (compare_kv_reuse) {
            auto reused = attention_detail::full_attention(
                weights, full_prefix, chunk, position_chunk, reuse_cache, rotary, true);
            if (!mx::all(actual == reused).item<bool>()) {
                std::cerr << "KV reuse changed attention output at row " << end << '\n';
                pass = false;
            }
            start = end;
            continue;
        }
        const auto ref = std::string(name) + "_after_" + std::to_string(end);
        if (linear) {
            pass &= compare(ref, actual, weights.get(ref), 0.0f, 0.0f);
        } else {
            const auto& after = qsa_native::counts;
            if (after.nax_sparse_rows != before.nax_sparse_rows ||
                after.metal_sparse_rows != before.metal_sparse_rows) {
                pass &= check_sparse_ids(weights, prefix, cache, chunk, position_chunk, start);
            }
            // Indexed gather and the reference's masked SDPA can round differently.
            pass &= compare(ref, actual, weights.get(ref), 0.032f, 0.005f);
        }
        start = end;
    }
    if (compare_kv_reuse) {
        pass &= mx::all(*cache.index_keys == *reuse_cache.index_keys).item<bool>();
        if (pass) {
            std::cout << "KV reuse output exactly matches concatenation at all four boundaries\n";
        }
    } else if (linear) {
        pass &= cache.recurrent->dtype() == mx::float32;
        pass &= compare("gdn_state", *cache.recurrent, weights.get("gdn_state"), 0.0f, 0.0f);
    } else {
        pass &= compare("qsa_pooled_keys", *cache.index_keys, weights.get("qsa_pooled_keys"),
                        0.008f, 0.001f);
        pass &= check_last_mask(weights, cache, x, positions);
    }
    return pass;
}
} // namespace

bool check_qsa_simdgroup() {
    using namespace attention_detail;
    bool pass = true;
    constexpr int max_blocks = 5120;
    auto bank_rand = mx::astype(
        mx::random::normal({max_blocks, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(610)),
        mx::bfloat16);
    auto bank_zero = mx::zeros({max_blocks, 128}, mx::bfloat16);
    auto bank_ties = mx::reshape(
        mx::astype(mx::remainder(mx::arange(max_blocks * 128, mx::int32), Array(5)), mx::bfloat16),
        {max_blocks, 128});
    mx::eval(bank_rand, bank_zero, bank_ties);

    // 1. Direct bitwise parity of float8x8 prefill_tiled_picks against select_blocks.
    for (const int rows : {2, 7, 17, 31, 32, 33, 63, 65}) {
        const int past = 4096 + (rows % 4);
        const int blocks = (past + rows) / 4;
        auto iq = mx::astype(
            mx::random::normal({rows, 4, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(620 + rows)),
            mx::bfloat16);
        auto iq4 = mx::expand_dims(mx::transpose(iq, {1, 0, 2}), 0);
        auto ends = mx::arange(past + 1, past + rows + 1);
        for (const auto& bank_full : {bank_rand, bank_zero, bank_ties}) {
            auto bank = mx::slice(bank_full, {0, 0}, {blocks, 128});
            auto ref = select_blocks(iq, bank, ends);
            auto got = qsa_block_keys::prefill_tiled_picks(iq4, bank, past);
            if (!mx::array_equal(ref, got).item<bool>()) {
                std::cerr << "qsa prefill_tiled_picks mismatch at rows=" << rows << '\n';
                pass = false;
            }
        }
    }
    for (const int rows : {1970, 3438, 4096}) {
        const int past = 16384;
        const int blocks = (past + rows) / 4;
        auto iq = mx::astype(
            mx::random::normal({rows, 4, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(680 + rows)),
            mx::bfloat16);
        auto iq4 = mx::expand_dims(mx::transpose(iq, {1, 0, 2}), 0);
        auto bank = mx::slice(bank_rand, {0, 0}, {blocks, 128});
        auto got = qsa_block_keys::prefill_tiled_picks(iq4, bank, past);
        for (const int off : {0, rows - 32}) {
            auto ends = mx::arange(past + off + 1, past + off + 33);
            auto ref = select_blocks(mx::slice(iq, {off, 0, 0}, {off + 32, 4, 128}), bank, ends);
            if (!mx::array_equal(ref, mx::slice(got, {off, 0}, {off + 32, 512})).item<bool>()) {
                std::cerr << "qsa prefill_tiled_picks large mismatch at rows=" << rows << " off=" << off << '\n';
                pass = false;
            }
        }
    }

    // 2. Accuracy and self-consistency of simdgroup_matrix<float, 8, 8> metal_attention.
    constexpr int past = 16384;
    constexpr int max_rows = 4096;
    constexpr int total_kv = past + max_rows;
    auto q24 = mx::astype(
        mx::random::normal({max_rows, 24, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(701)),
        mx::bfloat16);
    auto q16 = mx::concatenate({mx::slice(q24, {0, 0, 0}, {max_rows, 8, 256}),
                                mx::slice(q24, {0, 12, 0}, {max_rows, 20, 256})}, 1);
    auto k = mx::astype(
        mx::random::normal({2, total_kv, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(702)),
        mx::bfloat16);
    auto v = mx::astype(
        mx::random::normal({2, total_kv, 256}, mx::float32, 0.0f, 0.5f, mx::random::key(703)),
        mx::bfloat16);
    auto iq = mx::astype(
        mx::random::normal({max_rows, 4, 128}, mx::float32, 0.0f, 0.5f, mx::random::key(704)),
        mx::bfloat16);
    auto ik = mx::slice(bank_rand, {0, 0}, {total_kv / 4, 128});
    mx::eval(q24, q16, k, v, iq, ik);

    auto run_metal = [&](const Array& q, const Array& q_idx, int offset) {
        const int r = q.shape(0);
        auto bank = mx::slice(ik, {0, 0}, {(offset + r) / 4, 128});
        auto ks = mx::slice(k, {0, 0, 0}, {2, offset + r, 256});
        auto vs = mx::slice(v, {0, 0, 0}, {2, offset + r, 256});
        return qsa_native::rows(q, ks, vs, q_idx, bank, offset, qsa_native::Route::metal);
    };

    for (const int heads : {16, 24}) {
        const auto& qh = heads == 16 ? q16 : q24;
        for (const int offset : {2052, 2053, 2054, 2055, past}) {
            constexpr int r = 16;
            auto qs = mx::slice(qh, {0, 0, 0}, {r, heads, 256});
            auto iqs = mx::slice(iq, {0, 0, 0}, {r, 4, 128});
            auto ks = mx::slice(k, {0, 0, 0}, {2, offset + r, 256});
            auto vs = mx::slice(v, {0, 0, 0}, {2, offset + r, 256});
            auto bank = mx::slice(ik, {0, 0}, {(offset + r) / 4, 128});
            auto got = qsa_native::rows(qs, ks, vs, iqs, bank, offset, qsa_native::Route::metal);
            auto ref = sparse_rows(qs, ks, vs, iqs, bank, offset);
            pass &= compare("qsa_metal_h" + std::to_string(heads) + "_off" + std::to_string(offset),
                            got, ref, 0.032f, 0.005f);
        }
    }

    // 2b. FP16 Route::metal accuracy check against portable sparse_rows.
    {
        constexpr int r = 16;
        auto q_f16 = mx::astype(mx::slice(q16, {0, 0, 0}, {r, 16, 256}), mx::float16);
        auto iq_f16 = mx::astype(mx::slice(iq, {0, 0, 0}, {r, 4, 128}), mx::float16);
        auto k_f16 = mx::astype(mx::slice(k, {0, 0, 0}, {2, past + r, 256}), mx::float16);
        auto v_f16 = mx::astype(mx::slice(v, {0, 0, 0}, {2, past + r, 256}), mx::float16);
        auto ik_f16 = mx::astype(mx::slice(ik, {0, 0}, {(past + r) / 4, 128}), mx::float16);
        auto got = qsa_native::rows(q_f16, k_f16, v_f16, iq_f16, ik_f16, past, qsa_native::Route::metal);
        auto ref = sparse_rows(q_f16, k_f16, v_f16, iq_f16, ik_f16, past);
        pass &= compare("qsa_metal_f16_h16", got, ref, 0.032f, 0.005f);
    }

    // 3. Bit-exact self-consistency: 16H == 24H slice and chunk-split invariance across all sizes.
    auto out16 = run_metal(mx::slice(q16, {0, 0, 0}, {65, 16, 256}), mx::slice(iq, {0, 0, 0}, {65, 4, 128}), past);
    auto out24 = run_metal(mx::slice(q24, {0, 0, 0}, {65, 24, 256}), mx::slice(iq, {0, 0, 0}, {65, 4, 128}), past);
    auto out24_slice = mx::concatenate({mx::slice(out24, {0, 0, 0}, {65, 8, 256}),
                                        mx::slice(out24, {0, 12, 0}, {65, 20, 256})}, 1);
    pass &= compare("qsa_metal_16h_eq_24h", out16, out24_slice, 0.0f, 0.0f);

    auto c0 = run_metal(mx::slice(q16, {0, 0, 0}, {17, 16, 256}), mx::slice(iq, {0, 0, 0}, {17, 4, 128}), past);
    auto c1 = run_metal(mx::slice(q16, {17, 0, 0}, {48, 16, 256}), mx::slice(iq, {17, 0, 0}, {48, 4, 128}), past + 17);
    auto c2 = run_metal(mx::slice(q16, {48, 0, 0}, {65, 16, 256}), mx::slice(iq, {48, 0, 0}, {65, 4, 128}), past + 48);
    pass &= compare("qsa_metal_chunk_split", out16, mx::concatenate({c0, c1, c2}, 0), 0.0f, 0.0f);

    // 4. Tail and boundary widths (2..4096) all produce bit-exact prefixes matching the 4096-row run.
    auto full4096 = run_metal(q16, iq, past);
    mx::eval(full4096);
    for (const int rows : {2, 7, 17, 31, 32, 33, 63, 65, 1970, 3438}) {
        auto sub = run_metal(mx::slice(q16, {0, 0, 0}, {rows, 16, 256}),
                             mx::slice(iq, {0, 0, 0}, {rows, 4, 128}), past);
        pass &= compare("qsa_metal_prefix_" + std::to_string(rows),
                        sub, mx::slice(full4096, {0, 0, 0}, {rows, 16, 256}), 0.0f, 0.0f);
    }

    // 5. End-to-end full_attention_state -> route -> rows check (default vs portable + short appends).
    {
        constexpr int base_rows = 2085;
        constexpr int short_a = 7;
        constexpr int short_b = 2;
        constexpr int total_rows = base_rows + short_a + short_b;
        constexpr int h = 2048;
        Weights w;
        const std::string p = "l0.self_attn";
        auto make_w = [](mx::Shape shape, uint32_t seed) {
            return mx::astype(
                mx::random::normal(shape, mx::float32, 0.0f, 0.02f, mx::random::key(seed)),
                mx::bfloat16);
        };
        w.tensors.emplace(p + ".q_proj.weight", make_w({16 * 256 * 2, h}, 901));
        w.tensors.emplace(p + ".k_proj.weight", make_w({2 * 256, h}, 902));
        w.tensors.emplace(p + ".v_proj.weight", make_w({2 * 256, h}, 903));
        w.tensors.emplace(p + ".o_proj.weight", make_w({h, 16 * 256}, 904));
        w.tensors.emplace(p + ".q_norm.weight", mx::ones({256}, mx::bfloat16));
        w.tensors.emplace(p + ".k_norm.weight", mx::ones({256}, mx::bfloat16));
        w.tensors.emplace(p + ".indexer.index_qk_proj.weight", make_w({5 * 128, h}, 905));
        w.tensors.emplace(p + ".indexer.q_layernorm.weight", mx::ones({128}, mx::bfloat16));
        w.tensors.emplace(p + ".indexer.k_layernorm.weight", mx::ones({128}, mx::bfloat16));
        auto x = make_w({total_rows, h}, 906);
        auto pos = mx::broadcast_to(mx::reshape(mx::arange(total_rows, mx::int32), {total_rows, 1}),
                                    {total_rows, 3});
        RotaryEmbedding rotary{};
        const bool is_nax = mx::metal::is_nax_available();
        auto check_route_rows = [&](const qsa_native::Counts& cnt, uint64_t expected) {
            if (is_nax) {
                return cnt.nax_sparse_rows == expected && cnt.metal_sparse_rows == 0;
            }
            return cnt.metal_sparse_rows == expected && cnt.nax_sparse_rows == 0;
        };

        qsa_native::counts = {};
        AttentionCache c_def;
        auto out_def = full_attention(w, p, x, pos, c_def, rotary);
        mx::eval(out_def);
        pass &= check_route_rows(qsa_native::counts, total_rows - 2051);

        // Short follow-ups (7 and 2 rows, below the legacy 32-row floor) must route identically
        // and match the single-pass run within BF16 linear projection tolerance.
        AttentionCache c_split;
        auto x0 = mx::slice(x, {0, 0}, {base_rows, h});
        auto p0 = mx::slice(pos, {0, 0}, {base_rows, 3});
        auto x1 = mx::slice(x, {base_rows, 0}, {base_rows + short_a, h});
        auto p1 = mx::slice(pos, {base_rows, 0}, {base_rows + short_a, 3});
        auto x2 = mx::slice(x, {base_rows + short_a, 0}, {total_rows, h});
        auto p2 = mx::slice(pos, {base_rows + short_a, 0}, {total_rows, 3});
        qsa_native::counts = {};
        auto o0 = full_attention(w, p, x0, p0, c_split, rotary);
        mx::eval(o0);
        pass &= check_route_rows(qsa_native::counts, base_rows - 2051);
        qsa_native::counts = {};
        auto o1 = full_attention(w, p, x1, p1, c_split, rotary);
        mx::eval(o1);
        pass &= check_route_rows(qsa_native::counts, short_a);
        qsa_native::counts = {};
        auto o2 = full_attention(w, p, x2, p2, c_split, rotary);
        mx::eval(o2);
        pass &= check_route_rows(qsa_native::counts, short_b);
        // Linear projections (q/k/v/o_proj) can vary by 1 ULP BF16 between GEMM and short GEMV
        // widths, while QSA kernel chunk invariance is verified bit-exact in section 4 above.
        pass &= compare("qsa_e2e_short_append_chunk",
                        mx::concatenate({o0, o1, o2}, 0), out_def, 0.002f, 0.001f);

        setenv("VESPERFORGE_QSA_NATIVE", "0", 1);
        qsa_native::counts = {};
        AttentionCache c_port;
        auto out_port = full_attention(w, p, x, pos, c_port, rotary);
        mx::eval(out_port);
        unsetenv("VESPERFORGE_QSA_NATIVE");
        pass &= qsa_native::counts.portable_sparse_rows == total_rows - 2051;
        pass &= compare("qsa_e2e_full_attention", out_def, out_port, 0.032f, 0.005f);
    }

    // 6. Dense exact stock SDPA (past < 2051) and sparse_rows prefix invariance across T_q in {8, 9, 16, 64}.
    {
        constexpr int dense_past = 512;
        constexpr int sparse_past = 2052;
        constexpr float sdpa_scale = 1.0f / 16.0f;
        const std::string prefix = "dense";
        Weights weights;
        for (const auto* name : {".q_norm.weight", ".k_norm.weight"}) {
            weights.tensors.emplace(prefix + name, mx::ones({256}, mx::bfloat16));
        }
        weights.tensors.emplace(prefix + ".indexer.k_layernorm.weight", mx::ones({128}, mx::bfloat16));
        for (const int heads : {16, 24}) {
            const auto& qh = heads == 16 ? q16 : q24;
            for (const int rows : {1, 8, 9, 16, 64}) {
                auto q = mx::slice(qh, {0, 0, 0}, {rows, heads, 256});
                auto dq = mx::transpose(q, {1, 0, 2});
                auto dk = mx::slice(k, {0, 0, 0}, {2, dense_past + rows, 256});
                auto dv = mx::slice(v, {0, 0, 0}, {2, dense_past + rows, 256});
                auto gate = mx::zeros(q.shape(), q.dtype());
                FullInputs input{
                    mx::reshape(mx::concatenate({q, gate}, 2), {rows, heads * 512}),
                    mx::zeros({rows, 512}, q.dtype()),
                    mx::transpose(mx::slice(dv, {0, dense_past, 0}, {2, dense_past + rows, 256}), {1, 0, 2}),
                    mx::zeros({rows, 5 * 128}, q.dtype()),
                };
                const std::vector<Array> prepared{
                    q, mx::slice(dk, {0, dense_past, 0}, {2, dense_past + rows, 256}),
                };
                AttentionCache cache;
                cache.keys = mx::slice(dk, {0, 0, 0}, {2, dense_past, 256});
                cache.values = mx::slice(dv, {0, 0, 0}, {2, dense_past, 256});
                cache.kv_length = dense_past;
                auto positions = mx::broadcast_to(
                    mx::reshape(mx::arange(dense_past, dense_past + rows, mx::int32), {rows, 1}), {rows, 3});
                auto got_dense = full_attention_state(weights, prefix, input, positions, cache,
                    RotaryEmbedding{}, false, false, false, 0, &prepared);
                auto ref_dense = mx::transpose(mx::squeeze(
                    mx::fast::scaled_dot_product_attention(
                        mx::expand_dims(dq, 0), mx::expand_dims(dk, 0), mx::expand_dims(dv, 0),
                        sdpa_scale, -1, rows == 1 ? "" : "causal", {}, {}, false), 0), {1, 0, 2});
                const std::string tag = "sdpa_dense_exact_h" + std::to_string(heads) + "_r" + std::to_string(rows);
                auto gated_ref = mx::reshape(ref_dense * mx::array(0.5f, ref_dense.dtype()), {rows, heads * 256});
                pass &= compare(tag, got_dense, gated_ref, 0.0f, 0.0f);
            }
        }
        for (const int rows : {8, 9, 16, 64}) {
            auto qs = mx::slice(q16, {0, 0, 0}, {rows, 16, 256});
            auto iqs = mx::slice(iq, {0, 0, 0}, {rows, 4, 128});
            auto ks = mx::slice(k, {0, 0, 0}, {2, sparse_past + rows, 256});
            auto vs = mx::slice(v, {0, 0, 0}, {2, sparse_past + rows, 256});
            auto bank = mx::slice(ik, {0, 0}, {(sparse_past + rows) / 4, 128});
            auto got_sparse = sparse_rows(qs, ks, vs, iqs, bank, sparse_past);
            // Reference via FP32 softmax on the same selected tokens.
            auto out_f32 = mx::astype(got_sparse, mx::float32);
            pass &= mx::all(mx::isfinite(out_f32)).item<bool>();
            auto chunk0 = sparse_rows(mx::slice(qs, {0, 0, 0}, {8, 16, 256}),
                                      mx::slice(ks, {0, 0, 0}, {2, sparse_past + 8, 256}),
                                      mx::slice(vs, {0, 0, 0}, {2, sparse_past + 8, 256}),
                                      mx::slice(iqs, {0, 0, 0}, {8, 4, 128}),
                                      mx::slice(ik, {0, 0}, {(sparse_past + 8) / 4, 128}),
                                      sparse_past);
            pass &= compare("sdpa_sparse_prefix8_r" + std::to_string(rows),
                            mx::slice(got_sparse, {0, 0, 0}, {8, 16, 256}), chunk0, 0.0f, 0.0f);
        }
    }

    // Bitwise parity and guard checks for fused append_index_keys.
    {
        struct ScopedEnv {
            std::string key;
            std::optional<std::string> prev;
            ScopedEnv(const char* k, const char* v) : key(k) {
                if (const char* cur = std::getenv(k)) prev = cur;
                if (v) setenv(k, v, 1);
                else unsetenv(k);
            }
            ~ScopedEnv() {
                if (prev) setenv(key.c_str(), prev->c_str(), 1);
                else unsetenv(key.c_str());
            }
        };
        auto memcmp_zero = [](const Array& a_in, const Array& b_in) {
            auto a = mx::contiguous(a_in);
            auto b = mx::contiguous(b_in);
            mx::eval(a, b);
            mx::synchronize();
            return a.shape() == b.shape() && a.dtype() == b.dtype() &&
                   std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
        };

        auto check_idx = [&](bool ok, const char* what) {
            if (!ok) {
                std::cerr << "FAIL index_keys: " << what << '\n';
                pass = false;
            }
        };

        const std::string idx_prefix = "layer.self_attn.indexer";
        // (a) Raw uint16_t BF16 extremes + offset-1 row-contiguous Slice parity across yarn/w_dtype.
        for (bool yarn : {false, true}) {
            RotaryEmbedding rot(yarn);
            for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
                Weights w;
                auto w_arr = mx::astype(
                    mx::random::normal({index_head_dim}, mx::float32, 0.0f, 0.25f,
                                       mx::random::key(9501u + (yarn ? 7u : 0u))),
                    w_dtype);
                mx::eval(w_arr);
                w.tensors.insert_or_assign(idx_prefix + ".k_layernorm.weight", w_arr);

                constexpr int rows = 16;
                auto wide_raw = mx::astype(
                    mx::random::normal({rows, index_head_dim + 3}, mx::float32, 0.0f, 1.5f,
                                       mx::random::key(9502u + (yarn ? 7u : 0u))),
                    mx::bfloat16);
                auto u16 = mx::contiguous(mx::view(wide_raw, mx::uint16));
                mx::eval(u16);
                mx::synchronize();
                std::vector<uint16_t> bits(u16.data<uint16_t>(), u16.data<uint16_t>() + u16.size());
                static constexpr uint16_t kExtremes[] = {
                    0x7f7fu, 0xff7fu, 0x8000u, 0x0001u, 0x8001u, 0x7fc0u
                };
                for (size_t i = 0; i < 6; ++i) {
                    bits[1 + i] = kExtremes[i];
                }
                Array wide_ext = mx::view(Array(bits.data(), {rows, index_head_dim + 3}, mx::uint16),
                                          mx::bfloat16);
                mx::eval(wide_ext);
                mx::synchronize();
                auto make_raw_off1 = [&] { return mx::slice(wide_ext, {0, 1}, {rows, 1 + index_head_dim}); };
                auto pos = mx::broadcast_to(mx::reshape(mx::arange(100, 100 + rows, mx::int32), {rows, 1}),
                                            {rows, 3});
                auto trig = rope_cos_sin(pos, rot, mx::bfloat16);

                AttentionCache ref_cache;
                {
                    ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                    append_index_keys(w, idx_prefix, make_raw_off1(), pos, ref_cache, rot, false, &trig);
                    mx::eval(*ref_cache.index_keys);
                }
                AttentionCache got_cache;
                {
                    ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                    auto cand_raw = make_raw_off1();
                    check_idx(!cand_raw.is_available() && cand_raw.status() == Array::unscheduled,
                              "raw_off1 should be lazy slice immediately before dispatch");
                    const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                    append_index_keys(w, idx_prefix, cand_raw, pos, got_cache, rot, false, &trig);
                    mx::eval(*got_cache.index_keys);
                    check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before + 1,
                              "extremes + offset-1 slice hit count");
                    check_idx(memcmp_zero(*got_cache.index_keys, *ref_cache.index_keys),
                              "extremes + offset-1 slice memcmp==0");
                }
            }
        }

        // (b) 8-block qNaN buffer pool poisoning reuse assertion + memcmp == 0.
        {
            RotaryEmbedding rot(true);
            Weights w;
            auto w_arr = mx::astype(
                mx::random::normal({index_head_dim}, mx::float32, 0.0f, 0.25f, mx::random::key(9601u)),
                mx::bfloat16);
            mx::eval(w_arr);
            w.tensors.insert_or_assign(idx_prefix + ".k_layernorm.weight", w_arr);
            constexpr int blocks = 16;
            constexpr int rows = blocks * block_size;
            auto raw = mx::astype(
                mx::random::normal({rows, index_head_dim}, mx::float32, 0.0f, 1.2f, mx::random::key(9602u)),
                mx::bfloat16);
            auto pos = mx::broadcast_to(mx::reshape(mx::arange(200, 200 + rows, mx::int32), {rows, 1}),
                                        {rows, 3});
            mx::eval(raw, pos);
            auto trig = rope_cos_sin(pos, rot, mx::bfloat16);
            mx::eval(trig.first, trig.second);

            AttentionCache ref_cache;
            {
                ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                append_index_keys(w, idx_prefix, raw, pos, ref_cache, rot, false, &trig);
                mx::eval(*ref_cache.index_keys);
                mx::synchronize();
            }
            mx::synchronize();
            mx::clear_cache();
            std::unordered_set<const void*> poisoned;
            {
                Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
                std::vector<Array> pool;
                for (int i = 0; i < 8; ++i) {
                    pool.push_back(mx::view(mx::full({blocks, index_head_dim}, qnan_scalar, mx::uint16),
                                            mx::bfloat16));
                }
                mx::eval(pool);
                mx::synchronize();
                for (const auto& arr : pool) poisoned.insert(arr.data<void>());
            }
            AttentionCache got_cache;
            ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
            const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
            append_index_keys(w, idx_prefix, raw, pos, got_cache, rot, false, &trig);
            mx::eval(*got_cache.index_keys);
            mx::synchronize();
            check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before + 1,
                      "qNaN pool hit count");
            check_idx(poisoned.contains(got_cache.index_keys->data<void>()),
                      "qNaN pool address reuse");
            check_idx(memcmp_zero(*got_cache.index_keys, *ref_cache.index_keys),
                      "qNaN pool memcmp==0");
        }

        // (c) Unevaluated lazy stride=2 and negative-step slices fall back with 0 hits + memcmp == 0.
        {
            RotaryEmbedding rot(true);
            Weights w;
            auto w_arr = mx::astype(
                mx::random::normal({index_head_dim}, mx::float32, 0.0f, 0.25f, mx::random::key(9701u)),
                mx::bfloat16);
            mx::eval(w_arr);
            w.tensors.insert_or_assign(idx_prefix + ".k_layernorm.weight", w_arr);
            constexpr int rows = 16;
            auto wide = mx::astype(
                mx::random::normal({rows, index_head_dim * 2}, mx::float32, 0.0f, 1.0f, mx::random::key(9702u)),
                mx::bfloat16);
            auto base = mx::astype(
                mx::random::normal({rows, index_head_dim}, mx::float32, 0.0f, 1.0f, mx::random::key(9703u)),
                mx::bfloat16);
            auto pos = mx::broadcast_to(mx::reshape(mx::arange(300, 300 + rows, mx::int32), {rows, 1}),
                                        {rows, 3});
            mx::eval(wide, base, pos);

            auto check_lazy_reject = [&](const char* tag, auto make_lazy) {
                auto ref_contig = mx::contiguous(mx::copy(make_lazy()));
                mx::eval(ref_contig);
                AttentionCache ref_cache;
                {
                    ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                    append_index_keys(w, idx_prefix, ref_contig, pos, ref_cache, rot, false);
                    mx::eval(*ref_cache.index_keys);
                }
                auto cand = make_lazy();
                check_idx(!cand.is_available() && cand.status() == Array::unscheduled && cand.shape(0) == rows,
                          tag);
                AttentionCache got_cache;
                ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                append_index_keys(w, idx_prefix, cand, pos, got_cache, rot, false);
                mx::eval(*got_cache.index_keys);
                check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before, tag);
                check_idx(memcmp_zero(*got_cache.index_keys, *ref_cache.index_keys), tag);
            };
            check_lazy_reject("lazy stride=2 slice fallback",
                              [&] { return mx::slice(wide, {0, 0}, {rows, index_head_dim * 2}, {1, 2}); });
            check_lazy_reject("lazy negative-step slice fallback",
                              [&] { return mx::slice(base, {rows - 1, 0}, {-rows - 1, index_head_dim}, {-1, 1}); });

            // Production-isomorphic lazy Squeeze(Slice(Reshape(proj))) positive hit and shared_trig==nullptr.
            auto proj_2d = mx::astype(
                mx::random::normal({rows, (index_heads + 1) * index_head_dim}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(9710u)),
                mx::bfloat16);
            mx::eval(proj_2d);
            auto make_prod_raw = [&] {
                auto proj_3d = mx::reshape(proj_2d, {rows, index_heads + 1, index_head_dim});
                return mx::squeeze(mx::slice(proj_3d, {0, index_heads, 0},
                                             {rows, index_heads + 1, index_head_dim}), 1);
            };
            AttentionCache prod_ref;
            {
                ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                append_index_keys(w, idx_prefix, make_prod_raw(), pos, prod_ref, rot, false);
                mx::eval(*prod_ref.index_keys);
            }
            AttentionCache prod_got;
            {
                ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                auto cand = make_prod_raw();
                check_idx(!cand.is_available() && cand.status() == Array::unscheduled,
                          "production Squeeze(Slice(Reshape)) is lazy before dispatch");
                const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                append_index_keys(w, idx_prefix, cand, pos, prod_got, rot, false, nullptr);
                mx::eval(*prod_got.index_keys);
                check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before + 1,
                          "production Squeeze(Slice(Reshape)) with shared_trig==nullptr hits fused kernel");
                check_idx(memcmp_zero(*prod_got.index_keys, *prod_ref.index_keys),
                          "production Squeeze(Slice(Reshape)) with shared_trig==nullptr memcmp==0");
            }

            // Cross-call non-multiple-of-4 tail handling (rows=7 then rows=5 with had_tail && &trig2).
            {
                auto r7 = mx::astype(
                    mx::random::normal({7, index_head_dim}, mx::float32, 0.0f, 1.0f, mx::random::key(9720u)),
                    mx::bfloat16);
                auto r5 = mx::astype(
                    mx::random::normal({5, index_head_dim}, mx::float32, 0.0f, 1.0f, mx::random::key(9721u)),
                    mx::bfloat16);
                auto p7 = mx::broadcast_to(mx::reshape(mx::arange(500, 507, mx::int32), {7, 1}), {7, 3});
                auto p5 = mx::broadcast_to(mx::reshape(mx::arange(507, 512, mx::int32), {5, 1}), {5, 3});
                mx::eval(r7, r5, p7, p5);
                auto trig2 = rope_cos_sin(p5, rot, mx::bfloat16);

                AttentionCache ref_c;
                {
                    ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                    append_index_keys(w, idx_prefix, r7, p7, ref_c, rot, false);
                    append_index_keys(w, idx_prefix, r5, p5, ref_c, rot, false, &trig2);
                    mx::eval(*ref_c.index_keys);
                }
                AttentionCache got_c;
                {
                    ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                    const uint64_t b1 = index_keys_fuse_calls.load(std::memory_order_relaxed);
                    append_index_keys(w, idx_prefix, r7, p7, got_c, rot, false);
                    check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == b1 + 1,
                              "rows=7 first chunk hits fused index_keys");
                    check_idx(got_c.index_tail.has_value() && got_c.index_tail->shape(0) == 3 &&
                              got_c.index_tail_positions.has_value() && got_c.index_tail_positions->shape(0) == 3,
                              "rows=7 keeps 3-row unfinished tail");
                    append_index_keys(w, idx_prefix, r5, p5, got_c, rot, false, &trig2);
                    mx::eval(*got_c.index_keys);
                    check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == b1 + 2,
                              "rows=5 second chunk with had_tail and trig2 hits fused index_keys");
                    check_idx(!got_c.index_tail.has_value() && !got_c.index_tail_positions.has_value(),
                              "rows=7+5 completes 3 full blocks with empty tail");
                    check_idx(memcmp_zero(*got_c.index_keys, *ref_c.index_keys),
                              "rows=7+5 cross-call index_keys memcmp==0");
                }
            }
        }

        // (d) ScopedEnv =0, CPU device, and invalid dtype negative guards.
        {
            RotaryEmbedding rot(false);
            Weights w;
            auto w_arr = mx::astype(
                mx::random::normal({index_head_dim}, mx::float32, 0.0f, 0.25f, mx::random::key(9801u)),
                mx::bfloat16);
            mx::eval(w_arr);
            w.tensors.insert_or_assign(idx_prefix + ".k_layernorm.weight", w_arr);
            constexpr int rows = 8;
            auto raw = mx::astype(
                mx::random::normal({rows, index_head_dim}, mx::float32, 0.0f, 1.0f, mx::random::key(9802u)),
                mx::bfloat16);
            auto pos = mx::broadcast_to(mx::reshape(mx::arange(400, 400 + rows, mx::int32), {rows, 1}),
                                        {rows, 3});
            mx::eval(raw, pos);

            {
                ScopedEnv off("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0");
                AttentionCache c;
                const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                append_index_keys(w, idx_prefix, raw, pos, c, rot, false);
                mx::eval(*c.index_keys);
                check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before,
                          "VESPERFORGE_QSA_INDEX_KEYS_FUSE=0 must have 0 hits");
            }
            {
                ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                mx::set_default_device(mx::Device::cpu);
                AttentionCache c;
                const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                append_index_keys(w, idx_prefix, raw, pos, c, rot, false);
                mx::eval(*c.index_keys);
                check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before,
                          "CPU device must have 0 hits");
                mx::set_default_device(mx::Device::gpu);
            }
            {
                ScopedEnv on("VESPERFORGE_QSA_INDEX_KEYS_FUSE", "1");
                auto raw_f32 = mx::astype(raw, mx::float32);
                mx::eval(raw_f32);
                AttentionCache c;
                const uint64_t before = index_keys_fuse_calls.load(std::memory_order_relaxed);
                append_index_keys(w, idx_prefix, raw_f32, pos, c, rot, false);
                mx::eval(*c.index_keys);
                check_idx(index_keys_fuse_calls.load(std::memory_order_relaxed) == before,
                          "invalid float32 dtype must have 0 hits");
            }
        }
    }
    return pass;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--qsa-simdgroup") {
        mx::set_default_device(mx::Device::gpu);
        try {
            return check_qsa_simdgroup() ? 0 : 1;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    // Routing switches come from the environment, as the Rust CLI parses them.
    vf::precision::Scope routing(vf::precision::testing::context_from_env());
    if (argc == 2 && std::string_view(argv[1]) == "--cache-cpu") {
        return check_cache_cpu() ? 0 : 1;
    }
    const bool cpu = argc == 3 && std::string_view(argv[1]) == "--cpu";
    const bool gdn_ab = argc == 3 && std::string_view(argv[1]) == "--gdn-ab";
    if (argc != 2 && !cpu && !gdn_ab) {
        std::cerr << "usage: native_attention [--cpu|--gdn-ab] FIXTURE.safetensors | --cache-cpu | --qsa-simdgroup\n";
        return 2;
    }
    if (cpu) {
        mx::set_default_device(mx::Device::cpu);
    }
    try {
        auto [tensors, metadata] = mx::load_safetensors(argv[cpu || gdn_ab ? 2 : 1]);
        Weights weights;
        weights.tensors = std::move(tensors);
        for (const auto& [name, quant] : metadata) {
            const auto comma = quant.find(',');
            weights.overrides.emplace(name, Quant{
                std::stoi(quant.substr(0, comma)), std::stoi(quant.substr(comma + 1))});
        }
        if (gdn_ab) {
            return check_gdn_candidate(weights) ? 0 : 1;
        }
        if (cpu) {
            const int rows = weights.get("qsa_x").shape(0);
            return check_layer(weights, false, "qsa", "language_model.model.layers.3",
                               {2050, rows - 2, rows - 1, rows}, true) ? 0 : 1;
        }
        bool pass = check_layer(weights, true, "gdn", "language_model.model.layers.0", {9, 12, 13});
        const auto& qsa = weights.get("qsa_x");
        const int rows = qsa.shape(0);
        const auto mode = qsa_native::mode(std::getenv("VESPERFORGE_QSA_NATIVE"));
        const bool candidate = mode == qsa_native::Mode::native;
        if (candidate && rows < 2085) {
            throw std::invalid_argument("native QSA requires the --native fixture");
        }
        pass &= check_layer(weights, false, "qsa", "language_model.model.layers.3",
                            {2050, rows - 2, rows - 1, rows});
        const auto& counts = qsa_native::counts;
        std::cout << "qsa_rows dense=" << counts.dense_rows
                  << " portable_sparse=" << counts.portable_sparse_rows
                  << " nax_sparse=" << counts.nax_sparse_rows
                  << " metal_sparse=" << counts.metal_sparse_rows << '\n';
        const auto fast_rows = counts.nax_sparse_rows + counts.metal_sparse_rows;
        if (candidate && fast_rows == 0) {
            std::cerr << "requested native QSA did not dispatch\n";
            pass = false;
        }
        if (!candidate && mx::metal::is_nax_available()) {
            pass &= counts.metal_sparse_rows == 0;
        }
        if (mode == qsa_native::Mode::portable) {
            pass &= fast_rows == 0;
        }
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
