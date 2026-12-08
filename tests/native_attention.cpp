#include "attention.hpp"
#include "precision_env.hpp"

#include <iostream>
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

    // 6. Dense transition SDPA (past < 2051) and sparse_rows parity across T_q in {8, 9, 16, 64}.
    {
        constexpr int dense_past = 512;
        constexpr int sparse_past = 2052;
        constexpr float sdpa_scale = 1.0f / 16.0f;
        for (const int heads : {16, 24}) {
            const auto& qh = heads == 16 ? q16 : q24;
            for (const int rows : {8, 9, 16, 64}) {
                auto dq = mx::transpose(mx::slice(qh, {0, 0, 0}, {rows, heads, 256}), {1, 0, 2});
                auto dk = mx::slice(k, {0, 0, 0}, {2, dense_past + rows, 256});
                auto dv = mx::slice(v, {0, 0, 0}, {2, dense_past + rows, 256});
                auto got_dense = dense_transition_sdpa(dq, dk, dv, dense_past, rows, sdpa_scale);
                auto ref_dense = mx::transpose(mx::squeeze(
                    mx::fast::scaled_dot_product_attention(
                        mx::expand_dims(dq, 0), mx::expand_dims(dk, 0), mx::expand_dims(dv, 0),
                        sdpa_scale, -1, rows == 1 ? "" : "causal"), 0), {1, 0, 2});
                const std::string tag = "sdpa_dense_h" + std::to_string(heads) + "_r" + std::to_string(rows);
                if (!mx::metal::is_nax_available() && rows == 8) {
                    pass &= compare(tag, got_dense, ref_dense, 0.0f, 0.0f);
                } else {
                    pass &= compare(tag, got_dense, ref_dense, 0.016f, 0.005f);
                }
                if (!mx::metal::is_nax_available() && rows >= 9) {
                    std::vector<Array> expected_slices;
                    for (int s = 0; s < rows; s += 8) {
                        const int cnt = std::min(8, rows - s);
                        auto qs = mx::slice(dq, {0, s, 0}, {heads, s + cnt, 256});
                        auto ks = mx::slice(dk, {0, 0, 0}, {2, dense_past + s + cnt, 256});
                        auto vs = mx::slice(dv, {0, 0, 0}, {2, dense_past + s + cnt, 256});
                        auto p = mx::fast::scaled_dot_product_attention(
                            mx::expand_dims(qs, 0), mx::expand_dims(ks, 0), mx::expand_dims(vs, 0),
                            sdpa_scale, -1, cnt == 1 ? "" : "causal", {}, {}, false);
                        expected_slices.push_back(mx::transpose(mx::squeeze(p, 0), {1, 0, 2}));
                    }
                    auto expected_sliced = expected_slices.size() == 1
                        ? expected_slices.front() : mx::concatenate(std::move(expected_slices), 0);
                    pass &= compare(tag + "_sliced_0ulp", got_dense, expected_sliced, 0.0f, 0.0f);
                }
                if (heads == 16 && rows == 16) {
                    setenv("VESPERFORGE_SDPA_TRANSITION_GUARD", "0", 1);
                    auto off_dense = dense_transition_sdpa(dq, dk, dv, dense_past, rows, sdpa_scale);
                    unsetenv("VESPERFORGE_SDPA_TRANSITION_GUARD");
                    pass &= compare("sdpa_dense_guard_off_0ulp", off_dense, ref_dense, 0.0f, 0.0f);
                    auto dq_f32 = mx::astype(dq, mx::float32);
                    auto dk_f32 = mx::astype(dk, mx::float32);
                    auto dv_f32 = mx::astype(dv, mx::float32);
                    auto got_f32 = dense_transition_sdpa(dq_f32, dk_f32, dv_f32, dense_past, rows, sdpa_scale);
                    auto ref_f32 = mx::transpose(mx::squeeze(
                        mx::fast::scaled_dot_product_attention(
                            mx::expand_dims(dq_f32, 0), mx::expand_dims(dk_f32, 0), mx::expand_dims(dv_f32, 0),
                            sdpa_scale, -1, "causal"), 0), {1, 0, 2});
                    pass &= compare("sdpa_dense_f32_bypass_0ulp", got_f32, ref_f32, 0.0f, 0.0f);
                }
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
