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
    edge.kv_length = flash_kv_reuse_limit - 1;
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
    for (const int blocks : {1890, 7972, 16384, 250000}) {
        const int tile = qsa_native::score_tile_rows(blocks);
        if (tile * blocks > qsa_native::max_score_entries) {
            std::cerr << "Native QSA score tile exceeds 128 MiB at " << blocks << " blocks\n";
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

int main(int argc, char** argv) {
    // Routing switches come from the environment, as the Rust CLI parses them.
    vf::precision::Scope routing(vf::precision::testing::context_from_env());
    if (argc == 2 && std::string_view(argv[1]) == "--cache-cpu") {
        return check_cache_cpu() ? 0 : 1;
    }
    const bool cpu = argc == 3 && std::string_view(argv[1]) == "--cpu";
    const bool gdn_ab = argc == 3 && std::string_view(argv[1]) == "--gdn-ab";
    if (argc != 2 && !cpu && !gdn_ab) {
        std::cerr << "usage: native_attention [--cpu|--gdn-ab] FIXTURE.safetensors | --cache-cpu\n";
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
        if (!candidate) {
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
