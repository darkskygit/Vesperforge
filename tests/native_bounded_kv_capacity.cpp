#include "glm53.hpp"
#include "qwen35.hpp"
#include "session_transaction.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <optional>
#include <vector>

namespace {
using namespace vf;
constexpr int limit = 65664;
constexpr std::array chunks{128, 32640, 32768, 1, 127};
static_assert(kv_capacity(1, 17) == 17);
static_assert(kv_capacity(128, limit) == 256);
static_assert(kv_capacity(2048, limit) == 2048);
static_assert(kv_capacity(2049, limit) == 4096);
static_assert(kv_capacity(32768, limit) == 32768);
static_assert(kv_capacity(32769, limit) == 65536);
static_assert(kv_capacity(32832, limit) == limit);
static_assert(kv_capacity(65537, limit) == limit);
static_assert(kv_capacity(65537, 0) == 131072);
static_assert(kv_capacity(16385, 16416) == 16416);
static_assert(kv_capacity(66000, 70096) == 70096);
static_assert(kv_capacity(2048, 1048576) == 2048);
static_assert(kv_capacity(2049, 1048576) == 4096);
static_assert(kv_capacity(4096, 1048576) == 4096);
static_assert(kv_capacity(65536, 1048576) == 65536);
static_assert(kv_capacity(65537, 1048576) == 131072);
static_assert(kv_capacity(131073, 1048576) == 196608);
static_assert(kv_capacity(524287, 1048576) == 524288);
static_assert(kv_capacity(524288, 1048576) == 1048576);
static_assert(kv_capacity(1048576, 1048576) == 1048576);

Array stock_grow(const Array& old, const Array& block, int past, int capacity) {
    auto prefix = attention_detail::kv_prefix(old, past);
    auto next = mx::zeros({block.shape(0), capacity, block.shape(2)}, block.dtype());
    next = mx::slice_update(next, prefix, {0, 0, 0}, prefix.shape());
    return mx::slice_update(next, block, {0, past, 0},
                            {block.shape(0), past + block.shape(1), block.shape(2)});
}

void check_grow_append(mx::Device device) {
    mx::set_default_device(device);
    constexpr int heads = 2, rows = 8, dim = 6, past = 5, capacity = 12;
    std::vector<uint16_t> bits(heads * rows * dim, 0x3f80);
    bits[2] = 0x7fc7;
    bits[3] = 0x7f80;
    bits[4] = 0xff80;
    bits[5] = 0x8000;
    bits[7] = 0x7fe1;
    auto old_base = mx::view(Array(bits.begin(), {heads, rows, dim}, mx::uint16), mx::bfloat16);
    auto old = mx::slice(old_base, {0, 0, 2}, {heads, rows, dim});
    auto base = mx::contiguous(mx::transpose(old_base, {1, 0, 2}));
    auto block = mx::transpose(mx::slice(base, {0, 0, 2}, {3, heads, dim}), {1, 0, 2});
    mx::eval(old, block);
    assert(old.offset() == 4 && block.offset() == 4);
    const auto actual = attention_detail::kv_grow_append(old, block, past, capacity);
    const auto expected = stock_grow(old, block, past, capacity);
    assert(actual.nbytes() == expected.nbytes());
    assert(glm_g6::same_bits(actual, expected));
    const auto tail = mx::slice(actual, {0, past + block.shape(1), 0}, actual.shape());
    assert(glm_g6::same_bits(tail, mx::zeros(tail.shape(), tail.dtype())));
}

size_t layered_growth_peak(bool immediate) {
    constexpr int layers = 8, past = 65536, capacity = 131072;
    std::vector<std::optional<Array>> banks;
    std::vector<Array> roots;
    for (int i = 0; i < layers; ++i) {
        auto seed = mx::full({2, past, 32}, Array(float(i + 1)), mx::bfloat16);
        banks.emplace_back(mx::contiguous(seed));
        mx::eval(*banks.back());
    }
    mx::synchronize();
    mx::reset_peak_memory();
    const auto block = mx::zeros({2, 1, 32}, mx::bfloat16);
    for (auto& bank : banks) {
        if (immediate) {
            attention_detail::append_kv(bank, block, past, true);
        } else {
            bank = stock_grow(*bank, block, past, capacity);
        }
        roots.push_back(*bank);
    }
    mx::eval(roots);
    mx::synchronize();
    return mx::get_peak_memory();
}

template<class Append>
void check_attention(int heads, int dim, Append append) {
    std::optional<Array> bounded, old;
    int past = 0;
    for (int count : chunks) {
        std::vector<uint16_t> bits(size_t(heads) * count * dim);
        for (size_t i = 0; i < bits.size(); ++i) {
            const auto head = i / (count * dim);
            bits[i] = 0x3e00 + (i * 17 + past * 11 + head * 53) % 1024;
        }
        bits.back() = 0x8000;  // Preserve the sign bit of zero.
        auto block = mx::view(Array(bits.begin(), {heads, count, dim}, mx::uint16), mx::bfloat16);
        auto actual = append(bounded, block, past, limit);
        auto expected = append(old, block, past, 0);
        assert(glm_g6::same_bits(actual, expected));
        if (past == 65536) {
            auto query = mx::full({1, heads, 1, dim}, Array(0.125f), mx::bfloat16);
            const auto attend = [&](const Array& bank) {
                auto kv = mx::expand_dims(bank, 0);
                return mx::fast::scaled_dot_product_attention(query, kv, kv, 0.0625f);
            };
            assert(glm_g6::same_bits(attend(actual), attend(expected)));
        }
        past += count;
        assert(bounded->shape(1) == kv_capacity(past, limit));
        assert(old->shape(1) == kv_capacity(past, 0));
    }
}

void check_rows(int budget, int prefix) {
    glm53::Rows bounded(budget), old;
    for (int count : {prefix, 1, budget - prefix - 1}) {
        auto block = mx::reshape(mx::arange(count * 2, mx::int32), {count, 2});
        bounded.append(block);
        old.append(block);
        assert(glm_g6::same_bits(bounded.active(), old.active()));
        std::vector<Array> storage;
        assert(bounded.retain(storage) && old.retain(storage));
        assert(storage[0].shape(0) == budget);
        assert(storage[1].shape(0) == kv_capacity(bounded.size(), 0));
    }
    try {
        bounded.append(mx::zeros({1, 2}, mx::int32));
        assert(false && "append beyond context succeeded");
    } catch (const std::length_error&) {
        assert(bounded.size() == budget);
    }
}

void check_segmented_1m_and_rollback() {
    constexpr int one_m = 1048576;
    const int heads = attention_detail::kv_heads;
    const int dim = attention_detail::full_head_dim;
    AttentionCache cache;
    cache.max_capacity = one_m;
    std::optional<Array> unbounded;

    auto make_block = [&](int past, int count, uint16_t salt) {
        std::vector<uint16_t> bits(size_t(heads) * count * dim);
        for (size_t i = 0; i < bits.size(); ++i) {
            bits[i] = 0x3e00 + (i * 13 + past * 7 + salt) % 1024;
        }
        return mx::view(Array(bits.begin(), {heads, count, dim}, mx::uint16), mx::bfloat16);
    };

    const std::array<std::pair<int, int>, 5> steps{{
        {2048, 2048},
        {1, 4096},
        {63487, 65536},
        {1, 131072},
        {7, 131072},
    }};
    for (const auto& [count, expected_cap] : steps) {
        const int past = cache.kv_length;
        auto block = make_block(past, count, 1);
        auto actual = attention_detail::append_kv(cache.keys, block, past, true, cache.max_capacity);
        auto v_actual = attention_detail::append_kv(cache.values, block, past, true, cache.max_capacity);
        auto expected = attention_detail::append_kv(unbounded, block, past, true, 0);
        cache.kv_length = past + count;
        assert(cache.keys->shape(1) == expected_cap);
        assert(cache.values->shape(1) == expected_cap);
        assert(glm_g6::same_bits(actual, expected));
        assert(glm_g6::same_bits(v_actual, expected));
    }

    // Rollback must keep the backing buffers identical without reallocating or shrinking.
    const auto mark = transaction::capture(cache);
    auto spec = make_block(cache.kv_length, 8, 99);
    attention_detail::append_kv(cache.keys, spec, cache.kv_length, true, cache.max_capacity);
    attention_detail::append_kv(cache.values, spec, cache.kv_length, true, cache.max_capacity);
    cache.kv_length += 8;
    const auto keys_id = transaction::buffer_identity(cache.keys);
    const auto values_id = transaction::buffer_identity(cache.values);
    transaction::restore(cache, mark);
    assert(transaction::buffer_identity(cache.keys) == keys_id);
    assert(transaction::buffer_identity(cache.values) == values_id);
    assert(cache.keys->shape(1) == 131072);
    assert(cache.values->shape(1) == 131072);

    // Next forward append writes in place and matches the unbounded reference at 0 ULP.
    auto retry = make_block(cache.kv_length, 4, 23);
    auto after = attention_detail::append_kv(cache.keys, retry, cache.kv_length, true, cache.max_capacity);
    auto expected = attention_detail::append_kv(unbounded, retry, cache.kv_length, true, 0);
    assert(glm_g6::same_bits(after, expected));
}
}  // namespace

int main() {
    check_grow_append(mx::Device::cpu);
    check_grow_append(mx::Device::gpu);
    const auto lazy_peak = layered_growth_peak(false);
    const auto immediate_peak = layered_growth_peak(true);
    assert(immediate_peak < lazy_peak);
    std::cout << "layered growth peak bytes " << lazy_peak << " -> " << immediate_peak << "\n";
    check_attention(qwen35::kv_heads, qwen35::head_dim,
        [](auto& buffer, const auto& block, int past, int capacity) {
            return qwen35::append_kv(buffer, block, past, capacity);
        });
    AttentionCache flash;
    flash.max_capacity = limit;
    flash.kv_length = 65536;
    auto flash_row = mx::zeros({attention_detail::kv_heads, 1, attention_detail::full_head_dim}, mx::bfloat16);
    assert(attention_detail::can_reuse_kv(flash, flash_row, flash_row));
    flash.kv_length = limit;
    assert(!attention_detail::can_reuse_kv(flash, flash_row, flash_row));
    check_attention(attention_detail::kv_heads, attention_detail::full_head_dim,
        [](auto& buffer, const auto& block, int past, int capacity) {
            return attention_detail::append_kv(buffer, block, past, true, capacity);
        });
    check_rows(limit, 65536);
    check_rows((limit + glm53::pool_width - 1) / glm53::pool_width, 16384);
    check_segmented_1m_and_rollback();
    std::cout << "bounded KV capacity and active-prefix bits match expectations\n";
}
