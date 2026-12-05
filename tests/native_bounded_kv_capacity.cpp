#include "glm53.hpp"
#include "qwen35.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <vector>

namespace {
using namespace vf;
constexpr int limit = 65664;
constexpr std::array chunks{128, 32640, 32768, 1, 127};
static_assert(kv_capacity(1, 17) == 17);
static_assert(kv_capacity(128, limit) == 256);
static_assert(kv_capacity(2048, limit) == 2048);
static_assert(kv_capacity(2049, limit) == limit);
static_assert(kv_capacity(32768, limit) == limit);
static_assert(kv_capacity(32769, limit) == limit);
static_assert(kv_capacity(65537, limit) == limit);
static_assert(kv_capacity(65537, 0) == 131072);
static_assert(kv_capacity(16385, 16416) == 16416);
static_assert(kv_capacity(2048, 1048576) == 2048);
static_assert(kv_capacity(4096, 1048576) == 1048576);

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
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    check_attention(qwen35::kv_heads, qwen35::head_dim, qwen35::append_kv);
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
    std::cout << "bounded KV capacity and active-prefix bits match expectations\n";
}
