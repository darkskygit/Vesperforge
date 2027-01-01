#include "flash_prefill_pipeline.hpp"
#include "glm53.hpp"
#include "qwen35.hpp"
#include "session_transaction.hpp"

#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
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

static_assert(attention_detail::index_bank_capacity(1, 1048576) == 256);
static_assert(attention_detail::index_bank_capacity(256, 1048576) == 256);
static_assert(attention_detail::index_bank_capacity(257, 1048576) == 512);
static_assert(attention_detail::index_bank_capacity(1024, 1048576) == 1024);
static_assert(attention_detail::index_bank_capacity(16384, 1048576) == 16384);
static_assert(attention_detail::index_bank_capacity(16385, 1048576) == 32768);
static_assert(attention_detail::index_bank_capacity(49152, 1048576) == 49152);
static_assert(attention_detail::index_bank_capacity(50000, 1048576) == 65536);
static_assert(attention_detail::index_bank_capacity(131071, 1048576) == 131072);
static_assert(attention_detail::index_bank_capacity(131072, 1048576) == 262144);
static_assert(attention_detail::index_bank_capacity(245760, 1048576) == 262144);
static_assert(attention_detail::index_bank_capacity(245761, 1048576) == 262144);
static_assert(attention_detail::index_bank_capacity(262144, 1048576) == 262144);
static_assert(attention_detail::index_bank_capacity(16385, limit) == 16416);
static_assert(attention_detail::index_bank_capacity(1, 100) == 25);
static_assert(attention_detail::index_bank_capacity(30, 100) == 30);
static_assert(attention_detail::index_bank_capacity(16385, 0) == 32768);
static_assert(attention_detail::index_bank_capacity(245761, 0) == 262144);

constexpr uint64_t kGiB = 1ull << 30;
constexpr int kMaxInt = std::numeric_limits<int>::max();
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 0) == 262144);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 16 * kGiB) == 16384);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 24 * kGiB) == 16384);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 32 * kGiB) == 16384);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 48 * kGiB) == 32768);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 64 * kGiB) == 32768);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 96 * kGiB) == 65536);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 128 * kGiB) == 65536);
static_assert(attention_detail::kv_eager_release_min_capacity(-1, 256 * kGiB) == 262144);
static_assert(attention_detail::kv_eager_release_min_capacity(0, 24 * kGiB) == kMaxInt);
static_assert(attention_detail::kv_eager_release_min_capacity(0, 48 * kGiB) == kMaxInt);
static_assert(attention_detail::kv_eager_release_min_capacity(0, 256 * kGiB) == kMaxInt);
static_assert(attention_detail::kv_eager_release_min_capacity(1, 24 * kGiB) == 65536);
static_assert(attention_detail::kv_eager_release_min_capacity(1, 48 * kGiB) == 65536);
static_assert(attention_detail::kv_eager_release_min_capacity(1, 256 * kGiB) == 65536);

static_assert(attention_detail::index_eager_release_min_blocks(-1) == 16384);
static_assert(attention_detail::index_eager_release_min_blocks(0) == kMaxInt);
static_assert(attention_detail::index_eager_release_min_blocks(1) == 16384);

Array stock_grow(const Array& old, const Array& block, int past, int capacity) {
    auto prefix = attention_detail::kv_prefix(old, past);
    auto next = mx::zeros({block.shape(0), capacity, block.shape(2)}, block.dtype());
    next = mx::slice_update(next, prefix, {0, 0, 0}, prefix.shape());
    return mx::slice_update(next, block, {0, past, 0},
                            {block.shape(0), past + block.shape(1), block.shape(2)});
}

struct ScopedKvFusedGrowEnv {
    std::optional<std::string> prior;
    explicit ScopedKvFusedGrowEnv(const char* value) {
        if (const char* cur = std::getenv("VESPERFORGE_KV_FUSED_GROW")) {
            prior = cur;
        }
        if (value) {
            setenv("VESPERFORGE_KV_FUSED_GROW", value, 1);
        } else {
            unsetenv("VESPERFORGE_KV_FUSED_GROW");
        }
    }
    ~ScopedKvFusedGrowEnv() {
        if (prior) {
            setenv("VESPERFORGE_KV_FUSED_GROW", prior->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_KV_FUSED_GROW");
        }
    }
};

void check_grow_append(mx::Device device) {
    mx::set_default_device(device);
    ScopedKvFusedGrowEnv env("1");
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
    attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
    const auto actual = attention_detail::kv_grow_append(old, block, past, capacity);
    const uint64_t hits = attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed);
    assert(hits == (device == mx::Device::gpu ? 1u : 0u));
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
    {
        ScopedKvFusedGrowEnv env(immediate ? "1" : "0");
        for (auto& bank : banks) {
            if (immediate) {
                attention_detail::append_kv(bank, block, past, true);
            } else {
                bank = stock_grow(*bank, block, past, capacity);
            }
            roots.push_back(*bank);
        }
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

struct ScopedIndexGrowEnv {
    std::optional<std::string> prior;
    explicit ScopedIndexGrowEnv(const char* value) {
        if (const char* cur = std::getenv("VESPERFORGE_QSA_FUSED_INDEX_GROW")) {
            prior = cur;
        }
        if (value) {
            setenv("VESPERFORGE_QSA_FUSED_INDEX_GROW", value, 1);
        } else {
            unsetenv("VESPERFORGE_QSA_FUSED_INDEX_GROW");
        }
    }
    ~ScopedIndexGrowEnv() {
        if (prior) {
            setenv("VESPERFORGE_QSA_FUSED_INDEX_GROW", prior->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_QSA_FUSED_INDEX_GROW");
        }
    }
};

void check_index_bank_grow_parity(mx::Device device) {
    mx::set_default_device(device);
    constexpr int old_rows = 12, add_rows = 5, D = attention_detail::index_head_dim;
    std::vector<uint16_t> old_bits(size_t(old_rows) * (D + 4), 0x3f80);
    for (size_t i = 0; i < old_bits.size(); ++i) {
        old_bits[i] = static_cast<uint16_t>(0x3c00 + (i * 29) % 1024);
    }
    old_bits[2] = 0x7fc7;  // qNaN payload
    old_bits[3] = 0x7f80;  // +Inf
    old_bits[4] = 0xff80;  // -Inf
    old_bits[5] = 0x8000;  // -0.0
    old_bits[6] = 0x7fe1;  // qNaN payload 2
    auto old_base = mx::view(Array(old_bits.begin(), {old_rows, D + 4}, mx::uint16), mx::bfloat16);
    auto old_slice = mx::slice(old_base, {0, 2}, {old_rows, 2 + D});

    std::vector<uint16_t> add_bits(size_t(add_rows) * (D + 4), 0x4000);
    for (size_t i = 0; i < add_bits.size(); ++i) {
        add_bits[i] = static_cast<uint16_t>(0x3e00 + (i * 17) % 1024);
    }
    add_bits[2] = 0x7fd3;  // qNaN
    add_bits[3] = 0x8000;  // -0.0
    add_bits[4] = 0xff80;  // -Inf
    add_bits[5] = 0x7f80;  // +Inf
    auto add_base = mx::view(Array(add_bits.begin(), {add_rows, D + 4}, mx::uint16), mx::bfloat16);
    auto add_slice = mx::slice(add_base, {0, 2}, {add_rows, 2 + D});
    mx::eval(old_slice, add_slice);
    assert(old_slice.offset() == 4 && add_slice.offset() == 4);

    AttentionCache fused, stock;
    fused.max_capacity = 1048576;
    stock.max_capacity = 1048576;
    fused.index_keys = old_slice;
    fused.index_bank_rows = old_rows;
    stock.index_keys = old_slice;
    stock.index_bank_rows = old_rows;

    const auto grows0 = qsa_singleton::bank_grows;
    const auto updates0 = qsa_singleton::bank_updates;
    {
        ScopedIndexGrowEnv env("1");
        attention_detail::append_pooled_index(fused, add_slice, true);
    }
    assert(qsa_singleton::bank_grows == grows0 + 1);
    assert(qsa_singleton::bank_updates == updates0 + 1);
    assert(fused.index_bank_rows == old_rows + add_rows);
    assert(fused.index_keys->shape(0) == 256);

    // Second append fits inside 256 blocks: in-place update without growing.
    auto inplace_rows = mx::slice(add_slice, {0, 0}, {3, D});
    {
        ScopedIndexGrowEnv env("1");
        attention_detail::append_pooled_index(fused, inplace_rows, true);
    }
    assert(qsa_singleton::bank_grows == grows0 + 1);
    assert(qsa_singleton::bank_updates == updates0 + 2);
    assert(fused.index_bank_rows == old_rows + add_rows + 3);

    {
        ScopedIndexGrowEnv env("0");
        attention_detail::append_pooled_index(stock, add_slice, true);
        assert(stock.index_keys->shape(0) == 262144);
        attention_detail::append_pooled_index(stock, inplace_rows, true);
    }
    assert(qsa_singleton::bank_grows == grows0 + 2);
    assert(qsa_singleton::bank_updates == updates0 + 4);
    assert(glm_g6::same_bits(attention_detail::index_prefix(fused),
                             attention_detail::index_prefix(stock)));
    const auto tail = mx::slice(*fused.index_keys, {fused.index_bank_rows, 0},
                                {fused.index_keys->shape(0), D});
    assert(glm_g6::same_bits(tail, mx::zeros(tail.shape(), tail.dtype())));
}

size_t layered_index_growth_peak(bool fused) {
    constexpr int layers = 17, past = 16384, cap_tokens = 131072;
    constexpr int D = attention_detail::index_head_dim;
    std::vector<AttentionCache> caches(layers);
    for (int i = 0; i < layers; ++i) {
        caches[i].max_capacity = cap_tokens;
        auto seed = mx::full({past, D}, Array(float(i + 1) * 0.01f), mx::bfloat16);
        caches[i].index_keys = mx::contiguous(seed);
        caches[i].index_bank_rows = past;
        mx::eval(*caches[i].index_keys);
    }
    mx::synchronize();
    mx::reset_peak_memory();
    const auto block = mx::zeros({1, D}, mx::bfloat16);
    std::vector<Array> roots;
    roots.reserve(layers);
    {
        ScopedIndexGrowEnv env(fused ? "1" : "0");
        for (auto& cache : caches) {
            attention_detail::append_pooled_index(cache, block, true);
            roots.push_back(*cache.index_keys);
        }
    }
    mx::eval(roots);
    mx::synchronize();
    return mx::get_peak_memory();
}

void check_index_bank_bounds_and_rollback() {
    mx::set_default_device(mx::Device::gpu);
    constexpr int one_m = 1048576;
    constexpr int D = attention_detail::index_head_dim;
    constexpr size_t row_bytes = size_t(D) * 2;  // bfloat16

    auto make_rows = [](int rows, uint16_t salt) {
        std::vector<uint16_t> bits(size_t(rows) * D);
        for (size_t i = 0; i < bits.size(); ++i) {
            bits[i] = static_cast<uint16_t>(0x3d00 + (i * 19 + salt) % 1024);
        }
        if (!bits.empty()) bits[0] = 0x7fc9;
        if (bits.size() > 1) bits[1] = 0x8000;
        return mx::view(Array(bits.begin(), {rows, D}, mx::uint16), mx::bfloat16);
    };

    // 4K / 64K / 200K allocated_bytes upper bounds under max_capacity = 1M.
    {
        ScopedIndexGrowEnv env("1");
        AttentionCache cache;
        cache.max_capacity = one_m;

        // 4K tokens = 1024 blocks -> capacity 1024 (256 KiB).
        attention_detail::append_pooled_index(cache, mx::zeros({1024, D}, mx::bfloat16), true);
        assert(cache.index_keys->shape(0) == 1024);
        assert(cache.index_keys->nbytes() == 1024 * row_bytes);

        // 64K tokens = 16384 blocks -> capacity 16384 (4 MiB).
        attention_detail::append_pooled_index(cache, mx::zeros({16384 - 1024, D}, mx::bfloat16), true);
        assert(cache.index_keys->shape(0) == 16384);
        assert(cache.index_keys->nbytes() == 16384 * row_bytes);

        // 200K tokens = 50000 blocks -> capacity 65536 (16 MiB).
        attention_detail::append_pooled_index(cache, mx::zeros({50000 - 16384, D}, mx::bfloat16), true);
        assert(cache.index_keys->shape(0) == 65536);
        assert(cache.index_keys->nbytes() == 65536 * row_bytes);
    }

    // Rollback truncation + cross-slab grow + zero tail + ENV=0 parity.
    {
        AttentionCache fused, stock;
        fused.max_capacity = one_m;
        stock.max_capacity = one_m;
        auto b1 = make_rows(200, 1);
        {
            ScopedIndexGrowEnv env("1");
            attention_detail::append_pooled_index(fused, b1, true);
        }
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(stock, b1, true);
        }
        assert(fused.index_keys->shape(0) == 256);
        assert(stock.index_keys->shape(0) == 262144);

        const auto mark_fused = transaction::capture(fused);
        const auto mark_stock = transaction::capture(stock);
        auto spec = make_rows(50, 77);
        {
            ScopedIndexGrowEnv env("1");
            attention_detail::append_pooled_index(fused, spec, true);
        }
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(stock, spec, true);
        }
        const auto fused_id = transaction::buffer_identity(fused.index_keys);
        transaction::restore(fused, mark_fused);
        transaction::restore(stock, mark_stock);
        assert(transaction::buffer_identity(fused.index_keys) == fused_id);
        assert(fused.index_bank_rows == 200);
        assert(stock.index_bank_rows == 200);

        auto b2 = make_rows(100, 33);
        {
            ScopedIndexGrowEnv env("1");
            attention_detail::append_pooled_index(fused, b2, true);
        }
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(stock, b2, true);
        }
        assert(fused.index_keys->shape(0) == 512);
        assert(fused.index_bank_rows == 300);
        assert(glm_g6::same_bits(attention_detail::index_prefix(fused),
                                 attention_detail::index_prefix(stock)));
        const auto tail = mx::slice(*fused.index_keys, {300, 0}, {512, D});
        assert(glm_g6::same_bits(tail, mx::zeros(tail.shape(), tail.dtype())));
    }

    const auto stock_peak = layered_index_growth_peak(false);
    const auto fused_peak = layered_index_growth_peak(true);
    assert(fused_peak < stock_peak);
    std::cout << "layered index growth peak bytes " << stock_peak << " -> " << fused_peak << "\n";
}
struct ScopedKvZeroCopyEnv {
    std::optional<std::string> prior;
    explicit ScopedKvZeroCopyEnv(const char* value) {
        if (const char* cur = std::getenv("VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK")) {
            prior = cur;
        }
        setenv("VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK", value, 1);
    }
    ~ScopedKvZeroCopyEnv() {
        if (prior) {
            setenv("VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK", prior->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_KV_ZERO_COPY_FIRST_CHUNK");
        }
    }
};

void check_exact_first_chunk_zero_copy() {
    mx::set_default_device(mx::Device::gpu);
    constexpr int heads = 2, rows = 256, dim = 64;
    std::vector<uint16_t> bits(size_t(heads) * rows * dim);
    for (size_t i = 0; i < bits.size(); ++i) {
        bits[i] = static_cast<uint16_t>(0x3c00 + (i * 19) % 1024);
    }
    bits[0] = 0x7fc7;  // qNaN payload
    bits[1] = 0x7f80;  // +Inf
    bits[2] = 0xff80;  // -Inf
    bits[3] = 0x8000;  // -0.0
    bits[4] = 0x7fe1;  // qNaN payload 2
    auto owned = mx::contiguous(mx::view(Array(bits.begin(), {heads, rows, dim}, mx::uint16), mx::bfloat16));
    mx::eval(owned);
    assert(owned.flags().row_contiguous && owned.buffer_size() == owned.nbytes());

    // 1. Evaluated exclusive contiguous block returns zero-copy directly.
    {
        ScopedKvZeroCopyEnv env("1");
        auto actual = attention_detail::kv_grow_append(std::nullopt, owned, 0, rows);
        assert(actual.id() == owned.id());
        assert(glm_g6::same_bits(actual, owned));
    }

    // 2. ENV=0 fallback allocates a fresh copy with bit-exact parity.
    {
        ScopedKvZeroCopyEnv env("0");
        auto fallback = attention_detail::kv_grow_append(std::nullopt, owned, 0, rows);
        assert(fallback.id() != owned.id());
        mx::eval(fallback);
        assert(fallback.buffer_size() == fallback.nbytes());
        assert(glm_g6::same_bits(fallback, owned));
    }

    // 3. Unscheduled CustomKernel output (and ExpandDims(CustomKernel)) returns zero-copy.
    static const auto passthrough = vf::metal_kernel(
        "vf_test_kv_passthrough", {"in"}, {"out"}, R"(
        const uint i = thread_position_in_grid.x;
        out[i] = in[i];
    )", "", false);
    {
        ScopedKvZeroCopyEnv env("1");
        auto lazy_custom = passthrough({owned}, {owned.shape()}, {mx::bfloat16},
                                       {static_cast<int>(owned.size()), 1, 1}, {256, 1, 1},
                                       {}, std::nullopt, false, {})[0];
        assert(lazy_custom.status() == mx::array::Status::unscheduled);
        assert(std::string_view(lazy_custom.primitive().name()) == "CustomKernel");
        auto actual = attention_detail::kv_grow_append(std::nullopt, lazy_custom, 0, rows);
        assert(actual.status() == mx::array::Status::unscheduled);
        assert(actual.id() == lazy_custom.id());
        mx::eval(actual);
        assert(actual.buffer_size() == actual.nbytes());
        assert(glm_g6::same_bits(actual, owned));

        // ExpandDims(CustomKernel) matches append_pooled_index.
        auto flat_in = mx::reshape(owned, {heads * rows, dim});
        mx::eval(flat_in);
        auto lazy_2d = passthrough({flat_in}, {flat_in.shape()}, {mx::bfloat16},
                                   {static_cast<int>(flat_in.size()), 1, 1}, {256, 1, 1},
                                   {}, std::nullopt, false, {})[0];
        auto expanded = mx::expand_dims(lazy_2d, 0);
        assert(expanded.status() == mx::array::Status::unscheduled);
        auto actual_exp = attention_detail::kv_grow_append(std::nullopt, expanded, 0, heads * rows);
        assert(actual_exp.id() == expanded.id());
        mx::eval(actual_exp);
        assert(actual_exp.buffer_size() == actual_exp.nbytes());
        assert(glm_g6::same_bits(actual_exp, mx::expand_dims(flat_in, 0)));
    }

    // 4. Multi-lane mx::slice (unscheduled & evaluated) must not pin the larger parent buffer.
    {
        ScopedKvZeroCopyEnv env("1");
        auto parent = mx::contiguous(mx::concatenate({owned, owned, owned, owned}, 1));
        mx::eval(parent);

        auto lazy_slice = mx::slice(parent, {0, rows, 0}, {heads, 2 * rows, dim});
        assert(lazy_slice.status() == mx::array::Status::unscheduled);
        auto from_lazy_slice = attention_detail::kv_grow_append(std::nullopt, lazy_slice, 0, rows);
        assert(from_lazy_slice.id() != lazy_slice.id());
        mx::eval(from_lazy_slice);
        assert(from_lazy_slice.buffer_size() == from_lazy_slice.nbytes());
        assert(from_lazy_slice.buffer_size() < parent.buffer_size());
        assert(glm_g6::same_bits(from_lazy_slice, owned));

        auto eval_slice = mx::slice(parent, {0, rows, 0}, {heads, 2 * rows, dim});
        mx::eval(eval_slice);
        assert(eval_slice.buffer_size() > eval_slice.nbytes());
        auto from_eval_slice = attention_detail::kv_grow_append(std::nullopt, eval_slice, 0, rows);
        assert(from_eval_slice.id() != eval_slice.id());
        mx::eval(from_eval_slice);
        assert(from_eval_slice.buffer_size() == from_eval_slice.nbytes());
        assert(glm_g6::same_bits(from_eval_slice, owned));

        // ExpandDims(evaluated_slice) must also not pin the parent buffer.
        auto eval_2d_parent = mx::contiguous(mx::reshape(parent, {heads * 4 * rows, dim}));
        mx::eval(eval_2d_parent);
        auto eval_2d_slice = mx::slice(eval_2d_parent, {0, 0}, {rows, dim});
        mx::eval(eval_2d_slice);
        assert(eval_2d_slice.buffer_size() > eval_2d_slice.nbytes());
        auto exp_eval_slice = mx::expand_dims(eval_2d_slice, 0);
        auto from_exp_slice = attention_detail::kv_grow_append(std::nullopt, exp_eval_slice, 0, rows);
        assert(from_exp_slice.id() != exp_eval_slice.id());
        mx::eval(from_exp_slice);
        assert(from_exp_slice.buffer_size() == from_exp_slice.nbytes());
        assert(glm_g6::same_bits(from_exp_slice, exp_eval_slice));
    }

    // 5. Non-row-contiguous transpose view must materialize into a contiguous buffer.
    {
        ScopedKvZeroCopyEnv env("1");
        auto rhd = mx::contiguous(mx::transpose(owned, {1, 0, 2}));
        mx::eval(rhd);
        auto transposed = mx::transpose(rhd, {1, 0, 2});
        auto from_trans = attention_detail::kv_grow_append(std::nullopt, transposed, 0, rows);
        assert(from_trans.id() != transposed.id());
        mx::eval(from_trans);
        assert(from_trans.flags().row_contiguous);
        assert(from_trans.buffer_size() == from_trans.nbytes());
        assert(glm_g6::same_bits(from_trans, owned));
    }
}

void check_qwen_dense_eager_release_below_threshold(mx::Device device) {
    mx::set_default_device(device);
    constexpr int past = 256, capacity = 320, dim = 8;
    static_assert(kv_capacity(past + 1, capacity) == capacity);
    static_assert(capacity < attention_detail::kv_eager_release_min_capacity(-1, 16 * kGiB));
    static_assert(capacity < attention_detail::kv_eager_release_min_capacity(1, 16 * kGiB));

    const std::array<uint16_t, dim> bits{0x7fc7, 0x7f80, 0xff80, 0x8000,
                                         0x3f80, 0xbf80, 0x4020, 0x7fe1};
    auto block = mx::view(Array(bits.begin(), {1, 1, dim}, mx::uint16), mx::bfloat16);
    auto seed = mx::broadcast_to(block, {1, past, dim});
    seed = mx::contiguous(seed);
    mx::eval(seed, block);

    std::optional<Array> stock = seed;
    {
        ScopedKvFusedGrowEnv env("0");
        qwen35::append_kv(stock, block, past, capacity);
        assert(stock->status() == Array::Status::unscheduled);
        mx::eval(*stock);
    }
    for (const char* mode : {static_cast<const char*>(nullptr), "1"}) {
        ScopedKvFusedGrowEnv env(mode);
        std::optional<Array> direct = seed;
        qwen35::append_kv(direct, block, past, capacity);
        const bool decoupled = !mode && device == mx::Device::gpu;
        if (decoupled) {
            assert(direct->status() == Array::Status::unscheduled);
            assert(!direct->inputs().empty());
            assert(direct->inputs()[0].status() != Array::Status::unscheduled);
        } else {
            assert(direct->is_available() && !direct->has_primitive());
        }

        std::optional<Array> deferred = seed;
        bool grew = false;
        qwen35::append_kv(deferred, block, past, capacity, &grew);
        assert(grew == !decoupled);
        if (grew) mx::eval(*deferred);
        mx::eval(*direct, *deferred);
        assert(direct->shape(1) == capacity && deferred->shape(1) == capacity);
        assert(glm_g6::same_bits(*stock, *direct));
        assert(glm_g6::same_bits(*stock, *deferred));
    }
}

void check_kv_fused_grow_three_state() {
    mx::set_default_device(mx::Device::gpu);

    // 1. Mode parsing and capacity gating boundaries.
    {
        ScopedKvFusedGrowEnv unset_env(nullptr);
        assert(attention_detail::kv_fused_grow_mode() == -1);
        assert(!attention_detail::kv_fused_grow_active(256));
        assert(!attention_detail::kv_fused_grow_active(65536));
        assert(!attention_detail::kv_fused_grow_active(131072));
        assert(!attention_detail::kv_fused_grow_active(196608));
        assert(!attention_detail::kv_fused_grow_active(200000));
        assert(!attention_detail::kv_fused_grow_active(262143));
        assert(attention_detail::kv_fused_grow_active(262144));
        assert(attention_detail::kv_fused_grow_active(327680));
    }
    {
        ScopedKvFusedGrowEnv off_env("0");
        assert(attention_detail::kv_fused_grow_mode() == 0);
        assert(!attention_detail::kv_fused_grow_active(65536));
        assert(!attention_detail::kv_fused_grow_active(131072));
        assert(!attention_detail::kv_fused_grow_active(262144));
        assert(!attention_detail::kv_fused_grow_active(327680));
    }
    {
        ScopedKvFusedGrowEnv on_env("1");
        assert(attention_detail::kv_fused_grow_mode() == 1);
        assert(attention_detail::kv_fused_grow_active(256));
        assert(attention_detail::kv_fused_grow_active(65536));
        assert(attention_detail::kv_fused_grow_active(131072));
        assert(attention_detail::kv_fused_grow_active(262144));
    }

    // 2. Cold first-chunk zero-copy remains active across all three modes.
    {
        constexpr int heads = 1, rows = 256, dim = 16;
        auto owned = mx::contiguous(mx::full({heads, rows, dim}, Array(1.5f), mx::bfloat16));
        mx::eval(owned);
        ScopedKvZeroCopyEnv zc_env("1");
        for (const char* env_val : {static_cast<const char*>(nullptr), "0", "1"}) {
            ScopedKvFusedGrowEnv env(env_val);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            auto actual = attention_detail::kv_grow_append(std::nullopt, owned, 0, rows);
            assert(actual.id() == owned.id());
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 0u);
        }
    }

    // 3. Three-state large_replacement, fused hit count, eager eval, and 0-ULP parity
    // across capacity in {16384, 32768, 65536, 131072, 262144, 524288}.
    struct GrowCase {
        int past;
        int expected_cap;
        bool expect_fused_auto;
        bool expect_eager_auto;
    };
    const int eager_min = attention_detail::kv_eager_release_min_capacity(
        -1, attention_detail::kv_grow_working_set_bytes());
    constexpr int heads = 1, dim = 8, max_cap = 1048576;
    const std::array<GrowCase, 6> cases{{
        {8192, 16384, false, 16384 >= eager_min},
        {16384, 32768, false, 32768 >= eager_min},
        {32768, 65536, false, 65536 >= eager_min},
        {65536, 131072, false, 131072 >= eager_min},
        {196608, 262144, true, 262144 >= eager_min},
        {458752, 524288, true, 524288 >= eager_min},
    }};

    std::vector<uint16_t> block_bits{0x7fc7, 0x7f80, 0xff80, 0x8000,
                                     0x3f80, 0xbf80, 0x4020, 0x7fe1};
    auto block = mx::contiguous(
        mx::view(Array(block_bits.begin(), {heads, 1, dim}, mx::uint16), mx::bfloat16));
    mx::eval(block);

    for (const auto& c : cases) {
        auto seed = mx::contiguous(mx::full({heads, c.past, dim}, Array(1.25f), mx::bfloat16));
        // Embed special IEEE bits in the first row of the existing prefix.
        seed = mx::slice_update(seed, block, {0, 0, 0}, {heads, 1, dim});
        mx::eval(seed);

        auto run_mode = [&](const char* env_val, bool expect_fused, bool expect_eager) {
            ScopedKvFusedGrowEnv env(env_val);

            // Out-param large_replacement path.
            std::optional<Array> buf_flag = seed;
            bool large_replacement = false;
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            auto prefix = attention_detail::append_kv(buf_flag, block, c.past, true, max_cap,
                                                      &large_replacement);
            const uint64_t hits_flag =
                attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed);
            assert(buf_flag->shape(1) == c.expected_cap);
            assert(prefix.shape(1) == c.past + 1);
            assert(hits_flag == (expect_fused ? 1u : 0u));
            assert(large_replacement == expect_eager);

            // Direct mx::eval path (large_replacement == nullptr).
            std::optional<Array> buf_direct = seed;
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_kv(buf_direct, block, c.past, true, max_cap, nullptr);
            const uint64_t hits_direct =
                attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed);
            const bool eager = buf_direct->is_available() && !buf_direct->has_primitive();
            assert(buf_direct->shape(1) == c.expected_cap);
            assert(hits_direct == (expect_fused ? 1u : 0u));
            assert(eager == expect_eager);

            Array out = *buf_flag;
            mx::eval(out, *buf_direct);
            assert(glm_g6::same_bits(out, *buf_direct));
            return out;
        };

        auto out_0 = run_mode("0", false, false);
        auto out_1 = run_mode("1", true, c.expected_cap >= 65536);
        assert(glm_g6::same_bits(out_1, out_0));

        // Auto mode (-1): below eager_min behaves like stock; at >= eager_min decouples prefix
        // slab release from the incoming block without draining lazy inputs.
        {
            ScopedKvFusedGrowEnv env(nullptr);
            std::optional<Array> buf_bits = seed;
            bool large_replacement = false;
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            auto prefix = attention_detail::append_kv(buf_bits, block, c.past, true, max_cap,
                                                      &large_replacement);
            assert(buf_bits->shape(1) == c.expected_cap);
            assert(prefix.shape(1) == c.past + 1);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) ==
                   (c.expect_fused_auto ? 1u : 0u));
            assert(!large_replacement);
            mx::eval(*buf_bits);
            assert(glm_g6::same_bits(*buf_bits, out_0));
            assert(glm_g6::same_bits(*buf_bits, out_1));

            if (c.expect_eager_auto) {
                auto lazy_block = mx::add(block, mx::zeros_like(block));
                assert(lazy_block.status() == Array::Status::unscheduled);

                std::optional<Array> buf_lazy = seed;
                bool flag_lazy = false;
                attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
                auto lazy_prefix = attention_detail::append_kv(buf_lazy, lazy_block, c.past, true,
                                                               max_cap, &flag_lazy);
                assert(buf_lazy->shape(1) == c.expected_cap);
                assert(lazy_prefix.shape(1) == c.past + 1);
                assert(!flag_lazy);
                assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) ==
                       (c.expect_fused_auto ? 1u : 0u));
                assert(lazy_block.status() == Array::Status::unscheduled);
                assert(buf_lazy->status() == Array::Status::unscheduled &&
                       buf_lazy->has_primitive());
                assert(!buf_lazy->inputs().empty() &&
                       buf_lazy->inputs()[0].status() != Array::Status::unscheduled);

                std::optional<Array> buf_ref0 = seed;
                {
                    ScopedKvFusedGrowEnv e0("0");
                    attention_detail::append_kv(buf_ref0, lazy_block, c.past, true, max_cap);
                }
                std::optional<Array> buf_ref1 = seed;
                {
                    ScopedKvFusedGrowEnv e1("1");
                    attention_detail::append_kv(buf_ref1, lazy_block, c.past, true, max_cap);
                }
                mx::eval(*buf_lazy, *buf_ref0, *buf_ref1);
                assert(glm_g6::same_bits(*buf_lazy, *buf_ref0));
                assert(glm_g6::same_bits(*buf_lazy, *buf_ref1));
            }
        }
    }

    // 3b. Decoupled append_attention_kv with non-contiguous transposed lazy K/V inputs.
    {
        constexpr int kv_h = 2, kv_d = 16, past = 196608, rows = 4;
        auto make_seed = [&](float v) {
            auto s = mx::contiguous(mx::full({kv_h, past, kv_d}, Array(v), mx::bfloat16));
            auto row = mx::contiguous(mx::view(
                Array(std::vector<uint16_t>{0x7fc7, 0x7fe1, 0x8000, 0x7f80, 0xff80, 0x3f80, 0xbf80,
                                            0x4020, 0x7fc7, 0x7fe1, 0x8000, 0x7f80, 0xff80, 0x3f80,
                                            0xbf80, 0x4020}
                          .begin(),
                      {1, 1, kv_d}, mx::uint16),
                mx::bfloat16));
            s = mx::slice_update(s, row, {0, 0, 0}, {1, 1, kv_d});
            mx::eval(s);
            return s;
        };
        auto k_seed = make_seed(1.25f);
        auto v_seed = make_seed(-0.5f);
        auto k_rhd = mx::contiguous(mx::full({rows, kv_h, kv_d}, Array(0.75f), mx::bfloat16));
        auto v_rhd = mx::contiguous(mx::full({rows, kv_h, kv_d}, Array(-1.25f), mx::bfloat16));
        mx::eval(k_rhd, v_rhd);

        auto k_lazy = mx::transpose(mx::add(k_rhd, mx::zeros_like(k_rhd)), {1, 0, 2});
        auto v_lazy = mx::transpose(mx::add(v_rhd, mx::zeros_like(v_rhd)), {1, 0, 2});
        assert(k_lazy.status() == Array::Status::unscheduled);
        assert(v_lazy.status() == Array::Status::unscheduled);

        AttentionCache auto_cache;
        auto_cache.max_capacity = max_cap;
        auto_cache.keys = k_seed;
        auto_cache.values = v_seed;
        auto_cache.kv_length = past;
        {
            ScopedKvFusedGrowEnv env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            Array k_in = k_lazy, v_in = v_lazy;
            attention_detail::append_attention_kv(auto_cache, k_in, v_in, past, true);
            assert(auto_cache.keys->shape(1) == 262144);
            assert(auto_cache.values->shape(1) == 262144);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 2u);
            assert(k_lazy.status() == Array::Status::unscheduled);
            assert(v_lazy.status() == Array::Status::unscheduled);
            assert(auto_cache.keys->status() == Array::Status::unscheduled &&
                   auto_cache.keys->has_primitive());
            assert(auto_cache.values->status() == Array::Status::unscheduled &&
                   auto_cache.values->has_primitive());
            assert(!auto_cache.keys->inputs().empty() &&
                   auto_cache.keys->inputs()[0].status() != Array::Status::unscheduled);
            assert(!auto_cache.values->inputs().empty() &&
                   auto_cache.values->inputs()[0].status() != Array::Status::unscheduled);
        }

        auto run_ref = [&](const char* env_val) {
            ScopedKvFusedGrowEnv env(env_val);
            AttentionCache c;
            c.max_capacity = max_cap;
            c.keys = k_seed;
            c.values = v_seed;
            c.kv_length = past;
            Array k_in = k_lazy, v_in = v_lazy;
            attention_detail::append_attention_kv(c, k_in, v_in, past, true);
            mx::eval(*c.keys, *c.values);
            return c;
        };
        auto ref0 = run_ref("0");
        auto ref1 = run_ref("1");
        mx::eval(*auto_cache.keys, *auto_cache.values);
        assert(glm_g6::same_bits(*auto_cache.keys, *ref0.keys));
        assert(glm_g6::same_bits(*auto_cache.values, *ref0.values));
        assert(glm_g6::same_bits(*auto_cache.keys, *ref1.keys));
        assert(glm_g6::same_bits(*auto_cache.values, *ref1.values));
    }

    // 3c. Non-256-divisible capacity (262147) and past == 0 replacement under auto mode.
    {
        constexpr int odd_cap = 262147;
        // past > 0 with odd capacity exercises threadgroup bounds guards.
        constexpr int odd_past = 196608;
        auto odd_seed = mx::contiguous(mx::full({heads, odd_past, dim}, Array(0.5f), mx::bfloat16));
        odd_seed = mx::slice_update(odd_seed, block, {0, 0, 0}, {heads, 1, dim});
        mx::eval(odd_seed);

        auto odd_lazy = mx::add(block, mx::zeros_like(block));
        assert(odd_lazy.status() == Array::Status::unscheduled);
        std::optional<Array> odd_auto = odd_seed;
        {
            ScopedKvFusedGrowEnv env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_kv(odd_auto, odd_lazy, odd_past, true, odd_cap);
            assert(odd_auto->shape(1) == odd_cap);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 1u);
            assert(odd_lazy.status() == Array::Status::unscheduled);
            assert(odd_auto->status() == Array::Status::unscheduled && odd_auto->has_primitive());
            assert(!odd_auto->inputs().empty() &&
                   odd_auto->inputs()[0].status() != Array::Status::unscheduled);
        }
        std::optional<Array> odd_ref0 = odd_seed, odd_ref1 = odd_seed;
        {
            ScopedKvFusedGrowEnv env("0");
            attention_detail::append_kv(odd_ref0, odd_lazy, odd_past, true, odd_cap);
        }
        {
            ScopedKvFusedGrowEnv env("1");
            attention_detail::append_kv(odd_ref1, odd_lazy, odd_past, true, odd_cap);
        }
        mx::eval(*odd_auto, *odd_ref0, *odd_ref1);
        assert(glm_g6::same_bits(*odd_auto, *odd_ref0));
        assert(glm_g6::same_bits(*odd_auto, *odd_ref1));

        // past == 0 replacement into odd_cap with existing buffer.
        constexpr int replace_rows = 131074;
        auto small_old = mx::contiguous(mx::full({heads, 256, dim}, Array(-2.0f), mx::bfloat16));
        auto big_block =
            mx::contiguous(mx::full({heads, replace_rows, dim}, Array(0.25f), mx::bfloat16));
        big_block = mx::slice_update(big_block, block, {0, 0, 0}, {heads, 1, dim});
        mx::eval(small_old, big_block);

        auto big_lazy = mx::add(big_block, mx::zeros_like(big_block));
        assert(big_lazy.status() == Array::Status::unscheduled);
        std::optional<Array> rep_auto = small_old;
        {
            ScopedKvFusedGrowEnv env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_kv(rep_auto, big_lazy, 0, true, odd_cap);
            assert(rep_auto->shape(1) == odd_cap);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 1u);
            assert(big_lazy.status() == Array::Status::unscheduled);
            assert(rep_auto->status() == Array::Status::unscheduled && rep_auto->has_primitive());
        }
        std::optional<Array> rep_ref0 = small_old, rep_ref1 = small_old;
        {
            ScopedKvFusedGrowEnv env("0");
            attention_detail::append_kv(rep_ref0, big_lazy, 0, true, odd_cap);
        }
        {
            ScopedKvFusedGrowEnv env("1");
            attention_detail::append_kv(rep_ref1, big_lazy, 0, true, odd_cap);
        }
        mx::eval(*rep_auto, *rep_ref0, *rep_ref1);
        assert(glm_g6::same_bits(*rep_auto, *rep_ref0));
        assert(glm_g6::same_bits(*rep_auto, *rep_ref1));
    }

    // 3d. In-place buffer donation check for decoupled auto growth on a large slab.
    {
        constexpr int d_heads = 2, d_past = 196608, d_cap = 262144, d_dim = 128;
        const size_t new_slab_bytes =
            size_t(d_heads) * size_t(d_cap) * size_t(d_dim) * sizeof(uint16_t);
        auto d_seed = mx::contiguous(mx::full({d_heads, d_past, d_dim}, Array(1.0f), mx::bfloat16));
        auto d_block = mx::contiguous(mx::full({d_heads, 1, d_dim}, Array(-1.0f), mx::bfloat16));
        mx::eval(d_seed, d_block);
        mx::synchronize();
        mx::clear_cache();

        auto d_lazy = mx::add(d_block, mx::zeros_like(d_block));
        assert(d_lazy.status() == Array::Status::unscheduled);
        std::optional<Array> d_buf = std::move(d_seed);
        d_seed = Array(0.0f);
        {
            ScopedKvFusedGrowEnv env(nullptr);
            attention_detail::append_kv(d_buf, d_lazy, d_past, true, max_cap);
            assert(d_buf->shape(1) == d_cap);
            assert(d_lazy.status() == Array::Status::unscheduled);
            assert(d_buf->status() == Array::Status::unscheduled && d_buf->has_primitive());
            assert(!d_buf->inputs().empty() &&
                   d_buf->inputs()[0].status() != Array::Status::unscheduled);
            const void* pre_ptr = d_buf->inputs()[0].data<void>();
            mx::reset_peak_memory();
            mx::eval(*d_buf);
            mx::synchronize();
            const void* post_ptr = d_buf->data<void>();
            const size_t peak_bytes = mx::get_peak_memory();
            std::cout << "decoupled slab donate pre_ptr=" << pre_ptr << " post_ptr=" << post_ptr
                      << " peak_bytes=" << peak_bytes << " new_slab_bytes=" << new_slab_bytes
                      << "\n";
            assert(pre_ptr != nullptr && post_ptr == pre_ptr);
            assert(peak_bytes <= (new_slab_bytes * 11) / 10 + (16ull << 20));
        }
        d_buf.reset();
        mx::synchronize();
        mx::clear_cache();

        // Batched K+V release in append_attention_kv must also donate both slabs in place.
        {
            auto k_seed = mx::contiguous(mx::full({d_heads, d_past, d_dim}, Array(1.0f), mx::bfloat16));
            auto v_seed = mx::contiguous(mx::full({d_heads, d_past, d_dim}, Array(-0.5f), mx::bfloat16));
            mx::eval(k_seed, v_seed);
            mx::synchronize();
            mx::clear_cache();

            auto k_lazy = mx::add(d_block, mx::zeros_like(d_block));
            auto v_lazy = mx::add(d_block, mx::zeros_like(d_block));
            AttentionCache kv_cache;
            kv_cache.max_capacity = max_cap;
            kv_cache.keys = std::move(k_seed);
            kv_cache.values = std::move(v_seed);
            kv_cache.kv_length = d_past;
            k_seed = Array(0.0f);
            v_seed = Array(0.0f);

            ScopedKvFusedGrowEnv env(nullptr);
            Array k_in = k_lazy, v_in = v_lazy;
            attention_detail::append_attention_kv(kv_cache, k_in, v_in, d_past, true);
            assert(k_lazy.status() == Array::Status::unscheduled);
            assert(v_lazy.status() == Array::Status::unscheduled);
            const void* k_pre = kv_cache.keys->inputs()[0].data<void>();
            const void* v_pre = kv_cache.values->inputs()[0].data<void>();
            mx::reset_peak_memory();
            mx::eval(*kv_cache.keys, *kv_cache.values);
            mx::synchronize();
            const void* k_post = kv_cache.keys->data<void>();
            const void* v_post = kv_cache.values->data<void>();
            const size_t kv_peak = mx::get_peak_memory();
            assert(k_pre != nullptr && k_post == k_pre);
            assert(v_pre != nullptr && v_post == v_pre);
            assert(kv_peak <= (2 * new_slab_bytes * 11) / 10 + (16ull << 20));
        }
    }

    // 4. Pooled index growth activates the decoupled prefix path at 16384 blocks (64K tokens)
    // in auto mode without draining lazy inputs and preserves exact IEEE bit patterns.
    {
        constexpr int D = attention_detail::index_head_dim;
        constexpr int start_blocks = 8192;
        constexpr int add_blocks = 8192;
        std::vector<uint16_t> special_row(D, 0x3f80);
        special_row[0] = 0x7fc7;
        special_row[1] = 0x7fe1;
        special_row[2] = 0x8000;
        special_row[3] = 0x7f80;
        special_row[4] = 0xff80;
        auto special = mx::contiguous(
            mx::view(Array(special_row.begin(), {1, D}, mx::uint16), mx::bfloat16));
        auto seed = mx::contiguous(mx::full({start_blocks, D}, Array(1.25f), mx::bfloat16));
        seed = mx::slice_update(seed, special, {0, 0}, {1, D});
        auto add = mx::contiguous(mx::full({add_blocks, D}, Array(-0.75f), mx::bfloat16));
        add = mx::slice_update(add, special, {0, 0}, {1, D});
        mx::eval(seed, add);

        // Special IEEE bits parity across auto, stock, and forced modes.
        AttentionCache auto_bits_cache;
        auto_bits_cache.max_capacity = max_cap;
        auto_bits_cache.index_keys = seed;
        auto_bits_cache.index_bank_rows = start_blocks;
        {
            ScopedIndexGrowEnv env(nullptr);
            ScopedKvFusedGrowEnv kv_env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_pooled_index(auto_bits_cache, add, true);
            assert(auto_bits_cache.index_keys->shape(0) == 16384);
            assert(auto_bits_cache.index_bank_rows == 16384);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 1u);
            assert(auto_bits_cache.index_keys->status() == Array::Status::unscheduled &&
                   auto_bits_cache.index_keys->has_primitive());
            assert(!auto_bits_cache.index_keys->inputs().empty() &&
                   auto_bits_cache.index_keys->inputs()[0].status() != Array::Status::unscheduled);
        }

        AttentionCache stock_cache;
        stock_cache.max_capacity = max_cap;
        stock_cache.index_keys = seed;
        stock_cache.index_bank_rows = start_blocks;
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(stock_cache, add, true);
        }
        AttentionCache forced_cache;
        forced_cache.max_capacity = max_cap;
        forced_cache.index_keys = seed;
        forced_cache.index_bank_rows = start_blocks;
        {
            ScopedIndexGrowEnv env("1");
            attention_detail::append_pooled_index(forced_cache, add, true);
            assert(forced_cache.index_keys->is_available() &&
                   !forced_cache.index_keys->has_primitive());
        }
        mx::eval(*auto_bits_cache.index_keys, *stock_cache.index_keys);
        assert(glm_g6::same_bits(attention_detail::index_prefix(auto_bits_cache),
                                 attention_detail::index_prefix(stock_cache)));
        assert(glm_g6::same_bits(attention_detail::index_prefix(auto_bits_cache),
                                 attention_detail::index_prefix(forced_cache)));

        // Lazy input must stay unscheduled after auto append_pooled_index.
        auto lazy_add = mx::add(add, mx::zeros_like(add));
        assert(lazy_add.status() == Array::Status::unscheduled);
        AttentionCache auto_lazy_cache;
        auto_lazy_cache.max_capacity = max_cap;
        auto_lazy_cache.index_keys = seed;
        auto_lazy_cache.index_bank_rows = start_blocks;
        {
            ScopedIndexGrowEnv env(nullptr);
            ScopedKvFusedGrowEnv kv_env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_pooled_index(auto_lazy_cache, lazy_add, true);
            assert(auto_lazy_cache.index_keys->shape(0) == 16384);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 1u);
            assert(lazy_add.status() == Array::Status::unscheduled);
            assert(auto_lazy_cache.index_keys->status() == Array::Status::unscheduled &&
                   auto_lazy_cache.index_keys->has_primitive());
            assert(!auto_lazy_cache.index_keys->inputs().empty() &&
                   auto_lazy_cache.index_keys->inputs()[0].status() != Array::Status::unscheduled);
        }
        AttentionCache stock_lazy_cache;
        stock_lazy_cache.max_capacity = max_cap;
        stock_lazy_cache.index_keys = seed;
        stock_lazy_cache.index_bank_rows = start_blocks;
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(stock_lazy_cache, lazy_add, true);
        }
        mx::eval(*auto_lazy_cache.index_keys, *stock_lazy_cache.index_keys);
        assert(glm_g6::same_bits(attention_detail::index_prefix(auto_lazy_cache),
                                 attention_detail::index_prefix(stock_lazy_cache)));

        // start == 0 replacement into non-256-divisible block capacity (16385).
        constexpr int odd_idx_blocks = 16385;
        constexpr int odd_idx_max_cap = odd_idx_blocks * attention_detail::block_size;
        auto rep_add = mx::contiguous(mx::full({8193, D}, Array(0.5f), mx::bfloat16));
        rep_add = mx::slice_update(rep_add, special, {0, 0}, {1, D});
        auto old_idx = mx::zeros({0, D}, mx::bfloat16);
        mx::eval(rep_add, old_idx);
        auto rep_lazy = mx::add(rep_add, mx::zeros_like(rep_add));
        assert(rep_lazy.status() == Array::Status::unscheduled);

        AttentionCache rep_auto_idx;
        rep_auto_idx.max_capacity = odd_idx_max_cap;
        rep_auto_idx.index_keys = old_idx;
        rep_auto_idx.index_bank_rows = 0;
        {
            ScopedIndexGrowEnv env(nullptr);
            ScopedKvFusedGrowEnv kv_env(nullptr);
            attention_detail::kv_grow_fused_hits.store(0, std::memory_order_relaxed);
            attention_detail::append_pooled_index(rep_auto_idx, rep_lazy, true);
            assert(rep_auto_idx.index_keys->shape(0) == odd_idx_blocks);
            assert(attention_detail::kv_grow_fused_hits.load(std::memory_order_relaxed) == 1u);
            assert(rep_lazy.status() == Array::Status::unscheduled);
        }
        AttentionCache rep_stock_idx;
        rep_stock_idx.max_capacity = odd_idx_max_cap;
        rep_stock_idx.index_keys = old_idx;
        rep_stock_idx.index_bank_rows = 0;
        {
            ScopedIndexGrowEnv env("0");
            attention_detail::append_pooled_index(rep_stock_idx, rep_lazy, true);
        }
        mx::eval(*rep_auto_idx.index_keys, *rep_stock_idx.index_keys);
        assert(glm_g6::same_bits(attention_detail::index_prefix(rep_auto_idx),
                                 attention_detail::index_prefix(rep_stock_idx)));
    }

    // 5. Multi-layer flash_prefill_pipeline 0-ULP parity across KV and index growth.
    {
        constexpr int num_layers = 4;
        constexpr int kv_h = 2, kv_d = 16, idx_d = attention_detail::index_head_dim;
        constexpr int past_tok = 65536, chunk_tok = 64;
        constexpr int past_blk = past_tok / attention_detail::block_size;
        constexpr int chunk_blk = chunk_tok / attention_detail::block_size;

        auto make_kv_seed = [&](int layer) {
            return mx::contiguous(
                mx::full({kv_h, past_tok, kv_d}, Array(float(layer + 1) * 0.25f), mx::bfloat16));
        };
        auto make_idx_seed = [&](int layer) {
            return mx::contiguous(
                mx::full({past_blk, idx_d}, Array(float(layer + 1) * 0.5f), mx::bfloat16));
        };
        auto k_add = mx::contiguous(mx::full({kv_h, chunk_tok, kv_d}, Array(-1.5f), mx::bfloat16));
        auto v_add = mx::contiguous(mx::full({kv_h, chunk_tok, kv_d}, Array(2.25f), mx::bfloat16));
        auto idx_add = mx::contiguous(mx::full({chunk_blk, idx_d}, Array(0.75f), mx::bfloat16));
        mx::eval(k_add, v_add, idx_add);

        auto run_pipeline = [&](const char* kv_env, const char* idx_env) {
            ScopedKvFusedGrowEnv e1(kv_env);
            ScopedIndexGrowEnv e2(idx_env);
            std::vector<AttentionCache> caches(num_layers);
            for (int l = 0; l < num_layers; ++l) {
                caches[l].max_capacity = max_cap;
                caches[l].keys = make_kv_seed(l);
                caches[l].values = make_kv_seed(l);
                caches[l].kv_length = past_tok;
                caches[l].index_keys = make_idx_seed(l);
                caches[l].index_bank_rows = past_blk;
                mx::eval(*caches[l].keys, *caches[l].values, *caches[l].index_keys);
            }
            flash_prefill_pipeline::Pipeline pipe;
            Array hidden = mx::zeros({chunk_tok, kv_d}, mx::bfloat16);
            for (int l = 0; l < num_layers; ++l) {
                Array k = k_add, v = v_add;
                attention_detail::append_attention_kv(caches[l], k, v, past_tok, true);
                caches[l].kv_length = past_tok + chunk_tok;
                attention_detail::append_pooled_index(caches[l], idx_add, true);
                pipe.keep(caches[l].keys);
                pipe.keep(caches[l].values);
                pipe.keep(caches[l].index_keys);
                hidden = hidden + mx::sum(mx::slice(k, {0, past_tok, 0},
                                                    {kv_h, past_tok + chunk_tok, kv_d}),
                                          0);
            }
            pipe.submit(hidden);
            pipe.fence();
            return caches;
        };

        auto auto_caches = run_pipeline(nullptr, nullptr);
        auto stock_caches = run_pipeline("0", "0");
        for (int l = 0; l < num_layers; ++l) {
            assert(glm_g6::same_bits(
                attention_detail::kv_prefix(*auto_caches[l].keys, past_tok + chunk_tok),
                attention_detail::kv_prefix(*stock_caches[l].keys, past_tok + chunk_tok)));
            assert(glm_g6::same_bits(
                attention_detail::kv_prefix(*auto_caches[l].values, past_tok + chunk_tok),
                attention_detail::kv_prefix(*stock_caches[l].values, past_tok + chunk_tok)));
            assert(glm_g6::same_bits(attention_detail::index_prefix(auto_caches[l]),
                                     attention_detail::index_prefix(stock_caches[l])));
        }
    }
}
void check_contiguous_kv_slab_retirement() {
    mx::set_default_device(mx::Device::gpu);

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

    // 1. Multi-round doubling parity (256 -> 512 -> 1024) and flush counts on paired qwen35 KV.
    {
        constexpr int heads = qwen35::kv_heads;
        constexpr int dim = 32;
        constexpr int max_cap = 2048;
        auto make_block = [&](int past, int count, uint16_t salt) {
            std::vector<uint16_t> bits(size_t(heads) * size_t(count) * size_t(dim));
            for (size_t i = 0; i < bits.size(); ++i) {
                bits[i] = static_cast<uint16_t>(0x3e00 + (i * 19 + past * 13 + salt * 7) % 1024);
            }
            bits[0] = 0x8000;
            bits[1] = 0x7fc7;
            bits[2] = 0x7f80;
            bits[3] = 0xff80;
            return mx::contiguous(
                mx::view(Array(bits.begin(), {heads, count, dim}, mx::uint16), mx::bfloat16));
        };

        struct Step {
            int count;
            int expected_cap;
            uint64_t expected_flushes;
        };
        const std::array<Step, 5> steps{{
            {128, 256, 0u},
            {64, 256, 0u},
            {65, 512, 1u},
            {100, 512, 0u},
            {200, 1024, 1u},
        }};

        qwen35::Cache retired_cache;
        retired_cache.max_capacity = max_cap;
        qwen35::Cache stock_cache;
        stock_cache.max_capacity = max_cap;

        int past = 0;
        for (const auto& s : steps) {
            auto k_blk = make_block(past, s.count, 1);
            auto v_blk = make_block(past, s.count, 2);
            mx::eval(k_blk, v_blk);

            {
                ScopedKvFusedGrowEnv env(nullptr);
                attention_detail::kv_slab_retire_flushes.store(0, std::memory_order_relaxed);
                bool grew = false;
                bool retired_slab = false;
                std::vector<Array> release_slabs;
                qwen35::append_kv(retired_cache.keys, k_blk, past, retired_cache.max_capacity,
                                  &grew, &release_slabs, &retired_slab);
                qwen35::append_kv(retired_cache.values, v_blk, past, retired_cache.max_capacity,
                                  &grew, &release_slabs, &retired_slab);
                attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab,
                                                        retired_cache.keys, retired_cache.values);
                const uint64_t flushes =
                    attention_detail::kv_slab_retire_flushes.load(std::memory_order_relaxed);
                assert(flushes == s.expected_flushes);
                if (s.expected_flushes > 0) {
                    assert(mx::get_cache_memory() == 0);
                }
            }
            {
                ScopedKvFusedGrowEnv env("0");
                qwen35::append_kv(stock_cache.keys, k_blk, past, stock_cache.max_capacity);
                qwen35::append_kv(stock_cache.values, v_blk, past, stock_cache.max_capacity);
            }
            past += s.count;
            assert(retired_cache.keys->shape(1) == s.expected_cap);
            assert(retired_cache.values->shape(1) == s.expected_cap);
            assert(same_raw_bits(attention_detail::kv_prefix(*retired_cache.keys, past),
                                 attention_detail::kv_prefix(*stock_cache.keys, past)));
            assert(same_raw_bits(attention_detail::kv_prefix(*retired_cache.values, past),
                                 attention_detail::kv_prefix(*stock_cache.values, past)));
        }
    }

    // 2. Paired K and V growth in append_attention_kv flushes once and clears cache.
    for (const char* mode : {static_cast<const char*>(nullptr), "1"}) {
        constexpr int heads = 2;
        constexpr int dim = 32;
        const int eager_min = attention_detail::kv_eager_release_min_capacity(
            mode ? 1 : -1, attention_detail::kv_grow_working_set_bytes());
        const int past = eager_min;
        const int max_cap = eager_min * 2;

        auto k_seed = mx::contiguous(mx::full({heads, past, dim}, Array(1.25f), mx::bfloat16));
        auto v_seed = mx::contiguous(mx::full({heads, past, dim}, Array(-0.75f), mx::bfloat16));
        auto k_add = mx::contiguous(mx::full({heads, 2, dim}, Array(0.5f), mx::bfloat16));
        auto v_add = mx::contiguous(mx::full({heads, 2, dim}, Array(-1.5f), mx::bfloat16));
        mx::eval(k_seed, v_seed, k_add, v_add);
        mx::synchronize();
        mx::clear_cache();

        AttentionCache actual;
        actual.max_capacity = max_cap;
        actual.keys = std::move(k_seed);
        actual.values = std::move(v_seed);
        actual.kv_length = past;

        {
            ScopedKvFusedGrowEnv env(mode);
            attention_detail::kv_slab_retire_flushes.store(0, std::memory_order_relaxed);
            Array k_in = k_add;
            Array v_in = v_add;
            attention_detail::append_attention_kv(actual, k_in, v_in, past, true);
            assert(attention_detail::kv_slab_retire_flushes.load(std::memory_order_relaxed) == 1u);
            assert(mx::get_cache_memory() == 0);

            // Steady-state append without growth must never flush.
            Array k_next = k_add;
            Array v_next = v_add;
            attention_detail::append_attention_kv(actual, k_next, v_next, past + 2, true);
            assert(attention_detail::kv_slab_retire_flushes.load(std::memory_order_relaxed) == 1u);
        }
        actual.keys.reset();
        actual.values.reset();
        mx::synchronize();
        mx::clear_cache();
    }

    // 3. Sixteen-layer contiguous KV doubling clears old slabs per layer and cuts peak memory.
    {
        constexpr int num_layers = 16;
        constexpr int heads = qwen35::kv_heads;
        constexpr int dim = qwen35::head_dim;
        constexpr int past = 4096;
        constexpr int next_cap = 8192;
        const auto k_blk = mx::contiguous(mx::full({heads, 1, dim}, Array(0.25f), mx::bfloat16));
        const auto v_blk = mx::contiguous(mx::full({heads, 1, dim}, Array(-0.25f), mx::bfloat16));
        mx::eval(k_blk, v_blk);

        auto measure_layers = [&](bool retire_enabled, size_t& out_cache_after,
                                  size_t& out_peak_resident, uint64_t& out_flushes) {
            std::vector<qwen35::Cache> layers(num_layers);
            for (int l = 0; l < num_layers; ++l) {
                layers[l].max_capacity = next_cap;
                layers[l].keys = mx::contiguous(
                    mx::full({heads, past, dim}, Array(float(l + 1) * 0.125f), mx::bfloat16));
                layers[l].values = mx::contiguous(
                    mx::full({heads, past, dim}, Array(float(l + 1) * -0.125f), mx::bfloat16));
                layers[l].length = past;
                mx::eval(*layers[l].keys, *layers[l].values);
            }
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            attention_detail::kv_slab_retire_flushes.store(0, std::memory_order_relaxed);
            out_peak_resident = mx::get_active_memory() + mx::get_cache_memory();

            ScopedKvFusedGrowEnv env(retire_enabled ? nullptr : "0");
            for (int l = 0; l < num_layers; ++l) {
                bool grew = false;
                bool retired_slab = false;
                std::vector<Array> release_slabs;
                qwen35::append_kv(layers[l].keys, k_blk, past, layers[l].max_capacity, &grew,
                                  &release_slabs, &retired_slab);
                qwen35::append_kv(layers[l].values, v_blk, past, layers[l].max_capacity, &grew,
                                  &release_slabs, &retired_slab);
                if (retire_enabled) {
                    attention_detail::retire_grown_kv_slabs(release_slabs, grew, retired_slab,
                                                            layers[l].keys, layers[l].values);
                    assert(mx::get_cache_memory() == 0);
                    assert(attention_detail::kv_slab_retire_flushes.load(
                               std::memory_order_relaxed) == static_cast<uint64_t>(l + 1));
                } else {
                    mx::eval(*layers[l].keys, *layers[l].values);
                    mx::synchronize();
                }
                const size_t resident = mx::get_active_memory() + mx::get_cache_memory();
                if (resident > out_peak_resident) {
                    out_peak_resident = resident;
                }
            }
            out_cache_after = mx::get_cache_memory();
            out_flushes = attention_detail::kv_slab_retire_flushes.load(std::memory_order_relaxed);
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
            static_cast<size_t>(num_layers) * 2u * static_cast<size_t>(heads) *
            static_cast<size_t>(past) * static_cast<size_t>(dim) * sizeof(uint16_t);
        std::cout << "16-layer kv slab retirement: baseline_resident=" << baseline_peak_resident
                  << " retired_resident=" << retired_peak_resident
                  << " baseline_active=" << baseline_peak_active
                  << " retired_active=" << retired_peak_active
                  << " baseline_cache=" << baseline_cache
                  << " retired_cache=" << retired_cache << "\n";
        assert(baseline_flushes == 0u);
        assert(retired_flushes == static_cast<uint64_t>(num_layers));
        assert(retired_cache == 0u);
        assert(baseline_cache >= old_slabs_bytes);
        assert(retired_peak_resident + old_slabs_bytes / 2u < baseline_peak_resident);
    }
}
}  // namespace

int main() {
    check_grow_append(mx::Device::cpu);
    check_grow_append(mx::Device::gpu);
    check_exact_first_chunk_zero_copy();
    check_kv_fused_grow_three_state();
    check_contiguous_kv_slab_retirement();
    check_qwen_dense_eager_release_below_threshold(mx::Device::cpu);
    check_qwen_dense_eager_release_below_threshold(mx::Device::gpu);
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
    check_index_bank_grow_parity(mx::Device::cpu);
    check_index_bank_grow_parity(mx::Device::gpu);
    check_index_bank_bounds_and_rollback();
    std::cout << "bounded KV capacity and active-prefix bits match expectations\n";
}
