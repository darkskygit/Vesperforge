// Build with the release MLX 0.32.5 installation and oMLX 0.8.4 metallibs:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_1m_context_parity.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_1m_context_parity
//   target/native_1m_context_parity
#include "attention.hpp"
#include "glm53.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;
namespace qsa = vf::qsa_singleton;
namespace glm = vf::glm53;

static void equal(const mx::array& got, const mx::array& expected, const char* what,
                  int blocks, int tail) {
    if (got.dtype() != expected.dtype() || got.shape() != expected.shape()) {
        throw std::runtime_error(std::string(what) + " shape or dtype mismatch");
    }
    auto ok = mx::array_equal(got, expected);
    if (!ok.item<bool>()) {
        const auto actual = mx::contiguous(got);
        const auto reference = mx::contiguous(expected);
        mx::eval(actual, reference);
        const auto* a = actual.data<int32_t>();
        const auto* b = reference.data<int32_t>();
        size_t i = 0;
        while (i < actual.size() && a[i] == b[i]) ++i;
        std::fprintf(stderr, "%s blocks=%d tail=%d index=%zu, native=%d reference=%d\n",
                     what, blocks, tail, i, a[i], b[i]);
        throw std::runtime_error("integer parity mismatch");
    }
}

static mx::array qsa_reference(const mx::array& picks, int blocks, int tail) {
    auto ids = mx::reshape(mx::expand_dims(picks, -1) * 4 + mx::arange(4, mx::int32), {1, 2048});
    return mx::concatenate({ids, mx::reshape(mx::arange(blocks * 4, blocks * 4 + tail, mx::int32),
                                           {1, tail})}, 1);
}

static void check_qsa(int blocks, bool flat) {
    const auto columns = mx::arange(blocks, mx::int32);
    const auto grid = mx::reshape(columns, {1, 1, blocks});
    const auto heads = mx::reshape(mx::arange(8, mx::int32), {8, 1, 1});
    const auto raw = flat ? mx::zeros({8, 1, blocks}, mx::float32)
        : mx::astype(((grid * (heads + 3) + heads * 13) % 29) - 9, mx::float32);
    const auto per = qsa::blocks_per_thread(blocks);
    const auto keep = qsa::qualified_pair_keep(per);
    if (keep < 0) throw std::runtime_error("QSA pair Metal qualification failed at PER=" + std::to_string(per));

    const auto row_scores = [&](int row, int visible) {
        return mx::slice(raw, {4 * row, 0, 0}, {4 * (row + 1), 1, visible});
    };
    const auto block_picks = [&](const mx::array& scores) {
        const auto sums = mx::sum(mx::maximum(scores, mx::array(0.0f)), 0) / qsa::divisor();
        auto expected = qsa::portable_picks(sums, 512);
        equal(qsa::topk_picks(sums), expected, "QSA qsa_topk_indices", scores.shape(-1), -1);
        return expected;
    };
    const auto row0 = row_scores(0, blocks - 1);
    const auto row1 = row_scores(1, blocks);
    const auto picks0 = block_picks(row0);
    const auto picks1 = block_picks(row1);
    for (int tail = 0; tail < 4; ++tail) {
        const auto single = qsa::tokens(row1, 4 * blocks + tail);
        if (!single) throw std::runtime_error("QSA singleton Metal path declined");
        const auto expected = qsa_reference(picks1, blocks, tail);
        equal(*single, expected, "QSA select", blocks, tail);

        const int tail0 = (tail + 3) % 4;
        const int32_t counts[] = {blocks - 1, blocks, tail0, tail};
        auto pair = qsa::select_pair(raw, mx::array(counts, {4}, mx::int32), per, keep, tail0, tail);
        equal(pair[0], qsa_reference(picks0, blocks - 1, tail0), "QSA select_pair row 0", blocks, tail0);
        equal(pair[1], expected, "QSA select_pair row 1", blocks, tail);
    }
}

static void check_glm(int pools, bool flat) {
    // One BF16-exact product per head, with BF16-exact integer sums. The repeated
    // values exercise the cutoff tie through both real scoring kernels.
    auto indices = mx::reshape(mx::arange(pools, mx::int32), {pools, 1});
    auto dimensions = mx::reshape(mx::arange(glm::index_dim, mx::int32), {1, glm::index_dim});
    auto values = flat ? mx::zeros({pools, 1}, mx::int32) : ((indices * 13) % 29) - 8;
    auto bank = mx::astype(mx::where(dimensions == 0, values, mx::array(0)), mx::bfloat16);
    auto query = mx::ones({4, glm::index_heads, glm::index_dim}, mx::bfloat16);
    auto weights = mx::astype(mx::reshape(mx::arange(4, mx::int32) + 1, {4, 1}) *
                              mx::ones({1, glm::index_heads}, mx::int32), mx::bfloat16);

    for (int rows : {1, 4}) {
        const auto q = mx::slice(query, {0, 0, 0}, {rows, glm::index_heads, glm::index_dim});
        const auto w = mx::slice(weights, {0, 0}, {rows, glm::index_heads});
        for (int tail = 0; tail < 4; ++tail) {
            const int context = 4 * pools + tail;
            const int past = context - rows;
            const auto expected = glm::select(q, w, glm::fp32(bank), past, rows, context);
            equal(glm::fast_decode_select(q, w, bank, past, context, false), expected,
                  "GLM fast_decode_select row tiles", pools, tail);
            equal(glm::fast_decode_select(q, w, bank, past, context, true), expected,
                  "GLM fast_decode_select head tiles", pools, tail);

            const auto before = glm::fast_select_counts.calls;
            equal(glm::select_decode(q, w, bank, past, rows, context), expected,
                  "GLM select_decode", pools, tail);
            if (glm::fast_select_counts.calls != before + 1) {
                throw std::runtime_error("GLM serving selector did not activate");
            }
        }
    }
}

static void check_qsa_score_tile() {
    constexpr int blocks = 262144;
    constexpr int rows = 512;
    constexpr int context = blocks * 4;
    constexpr int past = context - rows;
    if (vf::qsa_native::effective_max_score_entries() == vf::qsa_native::max_score_entries &&
        vf::qsa_native::score_tile_rows(blocks) != rows) {
        throw std::runtime_error("unexpected QSA score tile at 1M");
    }
    const auto queries = mx::zeros({1, 4, rows, 128}, mx::bfloat16);
    const auto index_bank = mx::zeros({1, 1, blocks, 128}, mx::bfloat16);
    const auto scores = vf::qsa_native::scores(queries, index_bank, past);
    if (scores.nbytes() != size_t{512} * 1024 * 1024)
        throw std::runtime_error("unexpected QSA score sheet size");

    // Zero dot products tie across the full visible prefix. The closed form
    // gives the last 512 visible blocks, including the final block at 1M.
    auto winners = qsa::topk_picks(mx::reshape(scores, {rows, blocks}));
    const auto complete = mx::reshape(mx::floor_divide(mx::arange(past + 1, context + 1, mx::int32),
                                                       mx::array(4)), {rows, 1});
    auto expected = complete - 512 + mx::reshape(mx::arange(512, mx::int32), {1, 512});
    equal(winners, expected, "QSA indexer_scores + 512-row top-k", blocks, 0);
    std::puts("QSA 512 x 262144 FP32 scores (512 MiB) + top-k: exact");
}

static void check_pair_score_path(int blocks) {
    auto q = mx::astype(mx::random::normal({2, 4, 128}, mx::float32, 0.0f, 1.0f,
                                           mx::random::key(71)), mx::bfloat16);
    auto bank = mx::random::normal({blocks, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(72));
    const std::array<int, 2> lengths{blocks - 1, blocks};
    auto selected = qsa::pair_tokens(q, bank, lengths, {4 * blocks - 1, 4 * blocks});
    if (!selected) throw std::runtime_error("QSA serving MTP pair path declined");
    auto pair = mx::reshape(qsa::pair_head_scores(q, bank), {8, 1, blocks});
    for (int r = 0; r < 2; ++r) {
        const auto row_q = mx::slice(q, {r, 0, 0}, {r + 1, 4, 128});
        const auto row_bank = mx::slice(bank, {0, 0}, {lengths[r], 128});
        const auto expected = qsa::row_head_scores(row_q, row_bank);
        const auto actual = mx::slice(pair, {4 * r, 0, 0}, {4 * (r + 1), 1, lengths[r]});
        if (!mx::array_equal(mx::view(actual, mx::uint32), mx::view(expected, mx::uint32)).item<bool>())
            throw std::runtime_error("QSA MTP paired score bits differ");
        const auto tail = r == 0 ? 3 : 0;
        auto portable = mx::sum(mx::maximum(expected, mx::array(0.0f)), 0) / qsa::divisor();
        equal((*selected)[r], qsa_reference(qsa::portable_picks(portable, 512), lengths[r], tail),
              "QSA serving MTP pair path", blocks, tail);
    }
    std::printf("QSA serving MTP matmul + select_pair at %d blocks: exact\n", blocks);
}

static void check_sparse_gqa() {
    constexpr int context = 1 << 20;
    // Read late positions through real head and token strides. One allocation
    // serves as both K and V, with the second head distinguished from the first.
    const auto query = mx::zeros({1, 24, 1, 256}, mx::bfloat16);
    const auto head_value = mx::reshape(mx::array({1.0f, 2.0f}, mx::bfloat16), {1, 2, 1, 1});
    const auto kv = mx::contiguous(mx::broadcast_to(head_value, {1, 2, context, 256}));
    const auto blocks = mx::reshape(mx::arange(context / 4 - 512, context / 4, mx::uint32),
                                    {1, 1, 1, 512});
    const auto got = vf::omlx_qsa::sparse_gqa_attention(query, kv, kv, blocks, 1.0f / 16.0f,
                                                       context - 1, 64, 64, {});
    const auto expected = mx::broadcast_to(mx::reshape(mx::astype(
        mx::floor_divide(mx::arange(24, mx::int32), mx::array(12)) + 1, mx::bfloat16),
        {1, 24, 1, 1}), got.shape());
    if (!mx::array_equal(got, expected).item<bool>())
        throw std::runtime_error("sparse GQA mismatch at 1M");
    std::puts("Metal sparse GQA at 1048576 KV rows: exact");
}

static void check_kv_position() {
    for (int limit : {1'000'000, 1'048'576}) {
        vf::AttentionCache cache;
        cache.max_capacity = limit;
        const auto rows = mx::ones({2, limit - 1, 1}, mx::bfloat16);
        if (!vf::attention_detail::can_reuse_kv(cache, rows, rows))
            throw std::runtime_error("KV prefill reuse declined");
        auto prefix = vf::attention_detail::append_kv(cache.keys, rows, 0, true, limit);
        cache.kv_length = limit - 1;
        const auto tail = mx::full({2, 1, 1}, mx::array(2), mx::bfloat16);
        cache.values = cache.keys;
        if (!vf::attention_detail::can_reuse_kv(cache, tail, tail))
            throw std::runtime_error("KV final token reuse declined");
        auto full = vf::attention_detail::append_kv(cache.keys, tail, limit - 1, true, limit);
        if (cache.keys->shape(1) != limit || prefix.shape(1) != limit - 1 ||
            !mx::array_equal(mx::slice(full, {0, limit - 2, 0}, {2, limit, 1}),
                             mx::concatenate({mx::ones_like(tail), tail}, 1)).item<bool>()) {
            throw std::runtime_error("KV capacity or final rows mismatch");
        }
        const auto x = mx::ones({1, 1, 128}, mx::bfloat16);
        const auto pos = mx::full({1, 3}, mx::array(limit - 1), mx::int32);
        for (bool yarn : {false, true}) {
            const auto rotated = vf::attention_detail::rope(x, pos, vf::attention_detail::RotaryEmbedding(yarn));
            if (!mx::all(mx::isfinite(rotated)).item<bool>())
                throw std::runtime_error("RoPE produced nonfinite values at final position");
        }
    }
}

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        const auto info = mx::device_info();
        std::printf("GPU architecture=%s\n", std::get<std::string>(info.at("architecture")).c_str());
        for (int blocks : {600, 65536, 65537, 131072, 250000, 262144, 262145}) {
            for (bool flat : {true, false}) {
                check_qsa(blocks, flat);
                check_glm(blocks, flat);
            }
            std::printf("blocks=%d tails=0..3 flat/mixed: QSA select, select_pair, top-k; GLM rows=1,4: exact\n",
                        blocks);
            std::fflush(stdout);
        }
        for (int blocks : {65537, 131072, 250000, 262144}) check_pair_score_path(blocks);
        check_qsa_score_tile();
        check_sparse_gqa();
        check_kv_position();
        std::puts("KV capacity and finite RoPE/YaRN at 1,000,000 and 1,048,576: PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
