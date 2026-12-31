#include "../native/attention.hpp"
#include "../native/flash_batch_attention.hpp"
#include "../native/flash_batch_qk_prep.hpp"
#include "../native/flash_batch_qsa.hpp"
#include "../native/flash_mtp.hpp"
#include "metal_pipeline_counter.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mx = mlx::core;
using vf::Array;
using namespace vf::attention_detail;

struct EnvGuard {
    const char* name;
    bool had_old = false;
    std::string old_val;

    EnvGuard(const char* key, const char* value) : name(key) {
        if (const char* prev = std::getenv(name)) {
            had_old = true;
            old_val = prev;
        }
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }

    ~EnvGuard() {
        if (had_old) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

Array bf16(const mx::Shape& shape) {
    return mx::astype(mx::random::normal(shape), mx::bfloat16);
}

int mismatch(const Array& a, const Array& b) {
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, mx::uint16),
                                           mx::view(b, mx::uint16)), mx::int32)).item<int>();
}

bool memcmp_equal(const Array& a_in, const Array& b_in) {
    if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
        return false;
    }
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    mx::synchronize();
    return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
}

Array stock_batch_qsa_gate(const Array& attn_all, const Array& q_proj, int q_heads) {
    const int rows = attn_all.shape(0);
    auto q_3d = mx::reshape(q_proj, {rows, q_heads, 2 * full_head_dim});
    std::vector<Array> outs;
    outs.reserve(rows);
    for (int n = 0; n < rows; ++n) {
        auto a = mx::slice(attn_all, {n, 0, 0}, {n + 1, q_heads, full_head_dim});
        auto g = mx::slice(q_3d, {n, 0, full_head_dim}, {n + 1, q_heads, 2 * full_head_dim});
        outs.push_back(mx::reshape(a * mx::sigmoid(g), {1, q_heads * full_head_dim}));
    }
    return mx::concatenate(std::move(outs), 0);
}

vf::AttentionCache make_sparse_cache(int past, uint32_t seed) {
    vf::AttentionCache cache;
    const int cap = past + 8;
    const int blocks = past / block_size;
    auto k = mx::astype(mx::random::normal({kv_heads, cap, full_head_dim}, mx::float32, 0.0f, 0.5f,
                                           mx::random::key(seed)), mx::bfloat16);
    auto v = mx::astype(mx::random::normal({kv_heads, cap, full_head_dim}, mx::float32, 0.0f, 0.5f,
                                           mx::random::key(seed + 1u)), mx::bfloat16);
    auto ik = mx::astype(mx::random::normal({blocks, index_head_dim}, mx::float32, 0.0f, 0.5f,
                                            mx::random::key(seed + 2u)), mx::bfloat16);
    mx::eval(k, v, ik);
    cache.keys = std::move(k);
    cache.values = std::move(v);
    cache.kv_length = past;
    cache.index_keys = std::move(ik);
    cache.index_bank_rows = blocks;
    cache.max_capacity = cap;
    return cache;
}

vf::Weights make_qsa_norm_weights(const std::string& prefix) {
    vf::Weights w;
    w.tensors.emplace(prefix + ".q_norm.weight", mx::ones({full_head_dim}, mx::bfloat16));
    w.tensors.emplace(prefix + ".k_norm.weight", mx::ones({full_head_dim}, mx::bfloat16));
    w.tensors.emplace(prefix + ".indexer.q_layernorm.weight", mx::ones({index_head_dim}, mx::bfloat16));
    w.tensors.emplace(prefix + ".indexer.k_layernorm.weight", mx::ones({index_head_dim}, mx::bfloat16));
    return w;
}

void sparse_and_pair_toggle_check() {
    constexpr int past = (block_budget + 1) * block_size;  // 2052
    const std::string prefix = "layer.self_attn";
    const auto w = make_qsa_norm_weights(prefix);
    const RotaryEmbedding rotary(false);

    // (a) sparse_lanes (W = 2) on vs off toggle check.
    {
        constexpr int qh = 16;
        constexpr int width = 2;
        const FullInputs proj{
            bf16({width, qh * 2 * full_head_dim}),
            bf16({width, kv_heads * full_head_dim}),
            bf16({width, kv_heads * full_head_dim}),
            bf16({width, (index_heads + 1) * index_head_dim}),
        };
        mx::eval(proj.q, proj.k, proj.v, proj.index);
        const int32_t pos_vals[] = {past, past, past, past, past, past};
        const Array positions(pos_vals, {width, 3}, mx::int32);
        std::optional<vf::flash_qk_prep::Scales> scales;
        auto prep = vf::flash_batch_qk_prep::run(
            mx::reshape(proj.q, {width, qh, 2 * full_head_dim}),
            mx::reshape(proj.k, {width, kv_heads, full_head_dim}),
            mx::reshape(proj.index, {width, index_heads + 1, index_head_dim}),
            positions, rotary.axes, rotary.inv_freq, rotary.yarn, rotary.attention_scale,
            w.get(prefix + ".q_norm.weight"), w.get(prefix + ".k_norm.weight"),
            w.get(prefix + ".indexer.q_layernorm.weight"), scales);
        check(prep.has_value(), "sparse_lanes toggle prep failed");

        auto c0_off = make_sparse_cache(past, 9001u);
        auto c1_off = make_sparse_cache(past, 9011u);
        std::array<vf::flash_batch_attention::Lane, 2> lanes_off{{{&c0_off, nullptr, past}, {&c1_off, nullptr, past}}};
        auto out_off = [&] {
            EnvGuard off("VESPERFORGE_FLASH_BATCH_QSA_GATE", "0");
            const uint64_t before = vf::flash_batch_qsa::gate_calls;
            auto out = vf::flash_batch_attention::sparse_lanes(
                w, prefix, proj, lanes_off, rotary, true, *prep, qh, width);
            check(out.has_value() && vf::flash_batch_qsa::gate_calls == before,
                  "sparse_lanes with gate disabled must not increment gate_calls");
            return *out;
        }();

        auto c0_on = make_sparse_cache(past, 9001u);
        auto c1_on = make_sparse_cache(past, 9011u);
        std::array<vf::flash_batch_attention::Lane, 2> lanes_on{{{&c0_on, nullptr, past}, {&c1_on, nullptr, past}}};
        auto out_on = [&] {
            EnvGuard on("VESPERFORGE_FLASH_BATCH_QSA_GATE", nullptr);
            const uint64_t before = vf::flash_batch_qsa::gate_calls;
            auto out = vf::flash_batch_attention::sparse_lanes(
                w, prefix, proj, lanes_on, rotary, true, *prep, qh, width);
            check(out.has_value() && vf::flash_batch_qsa::gate_calls == before + 1,
                  "sparse_lanes with gate enabled must increment gate_calls by 1");
            return *out;
        }();

        check(memcmp_equal(out_on, out_off), "sparse_lanes toggle output mismatch");
        check(c0_on.kv_length == c0_off.kv_length && c1_on.kv_length == c1_off.kv_length,
              "sparse_lanes toggle kv_length mismatch");
        check(memcmp_equal(*c0_on.keys, *c0_off.keys) && memcmp_equal(*c0_on.values, *c0_off.values) &&
              memcmp_equal(*c1_on.keys, *c1_off.keys) && memcmp_equal(*c1_on.values, *c1_off.values),
              "sparse_lanes toggle cache mismatch");
    }

    // (b) full_attention_pair_lanes (2W = 4) on vs off toggle check.
    {
        constexpr int qh = 16;
        constexpr int rows = 4;
        const FullInputs proj{
            bf16({rows, qh * 2 * full_head_dim}),
            bf16({rows, kv_heads * full_head_dim}),
            bf16({rows, kv_heads * full_head_dim}),
            bf16({rows, (index_heads + 1) * index_head_dim}),
        };
        mx::eval(proj.q, proj.k, proj.v, proj.index);
        const auto p = vf::flash_mtp::position_rows(past, 2);
        const auto positions = mx::concatenate({p, p}, 0);

        auto c0_off = make_sparse_cache(past, 9101u);
        auto c1_off = make_sparse_cache(past, 9111u);
        std::array<vf::AttentionCache*, 2> caches_off{&c0_off, &c1_off};
        int marks_off = 0;
        auto out_off = [&] {
            EnvGuard off("VESPERFORGE_FLASH_BATCH_QSA_GATE", "0");
            const uint64_t before = vf::flash_batch_qsa::gate_calls;
            auto out = vf::flash_mtp::full_attention_pair_lanes(
                w, prefix, proj, positions, caches_off, rotary, true,
                [&](int, const vf::AttentionCache&) { ++marks_off; });
            check(out.has_value() && marks_off == 2 && vf::flash_batch_qsa::gate_calls == before,
                  "full_attention_pair_lanes with gate disabled must not increment gate_calls");
            return *out;
        }();

        auto c0_on = make_sparse_cache(past, 9101u);
        auto c1_on = make_sparse_cache(past, 9111u);
        std::array<vf::AttentionCache*, 2> caches_on{&c0_on, &c1_on};
        int marks_on = 0;
        auto out_on = [&] {
            EnvGuard on("VESPERFORGE_FLASH_BATCH_QSA_GATE", nullptr);
            const uint64_t before = vf::flash_batch_qsa::gate_calls;
            auto out = vf::flash_mtp::full_attention_pair_lanes(
                w, prefix, proj, positions, caches_on, rotary, true,
                [&](int, const vf::AttentionCache&) { ++marks_on; });
            check(out.has_value() && marks_on == 2 && vf::flash_batch_qsa::gate_calls == before + 1,
                  "full_attention_pair_lanes with gate enabled must increment gate_calls by 1");
            return *out;
        }();

        check(memcmp_equal(out_on, out_off), "full_attention_pair_lanes toggle output mismatch");
        check(c0_on.kv_length == past + 2 && c1_on.kv_length == past + 2 &&
              c0_on.kv_length == c0_off.kv_length && c1_on.kv_length == c1_off.kv_length,
              "full_attention_pair_lanes toggle kv_length mismatch");
        check(memcmp_equal(*c0_on.keys, *c0_off.keys) && memcmp_equal(*c0_on.values, *c0_off.values) &&
              memcmp_equal(*c1_on.keys, *c1_off.keys) && memcmp_equal(*c1_on.values, *c1_off.values),
              "full_attention_pair_lanes toggle cache mismatch");
    }
}

Array offset_bf16(const mx::Shape& shape) {
    int size = 1;
    for (int dim : shape) size *= dim;
    const auto flat = bf16({size + 2});
    mx::eval(flat);
    auto sliced = mx::reshape(mx::slice(flat, {2}, {size + 2}), shape);
    mx::eval(sliced);
    check(sliced.flags().row_contiguous && sliced.offset() == 4,
          "BF16 input must keep the evaluated 4-byte slice offset");
    return sliced;
}

void packed_q_and_pipeline_check() {
    namespace batch = vf::flash_batch_qsa;
    namespace qid = vf::qsa_indexed_decode;
    EnvGuard enable("VESPERFORGE_FLASH_BATCH_QSA_GATE", nullptr);
    constexpr int heads = 24;
    const auto gate_before = batch::gate_calls;
    pipeline_counter::take();
    batch::prewarm(true, heads);
    check(batch::gate_calls == gate_before, "QSA prewarm changed gate statistics");
    const auto prewarmed = pipeline_counter::take();
    for (const std::string_view kernel : {"vf_flash_batch_qsa_gate",
                                         qid::stock_single_pass() ? "vf_flash_batch_qsa_single_pass"
                                                                  : "vf_flash_batch_qsa_indexed_1"}) {
        check(std::any_of(prewarmed.begin(), prewarmed.end(),
                          [&](const std::string& name) { return name.find(kernel) != std::string::npos; }),
              "QSA prewarm must build the attention and gate pipelines");
    }

    const auto has_concat = [](const auto& self, const Array& a) -> bool {
        if (a.has_primitive() && std::string_view(a.primitive().name()) == "Concatenate") return true;
        return std::any_of(a.inputs().begin(), a.inputs().end(),
                           [&](const Array& input) { return self(self, input); });
    };
    std::vector<Array> keys, values;
    for (int lane = 0; lane < 4; ++lane) {
        keys.push_back(bf16({qid::kv_heads, 4096, qid::head_dim}));
        values.push_back(bf16({qid::kv_heads, 4096, qid::head_dim}));
    }
    mx::eval(keys);
    mx::eval(values);
    for (int rows : {4, 8, 4}) {
        auto q_pack = offset_bf16({rows, heads, qid::head_dim});
        auto projection = offset_bf16({rows, heads * 2 * qid::head_dim});
        const auto ids_row = mx::reshape(mx::arange(0, 4096, 2, mx::int32), {1, 2048});
        const auto ids_pack = mx::concatenate(
            {mx::broadcast_to(ids_row, {rows, 2048}), mx::zeros({rows, 3}, mx::int32)}, 1);
        mx::eval(ids_pack);
        std::vector<Array> queries, indices(rows, ids_row);
        for (int r = 0; r < rows; ++r) {
            queries.push_back(mx::slice(q_pack, {r, 0, 0}, {r + 1, heads, qid::head_dim}));
        }
        mx::eval(queries);
        pipeline_counter::take();
        const uint64_t calls = batch::attention_calls[4];
        const auto packed = batch::attention_contiguous(queries, keys, values, indices,
                                                         rows / 4, &ids_pack, &q_pack);
        check(packed.has_value() && batch::attention_calls[4] == calls + 1,
              "packed Q must take the batch attention route");
        const auto legacy = batch::launch(queries, keys, values, indices, rows / 4, &ids_pack);
        check(!has_concat(has_concat, *packed) && has_concat(has_concat, legacy),
              "packed Q must omit query Concatenate from the graph");
        const auto gate_calls = batch::gate_calls;
        const auto gated = batch::gate_output(*packed, projection, heads);
        check(gated.has_value() && batch::gate_calls == gate_calls + 1,
              "packed gate with a 4-byte offset must take the fused route");
        mx::eval(*packed, *gated);
        mx::synchronize();
        for (const auto& name : pipeline_counter::take()) {
            check(name.find("vf_flash_batch_qsa_") == std::string::npos,
                  "4-to-8 QSA rows must reuse prewarmed attention and gate pipelines");
        }
        check(memcmp_equal(*packed, legacy), "packed Q output must equal concatenate fallback");
        check(memcmp_equal(*gated, stock_batch_qsa_gate(legacy, projection, heads)),
              "gate with a 4-byte offset must match stock");
    }
}

void gate_check() {
    // Clear any caller-supplied override so positive tests always exercise the fused kernel.
    EnvGuard enable("VESPERFORGE_FLASH_BATCH_QSA_GATE", nullptr);

    // 1) Normal parity across supported head counts and row counts + hit counter.
    for (int qh : {16, 24}) {
        for (int rows : {2, 4, 8}) {
            auto att = bf16({rows, qh, full_head_dim});
            auto qp = bf16({rows, qh * 2 * full_head_dim});
            mx::eval(att, qp);
            auto ref = stock_batch_qsa_gate(att, qp, qh);
            const uint64_t before = vf::flash_batch_qsa::gate_calls;
            auto got = vf::flash_batch_qsa::gate_output(att, qp, qh);
            check(got.has_value() && vf::flash_batch_qsa::gate_calls == before + 1,
                  "batch QSA gate must launch and increment gate_calls");
            check(memcmp_equal(*got, ref), "batch QSA gate 0-ULP mismatch");
        }
    }

    // 2) Single-row extreme bit patterns isolated in row 0 with finite neighbor rows.
    for (int qh : {16, 24}) {
        constexpr int rows = 4;
        auto att = bf16({rows, qh, full_head_dim});
        auto qp = bf16({rows, qh * 2 * full_head_dim});
        mx::eval(att, qp);
        mx::synchronize();
        std::vector<uint16_t> ab(att.size()), qb(qp.size());
        std::memcpy(ab.data(), att.data<uint16_t>(), att.nbytes());
        std::memcpy(qb.data(), qp.data<uint16_t>(), qp.nbytes());
        const uint16_t pats[] = {0x7f80u, 0xff80u, 0x8000u, 0x0000u, 0x0001u, 0x8001u, 0x3f80u, 0xbf80u};
        const size_t att_row = static_cast<size_t>(qh) * full_head_dim;
        const size_t qp_row = static_cast<size_t>(qh) * 2u * full_head_dim;
        for (size_t i = 0; i < att_row; ++i) ab[i] = pats[i % 8];
        for (size_t i = 0; i < qp_row; ++i) qb[i] = pats[(i + 2) % 8];
        std::fill_n(qb.begin() + qp_row, qp_row, uint16_t{0x7fc0u});
        auto att_ext = mx::view(Array(ab.data(), {rows, qh, full_head_dim}, mx::uint16), mx::bfloat16);
        auto qp_ext = mx::view(Array(qb.data(), {rows, qh * 2 * full_head_dim}, mx::uint16), mx::bfloat16);
        mx::eval(att_ext, qp_ext);
        mx::synchronize();
        const auto* ra = att_ext.data<uint16_t>();
        check(ra[0] == 0x7f80u && ra[2] == 0x8000u && ra[4] == 0x0001u,
              "extreme row must retain 0x7f80, 0x8000, and 0x0001");
        auto neighbor = mx::astype(mx::slice(qp_ext, {2, 0}, {3, qh * 2 * full_head_dim}), mx::float32);
        mx::eval(neighbor);
        check(mx::all(mx::isfinite(neighbor)).item<bool>(), "neighbor row must stay finite");
        auto ref = stock_batch_qsa_gate(att_ext, qp_ext, qh);
        const uint64_t before = vf::flash_batch_qsa::gate_calls;
        auto got = vf::flash_batch_qsa::gate_output(att_ext, qp_ext, qh);
        check(got.has_value() && vf::flash_batch_qsa::gate_calls == before + 1,
              "extreme batch QSA gate must increment gate_calls by 1");
        check(memcmp_equal(*got, ref), "batch QSA gate extreme 0-ULP mismatch");
    }

    // 3) True qNaN pool poisoning without clear_cache after release.
    {
        constexpr int qh = 24;
        constexpr int rows = 4;
        auto att = bf16({rows, qh, full_head_dim});
        auto qp = bf16({rows, qh * 2 * full_head_dim});
        mx::eval(att, qp);
        auto ref = stock_batch_qsa_gate(att, qp, qh);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned;
        {
            std::vector<Array> pool;
            for (int i = 0; i < 4; ++i) {
                auto p = mx::view(mx::full({rows, qh * full_head_dim}, uint16_t(0x7fc0u), mx::uint16),
                                  mx::bfloat16);
                mx::eval(p);
                poisoned.insert(p.data<void>());
                pool.push_back(std::move(p));
            }
        }
        mx::synchronize();
        const uint64_t before = vf::flash_batch_qsa::gate_calls;
        auto got = vf::flash_batch_qsa::gate_output(att, qp, qh);
        check(got.has_value() && vf::flash_batch_qsa::gate_calls == before + 1,
              "poisoned batch QSA gate must increment gate_calls by 1");
        mx::eval(*got);
        mx::synchronize();
        check(poisoned.count(got->data<void>()) == 1,
              "batch QSA gate output must reuse a poisoned pool buffer");
        check(memcmp_equal(*got, ref), "poisoned batch QSA gate 0-ULP mismatch");
    }

    // 4) True column-strided {1, 2} lazy slice on q_proj with independent contiguous reference.
    {
        constexpr int qh = 16;
        constexpr int rows = 4;
        auto att = bf16({rows, qh, full_head_dim});
        auto qp_wide = bf16({rows, qh * 4 * full_head_dim});
        mx::eval(att, qp_wide);
        auto qp_strided = mx::slice(qp_wide, {0, 0}, {rows, qh * 4 * full_head_dim}, {1, 2});
        auto qp_ref_copy = mx::contiguous(mx::slice(qp_wide, {0, 0}, {rows, qh * 4 * full_head_dim}, {1, 2}));
        mx::eval(qp_ref_copy);
        check(!qp_strided.is_available(), "strided q_proj slice must be lazy before call");
        auto ref = stock_batch_qsa_gate(att, qp_ref_copy, qh);
        const uint64_t before = vf::flash_batch_qsa::gate_calls;
        auto got = vf::flash_batch_qsa::gate_output(att, qp_strided, qh);
        check(got.has_value() && vf::flash_batch_qsa::gate_calls == before + 1,
              "strided batch QSA gate must increment gate_calls by 1");
        mx::eval(qp_strided, *got, ref);
        check(!qp_strided.flags().row_contiguous && qp_strided.strides()[1] == 2,
              "strided q_proj slice must keep column stride 2");
        check(memcmp_equal(*got, ref), "strided batch QSA gate 0-ULP mismatch");
    }

    // 5) Negative guards (disabled env, CPU device, bad head count, bad shape): gate_calls += 0.
    {
        auto att = bf16({4, 16, full_head_dim});
        auto qp = bf16({4, 16 * 2 * full_head_dim});
        mx::eval(att, qp);
        const uint64_t before = vf::flash_batch_qsa::gate_calls;
        {
            EnvGuard off("VESPERFORGE_FLASH_BATCH_QSA_GATE", "0");
            check(!vf::flash_batch_qsa::gate_output(att, qp, 16).has_value(),
                  "disabled env must decline gate_output");
        }
        {
            mx::set_default_device(mx::Device::cpu);
            check(!vf::flash_batch_qsa::gate_output(att, qp, 16).has_value(),
                  "CPU device must decline gate_output");
            mx::set_default_device(mx::Device::gpu);
        }
        check(!vf::flash_batch_qsa::gate_output(
                  mx::zeros({0, 16, full_head_dim}, mx::bfloat16),
                  mx::zeros({0, 32 * full_head_dim}, mx::bfloat16), 16).has_value(),
              "empty batch must decline gate_output");
        check(!vf::flash_batch_qsa::gate_output(mx::astype(att, mx::float32), qp, 16).has_value(),
              "unsupported dtype must decline gate_output");
        check(!vf::flash_batch_qsa::gate_output(att, qp, 12).has_value(),
              "unsupported head count must decline gate_output");
        check(!vf::flash_batch_qsa::gate_output(att, bf16({4, 16 * full_head_dim}), 16).has_value(),
              "wrong q_proj width must decline gate_output");
        check(vf::flash_batch_qsa::gate_calls == before,
              "declined gate_output calls must not increment gate_calls");
    }

    // 6) End-to-end sparse_lanes (W) and full_attention_pair_lanes (2W) toggle checks.
    sparse_and_pair_toggle_check();
}

void wide_qsa_selection_and_attention_check() {
    namespace qbk = vf::qsa_block_keys;
    namespace fbq = vf::flash_batch_qsa;
    namespace qid = vf::qsa_indexed_decode;
    namespace qs = vf::qsa_singleton;

    // 1) qsa_block_keys::tokens wide single-lane (rpl = 6, 8, 12, 16) across block boundaries.
    for (const int rpl : {6, 8, 12, 16}) {
        const int past = 2051 + (rpl % 3);
        const int total_blocks = (past + rpl) / block_size;
        auto bank = bf16({total_blocks, index_head_dim});
        auto queries = bf16({rpl, index_heads, index_head_dim});
        std::vector<int> blocks(rpl), tails(rpl);
        for (int r = 0; r < rpl; ++r) {
            const int end = past + r + 1;
            blocks[r] = end / block_size;
            tails[r] = end - block_size * blocks[r];
        }
        const std::array<Array, 1> banks{bank};
        auto got = qbk::tokens(queries, banks, blocks, tails, rpl);
        check(got.has_value() && static_cast<int>(got->rows.size()) == rpl,
              "single-lane wide qsa_block_keys::tokens must succeed");
        check(got->packed.shape() == mx::Shape{rpl, qbk::token_slots},
              "single-lane wide packed shape mismatch");
        for (int r = 0; r < rpl; ++r) {
            auto q_row = mx::slice(queries, {r, 0, 0}, {r + 1, index_heads, index_head_dim});
            const std::array<int, 1> b1{blocks[r]}, t1{tails[r]};
            auto ref = qbk::tokens(q_row, banks, b1, t1, 1);
            check(ref.has_value(), "single-row reference tokens must succeed");
            check(memcmp_equal(got->rows[r], ref->rows[0]),
                  "single-lane wide qsa_block_keys::tokens 0-ULP mismatch");
        }
    }

    // 2) qsa_block_keys::tokens and flash_batch_qsa::rows_tokens (BF16 + FP32) for W=2,4 x rpl=4,6,8.
    for (const int lanes : {2, 4}) {
        for (const int rpl : {4, 6, 8}) {
            const int rows = lanes * rpl;
            std::vector<Array> banks, lane_queries, head_scores;
            std::vector<int> blocks, tails, key_tokens;
            banks.reserve(lanes);
            lane_queries.reserve(lanes);
            head_scores.reserve(lanes);
            blocks.reserve(rows);
            tails.reserve(rows);
            key_tokens.reserve(rows);
            for (int n = 0; n < lanes; ++n) {
                const int past = 2051 + n * 7 + (n % 2) * 19;
                const int lane_blocks = (past + rpl) / block_size;
                banks.push_back(bf16({lane_blocks, index_head_dim}));
                lane_queries.push_back(bf16({rpl, index_heads, index_head_dim}));
                head_scores.push_back(qs::pair_head_scores(lane_queries.back(), banks.back()));
                for (int j = 0; j < rpl; ++j) {
                    const int end = past + j + 1;
                    blocks.push_back(end / block_size);
                    tails.push_back(end - block_size * blocks.back());
                    key_tokens.push_back(end);
                }
            }
            auto queries = mx::concatenate(lane_queries, 0);
            auto qbk_got = qbk::tokens(queries, banks, blocks, tails, rpl);
            check(qbk_got.has_value() && static_cast<int>(qbk_got->rows.size()) == rows,
                  "multi-lane wide qsa_block_keys::tokens must succeed");

            const uint64_t sel_before = fbq::select_calls[lanes];
            auto bf16_got = fbq::rows_tokens(queries, banks, blocks, key_tokens, rpl);
            check(bf16_got.has_value() && static_cast<int>(bf16_got->size()) == rows,
                  "BF16 rows_tokens must succeed");
            check(fbq::select_calls[lanes] == sel_before + 1,
                  "BF16 rows_tokens must increment select_calls");

            auto fp32_got = fbq::rows_tokens(head_scores, blocks, key_tokens, rpl);
            check(fp32_got.has_value() && static_cast<int>(fp32_got->size()) == rows,
                  "FP32 rows_tokens must succeed");
            check(fbq::select_calls[lanes] == sel_before + 2,
                  "FP32 rows_tokens must increment select_calls");

            for (int r = 0; r < rows; ++r) {
                const int lane = r / rpl;
                auto q_row = mx::slice(queries, {r, 0, 0}, {r + 1, index_heads, index_head_dim});
                const std::array<Array, 1> b_lane{banks[lane]};
                const std::array<int, 1> b1{blocks[r]}, t1{tails[r]};
                auto ref = qbk::tokens(q_row, b_lane, b1, t1, 1);
                check(ref.has_value(), "per-row reference tokens must succeed");
                check(memcmp_equal(qbk_got->rows[r], ref->rows[0]),
                      "multi-lane wide qsa_block_keys::tokens 0-ULP mismatch");
                check(memcmp_equal((*bf16_got)[r], ref->rows[0]),
                      "BF16 rows_tokens 0-ULP mismatch");
                check(memcmp_equal((*fp32_got)[r], ref->rows[0]),
                      "FP32 rows_tokens 0-ULP mismatch");
            }
        }
    }

    // 3) Negative guards for qsa_block_keys::tokens and rows_tokens (odd, >16, >32, wide off).
    {
        auto bank = bf16({530, index_head_dim});
        const std::array<Array, 1> b1{bank};
        const std::array<Array, 4> b4{bank, bank, bank, bank};
        check(!qbk::tokens(bf16({3, index_heads, index_head_dim}), b1,
                           std::array<int, 3>{520, 520, 520}, std::array<int, 3>{0, 1, 2}, 3).has_value(),
              "odd rpl must decline qsa_block_keys::tokens");
        check(!qbk::tokens(bf16({18, index_heads, index_head_dim}), b1,
                           std::vector<int>(18, 520), std::vector<int>(18, 0), 18).has_value(),
              "rpl > 16 must decline qsa_block_keys::tokens");
        check(!qbk::tokens(bf16({20, index_heads, index_head_dim}), std::span<const Array>(b4.data(), 2),
                           std::vector<int>(20, 520), std::vector<int>(20, 0), 10).has_value(),
              "multi-lane rpl > 8 must decline qsa_block_keys::tokens");
        check(!qbk::tokens(bf16({40, index_heads, index_head_dim}), b4,
                           std::vector<int>(40, 520), std::vector<int>(40, 0), 10).has_value(),
              "lanes * rpl > 32 must decline qsa_block_keys::tokens");
        {
            EnvGuard off("VESPERFORGE_QSA_WIDE_ROWS", "0");
            check(!qbk::tokens(bf16({4, index_heads, index_head_dim}), b1,
                               std::array<int, 4>{520, 520, 520, 520}, std::array<int, 4>{0, 1, 2, 3}, 4).has_value(),
                  "wide rows off must decline rpl=4 qsa_block_keys::tokens");
            check(!fbq::rows_tokens(bf16({8, index_heads, index_head_dim}), std::span<const Array>(b4.data(), 2),
                                    std::vector<int>(8, 520), std::vector<int>(8, 2080), 4).has_value(),
                  "wide rows off must decline rpl=4 rows_tokens");
        }
        const uint64_t sel_before = fbq::select_calls[2];
        check(!fbq::rows_tokens(bf16({6, index_heads, index_head_dim}), std::span<const Array>(b4.data(), 2),
                                std::vector<int>(6, 520), std::vector<int>(6, 2080), 3).has_value(),
              "odd rpl must decline rows_tokens");
        check(!fbq::rows_tokens(bf16({20, index_heads, index_head_dim}), std::span<const Array>(b4.data(), 2),
                                std::vector<int>(20, 520), std::vector<int>(20, 2080), 10).has_value(),
              "rpl > 8 must decline rows_tokens");
        check(fbq::select_calls[2] == sel_before, "declined rows_tokens must not increment select_calls");
    }

    // 4) attention_contiguous wide single-lane (rpl=10..16) and multi-lane (kv_lanes=4, rpl=8), q_heads=16,24.
    if (qid::matches_stock_plan()) {
        constexpr int kv_len = 2 * qbk::token_slots + 32;
        for (const int qh : {16, 24}) {
            for (const int rpl : {10, 12, 14, 16}) {
                std::vector<Array> q, k, v, ids, ref_rows;
                k.push_back(bf16({kv_heads, kv_len, full_head_dim}));
                v.push_back(bf16({kv_heads, kv_len, full_head_dim}));
                for (int r = 0; r < rpl; ++r) {
                    const int count = 2048 + (r % 4);
                    q.push_back(bf16({1, qh, full_head_dim}));
                    ids.push_back(mx::reshape(mx::arange(r, r + 2 * count, 2, mx::int32), {1, count}));
                    ref_rows.push_back(qid::stock_attention(q.back(), k[0], v[0], ids.back()));
                }
                const uint64_t before = fbq::attention_calls[1];
                auto got = fbq::attention_contiguous(q, k, v, ids, rpl);
                check(got.has_value() && fbq::attention_calls[1] == before + 1,
                      "single-lane wide attention_contiguous must succeed");
                check(memcmp_equal(*got, mx::concatenate(ref_rows, 0)),
                      "single-lane wide attention_contiguous 0-ULP mismatch");
            }
            {
                constexpr int kv_lanes = 4;
                constexpr int rpl = 8;
                std::vector<Array> q, k, v, ids, ref_rows;
                for (int n = 0; n < kv_lanes; ++n) {
                    k.push_back(bf16({kv_heads, kv_len + n * 7, full_head_dim}));
                    v.push_back(bf16({kv_heads, kv_len + n * 7, full_head_dim}));
                    for (int j = 0; j < rpl; ++j) {
                        const int count = 2048 + ((n + j) % 4);
                        q.push_back(bf16({1, qh, full_head_dim}));
                        ids.push_back(mx::reshape(mx::arange(j, j + 2 * count, 2, mx::int32), {1, count}));
                        ref_rows.push_back(qid::stock_attention(q.back(), k[n], v[n], ids.back()));
                    }
                }
                const uint64_t before = fbq::attention_calls[kv_lanes];
                auto got = fbq::attention_contiguous(q, k, v, ids, rpl);
                check(got.has_value() && fbq::attention_calls[kv_lanes] == before + 1,
                      "4x8 wide attention_contiguous must succeed");
                check(memcmp_equal(*got, mx::concatenate(ref_rows, 0)),
                      "4x8 wide attention_contiguous 0-ULP mismatch");
            }
        }
        // Negative guards for attention_contiguous (odd rpl, >16 single-lane, >32 total).
        {
            auto k1 = bf16({kv_heads, kv_len, full_head_dim});
            auto v1 = bf16({kv_heads, kv_len, full_head_dim});
            auto idx1 = mx::reshape(mx::arange(0, 2048, mx::int32), {1, 2048});
            const std::array<Array, 1> k_one{k1}, v_one{v1};
            const std::array<Array, 4> k_four{k1, k1, k1, k1}, v_four{v1, v1, v1, v1};
            const uint64_t before1 = fbq::attention_calls[1];
            const uint64_t before4 = fbq::attention_calls[4];
            for (const int bad_rpl : {3, 11, 18}) {
                std::vector<Array> q(bad_rpl, bf16({1, 16, full_head_dim}));
                std::vector<Array> ids(bad_rpl, idx1);
                check(!fbq::attention_contiguous(q, k_one, v_one, ids, bad_rpl).has_value(),
                      "invalid single-lane rpl must decline attention_contiguous");
            }
            for (const int bad_rpl : {3, 10}) {
                std::vector<Array> q(4 * bad_rpl, bf16({1, 16, full_head_dim}));
                std::vector<Array> ids(4 * bad_rpl, idx1);
                check(!fbq::attention_contiguous(q, k_four, v_four, ids, bad_rpl).has_value(),
                      "invalid multi-lane rpl must decline attention_contiguous");
            }
            check(fbq::attention_calls[1] == before1 && fbq::attention_calls[4] == before4,
                  "declined attention_contiguous must not increment attention_calls");
        }
    }
}

int qk_check(int width, bool yarn, int q_heads = 24) {
    const auto q = bf16({width, q_heads, 512});
    const auto k = bf16({width, 2, 256});
    const auto i = bf16({width, 5, 128});
    const auto qw = bf16({256});
    const auto kw = bf16({256});
    const auto iw = bf16({128});
    const auto positions = mx::reshape(mx::arange(7537, 7537 + width * 3), {width, 3});
    const RotaryEmbedding rope(yarn);
    std::optional<vf::flash_qk_prep::Scales> stock_scale, batch_scale;
    const auto batch = vf::flash_batch_qk_prep::run(q, k, i, positions, rope.axes, rope.inv_freq,
                                                   yarn, rope.attention_scale, qw, kw, iw, batch_scale);
    if (!batch) {
        throw std::runtime_error("Q/K batch canary did not select its kernel");
    }
    auto lane = [](const Array& x, int n) {
        return mx::slice(x, {n, 0, 0}, {n + 1, x.shape(1), x.shape(2)});
    };
    int different = 0;
    for (int n = 0; n < width; ++n) {
        const auto single = vf::flash_qk_prep::run(
            lane(q, n), lane(k, n), lane(i, n), mx::slice(positions, {n, 0}, {n + 1, 3}),
            rope.axes, rope.inv_freq, yarn, rope.attention_scale, qw, kw, iw, stock_scale);
        if (!single) {
            throw std::runtime_error("Singleton Q/K control was ineligible");
        }
        different += mismatch((*single)[0], lane((*batch)[0], n));
        different += mismatch((*single)[1], mx::transpose(lane((*batch)[1], n), {1, 0, 2}));
        different += mismatch((*single)[2], lane((*batch)[2], n));
    }
    return different;
}

int indexed_check(int width, int depth) {
    int different = 0;
    for (int n = 0; n < width; ++n) {
        const int end = depth + n;
        const auto q = bf16({1, full_heads, full_head_dim});
        const auto k_buffer = bf16({kv_heads, end + 19, full_head_dim});
        const auto v_buffer = bf16({kv_heads, end + 37, full_head_dim});
        const auto k = kv_prefix(k_buffer, end);
        const auto v = kv_prefix(v_buffer, end);
        const auto iq = bf16({1, index_heads, index_head_dim});
        const auto ik = bf16({end / block_size, index_head_dim});
        const auto a = sparse_rows(q, k, v, iq, ik, end - 1);
        const auto b = sparse_rows(q, k, v, iq, ik, end - 1, false, width);
        different += mismatch(a, b);
    }
    return different;
}
}

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::random::seed(42);
        pipeline_counter::install();
        packed_q_and_pipeline_check();
        int qk_diff = 0, indexed_diff = 0;
        for (int width : {2, 4}) {
            qk_diff += qk_check(width, false) + qk_check(width, true);
            for (int base : {7544, 16096, 65272}) {
                indexed_diff += indexed_check(width, base);
            }
        }
        for (int width : {3, 5, 6, 7, 8, 24, 32}) {
            qk_diff += qk_check(width, false, 16) + qk_check(width, true, 24);
        }
        const auto& qk = vf::flash_batch_qk_prep::dispatches;
        const auto qk_before_neg = qk;
        const RotaryEmbedding neg_rope(false);
        std::optional<vf::flash_qk_prep::Scales> neg_scales;
        const auto qw = bf16({256}), kw = bf16({256}), iw = bf16({128});
        bool neg_ok = true;
        for (int bad_w : {1, 33}) {
            const auto res = vf::flash_batch_qk_prep::run(
                bf16({bad_w, 16, 512}), bf16({bad_w, 2, 256}), bf16({bad_w, 5, 128}),
                mx::reshape(mx::arange(7537, 7537 + bad_w * 3), {bad_w, 3}),
                neg_rope.axes, neg_rope.inv_freq, false, neg_rope.attention_scale,
                qw, kw, iw, neg_scales);
            neg_ok &= !res.has_value();
        }
        {
            // Non-3D q_proj must be rejected before shape(0) is read.
            const auto res = vf::flash_batch_qk_prep::run(
                bf16({2, 16 * 512}), bf16({2, 2, 256}), bf16({2, 5, 128}),
                mx::reshape(mx::arange(7537, 7537 + 6), {2, 3}),
                neg_rope.axes, neg_rope.inv_freq, false, neg_rope.attention_scale,
                qw, kw, iw, neg_scales);
            neg_ok &= !res.has_value();
        }
        neg_ok &= (qk == qk_before_neg);
        const auto& qsa = vf::qsa_indexed_decode::batch_lane_calls;
        const bool pass = qk_diff == 0 && indexed_diff == 0 && neg_ok
                          && qk[2] == 2 && qk[3] == 2 && qk[4] == 2 && qk[5] == 2
                          && qk[6] == 2 && qk[7] == 2 && qk[8] == 2 && qk[24] == 2 && qk[32] == 2
                          && qsa[2] == 6 && qsa[4] == 12 && vf::qsa_indexed_decode::calls == 0;
        gate_check();
        wide_qsa_selection_and_attention_check();
        std::printf("{\"pass\":%s,\"qk_bitwise_mismatches\":%d,\"indexed_bitwise_mismatches\":%d,"
                    "\"gate_calls\":%llu,\"qk_dispatch_w2_w4\":[%llu,%llu],\"indexed_lanes_w2_w4\":[%llu,%llu]}\n",
                    pass ? "true" : "false", qk_diff, indexed_diff,
                    (unsigned long long)vf::flash_batch_qsa::gate_calls,
                    (unsigned long long)qk[2], (unsigned long long)qk[4],
                    (unsigned long long)qsa[2], (unsigned long long)qsa[4]);
        return pass ? 0 : 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
