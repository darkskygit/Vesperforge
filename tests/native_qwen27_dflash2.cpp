// Synthetic GPU parity for Qwen27 speculative verification.
// Build on macOS (Apple silicon) with MLX_ROOT set:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp native/bailing.cpp native/inkling2.cpp native/ernie55.cpp \
//     tests/native_qwen27_dflash2.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -framework Foundation -framework Metal -framework Accelerate \
//     -framework CoreFoundation -framework CoreGraphics -framework ImageIO \
//     -o target/native_qwen27_dflash2

#include "text.cpp"
#include "weights_fixture.hpp"

#include <chrono>
#include <cstdio>
#include <tuple>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {

using namespace vf;
namespace sdpa = vf::qwen27_pair_sdpa;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void same_bits(const Array& actual, const Array& expected, const std::string& label) {
    require(actual.shape() == expected.shape() && actual.dtype() == expected.dtype(), label + " shape/dtype");
    const auto view = actual.dtype() == mx::float32 ? mx::uint32 : mx::uint16;
    auto bad = mx::sum(mx::not_equal(mx::view(actual, view), mx::view(expected, view)), false).item<int>();
    require(bad == 0, label + " bit differences " + std::to_string(bad));
}

Array random_bf16(const mx::Shape& shape, uint64_t seed, float scale = 1.0f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), mx::bfloat16);
}

template<class Fn>
double median_ms(Fn&& run) {
    std::array<double, 9> times{};
    auto eval = [&] {
        mx::eval(run());
        mx::synchronize();
    };
    eval();
    eval();
    for (auto& elapsed : times) {
        const auto begin = std::chrono::steady_clock::now();
        eval();
        elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array serial_qmv(const Array& x, const std::vector<Array>& w, int group, int bits) {
    std::vector<Array> out;
    for (int r = 0; r < x.shape(0); ++r) {
        out.push_back(mx::quantized_matmul(mx::slice(x, {r, 0}, {r + 1, x.shape(1)}),
                                     w[0], w[1], w[2], true, group, bits));
    }
    return mx::concatenate(std::move(out), 0);
}

void qmv_cases() {
    constexpr int k = 1024, n = 768;
    int cases = 0;
    for (int group : {32, 64, 128}) {
        for (int bits : {4, 6, 8}) {
            auto w = mx::quantize(random_bf16({n, k}, 10), group, bits);
            mx::eval(w);
            for (int rows : {1, 2, 3, 5, 6, 7, 8, 15, 16, 24, 31, 32}) {
                auto x = random_bf16({rows, k}, 12);
                auto actual = row_exact_qmv::project(x, w[0], w[1], w[2], group, bits);
                const auto tag = "QMV M=" + std::to_string(rows) + " group=" + std::to_string(group)
                    + " bits=" + std::to_string(bits);
                if (rows == 1) {
                    require(!actual.has_value(), tag + " single row uses stock MLX");
                    continue;
                }
                require(actual.has_value(), tag + " route");
                same_bits(*actual, serial_qmv(x, w, group, bits), tag);
                ++cases;
            }
        }
    }
    std::printf("QMV %d layouts, 0 bit differences\n", cases);
    constexpr int hidden = 5120, out = 17408, group = 64, bits = 4;
    const auto w = [&] {
        constexpr int chunk_rows = 1024;
        std::array<std::vector<Array>, 3> tiles;
        for (int first = 0; first < out; first += chunk_rows) {
            const int rows = std::min(chunk_rows, out - first);
            auto dense = mx::random::normal({rows, hidden}, mx::bfloat16, 0.f, 1.f,
                                            mx::random::key(15 + first));
            auto packed = mx::quantize(dense, group, bits);
            mx::eval(packed);
            for (size_t i = 0; i < tiles.size(); ++i) {
                tiles[i].push_back(std::move(packed[i]));
            }
        }
        std::vector<Array> packed;
        for (auto& tile : tiles) {
            packed.push_back(mx::concatenate(std::move(tile), 0));
        }
        mx::eval(packed);
        return packed;
    }();
    mx::synchronize();
    mx::clear_cache();
    std::printf("Wide QMV out=%d hidden=%d\n", out, hidden);
    for (int rows : {3, 6, 8, 16, 32}) {
        auto x = random_bf16({rows, hidden}, 19);
        mx::eval(x);
        same_bits(*row_exact_qmv::project(x, w[0], w[1], w[2], group, bits),
                  serial_qmv(x, w, group, bits), "wide QMV " + std::to_string(rows));
        const auto shared = median_ms([&] { return *row_exact_qmv::project(x, w[0], w[1], w[2], group, bits); });
        const auto serial = median_ms([&] { return serial_qmv(x, w, group, bits); });
        const auto stock = median_ms([&] { return mx::quantized_matmul(x, w[0], w[1], w[2], true, group, bits); });
        std::printf("QMV M=%d shared %.3f ms, serial %.3f ms, %.2fx, stock batch %.3f ms\n",
                    rows, shared, serial, serial / shared, stock);
    }
}

Array serial_sdpa(const Array& q, const Array& qg, std::span<const qwen35::Cache> caches, int rows) {
    std::vector<Array> out;
    for (size_t n = 0; n < caches.size(); ++n) {
        const int first = static_cast<int>(n) * rows;
        out.push_back(qwen35::full_state_rows_attend(
            mx::slice(q, {first, 0, 0}, {first + rows, sdpa::query_heads, sdpa::head_dim}),
            mx::slice(qg, {first, 0}, {first + rows, sdpa::query_width * 2}), caches[n], caches[n].length));
    }
    return mx::concatenate(std::move(out), 0);
}

void sdpa_cases() {
    int cases = 0;
    for (const auto& layout : std::array{std::array{0, 64, 127, 13},
                                         std::array{1024, 1536, 2048, 1287},
                                         std::array{4096, 4608, 5120, 4359}}) {
        for (int width : {1, 2, 4}) {
            std::vector<qwen35::Cache> caches(width);
            std::vector<const Array*> k(width), v(width);
            std::vector<int> past(layout.begin(), layout.begin() + width);
            for (int n = 0; n < width; ++n) {
                const mx::Shape shape{sdpa::kv_heads, past[n] + 8, sdpa::head_dim};
                caches[n].length = past[n];
                caches[n].keys = random_bf16(shape, 21 + n);
                caches[n].values = random_bf16(shape, 31 + n);
                k[n] = &*caches[n].keys;
                v[n] = &*caches[n].values;
                mx::eval(*k[n], *v[n]);
            }
            for (int rows = 2; rows <= 8; ++rows) {
                auto q = random_bf16({width * rows, sdpa::query_heads, sdpa::head_dim}, 41 + rows);
                auto qg = random_bf16({width * rows, 2 * sdpa::query_width}, 51 + rows, 2.5f);
                auto actual = sdpa::attend_gated_rows_batch(q, qg, k, v, past, rows);
                const auto tag = "SDPA R=" + std::to_string(rows) + " W=" + std::to_string(width) +
                    " past=" + std::to_string(past[0]);
                require(actual.has_value(), tag + " route");
                same_bits(*actual, serial_sdpa(q, qg, caches, rows), tag);
                ++cases;
            }
        }
    }
    std::printf("SDPA %d layouts, 0 bit differences\n", cases);

    constexpr int rows = 8, past = 16384;
    std::array<qwen35::Cache, 1> cache{};
    const mx::Shape shape{sdpa::kv_heads, past + rows, sdpa::head_dim};
    cache[0].keys = random_bf16(shape, 104);
    cache[0].values = random_bf16(shape, 105);
    cache[0].length = past;
    const std::array<const Array*, 1> k{&*cache[0].keys}, v{&*cache[0].values};
    const std::array<int, 1> pasts{past}, second{past + 4};
    auto q = random_bf16({rows, sdpa::query_heads, sdpa::head_dim}, 106);
    auto qg = random_bf16({rows, 2 * sdpa::query_width}, 107);
    mx::eval(*k[0], *v[0], q, qg);
    auto four_twice = [&] {
        std::vector<Array> out;
        for (int first : {0, 4}) {
            out.push_back(*sdpa::attend_gated_rows_batch(
                mx::slice(q, {first, 0, 0}, {first + 4, sdpa::query_heads, sdpa::head_dim}),
                mx::slice(qg, {first, 0}, {first + 4, 2 * sdpa::query_width}),
                k, v, first == 0 ? pasts : second, 4));
        }
        return mx::concatenate(std::move(out), 0);
    };
    auto tiled = [&] { return *sdpa::attend_gated_rows_batch(q, qg, k, v, pasts, rows); };
    same_bits(tiled(), four_twice(), "single dispatch vs 2 x R4");
    const auto once = median_ms(tiled);
    const auto twice = median_ms(four_twice);
    const auto serial = median_ms([&] { return serial_sdpa(q, qg, cache, rows); });
    std::printf("SDPA past=%d R8 tiled %.3f ms, twice R4 %.3f ms, serial %.3f ms, %.2fx\n",
                past, once, twice, serial, serial / once);
}

constexpr int hidden = 512, vocab = 64, steps = 8;
constexpr auto embed_name = "language_model.model.embed_tokens";
constexpr auto head_name = "language_model.lm_head";
using Driver = Qwen27DFlash2Driver;

struct Fixture {
    Weights weights;
    const std::array<Driver::Layer, 2> layers{{{"layers.0", true}, {"layers.1", false}}};
    attention_detail::RotaryEmbedding rotary;
    uint64_t seed = 200;
    int target_vocab;

    void add(const std::string& key, const mx::Shape& shape, float scale = 0.015f, bool norm = false) {
        auto value = random_bf16(shape, seed++, scale);
        if (norm) value = value + Array(1.0f, mx::bfloat16);
        weights.tensors.emplace(key, value);
    }

    void proj(const std::string& key, int out, int in, Quant quant) {
        auto q = mx::quantize(random_bf16({out, in}, seed++, 0.02f), quant.group_size, quant.bits);
        weights.tensors.insert_or_assign(key + ".weight", q[0]);
        weights.tensors.insert_or_assign(key + ".scales", q[1]);
        weights.tensors.insert_or_assign(key + ".biases", q[2]);
        weights.overrides.insert_or_assign(key, quant);
    }

    void proj(const std::string& key, int out, int in) {
        proj(key, out, in, weights.defaults);
    }

    explicit Fixture(int vocab_size = vocab, Quant defaults = {64, 4}) : target_vocab(vocab_size) {
        weights.defaults = defaults;
        const int vocab = target_vocab;
        auto embeddings = random_bf16({vocab, hidden}, seed++, 0.12f);
        embeddings = mx::slice_update(embeddings, mx::full({1, hidden}, NAN, mx::bfloat16),
                                      {vocab - 1, 0}, {vocab, hidden});
        weights.tensors.emplace(std::string(embed_name) + ".weight", embeddings);
        proj(head_name, vocab, hidden);
        add(qwen35::norm_name, {hidden}, 0.1f, true);
        for (const auto& layer : layers) {
            const auto& p = layer.prefix;
            add(p + ".input_layernorm.weight", {hidden}, 0.1f, true);
            add(p + ".post_attention_layernorm.weight", {hidden}, 0.1f, true);
            proj(p + ".mlp.gate_proj", hidden, hidden);
            proj(p + ".mlp.up_proj", hidden, hidden);
            proj(p + ".mlp.down_proj", hidden, hidden);
        }
        const auto linear = layers[0].prefix + ".linear_attn";
        proj(linear + ".in_proj_qkv", gdn::channels, hidden);
        proj(linear + ".in_proj_z", gdn::value_heads * gdn::dim, hidden);
        proj(linear + ".in_proj_a", gdn::value_heads, hidden);
        proj(linear + ".in_proj_b", gdn::value_heads, hidden);
        proj(linear + ".out_proj", hidden, gdn::value_heads * gdn::dim);
        add(linear + ".conv1d.weight", {gdn::channels, 4, 1}, 0.3f);
        add(linear + ".norm.weight", {gdn::dim}, 0.1f, true);
        add(linear + ".A_log", {gdn::value_heads}, 0.2f);
        add(linear + ".dt_bias", {gdn::value_heads}, 0.2f);
        const auto full = layers[1].prefix + ".self_attn";
        proj(full + ".q_proj", 2 * qwen35::query_width, hidden);
        proj(full + ".k_proj", qwen35::kv_heads * qwen35::head_dim, hidden);
        proj(full + ".v_proj", qwen35::kv_heads * qwen35::head_dim, hidden);
        proj(full + ".o_proj", hidden, qwen35::query_width);
        add(full + ".q_norm.weight", {qwen35::head_dim}, 0.1f, true);
        add(full + ".k_norm.weight", {qwen35::head_dim}, 0.1f, true);
        std::vector<Array> materialize;
        for (const auto& [key, value] : weights.tensors) materialize.push_back(value);
        mx::eval(materialize);
    }

    dflash2::DFlash2Model draft_model(dflash2::DraftQuant quant = dflash2::DraftQuant::Bf16) {
        const int vocab = target_vocab;
        dflash2::DFlash2Config cfg;
        cfg.num_hidden_layers = 1;
        cfg.hidden_size = hidden;
        cfg.intermediate_size = hidden;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 32;
        cfg.vocab_size = vocab;
        cfg.valid_vocab_size = vocab - 1;
        cfg.mask_token_id = vocab - 2;
        cfg.sliding_window = 32;
        cfg.target_layer_ids = {1, 0};
        cfg.selector_rank = 16;
        dflash2::DFlash2Weights w;
        auto proj = [&](int out, int in) {
            return dflash2::LinearProj::from_bf16(random_bf16({out, in}, seed++, 0.02f), quant);
        };
        auto gamma = [](int dim) { return mx::ones({dim}, mx::bfloat16); };
        auto base = [&](int dim) { return random_bf16({2, 2, dim}, seed++, 0.4f); };
        w.fc = proj(hidden, cfg.tap_in_dim());
        w.hidden_norm = gamma(hidden);
        w.norm = gamma(hidden);
        w.selector_hidden_proj = random_bf16({cfg.selector_rank, hidden}, seed++, 0.05f);
        w.predecessor_codebook = random_bf16({vocab, cfg.selector_rank}, seed++, 0.05f);
        w.successor_codebook = random_bf16({vocab, cfg.selector_rank}, seed++, 0.05f);
        auto& l = w.layers.emplace_back();
        l.input_layernorm = gamma(hidden);
        l.attn_conv_base = base(hidden);
        l.attn_conv_kproj = random_bf16({cfg.conv_proj_dim(), hidden}, seed++, 0.02f);
        l.q_proj = proj(cfg.q_dim(), hidden);
        l.k_proj = proj(cfg.kv_dim(), hidden);
        l.v_proj = proj(cfg.kv_dim(), hidden);
        l.o_proj = proj(hidden, cfg.q_dim());
        l.q_norm = gamma(cfg.head_dim);
        l.k_norm = gamma(cfg.head_dim);
        l.post_attention_layernorm = gamma(hidden);
        l.mlp_conv_base = base(hidden);
        l.mlp_conv_kproj = random_bf16({cfg.conv_proj_dim(), hidden}, seed++, 0.02f);
        l.gate_proj = proj(hidden, hidden);
        l.up_proj = proj(hidden, hidden);
        l.down_proj = proj(hidden, hidden);
        mx::eval(w.predecessor_codebook, w.successor_codebook);
        return {cfg, w};
    }

    using Caches = std::array<qwen35::Cache, 2>;

    // One plain decode step: the [1, vocab] logits of `input` at `position` and its draft taps.
    std::pair<Array, Array> serial_scores(Caches& caches, uint32_t input, int position) const {
        const int32_t pos[] = {position, position, position};
        const Array positions(pos, {1, 3}, mx::int32);
        auto x = weights.embedding(Array(&input, {1}, mx::uint32), embed_name);
        auto first = qwen35::block(weights, layers[0].prefix, true, x, positions, caches[0], rotary);
        auto last = qwen35::block(weights, layers[1].prefix, false, first, positions, caches[1], rotary);
        auto logits = weights.linear(qwen35::norm(weights, last, qwen35::norm_name), head_name);
        mx::eval(logits, first, last, *caches[0].delta.conv_tail, *caches[0].delta.recurrent,
                 *caches[1].keys, *caches[1].values);
        return {logits, mx::concatenate({last, first}, 1)};
    }

    std::pair<uint32_t, Array> serial(Caches& caches, uint32_t input, int position) const {
        auto [logits, tap] = serial_scores(caches, input, position);
        return {mx::argmax(logits, -1).item<uint32_t>(), tap};
    }
};

sampling::Params sample_params(float temperature, uint64_t seed, uint64_t abs_pos,
                               uint32_t top_p_q20 = sampling::top_p_one, uint32_t top_k = 0) {
    return {seed, abs_pos, temperature, top_p_q20, top_k, 0};
}

// The token a plain sampled decode draws from one [1, vocab] logits row.
uint32_t draw(const Array& scores, const sampling::Params& params) {
    auto readout = sampling::sample_readout(scores, {&params, 1}, {});
    mx::eval(readout);
    const auto* words = readout.data<uint32_t>();
    require(words[0] != 0, "sampled reference row must be finite");
    return words[1];
}

void compare_cache(const Fixture::Caches& actual, const Fixture::Caches& expected, const std::string& tag) {
    same_bits(*actual[0].delta.conv_tail, *expected[0].delta.conv_tail, tag + " conv");
    same_bits(*actual[0].delta.recurrent, *expected[0].delta.recurrent, tag + " recurrent");
    const int len = expected[1].length;
    require(actual[1].length == len, tag + " KV length");
    auto prefix = [len](const Array& x) { return mx::slice(x, {0, 0, 0}, {x.shape(0), len, x.shape(2)}); };
    same_bits(prefix(*actual[1].keys), prefix(*expected[1].keys), tag + " keys");
    same_bits(prefix(*actual[1].values), prefix(*expected[1].values), tag + " values");
}

void compare_draft(const dflash2::DFlash2State& actual, const dflash2::DFlash2State& expected,
                   const std::string& tag) {
    require(actual.next_pos == expected.next_pos && actual.valid_count == expected.valid_count &&
            actual.write_cursor == expected.write_cursor && actual.ring_positions == expected.ring_positions,
            tag + " draft ring metadata");
    same_bits(actual.ring, expected.ring, tag + " draft ring");
}

void grouped_readout_case(const Fixture& fixture, dflash2::DFlash2Model draft) {
    const std::vector<Driver::Layer> layers(9, fixture.layers[1]);
    draft.config.target_layer_ids = {7, 8};
    draft.config.mask_token_id = 0;

    const int32_t zero_pos[3]{};
    const Array positions(zero_pos, {1, 3}, mx::int32);
    const uint32_t input = 8;
    auto x = fixture.weights.embedding(Array(&input, {1}, mx::uint32), embed_name);
    std::vector<qwen35::Cache> reference(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
        x = qwen35::block(fixture.weights, layers[i].prefix, false, x, positions, reference[i], fixture.rotary);
    }
    auto logits = fixture.weights.linear(qwen35::norm(fixture.weights, x, qwen35::norm_name), head_name);
    const uint32_t anchor = mx::argmax(logits, -1).item<uint32_t>();
    require(anchor > 0 && anchor < static_cast<uint32_t>(vocab), "grouped readout fixture needs valid anchor");

    std::vector<qwen35::Cache> caches(layers.size());
    auto state = draft.create_state();
    dflash2::DFlash2Proposal proposal;
    proposal.draft_tokens.push_back((anchor + 1) % (vocab - 1));
    const std::array<Driver::Lane, 1> lane{{{caches, input, proposal, 0, {}, state}}};
    Driver driver(fixture.weights, layers, fixture.rotary, draft);
    const auto result = driver.verify(lane, 2);
    require(result[0].tokens == std::vector<uint32_t>{anchor} && result[0].next_draft.has_value() &&
            !result[0].nonfinite,
            "grouped readout commits verified token and proposes next draft");
    require(state.committed_length() == 1 && driver.stats().committed == 1, "grouped readout commits the step");
    for (size_t i = 0; i < layers.size(); ++i) {
        require(caches[i].length == 1 && caches[i].keys && caches[i].keys->is_available() &&
                caches[i].values && caches[i].values->is_available(), "grouped evaluation commits each KV root");
        const auto live = [](const Array& kv) { return mx::slice(kv, {0, 0, 0}, {sdpa::kv_heads, 1, sdpa::head_dim}); };
        same_bits(live(*caches[i].keys), live(*reference[i].keys), "grouped evaluation keys");
        same_bits(live(*caches[i].values), live(*reference[i].values), "grouped evaluation values");
    }

    // Constructor validation guards: vocab_size, hidden_size, target_layer_ids, TapAdapter.
    auto check_bad = [&](auto mutate, const char* label) {
        auto bad = draft;
        mutate(bad);
        bool threw = false;
        try {
            Driver bad_driver(fixture.weights, layers, fixture.rotary, bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, std::string("constructor guard must reject ") + label);
    };
    check_bad([](dflash2::DFlash2Model& m) { m.config.vocab_size += 1; }, "vocab_size mismatch");
    check_bad([](dflash2::DFlash2Model& m) { m.config.hidden_size += 64; }, "hidden_size mismatch");
    check_bad([](dflash2::DFlash2Model& m) { m.config.target_layer_ids = {0, 9}; }, "target_layer_id OOB");
    check_bad([](dflash2::DFlash2Model& m) { m.config.tap_adapter = dflash2::TapAdapter::NextLayerHcAttnMixed; },
              "non-SingleStreamPostLayer adapter");

    // Anchor >= config.vocab_size or near max_position_embeddings guard skips drafting safely.
    {
        auto capped_draft = draft;
        capped_draft.config.max_position_embeddings = 8;
        std::vector<qwen35::Cache> c2(layers.size());
        auto st2 = capped_draft.create_state();
        Driver d2(fixture.weights, layers, fixture.rotary, capped_draft);
        const std::array<Driver::Lane, 1> l2{{{c2, input, proposal, 0, {}, st2}}};
        const auto r2 = d2.verify(l2, 2);
        require(r2[0].tokens == std::vector<uint32_t>{anchor} && !r2[0].next_draft.has_value(),
                "position boundary guard must suppress next_draft");
    }
    std::printf("Driver 9-layer grouped readout and constructor guards, 0 bit differences\n");
}

void quantized_embed_zero_copy_case() {
    Fixture qfix;
    const auto raw_embeds = random_bf16({vocab, hidden}, 777, 0.12f);
    mx::eval(raw_embeds);
    const auto q = mx::quantize(raw_embeds, 64, 8, "affine");
    mx::eval(q);
    Array deq = mx::dequantize(q[0], q[1], q[2], 64, 8, "affine");
    mx::eval(deq);

    // Replace full BF16 embed_tokens with 8-bit affine quantized tensors only.
    qfix.weights.tensors.erase(std::string(embed_name) + ".weight");
    qfix.weights.tensors.emplace(std::string(embed_name) + ".weight", q[0]);
    qfix.weights.tensors.emplace(std::string(embed_name) + ".scales", q[1]);
    qfix.weights.tensors.emplace(std::string(embed_name) + ".biases", q[2]);
    qfix.weights.overrides.emplace(embed_name, Quant{64, 8});

    const auto draft = qfix.draft_model();
    Driver driver(qfix.weights, qfix.layers, qfix.rotary, draft);

    Fixture::Caches cache, ref;
    const int position = 64;
    const mx::Shape shape{sdpa::kv_heads, position + steps + 4, sdpa::head_dim};
    cache[1].length = position - 1;
    cache[1].keys = random_bf16(shape, 901, 0.2f);
    cache[1].values = random_bf16(shape, 902, 0.2f);
    auto [anchor, tap] = qfix.serial(cache, 7, position - 1);
    auto state = draft.create_state();
    draft.commit_context(state, tap, position - 1);
    auto expected_state = state;
    ref = cache;

    std::vector<uint32_t> expected_tokens;
    uint32_t cur = anchor;
    for (int r = 0; r < 4; ++r) {
        auto [tok, tap_row] = qfix.serial(ref, cur, position + r);
        expected_tokens.push_back(tok);
        draft.commit_context(expected_state, tap_row, position + r);
        cur = tok;
    }

    dflash2::DFlash2Proposal prop;
    prop.draft_tokens.assign(steps - 1, (expected_tokens.back() + 1) % (vocab - 1));
    std::copy_n(expected_tokens.begin(), 3, prop.draft_tokens.begin());

    auto guarded_cache = cache;
    auto guarded_state = state;
    const std::array<Driver::Lane, 1> lane{{{cache, anchor, prop, position, {}, state}}};
    const auto result = driver.verify(lane, steps);
    require(result[0].tokens == expected_tokens, "quantized embed_tokens verify trajectory mismatch");

    int predicted_count = 0;
    const std::array<Driver::Lane, 1> guarded_lane{{{guarded_cache, anchor, prop, position, {}, guarded_state,
        {}, [&](int committed) { predicted_count = committed; return false; }}}};
    const auto guarded = driver.verify(guarded_lane, steps);
    require(predicted_count == static_cast<int>(expected_tokens.size()) &&
            guarded[0].tokens == expected_tokens && !guarded[0].next_draft,
            "draft guard must receive the verified count and suppress the next proposal");
    require(guarded_cache[0].delta.recurrent->is_available() &&
            guarded_state.ring.is_available(),
            "draft guard must still materialize selected replay and ring roots");
    compare_cache(guarded_cache, ref, "draft guard");
    compare_draft(guarded_state, expected_state, "draft guard");
    compare_cache(cache, ref, "quantized embed_tokens");
    compare_draft(state, expected_state, "quantized embed_tokens");
    require(result[0].next_draft.has_value(), "quantized embed_tokens must propose next_draft");
    auto expected_prop = draft.propose_block(expected_state, expected_tokens.back(), deq,
        [&](const Array& h) { return qfix.weights.linear(h, head_name, true); });
    require(result[0].next_draft->draft_tokens == expected_prop.draft_tokens,
            "quantized embed_tokens 0-ULP proposal mismatch vs dequantized reference");
    std::printf("Driver 8-bit affine quantized embed_tokens zero-copy, 0 bit differences\n");
}

void iq4_nl_embed_zero_copy_and_stop_first_draft_cases() {
    Fixture iq4_fix;
    const int blocks_per_row = hidden / iq4_nl::block_elements;
    const int row_bytes = blocks_per_row * iq4_nl::block_bytes;
    std::vector<uint8_t> raw_bytes(static_cast<size_t>(vocab) * static_cast<size_t>(row_bytes), 0);
    for (int r = 0; r < vocab; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = raw_bytes.data() + (static_cast<size_t>(r) * blocks_per_row + b) * iq4_nl::block_bytes;
            const mx::float16_t d(0.03f + 0.002f * static_cast<float>((r + b) % 7));
            std::memcpy(blk, &d, sizeof(d));
            for (int j = 0; j < 16; ++j) {
                blk[2 + j] = static_cast<uint8_t>(((r * 5 + b * 3 + j) & 0x0Fu) |
                                                  ((((r * 7 + b + j * 3) & 0x0Fu)) << 4));
            }
        }
    }
    Array raw_iq4(raw_bytes.data(), {vocab, row_bytes}, mx::uint8);
    mx::eval(raw_iq4);
    Array deq_iq4 = iq4_nl::dequantize_rows(raw_iq4);
    mx::eval(deq_iq4);

    iq4_fix.weights.tensors.erase(std::string(embed_name) + ".weight");
    iq4_fix.weights.tensors.emplace(std::string(embed_name) + ".weight", raw_iq4);
    iq4_fix.weights.iq4_nl.insert(embed_name);

    const auto draft = iq4_fix.draft_model();
    Driver driver(iq4_fix.weights, iq4_fix.layers, iq4_fix.rotary, draft);

    // Negative guards for IQ4_NL hidden geometry and head_name rejection.
    auto check_iq4_reject = [&](auto mutate, const char* label) {
        auto bad_w = vf::test::make_weights_variant(iq4_fix.weights);
        require(bad_w.is_iq4_nl(embed_name), "IQ4_NL rejection requires a tagged embedding");
        mutate(bad_w);
        bool threw = false;
        try {
            Driver bad_driver(bad_w, iq4_fix.layers, iq4_fix.rotary, draft);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, std::string("IQ4_NL guard must reject ") + label);
    };
    check_iq4_reject([](Weights& w) {
        w.tensors.erase(std::string(head_name) + ".scales");
        w.tensors.erase(std::string(head_name) + ".biases");
        w.overrides.erase(head_name);
        w.tensors.insert_or_assign(std::string(head_name) + ".weight", w.get(std::string(embed_name) + ".weight"));
        w.iq4_nl.insert(head_name);
    }, "IQ4_NL head_name");
    check_iq4_reject([](Weights& w) {
        w.tensors.insert_or_assign(std::string(embed_name) + ".weight", mx::zeros({vocab, hidden / 2}, mx::uint8));
    }, "wrong IQ4_NL byte width");
    check_iq4_reject([](Weights& w) {
        w.tensors.insert_or_assign(std::string(embed_name) + ".weight", mx::zeros({vocab, row_bytes}, mx::bfloat16));
    }, "non-uint8 IQ4_NL weight");

    Fixture::Caches cache, ref;
    const int position = 64;
    const mx::Shape shape{sdpa::kv_heads, position + steps + 4, sdpa::head_dim};
    cache[1].length = position - 1;
    cache[1].keys = random_bf16(shape, 931, 0.2f);
    cache[1].values = random_bf16(shape, 932, 0.2f);
    auto [anchor, tap] = iq4_fix.serial(cache, 5, position - 1);
    auto state = draft.create_state();
    draft.commit_context(state, tap, position - 1);
    auto expected_state = state;
    ref = cache;

    std::vector<uint32_t> expected_tokens;
    uint32_t cur = anchor;
    for (int r = 0; r < 3; ++r) {
        auto [tok, tap_row] = iq4_fix.serial(ref, cur, position + r);
        expected_tokens.push_back(tok);
        draft.commit_context(expected_state, tap_row, position + r);
        cur = tok;
    }
    dflash2::DFlash2Proposal prop;
    prop.draft_tokens.assign(steps - 1, (expected_tokens.back() + 1) % (vocab - 1));
    std::copy_n(expected_tokens.begin(), 2, prop.draft_tokens.begin());

    const std::array<Driver::Lane, 1> lane{{{cache, anchor, prop, position, {}, state}}};
    const auto result = driver.verify(lane, steps);
    require(result[0].tokens == expected_tokens, "IQ4_NL embed_tokens verify trajectory mismatch");
    compare_cache(cache, ref, "IQ4_NL embed_tokens");
    compare_draft(state, expected_state, "IQ4_NL embed_tokens");
    require(result[0].next_draft.has_value(), "IQ4_NL embed_tokens must propose next_draft");
    auto expected_prop = draft.propose_block(expected_state, expected_tokens.back(), deq_iq4,
        [&](const Array& h) { return iq4_fix.weights.linear(h, head_name, true); });
    require(result[0].next_draft->draft_tokens == expected_prop.draft_tokens,
            "IQ4_NL embed_tokens 0-ULP proposal mismatch vs dequantized reference");

    // Stop token matching draft_tokens[0] must commit 1 token with accepted == 0.
    {
        Fixture::Caches stop_cache;
        stop_cache[1].length = position - 1;
        stop_cache[1].keys = random_bf16(shape, 941, 0.2f);
        stop_cache[1].values = random_bf16(shape, 942, 0.2f);
        auto [stop_anchor, stop_tap] = iq4_fix.serial(stop_cache, 6, position - 1);
        auto stop_state = draft.create_state();
        draft.commit_context(stop_state, stop_tap, position - 1);
        auto stop_ref = stop_cache;
        auto [eos_tok, _eos_tap] = iq4_fix.serial(stop_ref, stop_anchor, position);
        dflash2::DFlash2Proposal stop_prop;
        stop_prop.draft_tokens.assign(steps - 1, (eos_tok + 1) % (vocab - 1));
        stop_prop.draft_tokens[0] = eos_tok;
        Driver stop_driver(iq4_fix.weights, iq4_fix.layers, iq4_fix.rotary, draft);
        const auto stop_fn = [eos_tok](uint32_t tok) { return tok == eos_tok; };
        const std::array<Driver::Lane, 1> stop_lane{{{stop_cache, stop_anchor, stop_prop, position, stop_fn, stop_state}}};
        const auto stop_res = stop_driver.verify(stop_lane, steps);
        const auto stop_stats = stop_driver.stats();
        require(stop_res[0].stopped && stop_res[0].tokens == std::vector<uint32_t>{eos_tok} &&
                !stop_res[0].next_draft.has_value() &&
                stop_stats.committed == 1 && stop_stats.accepted == 0,
                "stop token matching draft_tokens[0] must record committed=1 and accepted=0");
    }
    std::printf("Driver IQ4_NL embed_tokens zero-copy and stop-at-draft[0] guards, 0 bit differences\n");
}

void dual_block_and_savepoint_case() {
    Fixture fixture(192);
    fixture.weights.pair_exact_four = true;
    const auto draft = fixture.draft_model();
    Driver driver(fixture.weights, fixture.layers, fixture.rotary, draft);
    Fixture::Caches initial;
    const auto [anchor, tap] = fixture.serial(initial, 2, 0);
    auto initial_draft = draft.create_state();
    draft.commit_context(initial_draft, tap, 0);
    const std::array<uint32_t, 8> ids{anchor, 2, 3, 4, 5, 6, 7, 8}, targets{2, 3, 4, 5, 6, 7, 8, 9};
    auto expected = initial;
    for (size_t row = 0; row < ids.size(); ++row) fixture.serial(expected, ids[row], row + 1);
    for (const int committed : {1, 3, 8}) {
        auto cache = initial;
        auto state = initial_draft;
        const dflash2::DFlash2Proposal proposal;
        const Driver::Lane lane{cache, anchor, proposal, 1, {}, state};
        std::array<plan_compare::DualStats, 8> stats{};
        std::array<uint32_t, 8> tokens{};
        precision::Context ctx;
        ctx.plan = committed == 3 ? precision::c_qwen_dflash_qmm : precision::exact;
        const auto stock_calls = dense_stock_m4_projection_calls;
        driver.dual_block(lane, std::span(ids).first(committed == 3 ? 4 : 8),
                          std::span(targets).first(committed), ctx,
                          std::span(stats).first(committed), std::span(tokens).first(committed));
        require(dense_stock_m4_projection_calls - stock_calls == (committed == 3 ? 16 : 0), "dual block route");
        for (int r = 0; r < committed; ++r) {
            require(stats[r].finite && stats[r].exact_top1 == tokens[r], "dual block stats");
            if (ctx.plan == precision::exact) require(stats[r].kl_full == 0, "exact dual block KL");
        }
        auto prefix = initial;
        for (int r = 0; r < committed; ++r) fixture.serial(prefix, ids[r], r + 1);
        compare_cache(cache, committed == 8 ? expected : prefix, "exact dual block frontier");
    }

    Qwen27DFlash2Session session(std::make_shared<const dflash2::DFlash2Model>(draft), fixture.layers.size());
    session.state = initial_draft;
    flash_dflash2::FlashDFlash2Sentinel production;
    session.sentinel.bypass = true;
    session.sentinel.reset();
    for (int i = 0; i < 32; ++i) {
        production.observe_step(1);
        session.sentinel.observe_step(1);
    }
    require(!production.should_use_draft() && session.sentinel.should_use_draft() &&
            !session.sentinel.disabled, "only probe sessions bypass acceptance backoff");
    require(!session.capture(false), "default savepoint leaves draft state unpinned");
    const auto mark = session.capture(true);
    auto cache = initial;
    dflash2::DFlash2Proposal proposal;
    proposal.draft_tokens.assign(steps - 1, 2);
    const std::array<Driver::Lane, 1> lane{{{cache, anchor, proposal, 1, {}, session.state}}};
    const auto first = driver.verify(lane, steps);
    const auto first_state = session.state;
    session.invalidate();
    require(!session.valid, "default rollback invalidates drafting");
    session.restore(*mark);
    require(session.valid && session.sentinel.bypass && session.pending_position == -1, "opt-in rollback restores draft frontier");
    cache = initial;
    const auto second = driver.verify(lane, steps);
    require(first[0].tokens == second[0].tokens && first[0].next_draft && second[0].next_draft &&
            first[0].next_draft->draft_tokens == second[0].next_draft->draft_tokens, "draft replay tokens");
    compare_draft(session.state, first_state, "draft replay state");
    std::printf("Dual block KL, exact partial commits and draft replay passed\n");
}

void verify_projection_plan_case() {
    Fixture fixture;
    fixture.weights.pair_exact_four = true;
    const auto draft = fixture.draft_model();
    Driver driver(fixture.weights, fixture.layers, fixture.rotary, draft);
    Fixture::Caches initial;
    const auto [anchor, tap] = fixture.serial(initial, 2, 0);
    auto initial_draft = draft.create_state();
    draft.commit_context(initial_draft, tap, 0);

    auto exact_cache = initial;
    const auto [exact_token, exact_tap] = fixture.serial(exact_cache, anchor, 1);
    auto exact_draft = initial_draft;
    draft.commit_context(exact_draft, exact_tap, 1);

    constexpr uint64_t projections = 16;
    for (const int rows : {4, steps}) {
        for (const auto plan : {precision::exact, precision::c_qwen_dflash_qmm}) {
            precision::Context context;
            context.plan = plan;
            context.routing.row_exact_qmv = precision::Override::enabled;
            const precision::Scope scope(context);
            const bool exact = plan == precision::exact;
            auto cache = initial;
            auto state = initial_draft;
            dflash2::DFlash2Proposal proposal;
            proposal.draft_tokens.assign(rows - 1, 2);
            const std::array<Driver::Lane, 1> lane{{{
                cache, anchor, proposal, 1, [](uint32_t) { return true; }, state,
            }}};

            const auto row_calls = row_exact_qmv::calls[rows];
            const auto stock_calls = dense_stock_m4_projection_calls;
            const auto result = driver.verify(lane, rows);
            require(row_exact_qmv::calls[rows] - row_calls == (exact ? projections : 0),
                    "verify projection route must select all row-exact projections or none");
            if (rows == 4) {
                require(dense_stock_m4_projection_calls - stock_calls == (exact ? 0 : projections),
                        "stock verify must reach quantized_matmul for every projection");
            }
            require(!result[0].nonfinite && result[0].tokens.size() == 1 && result[0].stopped &&
                    cache[1].length == 2 && state.next_pos == 2, "verify must retain just the terminal row");
            if (exact) {
                require(result[0].tokens[0] == exact_token, "exact verify token");
                compare_cache(cache, exact_cache, "explicit exact verify");
                compare_draft(state, exact_draft, "explicit exact verify");
            }

            cache = initial;
            state = initial_draft;
            proposal.draft_tokens.back() = vocab - 1;
            const auto rejected = driver.verify(lane, rows);
            require(rejected[0].nonfinite && rejected[0].tokens.empty(), "poisoned verify must reject the block");
            compare_cache(cache, initial, "non-finite verify rollback");
            compare_draft(state, initial_draft, "non-finite verify rollback");
        }
    }
    std::printf("Verify plans: R4 exact/stock 16 projections each, R8 exact/stock finite and rollback\n");
}

// Sampled verification against plain sampled decode. Each lane draws every row with the
// sampling readout at its absolute position, so the emitted stream must equal the stream of
// a no-draft sampled decode with the same seed token for token, whatever the draft proposes:
// keyed Gumbel drafts from the draft model, and oracle drafts with one wrong token in every
// other block. A width-2 block mixes a greedy lane with a sampled one. Sampling can draw any
// token, so this fixture replaces the poisoned last embedding row with a finite one.
void sampled_coupling_case() {
    Fixture fixture;
    auto& embedding = fixture.weights.tensors.at(std::string(embed_name) + ".weight");
    embedding = random_bf16({vocab, hidden}, 990, 0.12f);
    mx::eval(embedding);
    const auto draft = fixture.draft_model();
    const auto& embeds = fixture.weights.get(std::string(embed_name) + ".weight");
    Driver driver(fixture.weights, fixture.layers, fixture.rotary, draft);
    struct Case {
        int width;
        std::array<float, 2> temperature;
        std::array<uint64_t, 2> seed;
        uint32_t top_p_q20;
        uint32_t top_k;
        bool oracle;
    };
    const std::array cases{
        Case{1, {0.8f, 0.0f}, {7, 0}, sampling::top_p_one, 0, false},
        Case{1, {1.3f, 0.0f}, {11, 0}, 943718, 24, false},
        Case{1, {0.8f, 0.0f}, {7, 0}, sampling::top_p_one, 0, true},
        Case{2, {0.6f, 0.0f}, {5, 0}, sampling::top_p_one, 0, false},
        Case{2, {0.6f, 1.1f}, {5, 9}, 838861, 0, true},
    };
    constexpr int position = 40, generated = 40;
    uint64_t blocks = 0, accepted = 0, tokens = 0;
    for (const auto& c : cases) {
        const auto params = [&](int lane, int pos) {
            return sample_params(c.temperature[lane], c.seed[lane], static_cast<uint64_t>(pos) + 1, c.top_p_q20, c.top_k);
        };
        std::vector<Fixture::Caches> caches(c.width);
        std::vector<dflash2::DFlash2State> states(c.width);
        std::vector<std::vector<uint32_t>> expected(c.width), emitted(c.width);
        std::vector<dflash2::DFlash2Proposal> proposals(c.width);
        std::vector<uint32_t> tok0(c.width);
        std::vector<int> pos(c.width, position);
        for (int n = 0; n < c.width; ++n) {
            auto& kv = caches[n][1];
            kv.length = position - 1;
            const mx::Shape shape{sdpa::kv_heads, position + generated + 2 * steps, sdpa::head_dim};
            kv.keys = random_bf16(shape, 160 + n, 0.2f);
            kv.values = random_bf16(shape, 170 + n, 0.2f);
            auto [scores, tap] = fixture.serial_scores(caches[n], 8 + n, position - 1);
            tok0[n] = draw(scores, params(n, position - 1));
            states[n] = draft.create_state();
            draft.commit_context(states[n], tap, position - 1);
            auto reference = caches[n];
            uint32_t token = tok0[n];
            for (int i = 0; i < generated + steps; ++i) {
                const auto row = fixture.serial_scores(reference, token, position + i).first;
                token = draw(row, params(n, position + i));
                expected[n].push_back(token);
            }
        }
        const auto oracle = [&](int n, uint64_t block) {
            const size_t e = emitted[n].size();
            dflash2::DFlash2Proposal proposal;
            proposal.draft_tokens.assign(expected[n].begin() + e, expected[n].begin() + e + steps - 1);
            if (block % 2 == 1) {
                auto& wrong = proposal.draft_tokens[block % (steps - 1)];
                wrong = (wrong + 1) % (vocab - 1);
            }
            return proposal;
        };
        for (int n = 0; n < c.width; ++n) {
            proposals[n] = c.oracle ? oracle(n, 0)
                : draft.propose_block(states[n], tok0[n], embeds,
                      [&](const Array& h) { return fixture.weights.linear(h, head_name, true); }, params(n, position));
        }
        const auto tag = "Sampled W=" + std::to_string(c.width) + " T=" + std::to_string(c.temperature[0]) +
            (c.oracle ? " oracle" : " draft");
        for (uint64_t block = 0;; ++block) {
            bool done = true;
            for (int n = 0; n < c.width; ++n) done &= emitted[n].size() >= static_cast<size_t>(generated);
            if (done) break;
            std::vector<Driver::Lane> lanes;
            for (int n = 0; n < c.width; ++n) {
                lanes.push_back({caches[n], tok0[n], proposals[n], pos[n], {}, states[n], params(n, pos[n])});
            }
            const auto result = driver.verify(lanes, steps);
            for (int n = 0; n < c.width; ++n) {
                const auto& out = result[n];
                require(!out.nonfinite && !out.stopped && !out.tokens.empty(), tag + " block outcome");
                const size_t e = emitted[n].size();
                require(std::equal(out.tokens.begin(), out.tokens.end(), expected[n].begin() + e),
                        tag + " lane " + std::to_string(n) + " differs from plain sampled decode");
                if (c.oracle) {
                    const size_t want = block % 2 == 1 ? block % (steps - 1) + 1 : steps;
                    require(out.tokens.size() == want, tag + " oracle acceptance length");
                }
                emitted[n].insert(emitted[n].end(), out.tokens.begin(), out.tokens.end());
                pos[n] += static_cast<int>(out.tokens.size());
                tok0[n] = out.tokens.back();
                require(states[n].committed_length() == pos[n], tag + " draft commit position");
                require(out.next_draft.has_value(), tag + " next proposal");
                proposals[n] = c.oracle ? oracle(n, block + 1) : *out.next_draft;
                ++blocks;
                accepted += out.tokens.size() - 1;
                tokens += out.tokens.size();
            }
        }
    }
    std::printf("Sampled coupling %llu blocks, %llu tokens, %llu accepted drafts, 0 token differences\n",
                static_cast<unsigned long long>(blocks), static_cast<unsigned long long>(tokens),
                static_cast<unsigned long long>(accepted));
}

void driver_cases() {
    Fixture fixture;
    const auto draft = fixture.draft_model();
    const auto& embeds = fixture.weights.get(std::string(embed_name) + ".weight");
    Driver driver(fixture.weights, fixture.layers, fixture.rotary, draft);
    uint64_t total_steps = 0, rollbacks = 0, total_accepted = 0, total_committed = 0;
    for (int width : {1, 2, 3, 4}) {
        for (const int mode : {0, 1, 2, 3, 4, 5}) {
            const int position = mode == 2 || mode == 4 ? 4092 : (width == 1 ? 1024 : 4100);
            const int base_count = std::array{steps, 1, 4, 2, 0, 4}[mode];
            std::vector<int> counts(width, base_count);
            if (mode == 4 && width > 1) counts.back() = steps;
            std::vector<Fixture::Caches> caches(width), reference(width);
            std::vector<std::vector<uint32_t>> tokens(width);
            std::vector<dflash2::DFlash2State> states(width), expected_states(width);
            std::vector<dflash2::DFlash2Proposal> proposals(width);
            std::vector<Driver::Lane> lanes;
            for (int n = 0; n < width; ++n) {
                const int count = counts[n];
                auto& kv = caches[n][1];
                kv.length = position - 1;
                const mx::Shape shape{sdpa::kv_heads, position + steps + 4, sdpa::head_dim};
                kv.keys = random_bf16(shape, 120 + n, 0.2f);
                kv.values = random_bf16(shape, 140 + n, 0.2f);
                auto [anchor, tap] = fixture.serial(caches[n], 8 + n, position - 1);
                states[n] = draft.create_state();
                draft.commit_context(states[n], tap, position - 1);
                expected_states[n] = states[n];
                reference[n] = caches[n];
                const auto first = anchor;
                for (int r = 0; r < count; ++r) {
                    auto [token, tap_row] = fixture.serial(reference[n], anchor, position + r);
                    tokens[n].push_back(token);
                    draft.commit_context(expected_states[n], tap_row, position + r);
                    anchor = token;
                }
                auto& proposal = proposals[n];
                const uint32_t bad = (anchor + 1) % (vocab - 1);
                proposal.draft_tokens.assign(steps - 1, bad);
                std::copy_n(tokens[n].begin(), count > 0 ? count - 1 : 0, proposal.draft_tokens.begin());
                if (count == 0) {
                    // Poison the last candidate, past the first likely mismatch.
                    proposal.draft_tokens.back() = vocab - 1;
                }
                if (mode == 3) require(tokens[n][0] != tokens[n][1], "EOS fixture needs a distinct second token");
                std::function<bool(uint32_t)> stop;
                if (mode == 3) {
                    proposal.draft_tokens[1] = tokens[n][1];
                    stop = [eos = tokens[n][1]](uint32_t token) { return token == eos; };
                }
                lanes.push_back({caches[n], first, proposal, position, stop, states[n],
                                 mode == 5 && n % 2 == 0 ? sample_params(1e-9f, 4242, position + 1)
                                                         : sampling::Params{}});
            }

            const auto tag = "Driver W=" + std::to_string(width) + " mode=" + std::to_string(mode);
            const auto result = driver.verify(lanes, steps);
            for (int n = 0; n < width; ++n) {
                const int count = counts[n];
                require(result[n].tokens == tokens[n], tag + " token trajectory");
                require(result[n].nonfinite == (count == 0) && result[n].stopped == (mode == 3),
                        tag + " outcome");
                if (count > 0 && count < steps) {
                    const auto& recurrent = caches[n][0].delta.recurrent;
                    require(recurrent && recurrent->is_available(), tag + " rollback checkpoint is materialized");
                }
                compare_cache(caches[n], reference[n], tag);
                compare_draft(states[n], expected_states[n], tag);
                const bool propose = count != 0 && mode != 3;
                require(result[n].next_draft.has_value() == propose, tag + " next proposal presence");
                if (propose) {
                    require(result[n].next_draft->draft_tokens.size() == steps - 1, tag + " next proposal shape");
                    if (lanes[n].sample.temperature == 0.0f) {
                        auto proposal = draft.propose_block(expected_states[n], tokens[n].back(), embeds,
                            [&](const Array& hidden) { return fixture.weights.linear(hidden, head_name, true); });
                        require(result[n].next_draft->draft_tokens == proposal.draft_tokens,
                                tag + " next proposal tokens");
                    }
                }
                total_steps += count != 0;
                rollbacks += count == 0;
                total_committed += count;
                total_accepted += count == 0 ? 0 : count - 1;
            }
        }
    }
    Fixture::Caches empty;
    auto empty_draft = draft.create_state();
    dflash2::DFlash2Proposal poison;
    poison.draft_tokens.assign(steps - 1, vocab - 1);
    const std::array<Driver::Lane, 1> first_step{{{empty, 2, poison, 0, {}, empty_draft}}};
    const auto outcome = driver.verify(first_step, steps);
    require(outcome[0].nonfinite && outcome[0].tokens.empty() && !empty[0].delta.conv_tail &&
            !empty[0].delta.recurrent && !empty[1].keys && !empty[1].values &&
            empty[1].length == 0 && empty_draft.committed_length() == 0, "empty state rollback");
    ++rollbacks;
    const auto stats = driver.stats();
    require(stats.verify_steps == total_steps && stats.draft_tokens == total_steps * (steps - 1) &&
            stats.committed == total_committed && stats.accepted == total_accepted, "driver counters");
    std::printf("Driver %llu verified blocks, %llu nonfinite rollbacks, %llu committed rows, 0 bit differences\n",
                static_cast<unsigned long long>(total_steps), static_cast<unsigned long long>(rollbacks),
                static_cast<unsigned long long>(total_committed));
    grouped_readout_case(fixture, draft);
    quantized_embed_zero_copy_case();
    iq4_nl_embed_zero_copy_and_stop_first_draft_cases();
}

void nax_session_verify_and_rollback_case() {
    if (!sdpa::nax_available()) return;
    Fixture fixture;
    vf::Model model(false, true);
    model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model());
    model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
    for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});

    std::array<Fixture::Caches, 2> before;
    const std::array seeds{fixture.serial(before[0], 2, 0), fixture.serial(before[1], 3, 0)};
    model.weights = std::move(fixture.weights);
    std::array<vf::Session, 2> sessions{vf::Session(model, 64), vf::Session(model, 64)};
    std::array<vf::DFlash2BatchLane, 2> lanes{};
    std::vector<dflash2::DFlash2State> draft_before;
    for (size_t n = 0; n < lanes.size(); ++n) {
        auto& session = sessions[n];
        session.qwen27_dflash2.emplace(model.dflash2_model, model.layers.size());
        const auto& [anchor, tap] = seeds[n];
        for (size_t i = 0; i < before[n].size(); ++i) session.layers[i].dense = before[n][i];
        auto& df = *session.qwen27_dflash2;
        model.dflash2_model->commit_context(df.state, tap, 0);
        df.pending_draft.draft_tokens.assign(steps - 1, 2);
        df.pending_position = 1;
        draft_before.push_back(df.state);
        lanes[n] = {&session, anchor, 1, steps, sample_params(0.f, 1, 2)};
    }

    auto& poisoned = *sessions.back().qwen27_dflash2;
    poisoned.pending_draft.draft_tokens.back() = vocab - 1;
    const auto prior = sdpa::nax_calls[2 * steps];
    std::array<vf::DFlash2BatchStep, 2> out{};
    char error[512]{};
    const auto verify = [&](uint32_t plan) {
        return vf_text_dflash2_verify_qwen27_batch(lanes.data(), lanes.size(), plan,
                                                   out.data(), error, sizeof(error));
    };
    const int rejected = verify(precision::c_verify_nax_sdpa);
    require(rejected != 0 && std::string_view(error) == "non-finite MTP verification logits",
            "non-finite candidate must reject the entire batch");
    require(sdpa::nax_calls[2 * steps] == prior + 1, "rejected block must launch NAX SDPA");
    for (size_t n = 0; n < lanes.size(); ++n) {
        const auto& session = sessions[n];
        const auto& df = *session.qwen27_dflash2;
        compare_cache({session.layers[0].dense, session.layers[1].dense}, before[n], "NAX rollback caches");
        compare_draft(df.state, draft_before[n], "NAX rollback draft state");
        require(df.has_pending_draft(1) && df.stats.verify_steps == 0 &&
                df.pending_draft.draft_tokens.size() == steps - 1 &&
                df.pending_draft.draft_tokens.back() == (n == 0 ? 2u : uint32_t(vocab - 1)),
                "NAX rollback must preserve the armed proposal and counters");
    }

    poisoned.pending_draft.draft_tokens.back() = 2;
    require(verify(precision::c_verify_nax_sdpa) == 0, error);
    require(sdpa::nax_calls[2 * steps] == prior + 2, "finite W2 R8 block must launch NAX SDPA");
    for (size_t n = 0; n < lanes.size(); ++n) {
        require(out[n].count > 0 && !out[n].nonfinite &&
                sessions[n].qwen27_dflash2->stats.verify_steps == 1 &&
                sessions[n].layers[1].dense.length == 1 + static_cast<int>(out[n].count),
                "NAX verify must commit each selected prefix");
    }
    auto& single = sessions.front();
    auto& df = *single.qwen27_dflash2;
    const int position = single.layers[1].dense.length;
    const Fixture::Caches row_before{single.layers[0].dense, single.layers[1].dense};
    const auto draft_row_before = df.state;
    const auto stats_before = df.stats;
    df.pending_position = position;
    df.pending_draft.draft_tokens.assign(steps - 1, 2);
    df.sentinel.disabled = true;
    df.sentinel.cooldown_tokens = 0;
    uint32_t next = 0;
    size_t count = 0;
    const auto sample = sample_params(0.f, 1, position + 1);
    const auto verify_single = [&](uint32_t token) {
        return vf_text_session_dflash2_verify_step(&single, token, position, 1, precision::c_verify_nax_sdpa,
            &sample, &next, 1, &count, nullptr, nullptr, error, sizeof(error));
    };

    const auto before_single = sdpa::nax_calls[1];
    require(verify_single(vocab - 1) != 0 && std::string_view(error) == "non-finite text logits",
            "non-finite single-row fallback must report a readout failure");
    require(sdpa::nax_calls[1] > before_single, "failed single-row fallback must launch NAX SDPA");
    compare_cache({single.layers[0].dense, single.layers[1].dense}, row_before, "NAX fallback rollback caches");
    compare_draft(df.state, draft_row_before, "NAX fallback rollback draft state");
    require(df.has_pending_draft(position) && df.pending_draft.draft_tokens == std::vector<uint32_t>(steps - 1, 2) &&
            df.sentinel.cooldown_tokens == 0 && df.stats.sentinel_disabled_steps == stats_before.sentinel_disabled_steps &&
            df.stats.committed == stats_before.committed && count == 0,
            "failed single-row fallback must preserve the proposal and counters");
    df.sentinel.disabled = false;
    const auto before_final = sdpa::nax_calls[1];
    require(verify_single(2) == 0, error);
    require(count == 1 && sdpa::nax_calls[1] > before_final && single.layers[1].dense.length == position + 1 &&
            df.state.committed_length() == position + 1 && df.stats.committed == stats_before.committed + 1,
            "one-token budget must commit a NAX SDPA fallback row");
    std::puts("PASS DFlash2 NAX single-row fallback and rollback");
    std::puts("PASS DFlash2 NAX batch verification and rollback");
}

void nax_projection_session_case() {
    if (!sdpa::nax_available()) return;
    Fixture fixture;
    const std::string up = "layers.0.mlp.up_proj";
    const std::string value = "layers.1.self_attn.v_proj";
    fixture.proj(up, hidden, hidden, Quant{64, 5});
    fixture.proj(value, qwen35::kv_heads * qwen35::head_dim, hidden, Quant{64, 6});
    vf::Model model(false, true);
    model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model(dflash2::DraftQuant::Q4));
    model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
    for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});
    Fixture::Caches before;
    const auto [anchor, tap] = fixture.serial(before, 2, 0);
    model.weights = std::move(fixture.weights);
    require(vf_text_model_has_qwen27_dflash2_nax_qmv(&model), "mixed affine 4/5/6-bit target must admit NAX");
    {
        precision::Context context;
        context.plan = precision::c_verify_nax_qmv;
        const precision::Scope scope(context);
        const auto input = mx::ones({steps, hidden}, mx::bfloat16);
        for (const auto& prefix : {up, value}) {
            const auto calls = nax_verify_qmv::calls[steps];
            mx::eval(model.weights.linear(input, prefix, true));
            require(nax_verify_qmv::calls[steps] == calls + 1, prefix + " must use NAX");
        }
    }
    const auto prepare = [&](vf::Session& session, bool poison) {
        for (size_t i = 0; i < before.size(); ++i) session.layers[i].dense = before[i];
        session.qwen27_dflash2.emplace(model.dflash2_model, model.layers.size());
        auto& df = *session.qwen27_dflash2;
        model.dflash2_model->commit_context(df.state, tap, 0);
        df.pending_draft.draft_tokens.assign(steps - 1, 2);
        if (poison) df.pending_draft.draft_tokens.back() = vocab - 1;
        df.pending_position = 1;
        df.sentinel.bypass = true;
    };
    const auto sample = sample_params(0.f, 1, 2);
    for (auto plan : {precision::c_verify_nax_qmv, dflash2_nax_verify}) {
        for (uint32_t limit : {1u, 7u, 16u}) {
            vf::Session session(model, 64);
            prepare(session, false);
            std::array<uint32_t, steps> tokens{};
            size_t count = 0;
            bool armed = false;
            char error[512]{};
            const auto qmv_before = nax_verify_qmv::calls;
            const auto sdpa_before = sdpa::nax_calls;
            require(vf_text_session_dflash2_verify_step(&session, anchor, 1, limit, plan, &sample,
                tokens.data(), tokens.size(), &count, &armed, nullptr, error, sizeof(error)) == 0, error);
            const auto verify_rows = std::min(limit, uint32_t(steps));
            require(count > 0 && count <= verify_rows, "projection candidate must commit rows");
            if (verify_rows == steps) {
                require(nax_verify_qmv::calls[steps] > qmv_before[steps], "eight-row QMV must launch");
                require(armed, "a full verify with remaining budget must arm the next proposal");
            } else {
                require(nax_verify_qmv::calls == qmv_before, "short verification must skip QMV");
            }
            require((sdpa::nax_calls[verify_rows] > sdpa_before[verify_rows]) ==
                        (plan == dflash2_nax_verify && verify_rows > 1),
                    "SDPA must follow the selected verify plan and leave a one-row tail exact");
            if (armed) {
                auto& df = *session.qwen27_dflash2;
                auto actual = df.pending_draft.draft_tokens;
                auto next_sample = sample;
                next_sample.abs_pos += count;
                require(propose_qwen27_dflash2(session, tokens[count - 1], 1 + int(count), next_sample),
                        "exact proposal recomputation must arm");
                require(actual == df.pending_draft.draft_tokens, "next proposal must match exact recomputation");
            }
        }

        vf::Session replay(model, 64), exact(model, 64);
        prepare(replay, true);
        prepare(exact, false);
        auto& df = *replay.qwen27_dflash2;
        const auto state = df.state;
        std::array<uint32_t, steps> out{}, reference{};
        size_t count = 0, expected_count = 0;
        char error[512]{};
        require(vf_text_session_dflash2_verify_step(&replay, anchor, 1, steps, plan, &sample,
            out.data(), out.size(), &count, nullptr, nullptr, error, sizeof(error)) != 0 &&
            std::string_view(error) == "non-finite MTP verification logits", "projection failure must permit exact replay");
        compare_cache({replay.layers[0].dense, replay.layers[1].dense}, before, "projection rollback cache");
        compare_draft(df.state, state, "projection rollback draft");
        require(df.has_pending_draft(1) && df.pending_draft.draft_tokens.back() == vocab - 1 &&
                df.stats.verify_steps == 0 && count == 0, "projection rollback must preserve pending draft");

        vf::Session unchanged(model, 64);
        prepare(unchanged, true);
        auto retry_plan = plan;
        auto retry = [&] {
            return vf_text_session_dflash2_verify_step(&unchanged, anchor, 1, steps, retry_plan, &sample,
                out.data(), out.size(), &count, nullptr, nullptr, error, sizeof(error));
        };
        auto status = retry();
        if (status != 0 && std::string_view(error) == "non-finite MTP verification logits") {
            retry_plan = precision::exact;
            status = retry();
        }
        require(retry_plan == precision::exact && status != 0 && count == 0 &&
                std::string_view(error) == "non-finite MTP verification logits" &&
                unchanged.qwen27_dflash2->stats.verify_steps == 0,
                "unchanged nonfinite inputs must also fail the exact retry without a commit");
        compare_cache({unchanged.layers[0].dense, unchanged.layers[1].dense}, before, "exact retry cache");

        df.pending_draft.draft_tokens.back() = 2;
        require(vf_text_session_dflash2_verify_step(&replay, anchor, 1, steps, precision::exact, &sample,
            out.data(), out.size(), &count, nullptr, nullptr, error, sizeof(error)) == 0, error);
        require(vf_text_session_dflash2_verify_step(&exact, anchor, 1, steps, precision::exact, &sample,
            reference.data(), reference.size(), &expected_count, nullptr, nullptr, error, sizeof(error)) == 0, error);
        require(count == expected_count && out == reference, "projection recovery must replay exact tokens");
        compare_cache({replay.layers[0].dense, replay.layers[1].dense},
                      {exact.layers[0].dense, exact.layers[1].dense}, "projection recovery cache");
        compare_draft(df.state, exact.qwen27_dflash2->state, "projection recovery draft");
    }
    std::puts("PASS DFlash2 eight-row NAX projection and stacked attention");
}

void nax_projection_admission_case() {
    if (!nax_verify_qmv::available()) return;
    for (const auto& [defaults, override_bits, mxfp4, expected] : {
             std::tuple{Quant{64, 8}, 0, false, true},
             std::tuple{Quant{64, 4}, 2, false, false},
             std::tuple{Quant{64, 4}, 3, false, false},
             std::tuple{Quant{64, 4}, 0, true, false},
             std::tuple{Quant{32, 4}, 0, false, false},
         }) {
        Fixture fixture(vocab, defaults);
        const std::string key = "layers.0.mlp.up_proj";
        if (override_bits != 0) {
            fixture.proj(key, hidden, hidden, Quant{64, override_bits});
        }
        if (mxfp4) {
            const auto packed = mx::quantize(random_bf16({hidden, hidden}, 290, 0.02f), 32, 4, "mxfp4");
            fixture.weights.tensors.at(key + ".weight") = packed[0];
            fixture.weights.tensors.at(key + ".scales") = packed[1];
            fixture.weights.tensors.erase(key + ".biases");
            fixture.weights.overrides.at(key) = Quant{32, 4};
            fixture.weights.modes.emplace(key, QuantMode::mxfp4);
        }
        vf::Model model(false, true);
        model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model(dflash2::DraftQuant::Q4));
        model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
        model.weights = std::move(fixture.weights);
        require(vf_text_model_has_nax_verify(&model) == (defaults.group_size != 32),
                "fixture must distinguish unsupported projections from a target with no NAX geometry");
        require(vf_text_model_has_qwen27_dflash2_nax_qmv(&model) == expected,
                "DFlash2 must check effective projection quantization before prefill");
        // Group 32 projections qualify only for the explicit group 32 bit, never for DFlash2.
        require(model.weights.ensure_nax_verify_qmv_ready(true) == (defaults.group_size == 32),
                "the group 32 candidate must see exactly the group 32 projections");
        if (!mxfp4) {
            const auto& w = model.weights;
            const auto params = w.quant(key);
            require(nax_verify_qmv::supported_weights(w.get(key + ".weight"), w.get(key + ".scales"),
                                                      w.get(key + ".biases"), params.group_size, params.bits,
                                                      true) == (override_bits != 2 && override_bits != 3),
                    "the group 32 flag must keep rejecting unsupported bit widths");
        }
    }
}

void sampled_session_coupling_case() {
    Fixture fixture;
    fixture.weights.tensors.at(std::string(embed_name) + ".weight") = random_bf16({vocab, hidden}, 990, 0.12f);
    vf::Model model(false, true);
    model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model());
    model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
    for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});
    model.weights = std::move(fixture.weights);
    model.eos = vocab - 1;

    std::array<vf::Session, 2> subjects{vf::Session(model, 64), vf::Session(model, 64)};
    std::array<vf::Session, 2> references{vf::Session(model, 64), vf::Session(model, 64)};
    std::array<vf::DFlash2BatchLane, 2> lanes{};
    std::array<std::array<uint32_t, 2>, 2> expected{};
    char error[512]{};
    auto plain = [&](vf::Session& session, uint32_t input, int pos, const sampling::Params& sample, bool decode) {
        const int32_t positions[] = {pos, pos, pos};
        uint32_t token = 0;
        vf_text_sampled_readout(&sample, nullptr, 0, nullptr, 0);
        const int rc = decode
            ? vf_text_decode_p(&session, &input, positions, 1, nullptr, 0, nullptr, vocab, &token,
                               vf::precision::exact, nullptr, error, sizeof(error))
            : vf_text_forward_p(&session, &input, positions, 1, nullptr, 0, nullptr, vocab, &token,
                                vf::precision::exact, 0, nullptr, error, sizeof(error));
        vf_text_sampled_readout(nullptr, nullptr, 0, nullptr, 0);
        require(rc == 0, error);
        return token;
    };
    auto check_frontier = [&](size_t n) {
        compare_cache({subjects[n].layers[0].dense, subjects[n].layers[1].dense},
                      {references[n].layers[0].dense, references[n].layers[1].dense}, "sampled session cache");
    };
    for (size_t n = 0; n < lanes.size(); ++n) {
        auto& session = subjects[n];
        // The synthetic trunk uses a smaller hidden width than the production loader accepts.
        session.qwen27_dflash2.emplace(model.dflash2_model, model.layers.size());
        auto sample = sample_params(n == 0 ? 0.8f : 1.2f, 11 + n, 1, n == 0 ? 838861 : 943718, n == 0 ? 24 : 12);
        const uint32_t prompt = 8 + static_cast<uint32_t>(n);
        const uint32_t anchor = plain(session, prompt, 0, sample, false);
        require(anchor == plain(references[n], prompt, 0, sample, false), "sampled prefill parity");
        require(!vf_text_session_dflash2_has_draft(&session, 1), "expected unarmed Qwen27 session");
        ++sample.abs_pos;
        uint32_t out[steps]{};
        size_t count = 0;
        bool armed = false;
        require(vf_text_session_dflash2_verify_step(
            &session, anchor, 1, steps, precision::exact, &sample, out, steps, &count, &armed, nullptr,
            error, sizeof(error)) == 0, error);
        require(count == 1 && armed && out[0] == plain(references[n], anchor, 1, sample, true),
                "unarmed Qwen27 draw and re-proposal");
        check_frontier(n);
        ++sample.abs_pos;
        lanes[n] = {&session, out[0], 2, steps, sample};

        require(vf_text_session_dflash2_propose(&session, out[0], 2, &sample, &armed, error, sizeof(error)) == 0
                && armed, "sampled Qwen27 proposal");
        auto& pending = session.qwen27_dflash2->pending_draft.draft_tokens;
        expected[n][0] = plain(references[n], out[0], 2, sample, true);
        pending[0] = expected[n][0];
        if (n == 0) {
            ++sample.abs_pos;
            expected[n][1] = plain(references[n], pending[0], 3, sample, true);
            pending[1] = (expected[n][1] + 1) % vocab;
        } else {
            vf_text_session_set_stops(&session, pending.data(), 1);
        }
    }

    auto masked_lanes = lanes;
    masked_lanes[1].sample.flags = sampling::flag_mask;
    std::array<vf::DFlash2BatchStep, 2> out{};
    require(vf_text_dflash2_verify_qwen27_batch(masked_lanes.data(), masked_lanes.size(), precision::exact,
                                              out.data(), error, sizeof(error)) != 0, "masked Qwen27 lane must fail");
    require(vf_text_dflash2_verify_qwen27_batch(lanes.data(), lanes.size(), precision::exact,
                                              out.data(), error, sizeof(error)) == 0, error);
    require(out[0].count == 2 && out[0].tokens[0] == expected[0][0] &&
            out[0].tokens[1] == expected[0][1] && out[0].next_armed && !out[0].stopped,
            "sampled Qwen27 batch must commit the accepted token and the target draw on rejection");
    require(out[1].count == 1 && out[1].tokens[0] == expected[1][0] && !out[1].next_armed && out[1].stopped,
            "sampled Qwen27 batch must stop on the terminal token");
    for (size_t n = 0; n < lanes.size(); ++n) check_frontier(n);
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(0);
        qmv_cases();
        sdpa_cases();
        driver_cases();
        sampled_coupling_case();
        sampled_session_coupling_case();
        verify_projection_plan_case();
        nax_session_verify_and_rollback_case();
        nax_projection_session_case();
        nax_projection_admission_case();
        dual_block_and_savepoint_case();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
