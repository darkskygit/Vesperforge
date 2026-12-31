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

void nax_projection_multilane_case() {
    if (!nax_verify_qmv::available() || !sdpa::nax_available()) return;
    Fixture fixture;
    const std::string up = "layers.0.mlp.up_proj";
    const std::string value = "layers.1.self_attn.v_proj";
    fixture.proj(up, hidden, hidden, Quant{64, 5});
    fixture.proj(value, qwen35::kv_heads * qwen35::head_dim, hidden, Quant{64, 6});
    const auto draft = fixture.draft_model(dflash2::DraftQuant::Q4);
    require(Driver::has_affine_nax_projections(fixture.weights, fixture.layers, head_name),
            "mixed affine 4/5/6-bit target must admit multi-lane NAX");
    const auto& embeds = fixture.weights.get(std::string(embed_name) + ".weight");
    Driver driver(fixture.weights, fixture.layers, fixture.rotary, draft);

    constexpr int max_w = static_cast<int>(sdpa::max_lanes);
    std::array<Fixture::Caches, max_w> base_caches;
    std::array<uint32_t, max_w> base_anchors{};
    std::array<dflash2::DFlash2State, max_w> base_drafts;
    for (int n = 0; n < max_w; ++n) {
        auto [anchor, tap] = fixture.serial(base_caches[n], 2 + n, 0);
        base_anchors[n] = anchor;
        base_drafts[n] = draft.create_state();
        draft.commit_context(base_drafts[n], tap, 0);
    }

    const auto make_proposals = [&](int width, int poison_lane) {
        std::vector<dflash2::DFlash2Proposal> proposals(static_cast<size_t>(width));
        for (int n = 0; n < width; ++n) {
            proposals[n].draft_tokens.assign(steps - 1, 2);
            if (n == poison_lane) {
                proposals[n].draft_tokens.back() = vocab - 1;
            }
        }
        return proposals;
    };

    // 1. W=2 and W=4 wide batch (limit=16 -> 8 rows/lane) and short tail fallback (limit=7 -> 7 rows/lane).
    for (int width : {2, 4}) {
        for (auto plan : {precision::c_verify_nax_qmv, dflash2_nax_verify}) {
            for (uint32_t limit : {7u, 16u}) {
                const int verify_rows = static_cast<int>(std::min(limit, uint32_t(steps)));
                std::vector<Fixture::Caches> caches(base_caches.begin(), base_caches.begin() + width);
                std::vector<dflash2::DFlash2State> states(base_drafts.begin(), base_drafts.begin() + width);
                auto proposals = make_proposals(width, -1);
                std::vector<Driver::Lane> lanes;
                lanes.reserve(static_cast<size_t>(width));
                for (int n = 0; n < width; ++n) {
                    lanes.push_back({caches[n], base_anchors[n], proposals[n], 1, {}, states[n],
                                     sample_params(0.f, 1, 2),
                                     [limit](int committed) { return committed < static_cast<int>(limit); }});
                }

                const auto qmv_before = nax_verify_qmv::calls;
                const auto wide_before = nax_verify_qmv::wide_calls;
                const auto sdpa_before = sdpa::nax_calls;
                std::vector<Driver::Result> results;
                {
                    precision::Context context;
                    context.plan = plan;
                    const precision::Scope scope(context);
                    results = driver.verify(lanes, verify_rows);
                }
                const std::string tag = "NAX multi-lane W=" + std::to_string(width) +
                    " rows=" + std::to_string(verify_rows);
                if (verify_rows == steps) {
                    require(nax_verify_qmv::wide_calls > wide_before,
                            tag + " must launch wide NAX QMV");
                    require(nax_verify_qmv::calls[steps] == qmv_before[steps] &&
                                nax_verify_qmv::calls == qmv_before,
                            tag + " must not increment eight-row NAX QMV counter");
                } else {
                    require(nax_verify_qmv::wide_calls == wide_before &&
                                nax_verify_qmv::calls == qmv_before,
                            tag + " short tail must fall back to exact QMV");
                }
                const size_t total_rows = static_cast<size_t>(width * verify_rows);
                require((sdpa::nax_calls[total_rows] > sdpa_before[total_rows]) ==
                            (plan == dflash2_nax_verify),
                        tag + " SDPA counter must match selected verify plan");
                for (int n = 0; n < width; ++n) {
                    const auto& res = results[n];
                    require(!res.nonfinite && !res.tokens.empty() &&
                                res.tokens.size() <= static_cast<size_t>(verify_rows),
                            tag + " must commit finite tokens");
                    if (verify_rows == steps) {
                        require(res.next_draft.has_value(),
                                tag + " full verify with remaining budget must arm next proposal");
                        precision::Context exact_ctx;
                        exact_ctx.plan = precision::exact;
                        const precision::Scope exact_scope(exact_ctx);
                        auto expected = draft.propose_block(
                            states[n], res.tokens.back(), embeds,
                            [&](const Array& h) { return fixture.weights.linear(h, head_name, true); });
                        require(res.next_draft->draft_tokens == expected.draft_tokens,
                                tag + " next proposal must match exact recomputation");
                    }
                }
            }
        }
    }

    // 2. W=2 poisoned lane 1 non-finite logits must atomically roll back both lanes and allow 0-ULP exact replay.
    for (auto plan : {precision::c_verify_nax_qmv, dflash2_nax_verify}) {
        constexpr int width = 2;
        std::vector<Fixture::Caches> replay_caches(base_caches.begin(), base_caches.begin() + width);
        std::vector<dflash2::DFlash2State> replay_states(base_drafts.begin(), base_drafts.begin() + width);
        auto poisoned = make_proposals(width, 1);
        std::vector<Driver::Lane> replay_lanes;
        for (int n = 0; n < width; ++n) {
            replay_lanes.push_back({replay_caches[n], base_anchors[n], poisoned[n], 1, {}, replay_states[n],
                                    sample_params(0.f, 1, 2)});
        }
        const auto stats_before = driver.stats();
        const auto wide_before = nax_verify_qmv::wide_calls;
        bool threw = false;
        std::string message;
        try {
            precision::Context context;
            context.plan = plan;
            const precision::Scope scope(context);
            (void)driver.verify(replay_lanes, steps);
        } catch (const std::runtime_error& error) {
            threw = true;
            message = error.what();
        }
        require(threw && message.find("non-finite MTP verification logits") != std::string::npos,
                "W=2 poisoned lane 1 must throw non-finite MTP verification logits");
        require(nax_verify_qmv::wide_calls > wide_before,
                "W=2 poisoned batch must launch wide NAX QMV before rollback");
        require(driver.stats().verify_steps == stats_before.verify_steps,
                "W=2 rollback must not advance driver verify counters");
        for (int n = 0; n < width; ++n) {
            compare_cache(replay_caches[n], base_caches[n],
                          "W=2 NAX rollback cache lane " + std::to_string(n));
            compare_draft(replay_states[n], base_drafts[n],
                          "W=2 NAX rollback draft lane " + std::to_string(n));
        }

        // Unpoison lane 1 and replay under precision::exact against a clean exact reference.
        poisoned[1].draft_tokens.back() = 2;
        std::vector<Fixture::Caches> exact_caches(base_caches.begin(), base_caches.begin() + width);
        std::vector<dflash2::DFlash2State> exact_states(base_drafts.begin(), base_drafts.begin() + width);
        std::vector<Driver::Lane> exact_lanes;
        for (int n = 0; n < width; ++n) {
            exact_lanes.push_back({exact_caches[n], base_anchors[n], poisoned[n], 1, {}, exact_states[n],
                                   sample_params(0.f, 1, 2)});
        }
        std::vector<Driver::Result> replay_out, exact_out;
        {
            precision::Context exact_ctx;
            exact_ctx.plan = precision::exact;
            const precision::Scope scope(exact_ctx);
            replay_out = driver.verify(replay_lanes, steps);
            exact_out = driver.verify(exact_lanes, steps);
        }
        for (int n = 0; n < width; ++n) {
            require(!replay_out[n].nonfinite && replay_out[n].tokens == exact_out[n].tokens,
                    "W=2 exact replay tokens must match clean exact reference");
            require(replay_out[n].next_draft.has_value() && exact_out[n].next_draft.has_value() &&
                        replay_out[n].next_draft->draft_tokens == exact_out[n].next_draft->draft_tokens,
                    "W=2 exact replay next proposal must match clean exact reference");
            compare_cache(replay_caches[n], exact_caches[n],
                          "W=2 exact replay cache lane " + std::to_string(n));
            compare_draft(replay_states[n], exact_states[n],
                          "W=2 exact replay draft lane " + std::to_string(n));
        }
    }

    // 3. W=2..4 with precision::exact must stay 0-ULP bit-exact with zero NAX counters.
    for (int width : {2, 3, 4}) {
        std::vector<Fixture::Caches> caches(base_caches.begin(), base_caches.begin() + width);
        std::vector<Fixture::Caches> ref_caches(base_caches.begin(), base_caches.begin() + width);
        std::vector<dflash2::DFlash2State> states(base_drafts.begin(), base_drafts.begin() + width);
        std::vector<dflash2::DFlash2State> ref_states(base_drafts.begin(), base_drafts.begin() + width);
        auto proposals = make_proposals(width, -1);
        std::vector<std::vector<uint32_t>> expected_tokens(static_cast<size_t>(width));
        std::vector<Array> ref_taps;
        ref_taps.reserve(static_cast<size_t>(width));
        std::vector<std::vector<int>> ref_positions(static_cast<size_t>(width));
        for (int n = 0; n < width; ++n) {
            uint32_t anchor = base_anchors[n];
            std::vector<Array> lane_taps;
            for (int r = 0; r < steps; ++r) {
                auto [tok, tap] = fixture.serial(ref_caches[n], anchor, 1 + r);
                expected_tokens[n].push_back(tok);
                lane_taps.push_back(std::move(tap));
                ref_positions[n].push_back(1 + r);
                if (r + 1 >= steps || tok != proposals[n].draft_tokens[r]) break;
                anchor = tok;
            }
            ref_taps.push_back(lane_taps.size() == 1 ? std::move(lane_taps[0])
                                                     : mx::concatenate(std::move(lane_taps), 0));
        }
        std::vector<dflash2::DFlash2Model::CommitItem> ref_commits;
        ref_commits.reserve(static_cast<size_t>(width));
        for (int n = 0; n < width; ++n) {
            ref_commits.push_back({&ref_states[n], ref_taps[n], ref_positions[n]});
        }
        draft.commit_context_batch(ref_commits, nullptr, /*exact_lanes=*/true);
        std::vector<Driver::Lane> lanes;
        for (int n = 0; n < width; ++n) {
            lanes.push_back({caches[n], base_anchors[n], proposals[n], 1, {}, states[n],
                             sample_params(0.f, 1, 2)});
        }
        const auto qmv_before = nax_verify_qmv::calls;
        const auto wide_before = nax_verify_qmv::wide_calls;
        const auto sdpa_before = sdpa::nax_calls;
        std::vector<Driver::Result> results;
        {
            precision::Context exact_ctx;
            exact_ctx.plan = precision::exact;
            const precision::Scope scope(exact_ctx);
            results = driver.verify(lanes, steps);
        }
        require(nax_verify_qmv::wide_calls == wide_before &&
                    nax_verify_qmv::calls == qmv_before &&
                    sdpa::nax_calls == sdpa_before,
                "precision::exact multi-lane verify must not launch NAX kernels");
        for (int n = 0; n < width; ++n) {
            require(!results[n].nonfinite && results[n].tokens == expected_tokens[n],
                    "precision::exact multi-lane tokens must match serial reference");
            compare_cache(caches[n], ref_caches[n], "exact W=" + std::to_string(width) + " cache");
            compare_draft(states[n], ref_states[n], "exact W=" + std::to_string(width) + " draft");
        }
    }
    std::puts("PASS DFlash2 multi-lane wide NAX projection, rollback, and exact baseline");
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

void decode_cross_norm_parity_and_guards_case() {
    struct EnvGuard {
        std::optional<std::string> prev_fused;
        std::optional<std::string> prev_cross;
        EnvGuard() {
            if (const char* v = std::getenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM")) {
                prev_fused = v;
            }
            if (const char* v = std::getenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM")) {
                prev_cross = v;
            }
        }
        ~EnvGuard() {
            if (prev_fused) {
                setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", prev_fused->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
            }
            if (prev_cross) {
                setenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM", prev_cross->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM");
            }
            mx::set_default_device(mx::Device::gpu);
        }
    } env_guard;

    // 1. DFlash2 production call chain (> eval_group=8 layers) with lanes in {1,4} x rows in {2,8}.
    Fixture fixture;
    constexpr size_t num_layers = 10;
    std::vector<Driver::Layer> layers;
    layers.reserve(num_layers);
    for (size_t i = 0; i < num_layers; ++i) {
        layers.push_back(fixture.layers[i % 2]);
    }
    auto draft = fixture.draft_model();
    draft.config.target_layer_ids = {7, 9};
    draft.config.mask_token_id = 0;

    for (int nlanes : {1, 4}) {
        for (int rows : {2, 8}) {
            auto run_dflash = [&](const char* fused_env, const char* cross_env) {
                setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", fused_env, 1);
                setenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM", cross_env, 1);
                std::vector<std::vector<qwen35::Cache>> all_caches(nlanes, std::vector<qwen35::Cache>(num_layers));
                std::vector<dflash2::DFlash2State> states;
                std::vector<dflash2::DFlash2Proposal> props(nlanes);
                std::vector<Driver::Lane> lanes;
                for (int n = 0; n < nlanes; ++n) {
                    states.push_back(draft.create_state());
                    props[n].draft_tokens.assign(rows - 1, static_cast<uint32_t>(4 + n));
                }
                for (int n = 0; n < nlanes; ++n) {
                    lanes.push_back({all_caches[n], static_cast<uint32_t>(8 + n), props[n], 0, {}, states[n]});
                }
                Driver driver(fixture.weights, layers, fixture.rotary, draft);
                const uint64_t before = qwen35::residual_rms_norm_dispatch_count();
                auto res = driver.verify(lanes, rows);
                const uint64_t delta = qwen35::residual_rms_norm_dispatch_count() - before;
                return std::tuple{std::move(res), std::move(states), std::move(all_caches), delta};
            };

            auto [r_stock, s_stock, c_stock, d_stock] = run_dflash("0", "0");
            auto base_run = run_dflash("1", "0");
            const auto& r_base = std::get<0>(base_run);
            const auto& s_base = std::get<1>(base_run);
            const uint64_t d_base = std::get<3>(base_run);
            auto [r_fused, s_fused, c_fused, d_fused] = run_dflash("1", "1");

            require(d_stock == 0, "DFlash2 pure stock baseline must have 0 fused residual norm dispatches");
            require(d_base == num_layers, "DFlash2 cross-norm off must dispatch num_layers fused norms");
            require(d_fused == 2 * num_layers, "DFlash2 cross-norm on must dispatch 2*num_layers fused norms");
            for (int n = 0; n < nlanes; ++n) {
                const auto tag = "DFlash2 cross-norm L=" + std::to_string(nlanes) + " R=" + std::to_string(rows);
                require(!r_fused[n].nonfinite && !r_fused[n].tokens.empty(), tag + " finite non-empty tokens");
                require(r_fused[n].tokens == r_stock[n].tokens && r_fused[n].tokens == r_base[n].tokens,
                        tag + " tokens");
                require(r_fused[n].next_draft.has_value() == r_stock[n].next_draft.has_value() &&
                        r_fused[n].next_draft.has_value() == r_base[n].next_draft.has_value(),
                        tag + " next_draft presence");
                if (r_fused[n].next_draft) {
                    require(r_fused[n].next_draft->draft_tokens == r_stock[n].next_draft->draft_tokens &&
                            r_fused[n].next_draft->draft_tokens == r_base[n].next_draft->draft_tokens,
                            tag + " next_draft tokens");
                }
                compare_draft(s_fused[n], s_stock[n], tag + " vs stock");
                compare_draft(s_fused[n], s_base[n], tag + " vs base");
                for (size_t l = 0; l < num_layers; ++l) {
                    if (layers[l].linear) {
                        same_bits(*c_fused[n][l].delta.conv_tail, *c_stock[n][l].delta.conv_tail, tag + " conv");
                        same_bits(*c_fused[n][l].delta.recurrent, *c_stock[n][l].delta.recurrent, tag + " rec");
                    } else {
                        const int len = c_stock[n][l].length;
                        require(c_fused[n][l].length == len, tag + " kv len");
                        auto live = [len](const Array& kv) {
                            return mx::slice(kv, {0, 0, 0}, {sdpa::kv_heads, len, sdpa::head_dim});
                        };
                        same_bits(live(*c_fused[n][l].keys), live(*c_stock[n][l].keys), tag + " keys");
                        same_bits(live(*c_fused[n][l].values), live(*c_stock[n][l].values), tag + " values");
                    }
                }
            }
        }
    }

    // 2. Batch MTP production call chain (> eval_group=8 layers) for width in {2, 4} and both pre_norm_hidden modes.
    {
        Fixture mtp_fixture;
        vf::Model model(false, true);
        model.weights = std::move(mtp_fixture.weights);
        model.eos = vocab - 1;
        model.mtp_requested = true;
        for (size_t i = 0; i < num_layers; ++i) {
            model.layers.push_back({layers[i].prefix, layers[i].linear, false});
        }
        const std::string mtp = "language_model.mtp";
        auto add_t = [&](const std::string& key, const mx::Shape& shape, float scale, bool norm) {
            auto v = random_bf16(shape, mtp_fixture.seed++, scale);
            if (norm) v = v + Array(1.0f, mx::bfloat16);
            model.weights.tensors.emplace(key, v);
        };
        auto add_q = [&](const std::string& key, int out, int in) {
            auto q = mx::quantize(random_bf16({out, in}, mtp_fixture.seed++, 0.02f), 64, 4);
            model.weights.tensors.emplace(key + ".weight", q[0]);
            model.weights.tensors.emplace(key + ".scales", q[1]);
            model.weights.tensors.emplace(key + ".biases", q[2]);
            model.weights.overrides.emplace(key, Quant{64, 4});
        };
        add_t(mtp + ".norm.weight", {hidden}, 0.1f, true);
        add_t(mtp + ".pre_fc_norm_embedding.weight", {hidden}, 0.1f, true);
        add_t(mtp + ".pre_fc_norm_hidden.weight", {hidden}, 0.1f, true);
        add_t(mtp + ".fc.weight", {hidden, 2 * hidden}, 0.02f, false);
        const std::string m0 = mtp + ".layers.0";
        add_t(m0 + ".input_layernorm.weight", {hidden}, 0.1f, true);
        add_t(m0 + ".post_attention_layernorm.weight", {hidden}, 0.1f, true);
        add_q(m0 + ".mlp.gate_proj", hidden, hidden);
        add_q(m0 + ".mlp.up_proj", hidden, hidden);
        add_q(m0 + ".mlp.down_proj", hidden, hidden);
        const std::string m0a = m0 + ".self_attn";
        add_q(m0a + ".q_proj", 2 * qwen35::query_width, hidden);
        add_q(m0a + ".k_proj", qwen35::kv_heads * qwen35::head_dim, hidden);
        add_q(m0a + ".v_proj", qwen35::kv_heads * qwen35::head_dim, hidden);
        add_q(m0a + ".o_proj", hidden, qwen35::query_width);
        add_t(m0a + ".q_norm.weight", {qwen35::head_dim}, 0.1f, true);
        add_t(m0a + ".k_norm.weight", {qwen35::head_dim}, 0.1f, true);
        std::vector<Array> mat;
        for (const auto& [k, v] : model.weights.tensors) mat.push_back(v);
        mx::eval(mat);

        for (bool pre_norm_hidden : {false, true}) {
            for (size_t width : {size_t{2}, size_t{4}}) {
                auto run_mtp = [&](const char* fused_env, const char* cross_env) {
                    setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", fused_env, 1);
                    setenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM", cross_env, 1);
                    std::vector<std::unique_ptr<vf::Session>> sessions;
                    std::vector<vf::MtpLane> mtp_lanes;
                    for (size_t n = 0; n < width; ++n) {
                        auto s = std::make_unique<vf::Session>(model, 64);
                        s->mtp.emplace();
                        s->mtp->valid = true;
                        s->mtp->options.pre_norm_hidden = pre_norm_hidden;
                        s->mtp->pending = random_bf16({1, hidden}, 3000 + n, 0.1f);
                        s->mtp->pending_position = 0;
                        s->mtp->consumed = true;
                        mx::eval(*s->mtp->pending);
                        for (size_t l = 0; l < num_layers; ++l) {
                            if (!layers[l].linear) {
                                s->layers[l].dense.length = 1;
                                s->layers[l].dense.keys = random_bf16({sdpa::kv_heads, 16, sdpa::head_dim}, 4000 + n * 100 + l, 0.05f);
                                s->layers[l].dense.values = random_bf16({sdpa::kv_heads, 16, sdpa::head_dim}, 5000 + n * 100 + l, 0.05f);
                                mx::eval(*s->layers[l].dense.keys, *s->layers[l].dense.values);
                            }
                        }
                        mtp_lanes.push_back({s.get(), static_cast<uint32_t>(5 + n), static_cast<uint32_t>(9 + n), 1, 8});
                        sessions.push_back(std::move(s));
                    }
                    std::vector<vf::MtpStep> out(width);
                    const uint64_t before = qwen35::residual_rms_norm_dispatch_count();
                    verify_qwen27_mtp_lanes(mtp_lanes, out, nullptr);
                    const uint64_t delta = qwen35::residual_rms_norm_dispatch_count() - before;
                    return std::tuple{std::move(out), std::move(sessions), delta};
                };

                auto [o_stock, ss_stock, d_stock] = run_mtp("0", "0");
                auto base_run = run_mtp("1", "0");
                const auto& o_base = std::get<0>(base_run);
                const uint64_t d_base = std::get<2>(base_run);
                auto [o_fused, ss_fused, d_fused] = run_mtp("1", "1");

                require(d_stock == 0, "batch MTP pure stock baseline must have 0 fused residual norm dispatches");
                require(d_base >= num_layers, "batch MTP cross-norm off must still dispatch post-attention norms");
                require(d_fused == d_base + num_layers,
                        "batch MTP cross-norm on must add exactly num_layers fused dispatches");
                for (size_t n = 0; n < width; ++n) {
                    const auto tag = "batch MTP W=" + std::to_string(width) +
                        " pre_norm=" + std::to_string(pre_norm_hidden);
                    require(o_fused[n].count >= 1, tag + " non-empty committed count");
                    require(o_fused[n].count == o_stock[n].count && o_fused[n].count == o_base[n].count &&
                            o_fused[n].tokens[0] == o_stock[n].tokens[0] &&
                            o_fused[n].tokens[0] == o_base[n].tokens[0] &&
                            o_fused[n].tokens[1] == o_stock[n].tokens[1] &&
                            o_fused[n].tokens[1] == o_base[n].tokens[1] &&
                            o_fused[n].draft == o_stock[n].draft &&
                            o_fused[n].draft == o_base[n].draft,
                            tag + " step parity");
                    same_bits(*ss_fused[n]->mtp->pending, *ss_stock[n]->mtp->pending, tag + " pending");
                    for (size_t l = 0; l < num_layers; ++l) {
                        if (layers[l].linear) {
                            same_bits(*ss_fused[n]->layers[l].dense.delta.conv_tail,
                                      *ss_stock[n]->layers[l].dense.delta.conv_tail, tag + " conv");
                            same_bits(*ss_fused[n]->layers[l].dense.delta.recurrent,
                                      *ss_stock[n]->layers[l].dense.delta.recurrent, tag + " rec");
                        } else {
                            const int len = ss_stock[n]->layers[l].dense.length;
                            require(ss_fused[n]->layers[l].dense.length == len, tag + " kv len");
                            auto live = [len](const Array& kv) {
                                return mx::slice(kv, {0, 0, 0}, {sdpa::kv_heads, len, sdpa::head_dim});
                            };
                            same_bits(live(*ss_fused[n]->layers[l].dense.keys),
                                      live(*ss_stock[n]->layers[l].dense.keys), tag + " keys");
                            same_bits(live(*ss_fused[n]->layers[l].dense.values),
                                      live(*ss_stock[n]->layers[l].dense.values), tag + " values");
                        }
                    }
                }
            }
        }
    }

    // 3. Gate cascade (decode_cross_norm_enabled) and block_with_attention_fused min_next_norm_rows thresholds.
    {
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        unsetenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM");
        require(qwen35::decode_cross_norm_enabled(), "decode_cross_norm_enabled must default to true on GPU");

        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
        setenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM", "1", 1);
        require(!qwen35::decode_cross_norm_enabled(),
                "FUSED_RESIDUAL_NORM=0 must override DECODE_CROSS_NORM=1");

        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "1", 1);
        setenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM", "0", 1);
        require(!qwen35::decode_cross_norm_enabled(),
                "DECODE_CROSS_NORM=0 must disable cross-layer fusion");

        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        unsetenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM");
        mx::set_default_device(mx::Device::cpu);
        require(!qwen35::decode_cross_norm_enabled(), "CPU device must disable decode_cross_norm_enabled");
        mx::set_default_device(mx::Device::gpu);

        const std::string prefix = fixture.layers[0].prefix;
        const auto& next_w = fixture.weights.get(qwen35::norm_name);
        auto zero_attend = [](const Array& in) { return mx::zeros_like(in); };

        // Default min_next_norm_rows (64) at rows=4 < 64 returns nullopt next_norm and 1 fused dispatch.
        {
            auto x4 = random_bf16({4, hidden}, 6050, 0.2f);
            mx::eval(x4);
            const uint64_t before = qwen35::residual_rms_norm_dispatch_count();
            auto out = qwen35::block_with_attention_fused(
                fixture.weights, prefix, x4, zero_attend, nullptr, &next_w, true);
            mx::eval(out.hidden);
            require(!out.next_norm.has_value(),
                    "default min_next_norm_rows=64 must leave next_norm empty at rows=4");
            require(qwen35::residual_rms_norm_dispatch_count() == before + 1,
                    "default min_next_norm_rows=64 at rows=4 must dispatch only post-attention norm");
        }

        // Explicit min_next_norm_rows=1 at rows=1 returns next_norm and 2 fused dispatches at 0-ULP.
        {
            auto x1 = random_bf16({1, hidden}, 6051, 0.2f);
            mx::eval(x1);
            setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
            auto ref_h = qwen35::block_with_attention(fixture.weights, prefix, x1, zero_attend, true);
            auto ref_n = mx::fast::rms_norm(ref_h, next_w, attention_detail::eps);
            unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
            const uint64_t before = qwen35::residual_rms_norm_dispatch_count();
            auto out = qwen35::block_with_attention_fused(
                fixture.weights, prefix, x1, zero_attend, nullptr, &next_w, true, 1);
            require(out.next_norm.has_value(), "min_next_norm_rows=1 must populate next_norm at rows=1");
            mx::eval(ref_h, ref_n, out.hidden, *out.next_norm);
            require(qwen35::residual_rms_norm_dispatch_count() == before + 2,
                    "min_next_norm_rows=1 at rows=1 must dispatch both fused residual norms");
            same_bits(out.hidden, ref_h, "block_with_attention_fused rows=1 hidden");
            same_bits(*out.next_norm, ref_n, "block_with_attention_fused rows=1 next_norm");
        }

        // Explicit min_next_norm_rows=1 at rows=0 leaves next_norm empty and dispatches 0 fused kernels.
        {
            auto x0 = mx::zeros({0, hidden}, mx::bfloat16);
            const uint64_t before = qwen35::residual_rms_norm_dispatch_count();
            auto out = qwen35::block_with_attention_fused(
                fixture.weights, prefix, x0, zero_attend, nullptr, &next_w, true, 1);
            mx::eval(out.hidden);
            require(!out.next_norm.has_value() && out.hidden.shape() == mx::Shape{0, hidden},
                    "min_next_norm_rows=1 at rows=0 must leave next_norm empty");
            require(qwen35::residual_rms_norm_dispatch_count() == before,
                    "rows=0 must bypass fused residual norm");
        }
    }

    // 4. Isolated finite-extreme/-0.0 vs qNaN row parity with dispatch_count and exact bit checks.
    unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
    unsetenv("VESPERFORGE_QWEN35_DECODE_CROSS_NORM");
    {
        constexpr int rows = 4;
        const auto& nw = fixture.weights.get(qwen35::norm_name);
        auto base_x = random_bf16({rows, hidden}, 6100, 0.25f);
        auto base_y = random_bf16({rows, hidden}, 6101, 0.25f);
        auto x_u16 = mx::contiguous(mx::view(base_x, mx::uint16));
        auto y_u16 = mx::contiguous(mx::view(base_y, mx::uint16));
        mx::eval(x_u16, y_u16);
        mx::synchronize();
        std::vector<uint16_t> raw_x(x_u16.data<uint16_t>(), x_u16.data<uint16_t>() + x_u16.size());
        std::vector<uint16_t> raw_y(y_u16.data<uint16_t>(), y_u16.data<uint16_t>() + y_u16.size());
        raw_x[0] = 0x4600u;
        raw_x[1] = 0xc600u;
        raw_x[hidden] = 0x8000u; // -0.0 in both x[1, 0] and y[1, 0] so -0.0 + -0.0 keeps sign bit
        raw_y[hidden] = 0x8000u;
        Array x_ext = mx::view(Array(raw_x.data(), {rows, hidden}, mx::uint16), mx::bfloat16);
        Array y_ext = mx::view(Array(raw_y.data(), {rows, hidden}, mx::uint16), mx::bfloat16);
        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
        auto [h_ref, n_ref] = qwen35::residual_rms_norm_bf16(x_ext, y_ext, nw, attention_detail::eps);
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        const uint64_t c_ext = qwen35::residual_rms_norm_dispatch_count();
        auto [h_fus, n_fus] = qwen35::residual_rms_norm_bf16(x_ext, y_ext, nw, attention_detail::eps);
        mx::eval(h_ref, n_ref, h_fus, n_fus);
        require(qwen35::residual_rms_norm_dispatch_count() == c_ext + 1,
                "finite-extreme/-0.0 case must dispatch fused kernel");
        require(mx::all(mx::isfinite(h_fus)).item<bool>() && mx::all(mx::isfinite(n_fus)).item<bool>(),
                "finite-extreme/-0.0 rows must stay finite");
        same_bits(h_fus, h_ref, "finite-extreme/-0.0 h_out");
        same_bits(n_fus, n_ref, "finite-extreme/-0.0 norm_out");
        auto h_fus_u16 = mx::contiguous(mx::view(h_fus, mx::uint16));
        auto n_fus_u16 = mx::contiguous(mx::view(n_fus, mx::uint16));
        mx::eval(h_fus_u16, n_fus_u16);
        mx::synchronize();
        require(h_fus_u16.data<uint16_t>()[hidden] == 0x8000u &&
                n_fus_u16.data<uint16_t>()[hidden] == 0x8000u,
                "-0.0 + (-0.0) must preserve -0.0 sign bit in both h_out and norm_out");

        // Isolated qNaN row check: row 3 col 0 is qNaN while rows 0..2 stay finite.
        raw_x[3 * hidden] = 0x7fc0u;
        Array x_nan = mx::view(Array(raw_x.data(), {rows, hidden}, mx::uint16), mx::bfloat16);
        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
        auto [hn_ref, nn_ref] = qwen35::residual_rms_norm_bf16(x_nan, y_ext, nw, attention_detail::eps);
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        const uint64_t c_nan = qwen35::residual_rms_norm_dispatch_count();
        auto [hn_fus, nn_fus] = qwen35::residual_rms_norm_bf16(x_nan, y_ext, nw, attention_detail::eps);
        mx::eval(hn_ref, nn_ref, hn_fus, nn_fus);
        require(qwen35::residual_rms_norm_dispatch_count() == c_nan + 1,
                "isolated qNaN case must dispatch fused kernel");
        same_bits(hn_fus, hn_ref, "isolated qNaN h_out");
        same_bits(nn_fus, nn_ref, "isolated qNaN norm_out");
        require(mx::all(mx::isfinite(mx::slice(hn_fus, {0, 0}, {3, hidden}))).item<bool>() &&
                mx::all(mx::isfinite(mx::slice(nn_fus, {0, 0}, {3, hidden}))).item<bool>(),
                "healthy rows 0..2 must remain finite when row 3 has qNaN");
        require(mx::all(mx::isnan(mx::slice(nn_fus, {3, 0}, {4, hidden}))).item<bool>(),
                "qNaN row 3 norm_out must be all NaN");
        require(mx::isnan(mx::slice(hn_fus, {3, 0}, {4, 1})).item<bool>() &&
                mx::all(mx::isfinite(mx::slice(hn_fus, {3, 1}, {4, hidden}))).item<bool>(),
                "qNaN row 3 h_out must keep col 0 NaN and remaining cols finite");
    }

    // 5. Negative guards: non-default float32 dtype, empty size==0, transposed non-contiguous view, CPU device.
    {
        const auto& nw = fixture.weights.get(qwen35::norm_name);
        auto x_bf = random_bf16({4, hidden}, 6200, 0.25f);
        auto y_bf = random_bf16({4, hidden}, 6201, 0.25f);
        mx::eval(x_bf, y_bf);

        // Non-default float32 dtype must fall back without incrementing dispatch count.
        auto x_f32 = mx::astype(x_bf, mx::float32);
        auto y_f32 = mx::astype(y_bf, mx::float32);
        auto w_f32 = mx::astype(nw, mx::float32);
        const uint64_t c0 = qwen35::residual_rms_norm_dispatch_count();
        auto [hf32, nf32] = qwen35::residual_rms_norm_bf16(x_f32, y_f32, w_f32, attention_detail::eps);
        mx::eval(hf32, nf32);
        require(qwen35::residual_rms_norm_dispatch_count() == c0, "float32 dtype must bypass fused kernel");
        same_bits(nf32, mx::fast::rms_norm(x_f32 + y_f32, w_f32, attention_detail::eps), "float32 fallback");

        // size==0 empty rows must bypass fused kernel cleanly.
        auto x_empty = mx::zeros({0, hidden}, mx::bfloat16);
        const uint64_t c1 = qwen35::residual_rms_norm_dispatch_count();
        auto [he, ne] = qwen35::residual_rms_norm_bf16(x_empty, x_empty, nw, attention_detail::eps);
        mx::eval(he, ne);
        require(qwen35::residual_rms_norm_dispatch_count() == c1 && he.shape() == mx::Shape{0, hidden},
                "empty size==0 must bypass fused kernel");

        // Transposed non-contiguous BF16 view must dispatch fused kernel and stay 0-ULP with packed_bfloat4 alignment.
        auto xt = mx::transpose(random_bf16({hidden, 4}, 6202, 0.25f), {1, 0});
        auto yt = mx::transpose(random_bf16({hidden, 4}, 6203, 0.25f), {1, 0});
        setenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM", "0", 1);
        auto [ht_ref, nt_ref] = qwen35::residual_rms_norm_bf16(xt, yt, nw, attention_detail::eps);
        unsetenv("VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM");
        const uint64_t c_tr = qwen35::residual_rms_norm_dispatch_count();
        auto [ht_fus, nt_fus] = qwen35::residual_rms_norm_bf16(xt, yt, nw, attention_detail::eps);
        mx::eval(ht_ref, nt_ref, ht_fus, nt_fus);
        require(qwen35::residual_rms_norm_dispatch_count() == c_tr + 1,
                "transposed non-contiguous BF16 view must dispatch fused kernel");
        same_bits(ht_fus, ht_ref, "transposed view h_out");
        same_bits(nt_fus, nt_ref, "transposed view norm_out");

        // CPU default device must bypass fused kernel.
        mx::set_default_device(mx::Device::cpu);
        const uint64_t c2 = qwen35::residual_rms_norm_dispatch_count();
        auto [hc, nc] = qwen35::residual_rms_norm_bf16(x_bf, y_bf, nw, attention_detail::eps);
        mx::eval(hc, nc);
        require(qwen35::residual_rms_norm_dispatch_count() == c2, "CPU device must bypass fused kernel");
        mx::set_default_device(mx::Device::gpu);
    }
    std::puts("PASS DFlash2 and batch MTP cross-layer residual RMSNorm parity and guards");
}

void history_copy_session_case() {
    struct EnvRestore {
        std::optional<std::string> prev;
        EnvRestore() {
            if (const char* v = std::getenv("VESPERFORGE_COPY_DRAFT")) prev = v;
        }
        ~EnvRestore() {
            if (prev) setenv("VESPERFORGE_COPY_DRAFT", prev->c_str(), 1);
            else unsetenv("VESPERFORGE_COPY_DRAFT");
        }
    } env_guard;

    Fixture fixture;
    vf::Model model(false, true);
    model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model());
    model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
    for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});
    model.weights = std::move(fixture.weights);

    // Production attach_qwen27_dflash2 must still enforce hidden_size == 5120 without mutating history_copy.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session geom_check(model, 256);
        bool threw = false;
        try {
            geom_check.attach_qwen27_dflash2(model.dflash2_model);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw && !geom_check.qwen27_dflash2.has_value() && !geom_check.history_copy.has_value(),
                "attach_qwen27_dflash2 must reject 512 != 5120 hidden_size cleanly");
    }

    auto attach_fixture = [&](vf::Session& sess, std::shared_ptr<const dflash2::DFlash2Model> dmodel) {
        sess.qwen27_dflash2.emplace(std::move(dmodel), static_cast<int>(model.layers.size()));
        if (sess.mtp) sess.mtp->invalidate();
        int64_t trunk_pos = 0;
        for (size_t i = 0; i < sess.layers.size() && i < model.layers.size(); ++i) {
            if (!model.layers[i].linear) {
                trunk_pos = sess.layers[i].dense.length;
                break;
            }
        }
        sess.restart_history_copy(true);
        if (sess.history_copy && trunk_pos > 0) {
            sess.history_copy->restart(trunk_pos);
        }
    };

    constexpr int prompt_len = 44;
    const uint32_t safe_vocab = static_cast<uint32_t>(vocab - 2);
    std::vector<uint32_t> prompt(prompt_len);
    for (int i = 0; i < prompt_len; ++i) {
        prompt[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 7 + 3) % safe_vocab);
    }

    auto run_prefill = [&](vf::Session& sess, std::span<const uint32_t> toks) -> uint32_t {
        std::vector<int32_t> pos(toks.size() * 3);
        for (size_t i = 0; i < toks.size(); ++i) {
            const auto p = static_cast<int32_t>(i);
            pos[3 * i] = p;
            pos[3 * i + 1] = p;
            pos[3 * i + 2] = p;
        }
        uint32_t next = 0;
        vf::forward(sess, toks, pos.data(), {}, {}, vocab, &next, false);
        return next;
    };

    // Build exact greedy reference trajectory (`gold[0]` is first token after prompt).
    std::vector<uint32_t> gold;
    {
        vf::Session ref(model, 256);
        uint32_t tok = run_prefill(ref, prompt);
        gold.push_back(tok);
        for (int step = 0; step < 20; ++step) {
            const int32_t p = prompt_len + step;
            const std::array<int32_t, 3> pos3{p, p, p};
            uint32_t next = 0;
            vf::forward(ref, {&tok, 1}, pos3.data(), {}, {}, vocab, &next, true);
            tok = next;
            gold.push_back(tok);
        }
    }

    auto make_matching_history = [&](int pos, uint32_t anchor, std::span<const uint32_t> follow) {
        std::vector<uint32_t> hist(static_cast<size_t>(pos), 1u);
        const size_t tail = static_cast<size_t>(pos) - 12;
        const size_t span = std::max<size_t>(22, 13 + follow.size());
        require(tail >= span, "make_matching_history: pos too small for follow span");
        const size_t earlier = tail - span;
        for (size_t i = 0; i < 12; ++i) {
            const uint32_t tok = static_cast<uint32_t>((20 + i) % safe_vocab);
            hist[earlier + i] = tok;
            hist[tail + i] = tok;
        }
        hist[earlier + 12] = anchor;
        for (size_t i = 0; i < follow.size(); ++i) {
            hist[earlier + 13 + i] = follow[i];
        }
        return hist;
    };

    // 1. Deterministic two-phase natural continuation (forward + prefill_dense_cohort + verify)
    //    WITHOUT manual history_copy->restore(): unconditionally verifies real append() chain.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        const std::vector<uint32_t> expected_follow7(gold.begin() + 1, gold.begin() + 8);
        auto run_chunk_forward = [&](vf::Session& sess, std::span<const uint32_t> toks, int start_pos) -> uint32_t {
            std::vector<int32_t> pos(toks.size() * 3);
            for (size_t i = 0; i < toks.size(); ++i) {
                const auto p = static_cast<int32_t>(start_pos + static_cast<int>(i));
                pos[3 * i] = p;
                pos[3 * i + 1] = p;
                pos[3 * i + 2] = p;
            }
            uint32_t next = 0;
            vf::forward(sess, toks, pos.data(), {}, {}, vocab, &next, false);
            return next;
        };
        auto run_chunk_cohort = [&](vf::Session& sess, std::span<const uint32_t> toks, int start_pos) {
            std::vector<int32_t> pos(toks.size() * 3);
            for (size_t i = 0; i < toks.size(); ++i) {
                const auto p = static_cast<int32_t>(start_pos + static_cast<int>(i));
                pos[3 * i] = p;
                pos[3 * i + 1] = p;
                pos[3 * i + 2] = p;
            }
            Array x = model.weights.embedding(
                Array(toks.data(), {static_cast<int>(toks.size())}, mx::uint32), embedding_name);
            Array positions(pos.data(), {static_cast<int>(toks.size()), 3}, mx::int32);
            const vf::CohortView view{sess, toks, pos.data(), positions, 0,
                                      static_cast<int>(toks.size()), true};
            Array out = vf::prefill_dense_cohort(model, x, {&view, 1});
            mx::eval(out);
        };

        // Session A: forward prefill [0..44) -> verify_qwen27_dflash2_step to 60 (covers fallback append
        // on final budget<=2 step) -> forward append prompt[32..44) at [60..72) -> unconditional copy hit!
        vf::Session nat(model, 256);
        attach_fixture(nat, model.dflash2_model);
        require(run_chunk_forward(nat, prompt, 0) == gold[0], "natural phase1 seed mismatch");
        int nat_pos = prompt_len;
        uint32_t nat_tok = gold[0];
        require(vf::propose_qwen27_dflash2(nat, nat_tok, nat_pos, sample_params(0.f, 1, nat_pos + 1)),
                "natural phase1 propose must arm");
        int budget = 16;
        while (budget > 0) {
            std::vector<uint32_t> step_toks;
            vf::verify_qwen27_dflash2_step(nat, nat_tok, nat_pos, budget, step_toks,
                                           sample_params(0.f, 1, nat_pos + 1), nullptr);
            require(!step_toks.empty(), "natural phase1 verify must commit");
            nat_pos += static_cast<int>(step_toks.size());
            nat_tok = step_toks.back();
            budget -= static_cast<int>(step_toks.size());
        }
        require(nat_pos == prompt_len + 16, "natural phase1 must reach prompt_len + 16");
        const std::span<const uint32_t> suffix12(prompt.data() + prompt_len - 12, 12);
        (void)run_chunk_forward(nat, suffix12, nat_pos);
        nat_pos += 12;
        require(vf::propose_qwen27_dflash2(nat, gold[0], nat_pos, sample_params(0.f, 1, nat_pos + 1)) &&
                nat.qwen27_dflash2->pending_from_copy &&
                nat.qwen27_dflash2->pending_draft.draft_tokens == expected_follow7,
                "natural forward+verify+forward continuation must unconditionally arm exact copy draft");
        std::vector<uint32_t> nat_copy_out;
        vf::verify_qwen27_dflash2_step(nat, gold[0], nat_pos, 16, nat_copy_out,
                                       sample_params(0.f, 1, nat_pos + 1), nullptr);
        require(!nat_copy_out.empty() && nat.history_copy->stats.steps >= 1,
                "natural continuation copy verify must commit and increment history_copy stats");

        // Session B: prefill_dense_cohort prefill [0..44) -> verify to 60 -> prefill_dense_cohort
        // append prompt[32..44) at [60..72) -> unconditional copy hit!
        vf::Session coh(model, 256);
        attach_fixture(coh, model.dflash2_model);
        run_chunk_cohort(coh, prompt, 0);
        int coh_pos = prompt_len;
        uint32_t coh_tok = gold[0];
        require(vf::propose_qwen27_dflash2(coh, coh_tok, coh_pos, sample_params(0.f, 1, coh_pos + 1)),
                "cohort phase1 propose must arm");
        int coh_budget = 16;
        while (coh_budget > 0) {
            std::vector<uint32_t> step_toks;
            vf::verify_qwen27_dflash2_step(coh, coh_tok, coh_pos, coh_budget, step_toks,
                                           sample_params(0.f, 1, coh_pos + 1), nullptr);
            require(!step_toks.empty(), "cohort phase1 verify must commit");
            coh_pos += static_cast<int>(step_toks.size());
            coh_tok = step_toks.back();
            coh_budget -= static_cast<int>(step_toks.size());
        }
        run_chunk_cohort(coh, suffix12, coh_pos);
        coh_pos += 12;
        require(vf::propose_qwen27_dflash2(coh, gold[0], coh_pos, sample_params(0.f, 1, coh_pos + 1)) &&
                coh.qwen27_dflash2->pending_from_copy &&
                coh.qwen27_dflash2->pending_draft.draft_tokens == expected_follow7,
                "prefill_dense_cohort continuation must unconditionally arm exact copy draft");
    }

    // 2. VESPERFORGE_COPY_DRAFT=0 disables history_copy; reset() drops old history and honors env.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session s_off(model, 256);
        attach_fixture(s_off, model.dflash2_model);
        require(!s_off.history_copy.has_value(), "VESPERFORGE_COPY_DRAFT=0 must disable history_copy");
        const uint32_t seed_tok = run_prefill(s_off, prompt);
        require(seed_tok == gold[0], "off prefill seed mismatch");
        require(vf::propose_qwen27_dflash2(s_off, seed_tok, prompt_len, sample_params(0.f, 1, prompt_len + 1)),
                "off propose must arm DFlash2");
        require(!s_off.qwen27_dflash2->pending_from_copy && s_off.qwen27_dflash2->stats.propose_calls == 1,
                "off propose must use DFlash2 head");

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        s_off.reset();
        require(s_off.history_copy.has_value() && !s_off.qwen27_dflash2->pending_from_copy,
                "reset() with COPY_DRAFT=1 must re-enable history_copy");
        // Seed old history, reset(), and verify old history cannot leak into the new session.
        const std::vector<uint32_t> follow7(gold.begin() + 1, gold.begin() + 8);
        s_off.history_copy->restore(make_matching_history(prompt_len, gold[0], follow7), prompt_len);
        s_off.reset();
        require(run_prefill(s_off, prompt) == gold[0], "post-reset prefill seed mismatch");
        require(vf::propose_qwen27_dflash2(s_off, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                !s_off.qwen27_dflash2->pending_from_copy,
                "reset() must isolate old history from new session");
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        s_off.reset();
        require(!s_off.history_copy.has_value(), "reset() with COPY_DRAFT=0 must drop history_copy");
    }

    // 3. Full copy hit, partial acceptance (1 < committed < 8) + next DFlash2 0-ULP parity,
    //    mid-session COPY_DRAFT=0 via has_draft/pending_inputs/verify_lanes/verify_step,
    //    budget clamp, cooldown, and sentinel.bypass isolation.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session ctrl(model, 256);
        attach_fixture(ctrl, model.dflash2_model);
        require(run_prefill(ctrl, prompt) == gold[0], "ctrl prefill seed mismatch");

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session subj(model, 256);
        attach_fixture(subj, model.dflash2_model);
        require(subj.history_copy.has_value(), "COPY_DRAFT=1 must initialize history_copy");
        require(run_prefill(subj, prompt) == gold[0], "subj prefill seed mismatch");

        // Partial acceptance: first 3 copied drafts match gold[1..3], 4th mismatches -> committed == 4.
        std::vector<uint32_t> partial_follow(7, 2u);
        partial_follow[0] = gold[1];
        partial_follow[1] = gold[2];
        partial_follow[2] = gold[3];
        partial_follow[3] = (gold[4] + 3u) % safe_vocab;
        subj.history_copy->restore(make_matching_history(prompt_len, gold[0], partial_follow), prompt_len);
        require(vf::propose_qwen27_dflash2(subj, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)),
                "partial copy propose must arm");
        require(subj.qwen27_dflash2->pending_from_copy && subj.qwen27_dflash2->stats.propose_calls == 0,
                "partial copy propose must skip DFlash2");

        std::vector<uint32_t> committed;
        bool next_armed = false;
        vf::verify_qwen27_dflash2_step(subj, gold[0], prompt_len, 16, committed,
                                       sample_params(0.f, 1, prompt_len + 1), &next_armed);
        require(committed.size() == 4, "partial copy hit must commit 4 tokens (1 anchor + 3 accepted)");
        for (size_t i = 0; i < 4; ++i) {
            require(committed[i] == gold[i + 1], "partial copy token mismatch at " + std::to_string(i));
        }
        require(subj.history_copy->stats.steps == 1 && subj.history_copy->stats.draft_tokens == 7 &&
                subj.history_copy->stats.accepted == 3 && subj.history_copy->stats.committed == 4,
                "history_copy stats mismatch after partial copy hit");
        require(subj.qwen27_dflash2->stats.verify_steps == 0 && next_armed &&
                !subj.qwen27_dflash2->pending_from_copy && subj.qwen27_dflash2->stats.propose_calls == 1,
                "partial copy step must immediately arm DFlash2 for next step");

        // Follow-up DFlash2 step after partial copy hit must stay 0-ULP against control session.
        const int pos2 = prompt_len + 4;
        vf::verify_qwen27_dflash2_step(subj, gold[4], pos2, 12, committed,
                                       sample_params(0.f, 1, pos2 + 1), &next_armed);
        require(!committed.empty() && subj.qwen27_dflash2->stats.verify_steps == 1,
                "follow-up DFlash2 verify step must commit and increment verify_steps");
        const int total_advanced = 4 + static_cast<int>(committed.size());
        for (size_t i = 0; i < committed.size(); ++i) {
            require(committed[i] == gold[5 + i], "follow-up DFlash2 token mismatch");
        }
        for (int s = 0; s < total_advanced; ++s) {
            const int32_t p = prompt_len + s;
            const std::array<int32_t, 3> pos3{p, p, p};
            uint32_t next = 0;
            vf::forward(ctrl, {&gold[static_cast<size_t>(s)], 1}, pos3.data(), {}, {}, vocab, &next, true);
            require(next == gold[static_cast<size_t>(s + 1)], "ctrl step mismatch");
        }
        compare_cache({subj.layers[0].dense, subj.layers[1].dense},
                      {ctrl.layers[0].dense, ctrl.layers[1].dense}, "partial copy + DFlash2 caches");
        require(subj.qwen27_dflash2->state.next_pos == ctrl.qwen27_dflash2->state.next_pos &&
                subj.qwen27_dflash2->state.valid_count == ctrl.qwen27_dflash2->state.valid_count &&
                subj.qwen27_dflash2->state.write_cursor == ctrl.qwen27_dflash2->state.write_cursor &&
                subj.qwen27_dflash2->state.ring_positions == ctrl.qwen27_dflash2->state.ring_positions,
                "partial copy + DFlash2 state metadata");
        require(mx::allclose(subj.qwen27_dflash2->state.ring, ctrl.qwen27_dflash2->state.ring, 1e-2, 1e-2).item<bool>(),
                "partial copy + DFlash2 state ring parity");

        // Mid-session disable: arm copy draft, then set VESPERFORGE_COPY_DRAFT=0.
        // C FFI has_draft and pending_inputs must report false, verify_lanes must reject, and verify_step falls back.
        const int mid_pos = prompt_len + total_advanced;
        const uint32_t mid_anchor = gold[static_cast<size_t>(total_advanced)];
        std::vector<uint32_t> bad_follow(7, (gold[static_cast<size_t>(total_advanced + 1)] + 3u) % safe_vocab);
        subj.history_copy->restore(make_matching_history(mid_pos, mid_anchor, bad_follow), mid_pos);
        subj.qwen27_dflash2->clear_pending();
        require(vf::propose_qwen27_dflash2(subj, mid_anchor, mid_pos, sample_params(0.f, 1, mid_pos + 1)) &&
                subj.qwen27_dflash2->pending_from_copy,
                "expected copy draft before mid-session disable");
        require(vf_text_session_dflash2_has_draft(&subj, mid_pos), "has_draft must be true while copy enabled");
        std::array<uint32_t, 8> ids_buf{};
        require(vf_text_session_qwen27_dflash2_pending_inputs(&subj, mid_anchor, mid_pos, 8, ids_buf.data()),
                "pending_inputs must succeed while copy enabled");

        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        require(!vf_text_session_dflash2_has_draft(&subj, mid_pos),
                "has_draft must return false after mid-session COPY_DRAFT=0");
        require(!vf_text_session_qwen27_dflash2_pending_inputs(&subj, mid_anchor, mid_pos, 8, ids_buf.data()),
                "pending_inputs must return false after mid-session COPY_DRAFT=0");
        bool lanes_threw = false;
        try {
            const vf::DFlash2BatchLane stale_lane{&subj, mid_anchor, mid_pos, 8, sample_params(0.f, 1, mid_pos + 1)};
            vf::DFlash2BatchStep stale_step{};
            vf::verify_qwen27_dflash2_lanes({&stale_lane, 1}, {&stale_step, 1});
        } catch (const std::invalid_argument&) {
            lanes_threw = true;
        }
        require(lanes_threw && !subj.qwen27_dflash2->pending_from_copy,
                "verify_qwen27_dflash2_lanes must reject stale copy lane when COPY_DRAFT=0");
        const uint64_t copy_steps_before_off = subj.history_copy->stats.steps;
        vf::verify_qwen27_dflash2_step(subj, mid_anchor, mid_pos, 8, committed,
                                       sample_params(0.f, 1, mid_pos + 1), &next_armed);
        require(committed.size() == 1 && committed[0] == gold[static_cast<size_t>(total_advanced + 1)],
                "mid-session COPY_DRAFT=0 must fall back to exact plain decode");
        require(subj.history_copy->stats.steps == copy_steps_before_off &&
                !subj.qwen27_dflash2->pending_from_copy,
                "mid-session COPY_DRAFT=0 must not count a copy step");

        // Budget clamp (remaining_budget = 4 => 3 drafts, 4 rows) with full reject.
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        const int clamp_pos = mid_pos + 1;
        const uint32_t clamp_anchor = gold[static_cast<size_t>(total_advanced + 1)];
        std::vector<uint32_t> clamp_follow(7, (gold[static_cast<size_t>(total_advanced + 2)] + 5u) % safe_vocab);
        subj.history_copy->restore(make_matching_history(clamp_pos, clamp_anchor, clamp_follow), clamp_pos);
        subj.qwen27_dflash2->clear_pending();
        vf::verify_qwen27_dflash2_step(subj, clamp_anchor, clamp_pos, 4, committed,
                                       sample_params(0.f, 1, clamp_pos + 1), &next_armed);
        require(committed.size() == 1 && committed[0] == gold[static_cast<size_t>(total_advanced + 2)],
                "clamped full-reject copy step must emit exact token");
        require(subj.history_copy->stats.steps == 2 && subj.history_copy->stats.draft_tokens == 7 + 3,
                "remaining_budget=4 must clamp copy verify to 3 drafts");

        // Cooldown: repeated 0-accept copy steps suppress copy and fall back to DFlash2.
        const int cd_pos = clamp_pos + 1;
        const uint32_t cd_anchor = gold[static_cast<size_t>(total_advanced + 2)];
        subj.history_copy->restore(make_matching_history(cd_pos, cd_anchor, clamp_follow), cd_pos);
        subj.qwen27_dflash2->clear_pending();
        require(vf::propose_qwen27_dflash2(subj, cd_anchor, cd_pos, sample_params(0.f, 1, cd_pos + 1)) &&
                subj.qwen27_dflash2->pending_from_copy,
                "expected copy proposal before cooldown");
        bool cooled_down = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            subj.history_copy->settle(7, 0, 0);
            subj.qwen27_dflash2->clear_pending();
            const uint64_t calls_before = subj.qwen27_dflash2->stats.propose_calls;
            const bool armed = vf::propose_qwen27_dflash2(
                subj, cd_anchor, cd_pos, sample_params(0.f, 1, cd_pos + 1));
            if (armed && !subj.qwen27_dflash2->pending_from_copy &&
                subj.qwen27_dflash2->stats.propose_calls == calls_before + 1) {
                cooled_down = true;
                break;
            }
        }
        require(cooled_down, "HistoryCopyDraft cooldown must yield to DFlash2 after rejections");
    }

    // 4. sentinel.bypass = true (lossy_gate isolation) skips copy and increments DFlash2 verify_steps.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session s_bypass(model, 256);
        attach_fixture(s_bypass, model.dflash2_model);
        require(run_prefill(s_bypass, prompt) == gold[0], "bypass prefill seed mismatch");
        s_bypass.qwen27_dflash2->sentinel.bypass = true;
        const std::vector<uint32_t> follow7(gold.begin() + 1, gold.begin() + 8);
        s_bypass.history_copy->restore(make_matching_history(prompt_len, gold[0], follow7), prompt_len);
        require(vf::propose_qwen27_dflash2(s_bypass, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)),
                "bypass propose must arm DFlash2");
        require(!s_bypass.qwen27_dflash2->pending_from_copy && s_bypass.qwen27_dflash2->stats.propose_calls == 1,
                "sentinel.bypass must skip HistoryCopyDraft");
        std::vector<uint32_t> committed;
        vf::verify_qwen27_dflash2_step(s_bypass, gold[0], prompt_len, 16, committed,
                                       sample_params(0.f, 1, prompt_len + 1), nullptr);
        require(!committed.empty() && s_bypass.qwen27_dflash2->stats.verify_steps == 1 &&
                s_bypass.history_copy->stats.steps == 0 && !s_bypass.qwen27_dflash2->pending_from_copy,
                "sentinel.bypass verify must keep pure DFlash2 stats and skip copy");
    }

    // 5. block_size < 8 boundary: copy caps drafts at block_size - 1 (3 drafts / 4 rows).
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        auto small_draft = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model());
        small_draft->config.block_size = 4;
        auto saved_dflash = model.dflash2_model;
        struct RestoreDraft {
            vf::Model& m;
            std::shared_ptr<const dflash2::DFlash2Model> prev;
            ~RestoreDraft() { m.dflash2_model = std::move(prev); }
        } restore_draft{model, saved_dflash};
        model.dflash2_model = small_draft;

        vf::Session s_small(model, 256);
        attach_fixture(s_small, small_draft);
        require(run_prefill(s_small, prompt) == gold[0], "small block prefill seed mismatch");
        const std::vector<uint32_t> follow7(gold.begin() + 1, gold.begin() + 8);
        s_small.history_copy->restore(make_matching_history(prompt_len, gold[0], follow7), prompt_len);
        require(vf::propose_qwen27_dflash2(s_small, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                s_small.qwen27_dflash2->pending_from_copy &&
                s_small.qwen27_dflash2->pending_draft.draft_tokens.size() == 3,
                "block_size=4 must cap copied drafts at 3");
        std::array<uint32_t, 8> ids_buf{};
        require(vf_text_session_qwen27_dflash2_pending_inputs(&s_small, gold[0], prompt_len, 4, ids_buf.data()) &&
                !vf_text_session_qwen27_dflash2_pending_inputs(&s_small, gold[0], prompt_len, 5, ids_buf.data()),
                "pending_inputs must respect block_size=4 cap");
        std::vector<uint32_t> committed;
        vf::verify_qwen27_dflash2_step(s_small, gold[0], prompt_len, 16, committed,
                                       sample_params(0.f, 1, prompt_len + 1), nullptr);
        require(committed.size() == 4 && s_small.history_copy->stats.draft_tokens == 3 &&
                s_small.history_copy->stats.accepted == 3,
                "block_size=4 copy verify must commit 4 exact tokens");
        for (size_t i = 0; i < 4; ++i) {
            require(committed[i] == gold[i + 1], "block_size=4 copy token mismatch");
        }
    }

    // 6. Sentinel expiry (63 -> 64) on a full-reject copy step immediately re-arms DFlash2.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
        vf::Session s_ctrl(model, 256);
        attach_fixture(s_ctrl, model.dflash2_model);
        require(run_prefill(s_ctrl, prompt) == gold[0], "sent_ctrl seed mismatch");
        s_ctrl.qwen27_dflash2->sentinel.disabled = true;
        s_ctrl.qwen27_dflash2->sentinel.cooldown_tokens = 63;

        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session s_subj(model, 256);
        attach_fixture(s_subj, model.dflash2_model);
        require(run_prefill(s_subj, prompt) == gold[0], "sent_subj seed mismatch");
        s_subj.qwen27_dflash2->sentinel.disabled = true;
        s_subj.qwen27_dflash2->sentinel.cooldown_tokens = 63;

        std::vector<uint32_t> rej_follow(7, (gold[1] + 9u) % safe_vocab);
        s_subj.history_copy->restore(make_matching_history(prompt_len, gold[0], rej_follow), prompt_len);
        require(vf::propose_qwen27_dflash2(s_subj, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                s_subj.qwen27_dflash2->pending_from_copy && s_subj.qwen27_dflash2->stats.propose_calls == 0,
                "copy must still arm while DFlash2 sentinel is disabled");

        std::vector<uint32_t> out_subj, out_ctrl;
        vf::verify_qwen27_dflash2_step(s_subj, gold[0], prompt_len, 12, out_subj,
                                       sample_params(0.f, 1, prompt_len + 1), nullptr);
        vf::verify_qwen27_dflash2_step(s_ctrl, gold[0], prompt_len, 12, out_ctrl,
                                       sample_params(0.f, 1, prompt_len + 1), nullptr);
        require(out_subj.size() == 1 && out_subj[0] == gold[1] && out_ctrl == out_subj,
                "sentinel expiry copy step must emit exact token");
        require(s_subj.qwen27_dflash2->sentinel.cooldown_tokens == 64 &&
                s_subj.qwen27_dflash2->stats.propose_calls == 1 &&
                s_subj.qwen27_dflash2->has_pending_draft(prompt_len + 1) &&
                !s_subj.qwen27_dflash2->pending_from_copy,
                "sentinel expiry on copy step must immediately arm DFlash2");
        compare_draft(s_subj.qwen27_dflash2->state, s_ctrl.qwen27_dflash2->state, "sentinel 63->64");
        require(s_subj.qwen27_dflash2->pending_draft.draft_tokens ==
                s_ctrl.qwen27_dflash2->pending_draft.draft_tokens,
                "next DFlash2 draft must match control after sentinel expiry copy step");
    }

    // 7. Savepoint & rollback (preserve_dflash_on_savepoint = true/false) + snapshot_finish restore.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session sess(model, 256);
        attach_fixture(sess, model.dflash2_model);
        require(run_prefill(sess, prompt) == gold[0], "rollback prefill seed mismatch");
        const std::vector<uint32_t> follow7(gold.begin() + 1, gold.begin() + 8);
        sess.history_copy->restore(make_matching_history(prompt_len, gold[0], follow7), prompt_len);

        sess.preserve_dflash_on_savepoint = true;
        const uint64_t sp = sess.savepoint(false);
        const Fixture::Caches caches_before{sess.layers[0].dense, sess.layers[1].dense};
        const auto draft_before = sess.qwen27_dflash2->state;

        require(vf::propose_qwen27_dflash2(sess, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                sess.qwen27_dflash2->pending_from_copy,
                "savepoint test must arm copy draft");
        std::vector<uint32_t> committed;
        vf::verify_qwen27_dflash2_step(sess, gold[0], prompt_len, 16, committed,
                                       sample_params(0.f, 1, prompt_len + 1), nullptr);
        require(committed.size() == 8, "savepoint copy step must commit 8 tokens");

        sess.rollback(sp);
        require(sess.qwen27_dflash2->valid && !sess.qwen27_dflash2->pending_from_copy &&
                !sess.qwen27_dflash2->has_pending_draft(prompt_len),
                "preserved rollback must keep qwen27_dflash2 valid and clear copy pending");
        compare_cache({sess.layers[0].dense, sess.layers[1].dense}, caches_before, "preserved rollback caches");
        compare_draft(sess.qwen27_dflash2->state, draft_before, "preserved rollback draft");
        require(vf::propose_qwen27_dflash2(sess, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                !sess.qwen27_dflash2->pending_from_copy,
                "post-rollback propose must not reuse discarded post-savepoint history");

        sess.preserve_dflash_on_savepoint = false;
        const uint64_t sp2 = sess.savepoint(false);
        sess.rollback(sp2);
        require(!sess.qwen27_dflash2->valid && !sess.qwen27_dflash2->pending_from_copy,
                "non-preserved rollback must invalidate qwen27_dflash2 and copy flag");

        // Snapshot export/import (`vf_text_session_snapshot_export` -> `begin` -> `block` -> `finish`)
        // must restore history_copy and clear pending_from_copy (snapshot length is a multiple of 256).
        constexpr int snap_len = 256;
        std::vector<uint32_t> snap_prompt(snap_len);
        for (int i = 0; i < snap_len; ++i) {
            snap_prompt[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 5 + 1) % safe_vocab);
        }
        vf::Session snap_src(model, 512);
        attach_fixture(snap_src, model.dflash2_model);
        const uint32_t snap_seed = run_prefill(snap_src, snap_prompt);
        struct SnapBuf {
            std::vector<uint8_t> anchor;
            std::vector<std::vector<uint8_t>> blocks;
        } sbuf;
        auto collect_snap = [](void* user, uint32_t kind, uint64_t, const uint8_t* data, size_t size,
                               uint32_t) -> bool {
            auto* b = static_cast<SnapBuf*>(user);
            if (kind == 1) b->anchor.assign(data, data + size);
            else b->blocks.emplace_back(data, data + size);
            return true;
        };
        const uint64_t snap_end = snap_len;
        char err[256]{};
        require(vf_text_session_snapshot_export(&snap_src, snap_len, &snap_end, 1, true,
                                                collect_snap, &sbuf, err, sizeof(err)) == 0, err);
        require(sbuf.blocks.size() == 1, "snapshot export must emit 1 block for length 256");
        vf::Session snap(model, 512);
        attach_fixture(snap, model.dflash2_model);
        const auto snap_hist = make_matching_history(snap_len, snap_seed, follow7);
        void* imp = nullptr;
        require(vf_text_session_snapshot_begin(&snap, snap_len, sbuf.anchor.data(), sbuf.anchor.size(),
                                               0, nullptr, nullptr, nullptr, &imp, err, sizeof(err)) == 0 &&
                imp != nullptr, err);
        require(vf_text_session_snapshot_block(imp, 0, sbuf.blocks[0].data(), sbuf.blocks[0].size(),
                                               err, sizeof(err)) == 0, err);
        require(vf_text_session_snapshot_finish(imp, snap_hist.data(), err, sizeof(err)) == 0, err);
        require(snap.qwen27_dflash2->state.committed_length() == snap_len &&
                !snap.qwen27_dflash2->pending_from_copy,
                "snapshot_finish must set next_pos and clear pending_from_copy");
        require(vf::propose_qwen27_dflash2(snap, snap_seed, snap_len, sample_params(0.f, 1, snap_len + 1)) &&
                snap.qwen27_dflash2->pending_from_copy &&
                snap.qwen27_dflash2->pending_draft.draft_tokens == follow7,
                "snapshot_finish must restore history_copy so copy fires immediately");
    }

    // 8. NaN boundary on copied draft row + mixed W=2 batch (copy lane + DFlash2 lane) with
    //    compare_cache/compare_draft and step 2 continuation.
    {
        setenv("VESPERFORGE_COPY_DRAFT", "1", 1);
        vf::Session s_nan(model, 256);
        attach_fixture(s_nan, model.dflash2_model);
        require(run_prefill(s_nan, prompt) == gold[0], "nan prefill seed mismatch");
        std::vector<uint32_t> nan_follow(7, 2u);
        nan_follow.back() = static_cast<uint32_t>(vocab - 1);
        s_nan.history_copy->restore(make_matching_history(prompt_len, gold[0], nan_follow), prompt_len);
        require(vf::propose_qwen27_dflash2(s_nan, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                s_nan.qwen27_dflash2->pending_from_copy,
                "nan test must arm copy draft");
        const Fixture::Caches caches_before{s_nan.layers[0].dense, s_nan.layers[1].dense};
        const auto draft_before = s_nan.qwen27_dflash2->state;
        const vf::DFlash2BatchLane lane{&s_nan, gold[0], prompt_len, 16, sample_params(0.f, 1, prompt_len + 1)};
        vf::DFlash2BatchStep step{};
        vf::verify_qwen27_dflash2_lanes({&lane, 1}, {&step, 1});
        require(step.nonfinite && !s_nan.qwen27_dflash2->valid && !s_nan.qwen27_dflash2->pending_from_copy &&
                s_nan.history_copy->stats.steps == 0,
                "exact non-finite copy step must roll back, invalidate, and not count copy steps");
        compare_cache({s_nan.layers[0].dense, s_nan.layers[1].dense}, caches_before, "nan copy rollback caches");
        compare_draft(s_nan.qwen27_dflash2->state, draft_before, "nan copy rollback draft");

        // Mixed W=2 batch: lane 0 uses HistoryCopyDraft across 2 consecutive copy steps (covering
        // try_copy_next_fn append + re-arm), lane 1 uses DFlash2 head.
        vf::Session lane0(model, 256);
        attach_fixture(lane0, model.dflash2_model);
        require(run_prefill(lane0, prompt) == gold[0], "w2 lane0 seed mismatch");
        const std::vector<uint32_t> follow15(gold.begin() + 1, gold.begin() + 16);
        lane0.history_copy->restore(make_matching_history(prompt_len, gold[0], follow15), prompt_len);
        require(vf::propose_qwen27_dflash2(lane0, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                lane0.qwen27_dflash2->pending_from_copy,
                "w2 lane0 must arm from copy");

        vf::Session lane1(model, 256);
        attach_fixture(lane1, model.dflash2_model);
        require(run_prefill(lane1, prompt) == gold[0], "w2 lane1 seed mismatch");
        require(vf::propose_qwen27_dflash2(lane1, gold[0], prompt_len, sample_params(0.f, 1, prompt_len + 1)) &&
                !lane1.qwen27_dflash2->pending_from_copy,
                "w2 lane1 must arm from DFlash2");

        const std::array<vf::DFlash2BatchLane, 2> batch_lanes{{
            {&lane0, gold[0], prompt_len, 20, sample_params(0.f, 1, prompt_len + 1)},
            {&lane1, gold[0], prompt_len, 20, sample_params(0.f, 1, prompt_len + 1)},
        }};
        std::array<vf::DFlash2BatchStep, 2> batch_steps{};
        vf::verify_qwen27_dflash2_lanes(batch_lanes, batch_steps);
        require(!batch_steps[0].nonfinite && batch_steps[0].count == 8 && batch_steps[0].next_armed &&
                lane0.qwen27_dflash2->pending_from_copy &&
                lane0.history_copy->stats.steps == 1 && lane0.history_copy->stats.accepted == 7 &&
                lane0.qwen27_dflash2->stats.verify_steps == 0,
                "w2 copy lane step 1 must commit 8 exact tokens and re-arm next step from copy");
        require(!batch_steps[1].nonfinite && batch_steps[1].count >= 1 && batch_steps[1].next_armed &&
                lane1.history_copy->stats.steps == 0 && lane1.qwen27_dflash2->stats.verify_steps == 1,
                "w2 DFlash2 lane must record DFlash2 stats");
        for (uint32_t i = 0; i < batch_steps[0].count; ++i) {
            require(batch_steps[0].tokens[i] == gold[i + 1], "w2 lane0 token mismatch");
        }
        for (uint32_t i = 0; i < batch_steps[1].count; ++i) {
            require(batch_steps[1].tokens[i] == gold[i + 1], "w2 lane1 token mismatch");
        }

        // Step 2 continuation on W=2 mixed batch + 0-ULP cache/draft parity against serial reference.
        const int pos0_next = prompt_len + static_cast<int>(batch_steps[0].count);
        const int pos1_next = prompt_len + static_cast<int>(batch_steps[1].count);
        const std::array<vf::DFlash2BatchLane, 2> batch_lanes2{{
            {&lane0, batch_steps[0].tokens[batch_steps[0].count - 1], pos0_next,
             20u - batch_steps[0].count, sample_params(0.f, 1, pos0_next + 1)},
            {&lane1, batch_steps[1].tokens[batch_steps[1].count - 1], pos1_next,
             20u - batch_steps[1].count, sample_params(0.f, 1, pos1_next + 1)},
        }};
        std::array<vf::DFlash2BatchStep, 2> batch_steps2{};
        vf::verify_qwen27_dflash2_lanes(batch_lanes2, batch_steps2);
        require(!batch_steps2[0].nonfinite && batch_steps2[0].count == 8 &&
                lane0.history_copy->stats.steps == 2 && lane0.history_copy->stats.accepted == 14 &&
                !batch_steps2[1].nonfinite && batch_steps2[1].count >= 1,
                "w2 step 2 must commit 8 copied tokens (steps==2, accepted==14) on lane0 and commit on lane1");
        const int total0 = static_cast<int>(batch_steps[0].count + batch_steps2[0].count);
        const int total1 = static_cast<int>(batch_steps[1].count + batch_steps2[1].count);
        for (uint32_t i = 0; i < batch_steps2[0].count; ++i) {
            require(batch_steps2[0].tokens[i] == gold[batch_steps[0].count + 1 + i], "w2 lane0 step2 mismatch");
        }
        for (uint32_t i = 0; i < batch_steps2[1].count; ++i) {
            require(batch_steps2[1].tokens[i] == gold[batch_steps[1].count + 1 + i], "w2 lane1 step2 mismatch");
        }
        auto check_lane_against_serial = [&](const vf::Session& s, int total, const char* tag) {
            setenv("VESPERFORGE_COPY_DRAFT", "0", 1);
            vf::Session ref(model, 256);
            attach_fixture(ref, model.dflash2_model);
            require(run_prefill(ref, prompt) == gold[0], "w2 ref seed mismatch");
            for (int k = 0; k < total; ++k) {
                const int32_t p = prompt_len + k;
                const std::array<int32_t, 3> pos3{p, p, p};
                uint32_t nxt = 0;
                vf::forward(ref, {&gold[static_cast<size_t>(k)], 1}, pos3.data(), {}, {}, vocab, &nxt, true);
                require(nxt == gold[static_cast<size_t>(k + 1)], "w2 ref step mismatch");
            }
            compare_cache({s.layers[0].dense, s.layers[1].dense},
                          {ref.layers[0].dense, ref.layers[1].dense}, tag);
            require(s.qwen27_dflash2->state.next_pos == ref.qwen27_dflash2->state.next_pos &&
                    s.qwen27_dflash2->state.valid_count == ref.qwen27_dflash2->state.valid_count &&
                    s.qwen27_dflash2->state.write_cursor == ref.qwen27_dflash2->state.write_cursor &&
                    s.qwen27_dflash2->state.ring_positions == ref.qwen27_dflash2->state.ring_positions,
                    std::string(tag) + " draft metadata");
            require(mx::allclose(s.qwen27_dflash2->state.ring, ref.qwen27_dflash2->state.ring, 1e-2, 1e-2).item<bool>(),
                    std::string(tag) + " draft ring parity");
        };
        check_lane_against_serial(lane0, total0, "w2 lane0 after 2 steps");
        check_lane_against_serial(lane1, total1, "w2 lane1 after 2 steps");
    }

    std::puts("PASS Qwen27 DFlash2 HistoryCopyDraft parity, rollback, env toggle, NaN and W=2 batch");
}

void constrained_greedy_dflash2_parity_case() {
    Fixture fixture;
    vf::Model model(false, true);
    model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model());
    model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
    for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});
    model.weights = std::move(fixture.weights);
    auto attach_session = [&](vf::Session& s) {
        s.qwen27_dflash2.emplace(model.dflash2_model, static_cast<int>(model.layers.size()));
    };
    const uint32_t vocab = static_cast<uint32_t>(model.dflash2_model->config.vocab_size);
    const size_t mask_words = (vocab + 31u) / 32u;

    // Deterministic multi-step grammar oracle simulating <think>+JSON state machine:
    // - Even steps: allow all tokens (fast path: 0 mask upload, unconstrained argmax passes).
    // - Steps 3, 7, 11: disallow the unconstrained argmax to force single-row masked fallback
    //   onto a deterministic subset of allowed tokens.
    struct SynthGrammar {
        uint32_t vocab = 0;
        size_t words = 0;
        int step = 0;
        std::vector<uint32_t> forbidden_at_step;
        uint64_t fill_calls = 0;

        bool allows(uint32_t tok) const {
            if (tok >= vocab) return false;
            if (step < static_cast<int>(forbidden_at_step.size()) && forbidden_at_step[step] == tok) {
                return false;
            }
            return true;
        }
        void write_mask(uint32_t* out, size_t n) {
            ++fill_calls;
            std::fill_n(out, n, 0u);
            for (uint32_t id = 0; id < vocab; ++id) {
                if (allows(id)) {
                    out[id >> 5] |= (1u << (id & 31u));
                }
            }
        }
    };

    auto run_plain_masked = [&](const std::vector<uint32_t>& prompt, int total_steps,
                                const std::vector<uint32_t>& forbidden) {
        vf::Session ref(model, 128);
        std::vector<uint32_t> seq;
        const int32_t prompt_len = static_cast<int32_t>(prompt.size());
        std::vector<int32_t> pos3(static_cast<size_t>(prompt_len) * 3);
        for (int i = 0; i < prompt_len; ++i) {
            pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = i;
        }
        uint32_t cur = 0;
        vf::forward(ref, prompt, pos3.data(), {}, {}, vocab, &cur, false);
        seq.push_back(cur);

        SynthGrammar g{vocab, mask_words, 0, forbidden, 0};
        std::vector<uint32_t> mask(mask_words);
        for (int s = 0; s < total_steps; ++s) {
            g.write_mask(mask.data(), mask_words);
            vf::sampling::Params p{};
            p.temperature = 0.0f;
            p.flags = vf::sampling::flag_mask;
            vf::SampledReadout sr{p, mask, {}};
            const auto* prev = vf::sampled_readout;
            vf::sampled_readout = &sr;
            const int32_t p3[3] = {prompt_len + s, prompt_len + s, prompt_len + s};
            uint32_t next = 0;
            vf::forward(ref, {&cur, 1}, p3, {}, {}, vocab, &next, true);
            vf::sampled_readout = prev;
            require(g.allows(next), "plain masked decode produced disallowed token");
            seq.push_back(next);
            cur = next;
            ++g.step;
        }
        return seq;
    };

    const std::vector<uint32_t> prompt{2, 5, 9, 13, 17, 21};
    const int total_steps = 14;
    // First discover unconstrained trajectory so we can forbid specific unconstrained peaks.
    const auto unconstrained = run_plain_masked(prompt, total_steps, {});
    std::vector<uint32_t> forbidden(static_cast<size_t>(total_steps), UINT32_MAX);
    forbidden[3] = unconstrained[4];
    forbidden[7] = unconstrained[8];
    forbidden[11] = unconstrained[12];
    const auto gold = run_plain_masked(prompt, total_steps, forbidden);

    // Run speculative DFlash2 with lazy greedy grammar oracle.
    vf::Session spec(model, 128);
    attach_session(spec);
    const int32_t prompt_len = static_cast<int32_t>(prompt.size());
    std::vector<int32_t> pos3(static_cast<size_t>(prompt_len) * 3);
    for (int i = 0; i < prompt_len; ++i) {
        pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = i;
    }
    uint32_t cur = 0;
    vf::forward(spec, prompt, pos3.data(), {}, {}, vocab, &cur, false);
    require(cur == gold[0], "constrained DFlash2 prefill mismatch");

    vf::sampling::Params greedy{};
    greedy.temperature = 0.0f;
    bool armed = false;
    char err[256]{};
    require(vf_text_session_dflash2_propose(&spec, cur, prompt_len, &greedy, &armed, err, sizeof(err)) == 0 && armed,
            err);

    // Verify non-greedy + grammar oracle is strictly rejected.
    {
        vf::sampling::Params sampled{};
        sampled.temperature = 0.7f;
        SynthGrammar dummy{vocab, mask_words, 0, forbidden, 0};
        vf::GreedyGrammarOracle oracle{
            &dummy,
            [](void*, int, uint32_t) { return true; },
            [](void*, int, uint32_t*, size_t) { return true; },
            [](void*, int, uint32_t) { return true; },
        };
        uint32_t out_toks[8]{};
        size_t out_cnt = 0;
        require(vf_text_session_dflash2_verify_step_constrained(
                    &spec, cur, prompt_len, 4, vf::precision::exact, &sampled, &oracle,
                    out_toks, 8, &out_cnt, nullptr, nullptr, err, sizeof(err)) != 0,
                "non-greedy constrained DFlash2 must be rejected");
    }

    SynthGrammar g{vocab, mask_words, 0, forbidden, 0};
    vf::GreedyGrammarOracle oracle{
        &g,
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<SynthGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
        [](void* ctx, int, uint32_t* out, size_t n) -> bool {
            static_cast<SynthGrammar*>(ctx)->write_mask(out, n);
            return true;
        },
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<SynthGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
    };

    const uint64_t fast0 = vf::lazy_mask_fast_hits.load(std::memory_order_relaxed);
    const uint64_t fb0 = vf::lazy_mask_fallback_calls.load(std::memory_order_relaxed);
    std::vector<uint32_t> got{cur};
    int verify_calls = 0;
    while (static_cast<int>(got.size()) - 1 < total_steps) {
        const int done = static_cast<int>(got.size()) - 1;
        const int rem = total_steps - done;
        // Inject deterministic draft tokens matching gold for the first two steps so we exercise
        // multi-token acceptance AND single-row violation fallback in the same block.
        if (spec.qwen27_dflash2 && spec.qwen27_dflash2->has_pending_draft(prompt_len + done)) {
            auto& d = spec.qwen27_dflash2->pending_draft.draft_tokens;
            for (size_t k = 0; k < d.size() && done + 1 + static_cast<int>(k) < static_cast<int>(gold.size()); ++k) {
                d[k] = gold[static_cast<size_t>(done + 1 + static_cast<int>(k))];
            }
        }
        uint32_t out_toks[16]{};
        size_t out_cnt = 0;
        bool next_armed = false;
        require(vf_text_session_dflash2_verify_step_constrained(
                    &spec, got.back(), prompt_len + done, static_cast<uint32_t>(rem),
                    vf::precision::exact, &greedy, &oracle,
                    out_toks, 16, &out_cnt, &next_armed, nullptr, err, sizeof(err)) == 0,
                err);
        require(out_cnt >= 1, "expected at least one committed token");
        for (size_t i = 0; i < out_cnt; ++i) {
            got.push_back(out_toks[i]);
        }
        ++verify_calls;
    }

    require(got == gold, "constrained greedy DFlash2 must match plain masked decode 0-ULP");
    const uint64_t fast_delta = vf::lazy_mask_fast_hits.load(std::memory_order_relaxed) - fast0;
    const uint64_t fb_delta = vf::lazy_mask_fallback_calls.load(std::memory_order_relaxed) - fb0;
    require(verify_calls < total_steps, "expected multi-token speculative acceptance under grammar");
    require(fast_delta > 0 && fb_delta > 0 && g.fill_calls == fb_delta,
            "expected both fast-path hits and single-row masked fallbacks");

    // Mid-block stop_fn / EOS truncation under greedy grammar constraint.
    {
        vf::Session stop_sess(model, 128);
        attach_session(stop_sess);
        uint32_t stop_cur = 0;
        vf::forward(stop_sess, prompt, pos3.data(), {}, {}, vocab, &stop_cur, false);
        bool stop_armed = false;
        require(vf_text_session_dflash2_propose(&stop_sess, stop_cur, prompt_len, &greedy, &stop_armed, err, sizeof(err)) == 0 && stop_armed,
                err);
        size_t stop_idx = 2;
        while (stop_idx < 6 &&
               std::find(gold.begin() + 1, gold.begin() + static_cast<ptrdiff_t>(stop_idx),
                         gold[stop_idx]) != gold.begin() + static_cast<ptrdiff_t>(stop_idx)) {
            ++stop_idx;
        }
        require(stop_idx < 6, "fixture needs a distinct mid-block token for EOS test");
        stop_sess.stop_ids = {gold[stop_idx]};
        auto& d = stop_sess.qwen27_dflash2->pending_draft.draft_tokens;
        for (size_t k = 0; k < d.size() && 1 + static_cast<int>(k) < static_cast<int>(gold.size()); ++k) {
            d[k] = gold[1 + k];
        }
        SynthGrammar sg{vocab, mask_words, 0, forbidden, 0};
        vf::GreedyGrammarOracle soracle{
            &sg,
            [](void* ctx, int, uint32_t tok) -> bool {
                auto& s = *static_cast<SynthGrammar*>(ctx);
                if (!s.allows(tok)) return false;
                ++s.step;
                return true;
            },
            [](void* ctx, int, uint32_t* out, size_t n) -> bool {
                static_cast<SynthGrammar*>(ctx)->write_mask(out, n);
                return true;
            },
            [](void* ctx, int, uint32_t tok) -> bool {
                auto& s = *static_cast<SynthGrammar*>(ctx);
                if (!s.allows(tok)) return false;
                ++s.step;
                return true;
            },
        };
        uint32_t out_toks[8]{};
        size_t out_cnt = 0;
        bool next_armed = true;
        bool stopped = false;
        require(vf_text_session_dflash2_verify_step_constrained(
                    &stop_sess, stop_cur, prompt_len, 6, vf::precision::exact, &greedy, &soracle,
                    out_toks, 8, &out_cnt, &next_armed, &stopped, err, sizeof(err)) == 0,
                err);
        require(out_cnt == stop_idx && out_toks[stop_idx - 1] == gold[stop_idx] && stopped && !next_armed,
                "mid-block EOS must truncate constrained DFlash2 block cleanly");
    }

    // row > 0 non-finite rollback & mixed-batch flag_mask rejection in Qwen27DFlash2Driver.
    {
        Fixture f2;
        const auto d2 = f2.draft_model();
        Driver drv(f2.weights, f2.layers, f2.rotary, d2);
        Fixture::Caches c_roll, c_ref;
        auto [tok0, tap0] = f2.serial(c_roll, 4, 0);
        auto st_roll = d2.create_state();
        d2.commit_context(st_roll, tap0, 0);
        c_ref = c_roll;
        auto st_ref = st_roll;
        auto [tok1, tap1] = f2.serial(c_ref, tok0, 1);
        (void)tap1;
        // Restore c_ref to pre-step state for rollback comparison.
        c_ref = c_roll;

        dflash2::DFlash2Proposal prop;
        prop.draft_tokens.assign(steps - 1, vocab - 1);
        // Row 0 grammar allows only `vocab - 1`, so Row 0 selects `vocab - 1` via masked fallback,
        // accepts `draft_tokens[0] == vocab - 1`, and advances to Row 1 whose input `vocab - 1`
        // produces NaN logits on Row 1 (`row > 0`).
        struct Row0Poison {
            uint32_t poison_tok = 0;
            int calls = 0;
        } row0_poison{vocab - 1, 0};
        vf::GreedyGrammarOracle g_all{
            &row0_poison,
            [](void* ctx, int row, uint32_t tok) -> bool {
                auto& s = *static_cast<Row0Poison*>(ctx);
                ++s.calls;
                return row == 0 ? (tok == s.poison_tok) : true;
            },
            [](void* ctx, int row, uint32_t* out, size_t n) -> bool {
                const auto& s = *static_cast<const Row0Poison*>(ctx);
                if (row == 0) {
                    std::fill_n(out, n, 0u);
                    out[s.poison_tok / 32u] = 1u << (s.poison_tok % 32u);
                } else {
                    std::fill_n(out, n, 0xffffffffu);
                }
                return true;
            },
            [](void*, int, uint32_t) -> bool { return true; },
        };
        vf::sampling::Params gp{};
        gp.temperature = 0.0f;
        gp.flags = vf::sampling::flag_mask;
        const std::array<Driver::Lane, 1> bad_lanes{{{c_roll, tok0, prop, 1, {}, st_roll, gp, {}, {}, g_all}}};
        const auto res = drv.verify(bad_lanes, steps);
        require(res[0].nonfinite && res[0].tokens.empty() && !res[0].next_draft.has_value(),
                "row > 0 non-finite under grammar must fail the block");
        compare_cache(c_roll, c_ref, "constrained row>0 nonfinite rollback");
        compare_draft(st_roll, st_ref, "constrained row>0 nonfinite draft rollback");

        // Mixed-batch rejection: lane 0 greedy+grammar(flag_mask) + lane 1 temperature > 0.
        Fixture::Caches c_other = c_roll;
        auto st_other = st_roll;
        vf::sampling::Params sp{};
        sp.temperature = 0.7f;
        const std::array<Driver::Lane, 2> mixed{{
            {c_roll, tok0, prop, 1, {}, st_roll, gp, {}, {}, g_all},
            {c_other, tok0, prop, 1, {}, st_other, sp},
        }};
        bool mixed_rejected = false;
        try {
            (void)drv.verify(mixed, steps);
        } catch (const std::invalid_argument&) {
            mixed_rejected = true;
        }
        require(mixed_rejected, "mixed greedy+grammar and sampled DFlash2 batch must be rejected");
    }

    std::printf(
        "PASS constrained_greedy_dflash2_parity_case (tokens=%d verify_calls=%d speedup=%.2fx fast_hits=%llu mask_fallbacks=%llu mid_eos=PASS row_gt0_rollback=PASS mixed_reject=PASS)\n",
        total_steps, verify_calls, static_cast<double>(total_steps) / verify_calls,
        static_cast<unsigned long long>(fast_delta), static_cast<unsigned long long>(fb_delta));
}

void dflash2_batch_commit_propose_case() {
    struct EnvRestore {
        std::optional<std::string> prev;
        EnvRestore() {
            if (const char* v = std::getenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE")) {
                prev = std::string(v);
            }
        }
        ~EnvRestore() {
            if (prev) setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", prev->c_str(), 1);
            else unsetenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE");
        }
    } env_guard;

    Fixture fixture;
    const auto draft = fixture.draft_model(dflash2::DraftQuant::Q4);
    const auto& embeds = fixture.weights.get(std::string(embed_name) + ".weight");
    const int D = draft.config.hidden_size;
    const int tap_dim = draft.config.tap_in_dim();
    const int B = draft.config.block_size;

    // 1. 1D offset()==4u sliced view input check + exact_lanes 0-ULP parity on commit & propose.
    {
        setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
        constexpr int W = 4;
        const std::array<int, W> keep_ns = {1, 3, 5, 8};
        std::vector<dflash2::DFlash2State> st_batch, st_ref;
        std::vector<Array> tap_views, emb_views;
        std::vector<std::vector<int>> positions(W);
        for (int w = 0; w < W; ++w) {
            st_batch.push_back(draft.create_state());
            st_ref.push_back(draft.create_state());
            const int total_tap = keep_ns[w] * tap_dim;
            Array flat_tap = random_bf16({total_tap + 4}, 5100 + w, 0.1f);
            mx::eval(flat_tap);
            Array tap_view = mx::reshape(mx::slice(flat_tap, {2}, {2 + total_tap}), {keep_ns[w], tap_dim});
            mx::eval(tap_view);
            require(tap_view.flags().row_contiguous && tap_view.offset() == 4u,
                    "1D sliced tap_view must be row_contiguous with offset()==4u");
            tap_views.push_back(tap_view);

            const int total_emb = B * D;
            Array flat_emb = random_bf16({total_emb + 4}, 5200 + w, 0.1f);
            mx::eval(flat_emb);
            Array emb_view = mx::reshape(mx::slice(flat_emb, {2}, {2 + total_emb}), {B, D});
            mx::eval(emb_view);
            require(emb_view.flags().row_contiguous && emb_view.offset() == 4u,
                    "1D sliced emb_view must be row_contiguous with offset()==4u");
            emb_views.push_back(emb_view);

            positions[w].resize(keep_ns[w]);
            for (int i = 0; i < keep_ns[w]; ++i) positions[w][i] = i;
        }
        std::vector<dflash2::DFlash2Model::CommitItem> c_items;
        for (int w = 0; w < W; ++w) {
            c_items.push_back({&st_batch[w], tap_views[w], positions[w]});
            draft.commit_context(st_ref[w], tap_views[w], positions[w], nullptr, /*exact_lanes=*/true);
        }
        const auto c_before = dflash2::batch_commit_dispatch_count();
        draft.commit_context_batch(c_items, nullptr, /*exact_lanes=*/true);
        require(dflash2::batch_commit_dispatch_count() == c_before + 1,
                "commit_context_batch must dispatch batch path on offset()==4u input");
        for (int w = 0; w < W; ++w) {
            compare_draft(st_batch[w], st_ref[w], "offset4 commit lane " + std::to_string(w));
        }

        std::vector<dflash2::DFlash2Model::ProposeItem> p_items;
        std::vector<dflash2::DFlash2Proposal> ref_props;
        for (int w = 0; w < W; ++w) {
            const uint32_t anchor = static_cast<uint32_t>(2 + w);
            p_items.push_back({&st_batch[w], anchor, emb_views[w], {}, -1});
            ref_props.push_back(draft.propose_block_with_embeddings(
                st_ref[w], anchor, emb_views[w],
                [&](const Array& h) { return fixture.weights.linear(h, head_name, true); },
                {}, -1, {}, /*exact_lanes=*/true));
        }
        uint64_t batch_lm_calls = 0;
        const auto p_before = dflash2::batch_propose_dispatch_count();
        auto batch_props = draft.propose_blocks_with_embeddings_batch(
            p_items,
            [&](const Array& h) {
                ++batch_lm_calls;
                return fixture.weights.linear(h, head_name, true);
            },
            {}, /*exact_lanes=*/true);
        require(dflash2::batch_propose_dispatch_count() == p_before + 1 && batch_lm_calls == 1,
                "propose_blocks_with_embeddings_batch must dispatch once with 1 lm_head call");
        require(batch_props.size() == W, "batch_props size mismatch");
        for (int w = 0; w < W; ++w) {
            require(batch_props[w].draft_tokens == ref_props[w].draft_tokens,
                    "exact_lanes batch proposal must match single-lane 0-ULP");
        }
    }

    // 2 & 3. Variable keep_n in {1..8} + mixed copy/propose_next_fn + W=2/3/4 parity + W=4 lm_head 5->2 hard check + W=1 zero change.
    {
        auto build_lane_state = [&](int lane_idx, int position, int want_accept) {
            Fixture::Caches cache;
            const mx::Shape shape{sdpa::kv_heads, position + steps + 4, sdpa::head_dim};
            cache[1].length = position - 1;
            cache[1].keys = random_bf16(shape, 6000 + lane_idx * 10, 0.2f);
            cache[1].values = random_bf16(shape, 6001 + lane_idx * 10, 0.2f);
            auto [anchor, tap] = fixture.serial(cache, static_cast<uint32_t>(3 + lane_idx), position - 1);
            auto st = draft.create_state();
            draft.commit_context(st, tap, position - 1);

            auto ref = cache;
            std::vector<uint32_t> gold;
            uint32_t cur = anchor;
            for (int r = 0; r < want_accept; ++r) {
                auto [tok, _t] = fixture.serial(ref, cur, position + r);
                gold.push_back(tok);
                cur = tok;
            }
            dflash2::DFlash2Proposal prop;
            prop.draft_tokens.assign(steps - 1, (gold.back() + 1) % (vocab - 1));
            for (int r = 0; r + 1 < want_accept && r < steps - 1; ++r) {
                prop.draft_tokens[r] = gold[r];
            }
            return std::tuple{std::move(cache), anchor, std::move(prop), std::move(st), std::move(gold)};
        };

        // W=4 all-proposing: verify lm_head calls drop from 5 (ENV=0) to 2 (ENV=1) and tokens/caches/draft match.
        {
            const std::array<int, 4> want_keeps = {1, 3, 5, 8};
            const std::array<int, 4> pos_list = {16, 20, 24, 28};
            std::vector<Fixture::Caches> c_ser(4), c_bat(4);
            std::vector<dflash2::DFlash2State> s_ser(4), s_bat(4);
            std::vector<uint32_t> anchors(4);
            std::vector<dflash2::DFlash2Proposal> props(4);
            std::vector<std::vector<uint32_t>> golds(4);
            for (int w = 0; w < 4; ++w) {
                auto [cache, anchor, prop, st, gold] = build_lane_state(w, pos_list[w], want_keeps[w]);
                c_ser[w] = cache; c_bat[w] = std::move(cache);
                s_ser[w] = st; s_bat[w] = std::move(st);
                anchors[w] = anchor;
                props[w] = std::move(prop);
                golds[w] = std::move(gold);
            }

            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "0", 1);
            Driver drv_ser(fixture.weights, fixture.layers, fixture.rotary, draft);
            std::vector<Driver::Lane> l_ser;
            for (int w = 0; w < 4; ++w) l_ser.push_back({c_ser[w], anchors[w], props[w], pos_list[w], {}, s_ser[w]});
            const auto bc0 = dflash2::batch_commit_dispatch_count();
            const auto bp0 = dflash2::batch_propose_dispatch_count();
            const auto r_ser = drv_ser.verify(l_ser, steps);
            require(dflash2::batch_commit_dispatch_count() == bc0 && dflash2::batch_propose_dispatch_count() == bp0,
                    "ENV=0 must not dispatch batch commit or propose");
            require(drv_ser.stats().lm_head_calls == 5,
                    "W=4 ENV=0 single step must invoke lm_head 5 times (1 trunk + 4 draft)");

            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
            Driver drv_bat(fixture.weights, fixture.layers, fixture.rotary, draft);
            std::vector<Driver::Lane> l_bat;
            for (int w = 0; w < 4; ++w) l_bat.push_back({c_bat[w], anchors[w], props[w], pos_list[w], {}, s_bat[w]});
            const auto bc1 = dflash2::batch_commit_dispatch_count();
            const auto bp1 = dflash2::batch_propose_dispatch_count();
            const auto r_bat = drv_bat.verify(l_bat, steps);
            require(dflash2::batch_commit_dispatch_count() == bc1 + 1 && dflash2::batch_propose_dispatch_count() == bp1 + 1,
                    "W=4 batch mode must dispatch batch commit and batch propose once");
            require(drv_bat.stats().lm_head_calls == 2,
                    "W=4 batch mode single step must invoke lm_head exactly 2 times (1 trunk + 1 draft)");

            auto compare_draft_q4_batched = [](const dflash2::DFlash2State& actual,
                                               const dflash2::DFlash2State& expected,
                                               const std::string& tag) {
                require(actual.next_pos == expected.next_pos &&
                        actual.valid_count == expected.valid_count &&
                        actual.write_cursor == expected.write_cursor &&
                        actual.ring_positions == expected.ring_positions,
                        tag + " draft ring metadata");
                require(actual.ring.shape() == expected.ring.shape() &&
                        actual.ring.dtype() == expected.ring.dtype(),
                        tag + " draft ring shape/dtype");
                Array diff = mx::abs(mx::subtract(mx::astype(actual.ring, mx::float32),
                                                  mx::astype(expected.ring, mx::float32)));
                const float max_err = mx::max(diff).item<float>();
                require(std::isfinite(max_err) && max_err <= 5e-2f,
                        tag + " draft ring max_err=" + std::to_string(max_err));
            };
            for (int w = 0; w < 4; ++w) {
                require(r_bat[w].tokens == golds[w] && r_bat[w].tokens == r_ser[w].tokens,
                        "W=4 variable keep_n tokens mismatch on lane " + std::to_string(w));
                require(static_cast<int>(r_bat[w].tokens.size()) == want_keeps[w],
                        "W=4 keep_n count mismatch on lane " + std::to_string(w));
                require(r_bat[w].next_draft.has_value() && r_bat[w].next_draft->draft_tokens.size() == static_cast<size_t>(B - 1),
                        "W=4 batch lane must produce full next_draft");
                compare_cache(c_bat[w], c_ser[w], "W=4 batch cache lane " + std::to_string(w));
                compare_draft_q4_batched(s_bat[w], s_ser[w], "W=4 batch draft lane " + std::to_string(w));
            }
        }

        // Mixed W=2, W=3, W=4 with copy hit (pending_bonus), suppressed propose_next_fn, and normal draft.
        // Use a fixture with all-finite embeddings so no random seed accidentally hits the poisoned vocab-1 row.
        Fixture clean_fix;
        {
            auto& clean_emb = clean_fix.weights.tensors.at(std::string(embed_name) + ".weight");
            clean_emb = random_bf16({vocab, hidden}, 6500, 0.12f);
            mx::eval(clean_emb);
        }
        const auto clean_draft = clean_fix.draft_model(dflash2::DraftQuant::Q4);
        auto build_clean_lane = [&](int lane_idx, int position, int want_accept) {
            Fixture::Caches cache;
            const mx::Shape shape{sdpa::kv_heads, position + steps + 4, sdpa::head_dim};
            cache[1].length = position - 1;
            cache[1].keys = random_bf16(shape, 6100 + lane_idx * 10, 0.2f);
            cache[1].values = random_bf16(shape, 6101 + lane_idx * 10, 0.2f);
            auto [anchor, tap] = clean_fix.serial(cache, static_cast<uint32_t>(3 + lane_idx), position - 1);
            auto st = clean_draft.create_state();
            clean_draft.commit_context(st, tap, position - 1);

            auto ref = cache;
            std::vector<uint32_t> gold;
            uint32_t cur = anchor;
            for (int r = 0; r < want_accept; ++r) {
                auto [tok, _t] = clean_fix.serial(ref, cur, position + r);
                gold.push_back(tok);
                cur = tok;
            }
            dflash2::DFlash2Proposal prop;
            prop.draft_tokens.assign(steps - 1, (gold.back() + 1) % vocab);
            for (int r = 0; r + 1 < want_accept && r < steps - 1; ++r) {
                prop.draft_tokens[r] = gold[r];
            }
            return std::tuple{std::move(cache), anchor, std::move(prop), std::move(st), std::move(gold)};
        };
        for (int W : {2, 3, 4}) {
            std::vector<Fixture::Caches> c_ser(W), c_bat(W);
            std::vector<dflash2::DFlash2State> s_ser(W), s_bat(W);
            std::vector<uint32_t> anchors(W);
            std::vector<dflash2::DFlash2Proposal> props(W);
            for (int w = 0; w < W; ++w) {
                auto [cache, anchor, prop, st, _g] = build_clean_lane(10 + w, 18 + w * 3, 1 + (w * 2) % 7);
                c_ser[w] = cache; c_bat[w] = std::move(cache);
                s_ser[w] = st; s_bat[w] = std::move(st);
                anchors[w] = anchor;
                props[w] = std::move(prop);
            }
            auto make_lanes = [&](std::vector<Fixture::Caches>& cs, std::vector<dflash2::DFlash2State>& ss) {
                std::vector<Driver::Lane> ls;
                for (int w = 0; w < W; ++w) {
                    Driver::Lane l{cs[w], anchors[w], props[w], 18 + w * 3, {}, ss[w]};
                    if (w == 0) {
                        // Simulate pending_bonus / history copy hit on lane 0.
                        l.try_copy_next_fn = [](int, uint32_t, int32_t) -> std::optional<dflash2::DFlash2Proposal> {
                            dflash2::DFlash2Proposal cp;
                            cp.draft_tokens = {1, 2, 3, 4, 5, 6, 7};
                            return cp;
                        };
                    } else if (W == 4 && w == 1) {
                        // Suppress draft proposal on lane 1.
                        l.propose_next_fn = [](int) { return false; };
                    }
                    ls.push_back(std::move(l));
                }
                return ls;
            };
            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "0", 1);
            Driver d_ser(clean_fix.weights, clean_fix.layers, clean_fix.rotary, clean_draft);
            auto r_ser = d_ser.verify(make_lanes(c_ser, s_ser), steps);
            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
            Driver d_bat(clean_fix.weights, clean_fix.layers, clean_fix.rotary, clean_draft);
            auto r_bat = d_bat.verify(make_lanes(c_bat, s_bat), steps);
            // Active neural proposals: W=2 -> 1 (lane 1), W=3 -> 2 (lanes 1,2), W=4 -> 2 (lanes 2,3).
            const uint64_t expected_ser_calls = (W == 2) ? 2u : 3u;
            require(d_ser.stats().lm_head_calls == expected_ser_calls,
                    "mixed W=" + std::to_string(W) + " serial lm_head_calls mismatch");
            require(d_bat.stats().lm_head_calls == 2,
                    "mixed W=" + std::to_string(W) + " must invoke lm_head 2 times (1 trunk + 1 draft)");
            for (int w = 0; w < W; ++w) {
                require(r_bat[w].tokens == r_ser[w].tokens &&
                        r_bat[w].next_from_copy == r_ser[w].next_from_copy &&
                        r_bat[w].next_draft.has_value() == r_ser[w].next_draft.has_value(),
                        "mixed W=" + std::to_string(W) + " lane " + std::to_string(w) + " mismatch");
                if (r_bat[w].next_from_copy) {
                    require(r_bat[w].next_draft->draft_tokens == r_ser[w].next_draft->draft_tokens,
                            "copy proposal mismatch");
                }
                compare_cache(c_bat[w], c_ser[w], "mixed W=" + std::to_string(W) + " cache");
                require(s_bat[w].next_pos == s_ser[w].next_pos &&
                        s_bat[w].valid_count == s_ser[w].valid_count &&
                        s_bat[w].write_cursor == s_ser[w].write_cursor &&
                        s_bat[w].ring_positions == s_ser[w].ring_positions,
                        "mixed W=" + std::to_string(W) + " draft metadata");
                const float max_err = mx::max(mx::abs(mx::subtract(
                    mx::astype(s_bat[w].ring, mx::float32),
                    mx::astype(s_ser[w].ring, mx::float32)))).item<float>();
                require(std::isfinite(max_err) && max_err <= 5e-2f,
                        "mixed W=" + std::to_string(W) + " draft ring max_err=" + std::to_string(max_err));
            }
        }

        // W=1 zero change check.
        {
            setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
            auto [c1, a1, p1, s1, _g1] = build_lane_state(30, 16, 3);
            Driver d1(fixture.weights, fixture.layers, fixture.rotary, draft);
            const std::array<Driver::Lane, 1> l1{{{c1, a1, p1, 16, {}, s1}}};
            const auto bc = dflash2::batch_commit_dispatch_count();
            const auto bp = dflash2::batch_propose_dispatch_count();
            const auto r1 = d1.verify(l1, steps);
            require(dflash2::batch_commit_dispatch_count() == bc && dflash2::batch_propose_dispatch_count() == bp &&
                    d1.stats().lm_head_calls == 2 && r1[0].next_draft.has_value(),
                    "W=1 must bypass batch commit/propose completely");
        }
    }

    // 4. NaN / +-Inf row isolation in commit_context_batch & propose_blocks_with_embeddings_batch + Driver rollback.
    {
        setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
        constexpr int W = 4;
        std::vector<dflash2::DFlash2State> st_bat, st_clean;
        std::vector<Array> taps_poison, taps_clean, embs_poison, embs_clean;
        std::vector<std::vector<int>> positions(W);
        for (int w = 0; w < W; ++w) {
            st_bat.push_back(draft.create_state());
            st_clean.push_back(draft.create_state());
            Array t = random_bf16({3, tap_dim}, 7100 + w, 0.1f);
            Array e = random_bf16({B, D}, 7200 + w, 0.1f);
            mx::eval(t, e);
            taps_clean.push_back(t);
            embs_clean.push_back(e);
            if (w == 0) {
                t = mx::slice_update(t, mx::full({1, tap_dim}, NAN, mx::bfloat16), {0, 0}, {1, tap_dim});
                t = mx::slice_update(t, mx::full({1, tap_dim}, INFINITY, mx::bfloat16), {1, 0}, {2, tap_dim});
                t = mx::slice_update(t, mx::full({1, tap_dim}, -INFINITY, mx::bfloat16), {2, 0}, {3, tap_dim});
                e = mx::slice_update(e, mx::full({1, D}, NAN, mx::bfloat16), {0, 0}, {1, D});
                e = mx::slice_update(e, mx::full({1, D}, INFINITY, mx::bfloat16), {1, 0}, {2, D});
                e = mx::slice_update(e, mx::full({1, D}, -INFINITY, mx::bfloat16), {2, 0}, {3, D});
                mx::eval(t, e);
            }
            taps_poison.push_back(std::move(t));
            embs_poison.push_back(std::move(e));
            positions[w] = {0, 1, 2};
        }
        std::vector<dflash2::DFlash2Model::CommitItem> c_poison, c_clean;
        for (int w = 0; w < W; ++w) {
            c_poison.push_back({&st_bat[w], taps_poison[w], positions[w]});
            c_clean.push_back({&st_clean[w], taps_clean[w], positions[w]});
        }
        draft.commit_context_batch(c_poison, nullptr, /*exact_lanes=*/true);
        draft.commit_context_batch(c_clean, nullptr, /*exact_lanes=*/true);
        for (int w = 1; w < W; ++w) {
            compare_draft(st_bat[w], st_clean[w], "NaN/Inf commit isolation lane " + std::to_string(w));
        }

        // Propose isolation: lane 0 poisoned with NaN/+-Inf in blk_embeds; capture h_prop inside lm_head_fn
        // to prove lanes 1..3 hidden states are 0-ULP bit-exact, while lane 0's NaN triggers clean throw.
        std::vector<dflash2::DFlash2Model::ProposeItem> p_poison, p_clean;
        for (int w = 0; w < W; ++w) {
            p_poison.push_back({&st_bat[w], static_cast<uint32_t>(2 + w), embs_poison[w], {}, -1});
            p_clean.push_back({&st_clean[w], static_cast<uint32_t>(2 + w), embs_clean[w], {}, -1});
        }
        const int prop_steps = B - 1;
        std::optional<Array> h_poison_rest, h_clean_rest;
        auto props_clean = draft.propose_blocks_with_embeddings_batch(
            p_clean,
            [&](const Array& h) {
                h_clean_rest = mx::slice(h, {prop_steps, 0}, {W * prop_steps, D});
                return fixture.weights.linear(h, head_name, true);
            },
            {}, /*exact_lanes=*/true);
        bool threw = false;
        try {
            (void)draft.propose_blocks_with_embeddings_batch(
                p_poison,
                [&](const Array& h) {
                    h_poison_rest = mx::slice(h, {prop_steps, 0}, {W * prop_steps, D});
                    return fixture.weights.linear(h, head_name, true);
                },
                {}, /*exact_lanes=*/true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "all-NaN candidate row in batch propose must throw");
        require(h_poison_rest.has_value() && h_clean_rest.has_value(), "lm_head_fn must capture h_prop");
        mx::eval(*h_poison_rest, *h_clean_rest);
        same_bits(*h_poison_rest, *h_clean_rest, "NaN/Inf propose h_prop isolation lanes 1..3");

        // Partial-logit NaN/+-Inf isolation on lane 0 through top_candidates + select_candidates_batch.
        auto props_partial_nan = draft.propose_blocks_with_embeddings_batch(
            p_clean,
            [&](const Array& h) {
                Array raw = fixture.weights.linear(h, head_name, true);
                raw = mx::slice_update(raw, mx::full({prop_steps, 1}, NAN, raw.dtype()), {0, 0}, {prop_steps, 1});
                raw = mx::slice_update(raw, mx::full({prop_steps, 1}, INFINITY, raw.dtype()), {0, 1}, {prop_steps, 2});
                raw = mx::slice_update(raw, mx::full({prop_steps, 1}, -INFINITY, raw.dtype()), {0, 2}, {prop_steps, 3});
                return raw;
            },
            {}, /*exact_lanes=*/true);
        for (int w = 1; w < W; ++w) {
            require(props_partial_nan[w].draft_tokens == props_clean[w].draft_tokens,
                    "partial-logit NaN/Inf propose isolation failed on lane " + std::to_string(w));
        }

        // Driver rollback: lane 0 poisoned trunk row (vocab-1) rolls back while lanes 1..3 succeed in batch.
        Fixture::Caches c_bad, c_bad_ref, c_ok1, c_ok2;
        auto [a0, t0] = fixture.serial(c_bad, 3, 0);
        auto [a1, t1] = fixture.serial(c_ok1, 4, 0);
        auto [a2, t2] = fixture.serial(c_ok2, 5, 0);
        c_bad_ref = c_bad;
        auto s_bad = draft.create_state(); draft.commit_context(s_bad, t0, 0);
        auto s_bad_ref = s_bad;
        auto s_ok1 = draft.create_state(); draft.commit_context(s_ok1, t1, 0);
        auto s_ok2 = draft.create_state(); draft.commit_context(s_ok2, t2, 0);
        dflash2::DFlash2Proposal p_bad, p_ok;
        p_bad.draft_tokens.assign(steps - 1, vocab - 1);
        p_ok.draft_tokens.assign(steps - 1, 2);
        Driver drv(fixture.weights, fixture.layers, fixture.rotary, draft);
        const std::array<Driver::Lane, 3> mix_lanes{{
            {c_bad, a0, p_bad, 1, {}, s_bad},
            {c_ok1, a1, p_ok, 1, {}, s_ok1},
            {c_ok2, a2, p_ok, 1, {}, s_ok2},
        }};
        const auto res = drv.verify(mix_lanes, steps);
        require(res[0].nonfinite && res[0].tokens.empty() && !res[0].next_draft.has_value(),
                "poisoned lane 0 must report nonfinite");
        require(!res[1].nonfinite && res[1].next_draft.has_value() &&
                !res[2].nonfinite && res[2].next_draft.has_value(),
                "clean lanes 1..2 must succeed alongside poisoned lane 0");
        compare_cache(c_bad, c_bad_ref, "poisoned lane 0 cache rollback");
        compare_draft(s_bad, s_bad_ref, "poisoned lane 0 draft rollback");
        (void)embeds;
    }

    // 5. Dedicated attend_tiled_source() parity: 1D offset()==4u & addr%16==4, hist_len>256 (splits>1),
    //    GQA_TILE=4, 2D strided v_blk, causal=true/false, and NaN query row isolation.
    {
        constexpr int H_q = 8, H_kv = 2, d_h = 128, B_att = 8, hist_len = 600;
        dflash2::DFlash2Config acfg;
        acfg.num_hidden_layers = 1;
        acfg.block_size = B_att;
        acfg.hidden_size = 512;
        acfg.intermediate_size = 512;
        acfg.num_attention_heads = H_q;
        acfg.num_key_value_heads = H_kv;
        acfg.head_dim = d_h;
        acfg.sliding_window = 512;
        acfg.vocab_size = 64;
        acfg.mask_token_id = 63;
        acfg.target_layer_ids = {0};

        dflash2::DFlash2State ast(acfg);
        ast.ring = random_bf16({1, 2, H_kv, ast.ring_capacity, d_h}, 8100, 0.2f);
        // Wrap cursor across ring_capacity to exercise both ring spans and splits > 1.
        ast.write_cursor = 173;
        ast.valid_count = hist_len;
        ast.next_pos = 1000;
        for (int i = 0; i < hist_len; ++i) {
            const int slot = (ast.write_cursor - hist_len + i + 2 * ast.ring_capacity) % ast.ring_capacity;
            ast.ring_positions[static_cast<size_t>(slot)] = ast.next_pos - hist_len + i;
        }
        mx::eval(ast.ring);
        Array ring_pos(ast.ring_positions.data(), {ast.ring_capacity}, mx::int32);

        auto make_offset4 = [&](const mx::Shape& shape, uint64_t s) {
            int total = 1;
            for (int dim : shape) total *= dim;
            Array flat = random_bf16({total + 4}, s, 0.2f);
            mx::eval(flat);
            Array view = mx::reshape(mx::slice(flat, {2}, {2 + total}), shape);
            mx::eval(view);
            const auto addr = reinterpret_cast<uintptr_t>(view.data<mx::bfloat16_t>());
            require(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
                    "1D sliced attend input must have offset()==4u and uintptr_t%16u==4u");
            return view;
        };
        Array q_view = make_offset4({B_att, H_q, d_h}, 8200);
        Array k_view = make_offset4({B_att, H_kv, d_h}, 8201);
        Array kv_view = make_offset4({B_att, 2 * H_kv * d_h}, 8202);
        const int v_stride = 2 * H_kv * d_h;
        const int v_off = H_kv * d_h;
        Array v_3d = mx::reshape(mx::slice(kv_view, {0, v_off}, {B_att, v_stride}), {B_att, H_kv, d_h});

        for (bool causal : {false, true}) {
            acfg.is_causal = causal;
            Array out_tiled = dflash2::attend_ring_swa(
                q_view, k_view, kv_view, ast, ring_pos, 0, ast.next_pos, hist_len, acfg,
                v_stride, v_off, /*row_tiled=*/true);
            Array out_base = dflash2::attend_ring_swa(
                q_view, k_view, kv_view, ast, ring_pos, 0, ast.next_pos, hist_len, acfg,
                v_stride, v_off, /*row_tiled=*/false);
            Array out_ref = dflash2::attend_ring_reference(
                q_view, k_view, v_3d, ast, 0, ast.next_pos, hist_len, acfg);
            mx::eval(out_tiled, out_base, out_ref);
            const float err_base = mx::max(mx::abs(mx::subtract(
                mx::astype(out_tiled, mx::float32), mx::astype(out_base, mx::float32)))).item<float>();
            const float err_ref = mx::max(mx::abs(mx::subtract(
                mx::astype(out_tiled, mx::float32), mx::astype(out_ref, mx::float32)))).item<float>();
            require(std::isfinite(err_base) && err_base <= 2e-2f &&
                    std::isfinite(err_ref) && err_ref <= 2e-2f,
                    std::string("attend_tiled_source parity failed (causal=") + (causal ? "true" : "false") +
                    ") err_base=" + std::to_string(err_base) + " err_ref=" + std::to_string(err_ref));
        }

        // NaN / +-Inf query row isolation in attend_tiled_source (row 0 poisoned -> rows 1..B-1 0-ULP).
        acfg.is_causal = false;
        Array q_poison = mx::slice_update(q_view, mx::full({1, H_q, d_h}, NAN, mx::bfloat16),
                                          {0, 0, 0}, {1, H_q, d_h});
        q_poison = mx::slice_update(q_poison, mx::full({1, 1, d_h}, INFINITY, mx::bfloat16),
                                    {0, 1, 0}, {1, 2, d_h});
        mx::eval(q_poison);
        Array clean_t = dflash2::attend_ring_swa(
            q_view, k_view, kv_view, ast, ring_pos, 0, ast.next_pos, hist_len, acfg,
            v_stride, v_off, /*row_tiled=*/true);
        Array poison_t = dflash2::attend_ring_swa(
            q_poison, k_view, kv_view, ast, ring_pos, 0, ast.next_pos, hist_len, acfg,
            v_stride, v_off, /*row_tiled=*/true);
        mx::eval(clean_t, poison_t);
        same_bits(mx::slice(poison_t, {1, 0}, {B_att, H_q * d_h}),
                  mx::slice(clean_t, {1, 0}, {B_att, H_q * d_h}),
                  "attend_tiled_source NaN query row isolation");
    }

    // 6. Empty batch, B==0 grouped_conv_apply, and CPU fallback (guards against GPU-only stacked kernel on CPU).
    {
        setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
        draft.commit_context_batch({});
        auto empty_props = draft.propose_blocks_with_embeddings_batch(
            {}, [&](const Array& h) { return fixture.weights.linear(h, head_name, true); });
        require(empty_props.empty(), "empty propose_blocks_with_embeddings_batch must return empty");

        Array empty_x = mx::zeros({0, D}, mx::bfloat16);
        Array empty_d = mx::zeros({0, 2, draft.config.conv_kernel_size, draft.config.conv_groups()}, mx::bfloat16);
        Array conv0 = dflash2::grouped_conv_apply(
            empty_x, draft.weights.layers[0].attn_conv_base, empty_d, 0, draft.config, std::nullopt, B);
        mx::eval(conv0);
        require(conv0.shape() == mx::Shape({0, D}), "grouped_conv_apply B==0 must return empty [0, D]");

        struct CpuGuard {
            mx::Device prev = mx::default_device();
            CpuGuard() { mx::set_default_device(mx::Device::cpu); }
            ~CpuGuard() { mx::set_default_device(prev); }
        } cpu_guard;

        dflash2::DFlash2State s0 = draft.create_state(), s1 = draft.create_state();
        Array t0 = random_bf16({2, tap_dim}, 8500, 0.1f);
        Array t1 = random_bf16({3, tap_dim}, 8501, 0.1f);
        Array e0 = random_bf16({B, D}, 8502, 0.1f);
        Array e1 = random_bf16({B, D}, 8503, 0.1f);
        Array lm_w = random_bf16({vocab, D}, 8504, 0.05f);
        mx::eval(t0, t1, e0, e1, lm_w);
        const std::array<dflash2::DFlash2Model::CommitItem, 2> cpu_c{{
            {&s0, t0, {0, 1}},
            {&s1, t1, {0, 1, 2}},
        }};
        draft.commit_context_batch(cpu_c, nullptr, /*exact_lanes=*/true);
        require(s0.committed_length() == 2 && s1.committed_length() == 3,
                "CPU fallback commit_context_batch must commit all lanes");
        const std::array<dflash2::DFlash2Model::ProposeItem, 2> cpu_p{{
            {&s0, 2u, e0, {}, -1},
            {&s1, 3u, e1, {}, -1},
        }};
        auto cpu_props = draft.propose_blocks_with_embeddings_batch(
            cpu_p,
            [&](const Array& h) { return mx::matmul(mx::astype(h, mx::float32), mx::transpose(mx::astype(lm_w, mx::float32))); },
            {}, /*exact_lanes=*/true);
        require(cpu_props.size() == 2 &&
                cpu_props[0].draft_tokens.size() == static_cast<size_t>(B - 1) &&
                cpu_props[1].draft_tokens.size() == static_cast<size_t>(B - 1),
                "CPU fallback propose_blocks_with_embeddings_batch must succeed without GPU stacked kernels");
    }

    std::printf("PASS dflash2_batch_commit_propose_case (offset4=PASS keep_n_mixed=PASS lm_head_5_to_2=PASS nan_isolation_and_rollback=PASS attend_tiled=PASS empty_and_cpu=PASS)\n");
}

void exact_lanes_and_precision_scope_case() {
    struct EnvGuard {
        std::optional<std::string> prev_batch;
        std::optional<std::string> prev_packed;
        EnvGuard() {
            if (const char* v = std::getenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE")) prev_batch = v;
            if (const char* v = std::getenv("VESPERFORGE_PACKED_HEAD")) prev_packed = v;
        }
        ~EnvGuard() {
            if (prev_batch) setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", prev_batch->c_str(), 1);
            else unsetenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE");
            if (prev_packed) setenv("VESPERFORGE_PACKED_HEAD", prev_packed->c_str(), 1);
            else unsetenv("VESPERFORGE_PACKED_HEAD");
        }
    } env_guard;

    setenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1", 1);
    setenv("VESPERFORGE_PACKED_HEAD", "1", 1);

    // 1. W=1 vs W=3/4 (21/28 >= 16 lm_head rows) bit-exact parity across Q4/Q8 and affine/PackedHead,
    //    with zero nax_verify_qmv launches under precision::exact.
    constexpr int nax_vocab = 128;
    for (bool use_packed_head : {false, true}) {
        for (dflash2::DraftQuant quant : {dflash2::DraftQuant::Q4, dflash2::DraftQuant::Q8}) {
            Fixture fixture(nax_vocab);
            {
                auto& emb = fixture.weights.tensors.at(std::string(embed_name) + ".weight");
                emb = random_bf16({nax_vocab, hidden}, use_packed_head ? 9100 : 9110, 0.12f);
                mx::eval(emb);
            }
            if (use_packed_head) {
                fixture.weights.tensors.erase(std::string(head_name) + ".weight");
                fixture.weights.tensors.erase(std::string(head_name) + ".scales");
                fixture.weights.tensors.erase(std::string(head_name) + ".biases");
                fixture.weights.overrides.erase(head_name);
                Array bf16_head = random_bf16({nax_vocab, hidden}, 9120, 0.05f);
                mx::eval(bf16_head);
                fixture.weights.tensors.emplace(std::string(head_name) + ".weight", std::move(bf16_head));
                fixture.weights.prepare_text_packed_head(head_name);
                require(fixture.weights.packed_projection(head_name) != nullptr &&
                            fixture.weights.text_packed_head,
                        "PackedHead fixture must install text_packed_head");
            }

            const auto draft = fixture.draft_model(quant);
            const std::array<int, 4> want_keeps = {1, 3, 5, 8};
            const std::array<int, 4> pos_list = {12, 16, 20, 24};
            std::vector<Fixture::Caches> init_caches(4);
            std::vector<dflash2::DFlash2State> init_states;
            init_states.reserve(4);
            std::vector<uint32_t> anchors(4);
            std::vector<dflash2::DFlash2Proposal> init_props(4);

            for (int w = 0; w < 4; ++w) {
                auto& cache = init_caches[w];
                const int pos = pos_list[w];
                const mx::Shape shape{sdpa::kv_heads, pos + steps + 4, sdpa::head_dim};
                cache[1].length = pos - 1;
                cache[1].keys = random_bf16(shape, 9200 + w * 10, 0.2f);
                cache[1].values = random_bf16(shape, 9201 + w * 10, 0.2f);
                auto [anchor, tap] = fixture.serial(cache, static_cast<uint32_t>(3 + w), pos - 1);
                auto st = draft.create_state();
                draft.commit_context(st, tap, pos - 1, nullptr, /*exact_lanes=*/true);

                auto ref = cache;
                std::vector<uint32_t> gold;
                uint32_t cur = anchor;
                for (int r = 0; r < want_keeps[w]; ++r) {
                    auto [tok, _t] = fixture.serial(ref, cur, pos + r);
                    gold.push_back(tok);
                    cur = tok;
                }
                dflash2::DFlash2Proposal prop;
                prop.draft_tokens.assign(steps - 1, (gold.back() + 1) % (nax_vocab - 1));
                for (int r = 0; r + 1 < want_keeps[w] && r < steps - 1; ++r) {
                    prop.draft_tokens[r] = gold[r];
                }
                anchors[w] = anchor;
                init_props[w] = std::move(prop);
                init_states.push_back(std::move(st));
            }

            precision::Context exact_ctx;
            exact_ctx.plan = precision::exact;
            exact_ctx.phase = precision::Phase::decode;
            const precision::Scope exact_scope(exact_ctx);

            std::vector<Fixture::Caches> w1_caches = init_caches;
            std::vector<dflash2::DFlash2State> w1_states = init_states;
            std::vector<Driver::Result> w1_results;
            w1_results.reserve(4);
            const auto w1_qmv_before = nax_verify_qmv::calls;
            const auto w1_wide_before = nax_verify_qmv::wide_calls;
            for (int w = 0; w < 4; ++w) {
                Driver drv(fixture.weights, fixture.layers, fixture.rotary, draft);
                const std::array<Driver::Lane, 1> lane{{{w1_caches[w], anchors[w], init_props[w], pos_list[w], {}, w1_states[w]}}};
                auto res = drv.verify(lane, steps);
                require(res.size() == 1 && res[0].next_draft.has_value(),
                        "W=1 exact verify must produce next_draft");
                w1_results.push_back(std::move(res[0]));
            }
            require(nax_verify_qmv::calls == w1_qmv_before && nax_verify_qmv::wide_calls == w1_wide_before,
                    "W=1 exact verify must not dispatch nax_verify_qmv");

            for (int W : {3, 4}) {
                std::vector<Fixture::Caches> bat_caches(init_caches.begin(), init_caches.begin() + W);
                std::vector<dflash2::DFlash2State> bat_states(init_states.begin(), init_states.begin() + W);
                std::vector<Driver::Lane> bat_lanes;
                bat_lanes.reserve(static_cast<size_t>(W));
                for (int w = 0; w < W; ++w) {
                    bat_lanes.push_back({bat_caches[w], anchors[w], init_props[w], pos_list[w], {}, bat_states[w]});
                }
                const auto qmv_before = nax_verify_qmv::calls;
                const auto wide_before = nax_verify_qmv::wide_calls;
                Driver drv(fixture.weights, fixture.layers, fixture.rotary, draft);
                const auto bat_results = drv.verify(bat_lanes, steps);
                require(nax_verify_qmv::calls == qmv_before && nax_verify_qmv::wide_calls == wide_before,
                        "W=3/4 exact verify must not dispatch nax_verify_qmv");
                require(drv.stats().lm_head_calls == 2,
                        "W=3/4 batched verify must call lm_head twice (trunk plus batched draft)");
                const std::string tag = std::string(use_packed_head ? "PackedHead" : "Affine") +
                    (quant == dflash2::DraftQuant::Q4 ? "_Q4_W" : "_Q8_W") + std::to_string(W);
                for (int w = 0; w < W; ++w) {
                    require(bat_results[w].tokens == w1_results[w].tokens,
                            tag + " lane " + std::to_string(w) + " verified tokens mismatch");
                    require(bat_results[w].next_draft.has_value() && w1_results[w].next_draft.has_value(),
                            tag + " lane " + std::to_string(w) + " missing next_draft");
                    require(bat_results[w].next_draft->draft_tokens == w1_results[w].next_draft->draft_tokens,
                            tag + " lane " + std::to_string(w) + " next_draft mismatch vs W=1");
                    compare_draft(bat_states[w], w1_states[w], tag + " lane " + std::to_string(w));
                    compare_cache(bat_caches[w], w1_caches[w], tag + " lane " + std::to_string(w));
                }
            }
        }
    }

    // 2. Direct propose_qwen27_dflash2 under outer c_verify_nax_qmv decode scope must keep nax_verify_qmv delta 0.
    {
        Fixture fixture(nax_vocab);
        {
            auto& emb = fixture.weights.tensors.at(std::string(embed_name) + ".weight");
            emb = random_bf16({nax_vocab, hidden}, 9500, 0.12f);
            mx::eval(emb);
        }
        vf::Model model(false, true);
        model.dflash2_model = std::make_shared<dflash2::DFlash2Model>(fixture.draft_model(dflash2::DraftQuant::Q4));
        model.dflash2_qwen27_layers.assign(fixture.layers.begin(), fixture.layers.end());
        for (const auto& layer : fixture.layers) model.layers.push_back({layer.prefix, layer.linear, false});
        Fixture::Caches before;
        const auto [raw_anchor, tap] = fixture.serial(before, 2, 0);
        const uint32_t anchor = (raw_anchor == model.eos) ? 3u : raw_anchor;
        model.weights = std::move(fixture.weights);

        auto prepare_session = [&](vf::Session& sess) {
            for (size_t i = 0; i < before.size(); ++i) sess.layers[i].dense = before[i];
            sess.qwen27_dflash2.emplace(model.dflash2_model, model.layers.size());
            auto& df = *sess.qwen27_dflash2;
            model.dflash2_model->commit_context(df.state, tap, 0, nullptr, /*exact_lanes=*/true);
            df.sentinel.bypass = true;
        };

        vf::Session sess_exact(model, 64), sess_outer_nax(model, 64);
        prepare_session(sess_exact);
        prepare_session(sess_outer_nax);
        const auto sample = sample_params(0.f, 1, 1);

        {
            precision::Context ctx;
            ctx.plan = precision::exact;
            ctx.phase = precision::Phase::decode;
            const precision::Scope scope(ctx);
            require(propose_qwen27_dflash2(sess_exact, anchor, 1, sample),
                    "propose_qwen27_dflash2 under exact scope must succeed");
        }
        {
            precision::Context ctx;
            ctx.plan = precision::c_verify_nax_qmv;
            ctx.phase = precision::Phase::decode;
            const precision::Scope scope(ctx);
            if (nax_verify_qmv::available()) {
                const auto probe_before = nax_verify_qmv::calls[steps - 1];
                mx::eval(model.weights.linear(mx::ones({steps - 1, hidden}, mx::bfloat16), head_name, true));
                require(nax_verify_qmv::calls[steps - 1] == probe_before + 1,
                        "outer c_verify_nax_qmv scope must be active for direct lm_head calls");
            }
            const auto qmv_before = nax_verify_qmv::calls;
            const auto wide_before = nax_verify_qmv::wide_calls;
            require(propose_qwen27_dflash2(sess_outer_nax, anchor, 1, sample),
                    "propose_qwen27_dflash2 under outer c_verify_nax_qmv scope must succeed");
            require(nax_verify_qmv::calls == qmv_before && nax_verify_qmv::wide_calls == wide_before,
                    "propose_qwen27_dflash2 must not dispatch nax_verify_qmv under outer c_verify_nax_qmv scope");
        }
        require(sess_outer_nax.qwen27_dflash2->pending_draft.draft_tokens ==
                    sess_exact.qwen27_dflash2->pending_draft.draft_tokens,
                "propose_qwen27_dflash2 draft_tokens must match exact under outer c_verify_nax_qmv scope");
    }

    std::printf("PASS exact_lanes_and_precision_scope_case\n");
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
        nax_projection_multilane_case();
        nax_projection_admission_case();
        dual_block_and_savepoint_case();
        decode_cross_norm_parity_and_guards_case();
        history_copy_session_case();
        constrained_greedy_dflash2_parity_case();
        dflash2_batch_commit_propose_case();
        exact_lanes_and_precision_scope_case();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
