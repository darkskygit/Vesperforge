// SessionTransaction replay test.
//
// For each cache family: prefill -> savepoint -> N decode steps (reference) -> rollback ->
// the same N steps (with a nested step savepoint, rollback and commit in the middle) ->
// rollback -> the same N steps again. Every step output and every final cache state must be
// bit-identical to the reference. Append-only K/V, latent and pool buffers must stay
// donatable (held by the cache alone) right after every savepoint and every rollback, so
// the next MLX slice_update writes in place instead of copying the whole buffer.
//
// usage:
//   native_session_transaction --structural            CPU, no fixture
//   native_session_transaction --qwen QWEN35_FIXTURE   GPU, tests/native_qwen35 fixture
//   native_session_transaction --flash ATTENTION_FIXTURE  GPU, tests/native_attention fixture
//   native_session_transaction --qwen-synthetic        GPU, synthetic Qwen27 layers
//   native_session_transaction --flash-synthetic       GPU, synthetic Flash-Next layers
//   native_session_transaction --glm                   GPU, synthetic GLM KDA + MLA layers
// Options may be combined. Routing switches come from the environment.

#include "precision_env.hpp"
#include "session_transaction.hpp"

#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace vf;
namespace tx = vf::transaction;

// An evaluated bit copy that owns its buffer (never aliases a cache buffer).
Array bits(const Array& value) {
    const auto type = value.itemsize() == 1 ? mx::uint8
                    : value.itemsize() == 2 ? mx::uint16
                    : value.itemsize() == 4 ? mx::uint32 : mx::uint64;
    auto copy = mx::bitwise_xor(mx::view(value, type), Array(0, type));
    mx::eval(copy);
    return copy;
}

bool same_bits(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() && mx::array_equal(a, b).item<bool>();
}

const void* storage(const std::optional<Array>& buffer) {
    if (!buffer) {
        return nullptr;
    }
    mx::eval(*buffer);
    return buffer->buffer().raw_ptr();
}

using Buffers = std::vector<const std::optional<Array>*>;

// True when the next slice_update may donate every buffer: the cache is the only holder of
// the array and of its data. Raw addresses are not used because the allocator can hand the
// same address back after a copy.
bool donatable(const Buffers& buffers) {
    mx::synchronize();
    for (const auto* buffer : buffers) {
        if (*buffer && !(*buffer)->is_donatable()) {
            return false;
        }
    }
    return true;
}

void push(std::vector<Array>& out, const std::optional<Array>& value) {
    out.push_back(value ? bits(*value) : bits(Array(-1)));
}

struct Family {
    std::string name;
    std::function<Array(int)> step;                      // one decode step, returns its output
    std::function<std::vector<Array>()> state;           // all logical state, as bit copies
    std::function<Buffers()> buffers;                    // append-only buffers
};

struct Trace {
    std::vector<Array> outputs;
    std::vector<Array> state;
};

Trace run(const Family& family, int first, int last) {
    Trace trace;
    for (int step = first; step < last; ++step) {
        trace.outputs.push_back(bits(family.step(step)));
    }
    trace.state = family.state();
    return trace;
}

bool donation(const Family& family, const char* when) {
    const bool pass = donatable(family.buffers());
    if (!pass) {
        std::cerr << family.name << " append-only buffer is shared " << when << '\n';
    }
    return pass;
}

bool compare(const std::string& label, const Trace& reference, const Trace& replay,
             size_t output_offset) {
    bool pass = replay.state.size() == reference.state.size();
    for (size_t i = 0; i < replay.outputs.size(); ++i) {
        if (!same_bits(replay.outputs[i], reference.outputs[output_offset + i])) {
            std::cerr << label << " output " << output_offset + i << " differs\n";
            pass = false;
        }
    }
    for (size_t i = 0; pass && i < replay.state.size(); ++i) {
        if (!same_bits(replay.state[i], reference.state[i])) {
            std::cerr << label << " state " << i << " differs\n";
            pass = false;
        }
    }
    std::cout << label << (pass ? " ok" : " FAILED") << '\n';
    return pass;
}

template<class Cache>
bool replay(const Family& family, Cache& cache, int steps) {
    using Mark = decltype(tx::capture(cache));
    tx::Stack<Mark> stack;
    bool pass = donation(family, "after prefill");
    const auto frontier = stack.push(tx::capture(cache));
    pass &= donation(family, "after the frontier savepoint");
    const auto reference = run(family, 0, steps);

    // Replay with a nested step savepoint, its rollback and its commit.
    tx::restore(cache, stack.rollback_to(frontier));
    pass &= donation(family, "after the frontier rollback");
    const int middle = steps / 2;
    const auto head = run(family, 0, middle);
    const auto step = stack.push(tx::capture(cache));
    pass &= donation(family, "after the step savepoint");
    const auto tail = run(family, middle, steps);
    pass &= compare(family.name + " nested_tail", reference, tail, middle);
    tx::restore(cache, stack.rollback_to(step));
    pass &= donation(family, "after the step rollback");
    pass &= stack.depth() == 2;
    const auto retry = run(family, middle, steps);
    pass &= compare(family.name + " step_rollback", reference, retry, middle);
    stack.commit(step);
    pass &= stack.depth() == 1;
    for (int i = 0; i < middle; ++i) {
        pass &= same_bits(head.outputs[i], reference.outputs[i]);
    }

    // Full rollback to the frontier and an identical third run.
    tx::restore(cache, stack.rollback_to(frontier));
    pass &= donation(family, "after the second frontier rollback");
    const auto again = run(family, 0, steps);
    pass &= compare(family.name + " frontier_rollback", reference, again, 0);
    std::cout << family.name << (pass ? " transaction ok" : " transaction FAILED") << '\n';
    return pass;
}

Array text_positions(int begin, int end) {
    auto rows = mx::astype(mx::arange(begin, end), mx::int32);
    return mx::repeat(mx::expand_dims(rows, 1), 3, 1);
}

Array rows_of(const Array& x, int begin, int end) {
    return mx::take(x, mx::arange(begin, end) % x.shape(0), 0);
}

Weights load_fixture(const char* path) {
    auto [tensors, metadata] = mx::load_safetensors(path);
    Weights weights;
    weights.tensors = std::move(tensors);
    for (const auto& [name, spec] : metadata) {
        const auto comma = spec.find(',');
        if (comma != std::string::npos) {
            weights.overrides.emplace(name, Quant{std::stoi(spec.substr(0, comma)),
                                                  std::stoi(spec.substr(comma + 1))});
        }
    }
    return weights;
}

std::vector<Array> attention_state(const AttentionCache& cache) {
    std::vector<Array> out;
    for (const auto* entry : {&cache.conv_tail, &cache.recurrent, &cache.index_tail,
                              &cache.index_tail_positions}) {
        push(out, *entry);
    }
    if (cache.qk_scales) {
        for (const auto& scale : *cache.qk_scales) {
            out.push_back(bits(scale));
        }
    }
    out.push_back(bits(Array(cache.kv_length)));
    if (cache.keys) {
        using attention_detail::kv_prefix;
        out.push_back(bits(kv_prefix(*cache.keys, cache.kv_length)));
        out.push_back(bits(kv_prefix(*cache.values, cache.kv_length)));
    }
    if (cache.index_keys) {
        out.push_back(bits(attention_detail::index_prefix(cache)));
    }
    return out;
}

// Synthetic layer 0 (Gated DeltaNet) and layer 3 (full attention) with checkpoint shapes.
// Flash also gets the indexer; Qwen27 also gets the block norms and dense MLP.
Weights synthetic_attention(bool flash, int width) {
    using namespace attention_detail;
    Weights w;
    mx::random::seed(flash ? 4 : 27);
    const auto add = [&](const std::string& name, mx::Shape shape, float scale = 0.02f) {
        w.tensors.insert_or_assign(name, mx::astype(mx::random::normal(shape) * scale, mx::bfloat16));
    };
    constexpr int key_width = gdn_key_heads * gdn_head_dim;
    constexpr int value_width = gdn_value_heads * gdn_head_dim;
    constexpr int conv_channels = 2 * key_width + value_width;
    const std::string linear = "language_model.model.layers.0.linear_attn";
    add(linear + ".in_proj_qkv.weight", {conv_channels, width});
    add(linear + ".in_proj_z.weight", {value_width, width});
    add(linear + ".in_proj_a.weight", {gdn_value_heads, width});
    add(linear + ".in_proj_b.weight", {gdn_value_heads, width});
    add(linear + ".out_proj.weight", {width, value_width});
    add(linear + ".conv1d.weight", {conv_channels, conv_width, 1}, 0.3f);
    add(linear + ".A_log", {gdn_value_heads}, 0.5f);
    add(linear + ".dt_bias", {gdn_value_heads}, 0.5f);
    add(linear + ".norm.weight", {gdn_head_dim}, 1.0f);
    const std::string full = "language_model.model.layers.3.self_attn";
    const int kv_width = (flash ? kv_heads : qwen35::kv_heads) * full_head_dim;
    add(full + ".q_proj.weight", {2 * full_heads * full_head_dim, width});
    add(full + ".k_proj.weight", {kv_width, width});
    add(full + ".v_proj.weight", {kv_width, width});
    add(full + ".o_proj.weight", {width, full_heads * full_head_dim});
    add(full + ".q_norm.weight", {full_head_dim}, 0.1f);
    add(full + ".k_norm.weight", {full_head_dim}, 0.1f);
    if (flash) {
        add(full + ".indexer.index_qk_proj.weight", {(index_heads + 1) * index_head_dim, width});
        add(full + ".indexer.q_layernorm.weight", {index_head_dim}, 0.1f);
        add(full + ".indexer.k_layernorm.weight", {index_head_dim}, 0.1f);
    } else {
        constexpr int intermediate = 512;
        for (const int layer : {0, 3}) {
            const auto prefix = "language_model.model.layers." + std::to_string(layer);
            w.tensors.insert_or_assign(prefix + ".input_layernorm.weight", mx::ones({width}, mx::bfloat16));
            w.tensors.insert_or_assign(prefix + ".post_attention_layernorm.weight",
                                       mx::ones({width}, mx::bfloat16));
            add(prefix + ".mlp.gate_proj.weight", {intermediate, width});
            add(prefix + ".mlp.up_proj.weight", {intermediate, width});
            add(prefix + ".mlp.down_proj.weight", {width, intermediate});
        }
    }
    const auto inputs = mx::astype(mx::random::normal({4096, width}), mx::bfloat16);
    for (const char* name : flash ? std::vector<const char*>{"gdn_x", "qsa_x"}
                                  : std::vector<const char*>{"x_0", "x_3"}) {
        w.tensors.insert_or_assign(name, inputs);
    }
    std::vector<Array> all;
    for (const auto& [name, tensor] : w.tensors) {
        all.push_back(tensor);
    }
    mx::eval(all);
    return w;
}

// Qwen27: one Gated DeltaNet layer and one full-attention layer.
bool check_qwen(const Weights& weights) {
    const attention_detail::RotaryEmbedding rotary;
    bool pass = true;
    for (const auto& [layer, linear, prompt] : {std::tuple{0, true, 9}, std::tuple{3, false, 240}}) {
        const auto index = std::to_string(layer);
        const auto& x = weights.get("x_" + index);
        const auto prefix = "language_model.model.layers." + index;
        qwen35::Cache cache;
        auto prefill = qwen35::block(weights, prefix, linear, rows_of(x, 0, prompt),
                                     text_positions(0, prompt), cache, rotary);
        mx::eval(prefill);
        Family family{
            "qwen27_layer" + index,
            [&, prompt = prompt, linear = linear](int step) {
                const int row = prompt + step;
                return qwen35::block(weights, prefix, linear, rows_of(x, row, row + 1),
                                     text_positions(row, row + 1), cache, rotary);
            },
            [&] {
                auto out = attention_state(cache.delta);
                out.push_back(bits(Array(cache.length)));
                if (cache.keys) {
                    const mx::Shape end{qwen35::kv_heads, cache.length, qwen35::head_dim};
                    out.push_back(bits(mx::slice(*cache.keys, {0, 0, 0}, end)));
                    out.push_back(bits(mx::slice(*cache.values, {0, 0, 0}, end)));
                }
                return out;
            },
            [&] { return Buffers{&cache.keys, &cache.values}; },
        };
        // Stay below the 256-row K/V capacity so in-place updates are observable.
        pass &= replay(family, cache, 12);
    }
    return pass;
}

// Flash-Next: one Gated DeltaNet layer (fused singleton decode) and one QSA layer whose
// decode crosses index block boundaries past the dense window.
bool check_flash(const Weights& weights) {
    const attention_detail::RotaryEmbedding rotary;
    bool pass = true;
    const int dense_window = (attention_detail::block_budget + 1) * attention_detail::block_size;
    for (const auto& [name, layer, linear] : {std::tuple{"gdn", 0, true}, std::tuple{"qsa", 3, false}}) {
        const auto& x = weights.get(std::string(name) + "_x");
        const auto prefix = "language_model.model.layers." + std::to_string(layer);
        const int prompt = linear ? 9 : dense_window - 2;
        AttentionCache cache;
        auto prefill = attention(weights, prefix, linear, rows_of(x, 0, prompt),
                                 text_positions(0, prompt), cache, rotary);
        mx::eval(prefill);
        Family family{
            std::string("flash_") + name,
            [&, prompt = prompt, linear = linear](int step) {
                const int row = prompt + step;
                return attention(weights, prefix, linear, rows_of(x, row, row + 1),
                                 text_positions(row, row + 1), cache, rotary, true);
            },
            [&] { return attention_state(cache); },
            [&] { return Buffers{&cache.keys, &cache.values}; },
        };
        pass &= replay(family, cache, 11);
    }
    return pass;
}

// GLM: synthetic KDA (layer 0) and MLA (layer 3) weights. The prompt leaves an unfinished
// pool block and the steps cross two 4-token pool boundaries in the sparse range.
Weights glm_weights(int width) {
    using namespace glm53;
    Weights w;
    w.defaults = {64, 4};
    mx::random::seed(53);
    const auto dense = [&](const std::string& name, mx::Shape shape, float scale = 0.02f) {
        w.tensors.insert_or_assign(name, mx::astype(mx::random::normal(shape) * scale, mx::bfloat16));
    };
    const auto ones = [&](const std::string& name, int size) {
        w.tensors.insert_or_assign(name, mx::ones({size}, mx::bfloat16));
    };
    constexpr int rank_ab = 64, q_rank = 256, kda_width = heads * kda_dim;
    const auto kda = layer_name(0) + ".self_attn.";
    for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
        dense(kda + name + ".weight", {kda_width, width});
    }
    for (const char* name : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        dense(kda + name + ".weight", {kda_width, 1, 4}, 0.3f);
    }
    dense(kda + "f_a_proj.weight", {rank_ab, width});
    dense(kda + "f_b_proj.weight", {kda_width, rank_ab});
    dense(kda + "g_a_proj.weight", {rank_ab, width});
    dense(kda + "g_b_proj.weight", {kda_width, rank_ab});
    dense(kda + "b_proj.weight", {heads, width});
    dense(kda + "A_log", {heads}, 0.5f);
    dense(kda + "dt_bias", {kda_width}, 0.5f);
    ones(kda + "o_norm.weight", kda_dim);
    dense(kda + "o_proj.weight", {width, kda_width});

    const auto mla = layer_name(3) + ".self_attn.";
    dense(mla + "q_a_proj.weight", {q_rank, width});
    ones(mla + "q_a_layernorm.weight", q_rank);
    dense(mla + "q_b_proj.weight", {heads * q_dim, q_rank});
    dense(mla + "kv_a_proj_with_mqa.weight", {rank, width});
    ones(mla + "kv_a_layernorm.weight", rank);
    auto kv_b = mx::astype(mx::random::normal({heads * 2 * q_dim, rank}) * 0.02f, mx::bfloat16);
    auto packed = mx::quantize(kv_b, 64, 4);
    w.tensors.insert_or_assign(mla + "kv_b_proj.weight", packed[0]);
    w.tensors.insert_or_assign(mla + "kv_b_proj.scales", packed[1]);
    w.tensors.insert_or_assign(mla + "kv_b_proj.biases", packed[2]);
    dense(mla + "o_proj.weight", {width, heads * q_dim});
    const auto index = mla + "indexer.";
    dense(index + "wk.weight", {index_dim, width});
    ones(index + "k_norm.weight", index_dim);
    w.tensors.insert_or_assign(index + "k_norm.bias", mx::zeros({index_dim}, mx::bfloat16));
    dense(index + "index_kpool_compress_gate", {index_dim, width});
    dense(index + "index_kpool_compress_ape", {pool_width, index_dim});
    dense(index + "wq_b.weight", {index_heads * index_dim, q_rank});
    dense(index + "weights_proj.weight", {index_heads, width});
    std::vector<Array> all;
    for (const auto& [name, tensor] : w.tensors) {
        all.push_back(tensor);
    }
    mx::eval(all);
    return w;
}

bool check_glm() {
    using namespace glm53;
    constexpr int width = 256;
    auto weights = glm_weights(width);
    glm53::Parameters params;
    mx::random::seed(7);
    const auto inputs = mx::astype(mx::random::normal({4096, width}), mx::bfloat16);
    mx::eval(inputs);
    bool pass = true;
    for (const bool sparse_layer : {false, true}) {
        Cache cache;
        // 2402 rows: past the 2048-row dense window, 600 pools, a 2-row unfinished block.
        const int prompt = sparse_layer ? 2402 : 10;
        const auto forward = [&](int begin, int end) {
            auto x = rows_of(inputs, begin, end);
            return sparse_layer ? mla(weights, params, 3, x, cache, false, 1, false, end - begin <= 4)
                                : kda(weights, params, 0, x, cache, nullptr);
        };
        for (int start = 0; start < prompt; start += 1024) {
            mx::eval(forward(start, std::min(prompt, start + 1024)));
        }
        Family family{
            sparse_layer ? "glm_mla" : "glm_kda",
            [&, prompt = prompt](int step) { return forward(prompt + step, prompt + step + 1); },
            [&] {
                std::vector<Array> out;
                for (const auto* entry : {&cache.conv, &cache.recurrent, &cache.keys_tail, &cache.gate_tail}) {
                    push(out, *entry);
                }
                out.push_back(bits(Array(cache.latent.size())));
                out.push_back(bits(Array(cache.pools.size())));
                if (cache.latent.size()) {
                    out.push_back(bits(cache.latent.active()));
                }
                if (cache.pools.size()) {
                    out.push_back(bits(cache.pools.active()));
                }
                return out;
            },
            [&] { return Buffers{&cache.latent.storage(), &cache.pools.storage()}; },
        };
        pass &= replay(family, cache, 9);
    }
    return pass;
}

bool expect(bool condition, int line) {
    if (!condition) {
        std::cerr << "structural check failed at line " << line << '\n';
    }
    return condition;
}

// CPU structural checks: stack semantics, append-only marks and buffer identity.
bool check_structural() {
    mx::set_default_device(mx::Device::cpu);
    bool pass = true;

    tx::Stack<int> stack;
    const auto a = stack.push(1);
    const auto b = stack.push(2);
    bool overflow = false;
    try {
        stack.push(3);
    } catch (const std::logic_error&) {
        overflow = true;
    }
    pass &= expect(overflow && stack.rollback_to(a) == 1 && stack.depth() == 1, __LINE__);
    bool released = false;
    try {
        stack.rollback_to(b);
    } catch (const std::invalid_argument&) {
        released = true;
    }
    pass &= expect(released, __LINE__);
    stack.commit(a);
    pass &= expect(stack.depth() == 0, __LINE__);

    // Flash K/V: append, savepoint, append, rollback, append again.
    using namespace attention_detail;
    const auto kv = [](int begin, int end, int salt) {
        constexpr int width = kv_heads * full_head_dim;
        auto rows = mx::reshape((mx::arange(begin * width, end * width) + salt) % 61,
                                {end - begin, kv_heads, full_head_dim});
        return mx::transpose(mx::astype(rows, mx::bfloat16), {1, 0, 2});
    };
    AttentionCache cache;
    append_kv(cache.keys, kv(0, 100, 0), 0, true);
    cache.kv_length = 100;
    cache.recurrent = Array(1.0f);
    const auto mark = tx::capture(cache);
    const auto* before = storage(cache.keys);
    append_kv(cache.keys, kv(100, 110, 1), 100, true);
    cache.kv_length = 110;
    cache.recurrent = Array(2.0f);
    tx::restore(cache, mark);
    pass &= expect(cache.kv_length == 100 && cache.recurrent->item<float>() == 1.0f, __LINE__);
    auto active = append_kv(cache.keys, kv(100, 110, 0), 100, true);
    cache.kv_length = 110;
    pass &= expect(storage(cache.keys) == before, __LINE__);
    pass &= expect(mx::array_equal(active, kv(0, 110, 0)).item<bool>(), __LINE__);

    // Unpadded index keys roll back to their prefix without copying.
    cache.index_keys = mx::astype(mx::reshape(mx::arange(8 * 128), {8, 128}), mx::bfloat16);
    cache.index_bank_rows = 0;
    const auto index_mark = tx::capture(cache);
    append_pooled_index(cache, mx::zeros({2, 128}, mx::bfloat16), false);
    pass &= expect(index_prefix(cache).shape(0) == 10, __LINE__);
    tx::restore(cache, index_mark);
    pass &= expect(index_prefix(cache).shape(0) == 8, __LINE__);
    append_pooled_index(cache, mx::ones({1, 128}, mx::bfloat16), false);
    pass &= expect(index_prefix(cache).shape(0) == 9 && cache.index_bank_rows == 0, __LINE__);

    // GLM rows: truncate keeps the buffer object and the next append overwrites the tail.
    glm53::Cache glm;
    glm.latent.append(mx::zeros({6, 4}, mx::bfloat16));
    glm.keys_tail = mx::ones({2, 4}, mx::bfloat16);
    const auto glm_mark = tx::capture(glm);
    glm.latent.append(mx::ones({3, 4}, mx::bfloat16));
    glm.keys_tail.reset();
    const auto latent_id = glm.latent.storage()->id();
    tx::restore(glm, glm_mark);
    pass &= expect(glm.latent.size() == 6 && glm.latent.storage()->id() == latent_id && glm.keys_tail, __LINE__);
    glm.latent.append(mx::full({1, 4}, 2.0f, mx::bfloat16));
    pass &= expect(mx::sum(mx::astype(glm.latent.active(), mx::float32)).item<float>() == 8.0f, __LINE__);

    // PLE history and convolution tail.
    PleCache ple;
    ple.token_history = {1, 2};
    ple.conv_tail = Array(3.0f);
    const auto ple_mark = tx::capture(ple);
    ple.token_history = {5, 6};
    ple.conv_tail = Array(4.0f);
    tx::restore(ple, ple_mark);
    pass &= expect(ple.token_history == std::array<uint32_t, 2>{1, 2} && ple.conv_tail->item<float>() == 3.0f, __LINE__);

    std::cout << "structural " << (pass ? "ok" : "FAILED") << '\n';
    return pass;
}
}  // namespace

int main(int argc, char** argv) {
    vf::precision::Scope routing(vf::precision::testing::context_from_env());
    if (argc < 2) {
        std::cerr << "usage: native_session_transaction [--structural] [--qwen FIXTURE] "
                     "[--flash FIXTURE] [--qwen-synthetic] [--flash-synthetic] [--glm]\n";
        return 2;
    }
    try {
        bool pass = true;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--structural") {
                pass &= check_structural();
                vf::mx::set_default_device(vf::mx::Device::gpu);
            } else if (option == "--qwen" && i + 1 < argc) {
                pass &= check_qwen(load_fixture(argv[++i]));
            } else if (option == "--flash" && i + 1 < argc) {
                pass &= check_flash(load_fixture(argv[++i]));
            } else if (option == "--qwen-synthetic") {
                pass &= check_qwen(synthetic_attention(false, 256));
            } else if (option == "--flash-synthetic") {
                pass &= check_flash(synthetic_attention(true, attention_detail::hidden_size));
            } else if (option == "--glm") {
                pass &= check_glm();
            } else {
                std::cerr << "unknown option " << option << '\n';
                return 2;
            }
        }
        return pass ? 0 : 1;
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
