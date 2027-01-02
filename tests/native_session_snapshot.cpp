// Session snapshot export and import (GPU), on synthetic tensors at the real widths.
//
// For each model graph (Qwen3.8-27B dense GDN + GQA, Qwen4-35B-A3B GDN + QSA + PLE, GLM-5.3
// KDA + MLA) and with the MTP head off and on:
//   1. A reference session prefills N tokens in fixed chunks. At the start of its last
//      chunk (L tokens) it exports every 256-token block and the anchor.
//   2. A new session imports the blocks and the anchor. Exporting it again at L gives the
//      same bytes (the round trip keeps every bit of state).
//   3. The restored session prefills tokens [L, N) with the same chunk boundaries, then
//      decodes (or drafts and verifies with the MTP head). Every logit row, token and draft
//      equals the reference bit for bit.
// Records with a wrong version, from another layout or with a missing block are rejected,
// and the rejected session is left reset.
//
// c++ -std=c++20 -O2 -Inative -Itests -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp tests/native_session_snapshot.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Foundation \
//   -framework Metal -o target/native_session_snapshot
// target/native_session_snapshot [qwen27] [qwen4] [glm]   (no argument runs all three)

// The synthetic Qwen4 builders (and text.cpp) come from the batch MTP test and the GLM
// builders from the GLM batch MTP test. Their command-line drivers are renamed out of the way.
#define main flash_batch_mtp_main
#include "native_flash_batch_mtp.cpp"
#undef main
#define main glm_batch_mtp_main
#include "native_glm_batch_mtp.cpp"
#undef main

#include <string_view>

namespace snapshot_test {

using vf::Array;
char error[1024];

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check(int status, const std::string& what) {
    require(status == 0, what + ": " + error);
}

struct Snapshot {
    uint64_t length = 0;
    std::vector<std::vector<uint8_t>> blocks;
    std::vector<uint32_t> cells;
    std::vector<uint8_t> anchor;

    bool operator==(const Snapshot&) const = default;
};

bool collect(void* user, uint32_t kind, uint64_t end, const uint8_t* data, size_t size, uint32_t cells) {
    auto& snapshot = *static_cast<Snapshot*>(user);
    if (kind == 1) {
        snapshot.length = end;
        snapshot.anchor.assign(data, data + size);
    } else {
        snapshot.blocks.emplace_back(data, data + size);
        snapshot.cells.push_back(cells);
    }
    return true;
}

Snapshot capture(void* session, uint64_t length) {
    std::vector<uint64_t> ends;
    for (uint64_t end = 256; end <= length; end += 256) {
        ends.push_back(end);
    }
    Snapshot out;
    check(vf_text_session_snapshot_export(session, length, ends.data(), ends.size(), true, collect, &out,
                                          error, sizeof error), "export");
    require(out.length == length && out.blocks.size() == ends.size(), "export missed records");
    return out;
}

int restore(void* session, const Snapshot& snapshot) {
    void* importer = nullptr;
    int rc = vf_text_session_snapshot_begin(session, snapshot.length, snapshot.anchor.data(),
                                            snapshot.anchor.size(), 0, nullptr, nullptr, nullptr,
                                            &importer, error, sizeof error);
    if (rc != 0) return rc;
    for (size_t i = 0; i < snapshot.blocks.size(); ++i) {
        rc = vf_text_session_snapshot_block(importer, i, snapshot.blocks[i].data(),
                                            snapshot.blocks[i].size(), error, sizeof error);
        if (rc != 0) {
            vf_text_session_snapshot_abort(importer);
            return rc;
        }
    }
    return vf_text_session_snapshot_finish(importer, nullptr, error, sizeof error);
}

struct ColdSnapshot {
    const Snapshot& snapshot;
    bool readable;

    static bool fault(void* context, const vf::qsa_paged::CellRequest* requests, size_t count,
                      uint8_t* const* outputs) {
        const auto& source = *static_cast<const ColdSnapshot*>(context);
        if (!source.readable) return false;
        constexpr size_t bytes = vf::qsa_paged::cell_bytes;
        for (size_t i = 0; i < count; ++i) {
            const auto [block, cell] = requests[i];
            if (block >= source.snapshot.blocks.size() || cell >= source.snapshot.cells[block]) return false;
            const auto& record = source.snapshot.blocks[block];
            const size_t offset = record.size() - (source.snapshot.cells[block] - cell) * bytes;
            std::memcpy(outputs[i], record.data() + offset, bytes);
        }
        return true;
    }

    static void drop(void* context) { delete static_cast<ColdSnapshot*>(context); }
};

int restore_paged(void* session, const Snapshot& snapshot, bool readable = true) {
    void* importer = nullptr;
    int rc = vf_text_session_snapshot_begin(session, snapshot.length, snapshot.anchor.data(),
                                            snapshot.anchor.size(), 3, ColdSnapshot::fault,
                                            new ColdSnapshot{snapshot, readable}, ColdSnapshot::drop,
                                            &importer, error, sizeof error);
    if (rc != 0) return rc;
    for (size_t i = 0; i < snapshot.blocks.size(); ++i) {
        const size_t hot = snapshot.blocks[i].size() - snapshot.cells[i] * vf::qsa_paged::cell_bytes;
        rc = vf_text_session_snapshot_block(importer, i, snapshot.blocks[i].data(), hot, error, sizeof error);
        if (rc != 0) {
            vf_text_session_snapshot_abort(importer);
            return rc;
        }
    }
    return vf_text_session_snapshot_finish(importer, nullptr, error, sizeof error);
}

std::vector<int32_t> positions(int first, int count) {
    std::vector<int32_t> out;
    for (int p = first; p < first + count; ++p) {
        out.insert(out.end(), {p, p, p});
    }
    return out;
}

// One model graph under test.
struct Graph {
    std::string name;
    void* model;
    size_t vocab;
    int chunk;
    std::vector<uint32_t> prompt;
    std::function<void*()> session;
    // Decode `token` at `position`, write its logits and return the greedy next token.
    std::function<uint32_t(void*, uint32_t, int, std::vector<float>&)> decode;
    // Draft after `token`, verify [token, draft] at `position` and return the committed tokens,
    // their count and the next draft (plus verify logits when the graph reads them).
    std::function<std::vector<uint32_t>(void*, uint32_t, int, std::vector<float>&)> speculate;
};

struct Trace {
    std::vector<std::vector<float>> logits;
    std::vector<uint32_t> tokens;
};

// Prefill [start, N) in chunks on absolute boundaries. When `anchor` > 0 export at its start.
Trace run(const Graph& g, void* session, int start, int anchor, Snapshot* snapshot, bool mtp,
          int grow_to = 0) {
    Trace trace;
    const int n = static_cast<int>(g.prompt.size());
    std::vector<float> logits(g.vocab);
    uint32_t token = 0;
    for (int first = start; first < n; first += g.chunk) {
        if (first == anchor && snapshot) {
            *snapshot = capture(session, static_cast<uint64_t>(anchor));
        }
        const int count = std::min(g.chunk, n - first);
        const bool last = first + count == n;
        const auto pos = positions(first, count);
        check(vf_text_forward_p(session, g.prompt.data() + first, pos.data(), count, nullptr, 0,
                                last ? logits.data() : nullptr, g.vocab, last ? &token : nullptr,
                                vf::precision::exact, 0, nullptr, error, sizeof error), g.name + " prefill");
    }
    trace.logits.push_back(logits);
    trace.tokens.push_back(token);
    if (mtp) {
        if (grow_to) {
            check(vf_text_session_set_context_limit(session, grow_to, n, error, sizeof error), g.name + " growth");
        }
        std::vector<float> verify(2 * g.vocab);
        const auto step = g.speculate(session, token, n, verify);
        trace.tokens.insert(trace.tokens.end(), step.begin(), step.end());
        trace.logits.push_back(verify);
        return trace;
    }
    for (int step = 0; step < 4; ++step) {
        if (grow_to && step == 1) {
            check(vf_text_session_set_context_limit(session, grow_to, n + step, error, sizeof error),
                  g.name + " growth");
        }
        token = g.decode(session, token, n + step, logits);
        trace.logits.push_back(logits);
        trace.tokens.push_back(token);
    }
    return trace;
}

void same(const Trace& restored, const Trace& reference, const std::string& label) {
    require(restored.tokens == reference.tokens, label + ": tokens differ");
    require(restored.logits.size() == reference.logits.size(), label + ": readout count differs");
    for (size_t i = 0; i < reference.logits.size(); ++i) {
        require(std::memcmp(restored.logits[i].data(), reference.logits[i].data(),
                            reference.logits[i].size() * sizeof(float)) == 0,
                label + ": logits row " + std::to_string(i) + " differs");
    }
}

void enable_mtp(void* session, bool mtp) {
    if (mtp) {
        check(vf_text_mtp_enable(session, error, sizeof error), "mtp enable");
    }
}

struct CheckCapacity {
    int limit;

    void rows(vf::snapshot::Rows rows) {
        if (rows.storage) {
            require(rows.storage->shape(rows.axis) <= 1 + (limit - 1) / rows.map.stride,
                    "restored KV capacity exceeds the lease");
        }
    }
    void state(std::optional<Array>&) {}
    void value(int64_t&) {}
};

void test(const Graph& g, const Graph* other) {
    const int n = static_cast<int>(g.prompt.size());
    const int anchor = (n - 1) / g.chunk * g.chunk;
    require(anchor > 0 && anchor % 256 == 0, "the prompt needs a 256-aligned anchor");
    std::optional<Snapshot> kept[2];
    for (const bool mtp : {false, true}) {
        const std::string label = g.name + (mtp ? " mtp" : " plain");
        void* reference = g.session();
        enable_mtp(reference, mtp);
        Snapshot snapshot;
        const auto expected = run(g, reference, 0, anchor, &snapshot, mtp);
        vf_text_session_free(reference);

        void* restored = g.session();
        enable_mtp(restored, mtp);
        check(restore(restored, snapshot), label + " import");
        require(capture(restored, anchor) == snapshot, label + ": the re-exported snapshot differs");
        const auto actual = run(g, restored, anchor, -1, nullptr, mtp);
        same(actual, expected, label);

        if (snapshot.cells.front() != 0) {
            void* paged = g.session();
            enable_mtp(paged, mtp);
            check(restore_paged(paged, snapshot), label + " paged import");
            require(capture(paged, anchor) == snapshot, label + ": paged export differs");
            same(run(g, paged, anchor, -1, nullptr, mtp), expected, label + " paged");

            check(restore_paged(paged, snapshot, false), label + " failed-read import");
            const auto pos = positions(anchor, 1);
            const int status = vf_text_forward_p(paged, g.prompt.data() + anchor, pos.data(), 1, nullptr, 0,
                                                 nullptr, g.vocab, nullptr, vf::precision::exact, 0, nullptr,
                                                 error, sizeof error);
            require(status == -3 && std::string_view(error) == "QSA cold cell read failed",
                    label + ": a failed cold read did not reach the caller");
            check(vf_text_session_reset(paged, error, sizeof error), label + " reset after failed read");
            same(run(g, paged, 0, -1, nullptr, mtp), expected, label + " after a failed read");
            vf_text_session_free(paged);
        }

        void* leased = nullptr;
        check(vf_text_session_new_bounded(g.model, n + 1, &leased, error, sizeof error), label + " leased session");
        check(vf_text_session_set_context_limit(leased, n + 1, 0, error, sizeof error), label + " initial lease");
        enable_mtp(leased, mtp);
        check(restore(leased, snapshot), label + " leased import");
        CheckCapacity capacity{n + 1};
        vf::snapshot::walk(capacity, *static_cast<vf::Session*>(leased));
        require(capture(leased, anchor).blocks == snapshot.blocks, label + " restored rows differ");
        same(run(g, leased, anchor, -1, nullptr, mtp, n + 8), expected, label + " leased restore and growth");
        vf_text_session_free(leased);
        std::printf("%s: %d tokens restored at %d, %zu blocks (%zu bytes) + anchor (%zu bytes), "
                    "%zu readouts equal\n", label.c_str(), n, anchor, snapshot.blocks.size(),
                    snapshot.blocks.size() * snapshot.blocks[0].size(), snapshot.anchor.size(),
                    expected.logits.size());

        // Rejections leave a reset session that still prefills from zero.
        auto broken = snapshot;
        broken.anchor[4] ^= 1;
        require(restore(restored, broken) != 0, label + ": a wrong anchor version was accepted");
        broken = snapshot;
        broken.blocks.pop_back();
        require(restore(restored, broken) != 0, label + ": a missing block was accepted");
        broken = snapshot;
        std::swap(broken.blocks[0], broken.blocks[1]);
        require(restore(restored, broken) != 0, label + ": blocks out of order were accepted");
        same(run(g, restored, 0, -1, nullptr, mtp), expected, label + " after rejection");
        vf_text_session_free(restored);
        kept[mtp] = std::move(snapshot);
    }
    // The MTP head is part of the layout: a snapshot with it does not fit a session without it.
    void* plain = g.session();
    require(restore(plain, *kept[1]) != 0, g.name + ": an MTP snapshot fit a plain session");
    vf_text_session_free(plain);
    if (other) {
        void* foreign = other->session();
        require(restore(foreign, *kept[0]) != 0, g.name + ": a snapshot fit another model");
        vf_text_session_free(foreign);
    }
}

// ---------------------------------------------------------------------------------------
// Qwen3.8-27B: one GDN layer and one full-attention layer at the real widths.

constexpr int qwen27_vocab = 1024;
constexpr int qwen27_hidden = vf::qwen35::hidden_size;

struct Qwen27 {
    vf::Model model{false, true};
    uint64_t seed = 13;

    Array uniform(const mx::Shape& shape, float bound) {
        return mx::astype(mx::random::uniform(Array(-bound), Array(bound), shape, mx::float32,
                                             mx::random::key(seed++)), mx::bfloat16);
    }
    void tensor(const std::string& name, Array value) { model.weights.tensors.emplace(name, std::move(value)); }
    void gamma(const std::string& name, int size) { tensor(name, uniform({size}, 0.2f) + Array(1.0f, mx::bfloat16)); }
    void quant(const std::string& name, int out, int in, float gain = 1.0f) {
        constexpr int bits = 4;
        constexpr int group = 64;
        const float levels = static_cast<float>((1 << bits) - 1);
        const float scale = gain * std::sqrt(12.0f / in) / levels;
        auto scales = uniform({out, in / group}, 0.4f * scale) + Array(scale, mx::bfloat16);
        tensor(name + ".weight", mx::view(mx::random::bits({out, in * bits / 32}, 4, mx::random::key(seed++)),
                                          mx::uint32));
        tensor(name + ".scales", scales);
        tensor(name + ".biases", scales * Array(-0.5f * levels, mx::bfloat16));
        model.weights.overrides.emplace(name, vf::Quant{group, bits});
    }
    void block(const std::string& prefix, bool linear) {
        constexpr int intermediate = 1024;
        gamma(prefix + ".input_layernorm.weight", qwen27_hidden);
        gamma(prefix + ".post_attention_layernorm.weight", qwen27_hidden);
        quant(prefix + ".mlp.gate_proj", intermediate, qwen27_hidden);
        quant(prefix + ".mlp.up_proj", intermediate, qwen27_hidden);
        quant(prefix + ".mlp.down_proj", qwen27_hidden, intermediate, 0.5f);
        if (linear) {
            const auto name = prefix + ".linear_attn";
            constexpr int channels = (2 * 16 + 48) * 128;
            quant(name + ".in_proj_qkv", channels, qwen27_hidden);
            quant(name + ".in_proj_z", 48 * 128, qwen27_hidden);
            quant(name + ".in_proj_a", 48, qwen27_hidden);
            quant(name + ".in_proj_b", 48, qwen27_hidden);
            quant(name + ".out_proj", qwen27_hidden, 48 * 128, 0.5f);
            tensor(name + ".conv1d.weight", uniform({channels, 4, 1}, 0.4f));
            tensor(name + ".A_log", uniform({48}, 0.8f));
            tensor(name + ".dt_bias", uniform({48}, 0.4f));
            gamma(name + ".norm.weight", 128);
        } else {
            const auto name = prefix + ".self_attn";
            quant(name + ".q_proj", 2 * vf::qwen35::query_width, qwen27_hidden);
            quant(name + ".k_proj", 4 * 256, qwen27_hidden);
            quant(name + ".v_proj", 4 * 256, qwen27_hidden);
            quant(name + ".o_proj", qwen27_hidden, vf::qwen35::query_width, 0.5f);
            gamma(name + ".q_norm.weight", 256);
            gamma(name + ".k_norm.weight", 256);
        }
    }

    Qwen27() {
        model.eos = qwen27_vocab - 1;
        model.mtp_requested = true;
        model.weights.pair_exact_four = true;
        quant("language_model.model.embed_tokens", qwen27_vocab, qwen27_hidden, 8.0f);
        quant("language_model.lm_head", qwen27_vocab, qwen27_hidden, 4.0f);
        gamma(vf::qwen35::norm_name, qwen27_hidden);
        for (int i = 0; i < 2; ++i) {
            auto prefix = "language_model.model.layers." + std::to_string(i);
            block(prefix, i == 0);
            model.layers.push_back({std::move(prefix), i == 0, false});
        }
        const std::string mtp = "language_model.mtp";
        gamma(mtp + ".norm.weight", qwen27_hidden);
        gamma(mtp + ".pre_fc_norm_embedding.weight", qwen27_hidden);
        gamma(mtp + ".pre_fc_norm_hidden.weight", qwen27_hidden);
        tensor(mtp + ".fc.weight", uniform({qwen27_hidden, 2 * qwen27_hidden}, std::sqrt(3.0f / (2 * qwen27_hidden))));
        block(mtp + ".layers.0", false);
        std::vector<Array> roots;
        for (const auto& [name, value] : model.weights.tensors) {
            roots.push_back(value);
        }
        mx::eval(std::move(roots));
    }
};

uint32_t text_decode(void* session, uint32_t token, int position, std::vector<float>& logits) {
    uint32_t next = 0;
    const auto pos = positions(position, 1);
    check(vf_text_decode_p(session, &token, pos.data(), 1, nullptr, 0, logits.data(), logits.size(), &next,
                           vf::precision::exact, nullptr, error, sizeof error), "decode");
    return next;
}

std::vector<uint32_t> text_speculate(void* session, uint32_t token, int position, std::vector<float>& logits) {
    uint32_t draft = 0;
    check(vf_text_mtp_draft(session, token, &draft, error, sizeof error), "draft");
    vf::MtpStep step{};
    check(vf_text_verify_mtp2(session, token, draft, position, 2, &step, logits.data(), logits.size() / 2, 0, nullptr,
                              error, sizeof error), "verify");
    return {draft, step.tokens[0], step.tokens[1], step.count, step.draft};
}

std::vector<uint32_t> random_prompt(int length, uint32_t vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids(length);
    for (auto& id : ids) {
        id = rng() % vocab;
    }
    return ids;
}

// ---------------------------------------------------------------------------------------
// GLM-5.3: the 45-layer KDA + MLA trunk and the NextN head, with shared synthetic tensors.

constexpr uint32_t glm_eos = vf::glm53::vocabulary - 1;

void* glm_model() {
    auto synthetic = build_synthetic_model();
    void* handle = nullptr;
    check(vf_glm_model_new(64, 4, 0, &handle, error, sizeof error), "GLM model");
    auto& model = *static_cast<vf::Model*>(handle);
    model.weights = std::move(synthetic.weights);
    std::mt19937 rng(20261206u);
    add_q_proj(model.weights, rng, std::string(vf::glm53::trunk) + "embed_tokens", vf::glm53::vocabulary,
               vf::glm53::hidden, 4, 64);
    model.glm->experts_ready = synthetic.trunk.experts_ready;
    check(vf_text_mtp_request(handle, error, sizeof error), "GLM NextN request");
    check(vf_glm_mtp_set_eos(handle, &glm_eos, 1, error, sizeof error), "GLM NextN EOS");
    check(vf_text_model_check(handle, error, sizeof error), "GLM model check");
    return handle;
}

uint32_t glm_decode(void* session, uint32_t token, int, std::vector<float>& logits) {
    uint32_t next = 0;
    check(vf_glm_decode_p(session, token, logits.data(), logits.size(), &next, 0, 1,
                          vf::precision::exact, nullptr, error, sizeof error),
          "GLM decode");
    return next;
}

std::vector<uint32_t> glm_speculate(void* session, uint32_t token, int position, std::vector<float>&) {
    uint32_t draft = 0;
    check(vf_glm_mtp_draft_p(session, token, &draft, 0, 1, error, sizeof error), "GLM draft");
    vf::MtpStep step{};
    check(vf_glm_verify_mtp2_p(session, token, draft, position, &step, 0, 1, error, sizeof error), "GLM verify");
    return {draft, step.tokens[0], step.tokens[1], step.count, step.draft};
}

// ---------------------------------------------------------------------------------------
// Bailing V3 (Ling-3.2): KDA + paged latent MLA (BF16 and Q8_0) + NextN MTP.

vf::bailing::LinearWeight bailing_rand_linear(int out_dim, int in_dim, std::mt19937& rng, float scale = 0.08f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim));
    for (float& v : buf) v = dist(rng);
    return vf::bailing::LinearWeight::make_dense(
        mx::astype(Array(buf.data(), {out_dim, in_dim}, mx::float32), mx::bfloat16));
}

Array bailing_rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.08f) {
    size_t count = 1;
    for (int d : shape) count *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (float& v : buf) v = dist(rng);
    return mx::astype(Array(buf.data(), shape, mx::float32), mx::bfloat16);
}

Array bailing_ones_bf16(const mx::Shape& shape) {
    return mx::ones(shape, mx::bfloat16);
}

vf::bailing::MlaLayerWeights bailing_rand_mla(const vf::bailing::BailingV3Config& cfg, std::mt19937& rng) {
    vf::bailing::MlaLayerWeights m;
    const int d = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.qk_head_dim();
    m.q_proj = bailing_rand_linear(q_dim, d, rng);
    m.kv_a_proj_with_mqa = bailing_rand_linear(cfg.latent_dim(), d, rng);
    m.kv_a_layernorm = bailing_ones_bf16({cfg.kv_lora_rank});
    m.kv_b_proj = bailing_rand_linear(cfg.num_heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank, rng);
    m.g_proj = bailing_rand_linear(cfg.num_heads, d, rng);
    m.dense = bailing_rand_linear(d, cfg.num_heads * cfg.v_head_dim, rng);
    return m;
}

vf::bailing::KdaLayerWeights bailing_rand_kda(const vf::bailing::BailingV3Config& cfg, std::mt19937& rng) {
    vf::bailing::KdaLayerWeights k;
    const int d = cfg.hidden_size;
    const int kd = cfg.kda_proj_dim();
    k.q_proj = bailing_rand_linear(kd, d, rng);
    k.k_proj = bailing_rand_linear(kd, d, rng);
    k.v_proj = bailing_rand_linear(kd, d, rng);
    k.f_proj = bailing_rand_linear(kd, d, rng);
    k.g_proj = bailing_rand_linear(kd, d, rng);
    k.b_proj = bailing_rand_linear(cfg.num_heads, d, rng);
    k.o_proj = bailing_rand_linear(d, kd, rng);
    k.q_conv1d = bailing_rand_bf16({kd, 1, cfg.short_conv_kernel_size}, rng, 0.2f);
    k.k_conv1d = bailing_rand_bf16({kd, 1, cfg.short_conv_kernel_size}, rng, 0.2f);
    k.v_conv1d = bailing_rand_bf16({kd, 1, cfg.short_conv_kernel_size}, rng, 0.2f);
    k.a_log = mx::full({cfg.num_heads}, -1.5f, mx::float32);
    k.dt_bias = mx::zeros({kd}, mx::float32);
    k.o_norm = bailing_ones_bf16({cfg.head_dim});
    return k;
}

vf::bailing::DenseMlpWeights bailing_rand_dense_mlp(int d, int inter, std::mt19937& rng) {
    vf::bailing::DenseMlpWeights m;
    m.gate_proj = bailing_rand_linear(inter, d, rng);
    m.up_proj = bailing_rand_linear(inter, d, rng);
    m.down_proj = bailing_rand_linear(d, inter, rng);
    return m;
}

vf::bailing::MoeLayerWeights bailing_rand_moe(const vf::bailing::BailingV3Config& cfg, std::mt19937& rng) {
    vf::bailing::MoeLayerWeights m;
    const int d = cfg.hidden_size;
    const int inter = cfg.moe_inter_size;
    const int e = cfg.num_experts;
    m.gate = bailing_rand_linear(e, d, rng, 0.2f);
    m.expert_bias = mx::zeros({e}, mx::float32);
    auto [gw, gs] = vf::bailing::quantize_fp8_block_128_3d(mx::astype(bailing_rand_bf16({e, inter, d}, rng), mx::float32));
    auto [uw, us] = vf::bailing::quantize_fp8_block_128_3d(mx::astype(bailing_rand_bf16({e, inter, d}, rng), mx::float32));
    auto [dw, ds] = vf::bailing::quantize_fp8_block_128_3d(mx::astype(bailing_rand_bf16({e, d, inter}, rng), mx::float32));
    m.gate_bank = vf::bailing::ExpertBank3D::make_fp8_block(gw, gs);
    m.up_bank = vf::bailing::ExpertBank3D::make_fp8_block(uw, us);
    m.down_bank = vf::bailing::ExpertBank3D::make_fp8_block(dw, ds);
    m.shared_gate = bailing_rand_linear(inter, d, rng);
    m.shared_up = bailing_rand_linear(inter, d, rng);
    m.shared_down = bailing_rand_linear(d, inter, rng);
    return m;
}

std::unique_ptr<vf::Model> make_bailing_model(vf::bailing::LatentKvMode kv_mode, uint32_t seed) {
    auto cfg = vf::bailing::BailingV3Config::mini_air();
    cfg.kv_page_rows = 256;  // Exercise cross-page MTP boundary (row 255 -> page 1) at small lengths.
    std::mt19937 rng(seed);
    vf::bailing::BailingModel bm(cfg);
    bm.word_embeddings = bailing_rand_bf16({cfg.vocab_size, cfg.hidden_size}, rng, 0.2f);
    bm.final_norm = bailing_ones_bf16({cfg.hidden_size});
    bm.lm_head = bailing_rand_linear(cfg.vocab_size, cfg.hidden_size, rng, 0.1f);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = bm.layers[static_cast<size_t>(l)];
        lw.input_layernorm = bailing_ones_bf16({cfg.hidden_size});
        lw.post_attention_layernorm = bailing_ones_bf16({cfg.hidden_size});
        if (cfg.is_mla_layer(l)) lw.mla = bailing_rand_mla(cfg, rng);
        else lw.kda = bailing_rand_kda(cfg, rng);
        if (cfg.is_moe_layer(l)) lw.moe = bailing_rand_moe(cfg, rng);
        else lw.dense_mlp = bailing_rand_dense_mlp(cfg.hidden_size, cfg.dense_inter_size, rng);
    }
    vf::bailing::MtpLayerWeights mtp;
    mtp.enorm = bailing_ones_bf16({cfg.hidden_size});
    mtp.hnorm = bailing_ones_bf16({cfg.hidden_size});
    mtp.final_layernorm = bailing_ones_bf16({cfg.hidden_size});
    mtp.eh_proj = bailing_rand_linear(cfg.hidden_size, 2 * cfg.hidden_size, rng);
    mtp.input_layernorm = bailing_ones_bf16({cfg.hidden_size});
    mtp.post_attention_layernorm = bailing_ones_bf16({cfg.hidden_size});
    mtp.mla = bailing_rand_mla(cfg, rng);
    mtp.moe = bailing_rand_moe(cfg, rng);
    bm.mtp = std::move(mtp);
    bm.validate();

    auto model = std::make_unique<vf::Model>(false, false);
    model->max_context = static_cast<size_t>(cfg.max_position_embeddings);
    model->bailing_kv_mode = kv_mode;
    model->bailing_identity = vf::bailing::compute_identity(bm, kv_mode);
    model->bailing = std::move(bm);
    model->bailing_finished = true;
    return model;
}

void test_bailing() {
    mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    for (auto kv_mode : {vf::bailing::LatentKvMode::bf16, vf::bailing::LatentKvMode::q8_0}) {
        auto model = make_bailing_model(kv_mode, 20261213u);
        auto other = make_bailing_model(kv_mode, 20261299u);
        const auto& cfg = model->bailing->config;
        const auto prompt = random_prompt(600, static_cast<uint32_t>(cfg.vocab_size), 42u);
        const uint64_t snap_len = 512;

        for (bool mtp : {false, true}) {
            void* ref = nullptr;
            void* fresh = nullptr;
            check(vf_text_session_new_bounded(model.get(), 1024, &ref, error, sizeof error), "bailing ref session");
            check(vf_text_session_new_bounded(model.get(), 1024, &fresh, error, sizeof error), "bailing fresh session");
            auto& ref_s = *static_cast<vf::Session*>(ref);
            auto& fresh_s = *static_cast<vf::Session*>(fresh);
            ref_s.bailing->mtp_enabled = mtp;
            fresh_s.bailing->mtp_enabled = mtp;

            // Prefill [0, 512) in two 256-token chunks and export snapshot.
            std::vector<int32_t> i32_prompt(prompt.begin(), prompt.end());
            vf::bailing::forward_prefill(*model->bailing, *ref_s.bailing, {i32_prompt.data(), 256}, vf::precision::exact);
            vf::bailing::forward_prefill(*model->bailing, *ref_s.bailing, {i32_prompt.data() + 256, 256}, vf::precision::exact);
            const Snapshot snap = capture(ref, snap_len);
            require(snap.blocks[0].size() >= 4 && snap.blocks[0][0] == 'B' && snap.blocks[0][1] == 'L' &&
                        snap.blocks[0][2] == 'B' && snap.blocks[0][3] == '2',
                    "bailing block must emit BLB2 magic");
            require(snap.anchor.size() >= 4 && snap.anchor[0] == 'B' && snap.anchor[1] == 'L' &&
                        snap.anchor[2] == 'A' && snap.anchor[3] == '2',
                    "bailing anchor must emit BLA2 magic");

            // L1: want_readout = false must produce byte-identical blocks and anchor.
            void* noread = nullptr;
            check(vf_text_session_new_bounded(model.get(), 1024, &noread, error, sizeof error), "bailing noread");
            auto& noread_s = *static_cast<vf::Session*>(noread);
            noread_s.bailing->mtp_enabled = mtp;
            Array skip0 = vf::bailing::forward_prefill(
                *model->bailing, *noread_s.bailing, {i32_prompt.data(), 256}, vf::precision::exact, false, false);
            Array skip1 = vf::bailing::forward_prefill(
                *model->bailing, *noread_s.bailing, {i32_prompt.data() + 256, 256}, vf::precision::exact, false, false);
            require(skip0.shape(0) == 0 && skip1.shape(0) == 0, "bailing want_readout=false must return 0 rows");
            require(capture(noread, snap_len) == snap,
                    "bailing want_readout=false snapshot must match want_readout=true byte-for-byte");
            vf_text_session_free(noread);

            // Legacy VFA3/VFB3 magic must be rejected (breaking upgrade to BLA2/BLB2).
            Snapshot legacy_anchor = snap;
            legacy_anchor.anchor[0] = 'V';
            legacy_anchor.anchor[1] = 'F';
            legacy_anchor.anchor[2] = 'A';
            legacy_anchor.anchor[3] = '3';
            require(restore(fresh, legacy_anchor) != 0, "bailing must reject legacy VFA3 anchor magic");
            Snapshot legacy_block = snap;
            legacy_block.blocks[0][0] = 'V';
            legacy_block.blocks[0][1] = 'F';
            legacy_block.blocks[0][2] = 'B';
            legacy_block.blocks[0][3] = '3';
            require(restore(fresh, legacy_block) != 0, "bailing must reject legacy VFB3 block magic");

            // Restore into fresh session and verify bit-exact re-export.
            check(restore(fresh, snap), "bailing restore");
            require(capture(fresh, snap_len) == snap, "bailing re-export bytes differ");

            // Continue prefill [512, 600) on both and compare final logits bit-for-bit.
            Array ref_logits = vf::bailing::forward_prefill(
                *model->bailing, *ref_s.bailing, {i32_prompt.data() + snap_len, prompt.size() - snap_len},
                vf::precision::exact);
            Array got_logits = vf::bailing::forward_prefill(
                *model->bailing, *fresh_s.bailing, {i32_prompt.data() + snap_len, prompt.size() - snap_len},
                vf::precision::exact);
            mx::eval({ref_logits, got_logits});
            require(mx::array_equal(mx::view(ref_logits, mx::uint32), mx::view(got_logits, mx::uint32)).item<bool>(),
                    "bailing post-restore prefill logits differ");

            int32_t tok = mx::argmax(ref_logits, -1).item<int32_t>();
            if (mtp) {
                // Verify immediate NextN draft + verify parity after restore.
                auto d_ref = vf::bailing::forward_mtp_draft(
                    *model->bailing, *ref_s.bailing, ref_s.bailing->last_hidden(), tok,
                    ref_s.bailing->position() - 1, vf::precision::exact);
                auto d_got = vf::bailing::forward_mtp_draft(
                    *model->bailing, *fresh_s.bailing, fresh_s.bailing->last_hidden(), tok,
                    fresh_s.bailing->position() - 1, vf::precision::exact);
                require(d_ref.draft_token == d_got.draft_token, "bailing NextN draft token differs");

                int32_t pair[2] = {tok, d_ref.draft_token};
                auto v_ref = vf::bailing::forward_mtp_verify(*model->bailing, *ref_s.bailing, pair, vf::precision::exact);
                auto v_got = vf::bailing::forward_mtp_verify(*model->bailing, *fresh_s.bailing, pair, vf::precision::exact);
                require(v_ref.emitted == v_got.emitted && v_ref.accepted_drafts == v_got.accepted_drafts,
                        "bailing NextN verify result differs");
            } else {
                std::vector<vf::bailing::BailingSession*> r_vec{&*ref_s.bailing};
                std::vector<vf::bailing::BailingSession*> f_vec{&*fresh_s.bailing};
                Array dl_ref = vf::bailing::forward_decode_batch(*model->bailing, r_vec, {&tok, 1}, vf::precision::exact);
                Array dl_got = vf::bailing::forward_decode_batch(*model->bailing, f_vec, {&tok, 1}, vf::precision::exact);
                mx::eval({dl_ref, dl_got});
                require(mx::array_equal(mx::view(dl_ref, mx::uint32), mx::view(dl_got, mx::uint32)).item<bool>(),
                        "bailing post-restore decode logits differ");
            }

            // Rejection checks: wrong mtp_enabled, wrong weights, duplicate begin, mid-stream abort.
            void* wrong_mtp = nullptr;
            check(vf_text_session_new_bounded(model.get(), 1024, &wrong_mtp, error, sizeof error), "wrong mtp session");
            static_cast<vf::Session*>(wrong_mtp)->bailing->mtp_enabled = !mtp;
            require(restore(wrong_mtp, snap) != 0, "bailing must reject mismatched mtp_enabled");
            vf_text_session_free(wrong_mtp);

            void* wrong_model = nullptr;
            check(vf_text_session_new_bounded(other.get(), 1024, &wrong_model, error, sizeof error), "wrong model session");
            static_cast<vf::Session*>(wrong_model)->bailing->mtp_enabled = mtp;
            require(restore(wrong_model, snap) != 0, "bailing must reject mismatched weight identity");
            vf_text_session_free(wrong_model);

            // Duplicate begin + abort cleanup.
            void* imp1 = nullptr;
            void* imp2 = nullptr;
            check(vf_text_session_snapshot_begin(fresh, snap.length, snap.anchor.data(), snap.anchor.size(),
                                                 0, nullptr, nullptr, nullptr, &imp1, error, sizeof error),
                  "bailing begin 1");
            require(vf_text_session_snapshot_begin(fresh, snap.length, snap.anchor.data(), snap.anchor.size(),
                                                   0, nullptr, nullptr, nullptr, &imp2, error, sizeof error) != 0,
                    "bailing must reject duplicate active snapshot begin");
            vf_text_session_snapshot_abort(imp1);
            require(fresh_s.bailing->position() == 0, "abort must reset bailing session");
            check(restore(fresh, snap), "bailing restore after abort");

            // Corrupted block checksum rejected.
            Snapshot bad = snap;
            bad.blocks[0][16] ^= 0xff;
            require(restore(fresh, bad) != 0, "bailing must reject corrupted block");

            vf_text_session_free(fresh);
            vf_text_session_free(ref);
        }

        // Non-256-aligned tail test (snap_len = 300) with kv_page_rows = 512 (multi-block page + tail).
        auto tail_model = make_bailing_model(kv_mode, 20261277u);
        tail_model->bailing->config.kv_page_rows = 512;
        tail_model->bailing_identity = vf::bailing::compute_identity(*tail_model->bailing, kv_mode);
        const auto tail_prompt = random_prompt(340, static_cast<uint32_t>(tail_model->bailing->config.vocab_size), 99u);
        std::vector<int32_t> i32_tail(tail_prompt.begin(), tail_prompt.end());
        void* tref = nullptr;
        void* tfresh = nullptr;
        check(vf_text_session_new_bounded(tail_model.get(), 1024, &tref, error, sizeof error), "tail ref");
        check(vf_text_session_new_bounded(tail_model.get(), 1024, &tfresh, error, sizeof error), "tail fresh");
        auto& tref_s = *static_cast<vf::Session*>(tref);
        auto& tfresh_s = *static_cast<vf::Session*>(tfresh);
        tref_s.bailing->mtp_enabled = true;
        tfresh_s.bailing->mtp_enabled = true;
        vf::bailing::forward_prefill(*tail_model->bailing, *tref_s.bailing, {i32_tail.data(), 300}, vf::precision::exact);
        const Snapshot tsnap = capture(tref, 300);
        require(tsnap.blocks.size() == 1, "expected 1 full block for 300-token tail snapshot");
        check(restore(tfresh, tsnap), "bailing tail restore");
        require(capture(tfresh, 300) == tsnap, "bailing tail re-export differs");
        Array tl_ref = vf::bailing::forward_prefill(
            *tail_model->bailing, *tref_s.bailing, {i32_tail.data() + 300, 40}, vf::precision::exact);
        Array tl_got = vf::bailing::forward_prefill(
            *tail_model->bailing, *tfresh_s.bailing, {i32_tail.data() + 300, 40}, vf::precision::exact);
        mx::eval({tl_ref, tl_got});
        require(mx::array_equal(mx::view(tl_ref, mx::uint32), mx::view(tl_got, mx::uint32)).item<bool>(),
                "bailing tail post-restore logits differ");
        vf_text_session_free(tfresh);
        vf_text_session_free(tref);

        // G1: async_eval in-flight page export matches evaluated export byte-for-byte.
        {
            vf::bailing::PagedLatentKvPool eval_pool(
                tail_model->bailing->config.kv_lora_rank,
                tail_model->bailing->config.qk_rope_dim,
                64, 512, kv_mode);
            vf::bailing::PagedLatentKvPool lazy_pool(
                tail_model->bailing->config.kv_lora_rank,
                tail_model->bailing->config.qk_rope_dim,
                64, 512, kv_mode);
            Array c_kv = mx::astype(
                mx::reshape(mx::arange(0, 150 * tail_model->bailing->config.kv_lora_rank, mx::float32),
                            {150, tail_model->bailing->config.kv_lora_rank}) * 0.001f,
                mx::bfloat16);
            Array k_pe = mx::astype(
                mx::reshape(mx::arange(0, 150 * tail_model->bailing->config.qk_rope_dim, mx::float32),
                            {150, tail_model->bailing->config.qk_rope_dim}) * -0.002f,
                mx::bfloat16);
            mx::eval({c_kv, k_pe});
            eval_pool.append(c_kv, k_pe);
            std::vector<Array> eval_roots;
            eval_pool.retain_append_roots(0, eval_roots);
            mx::eval(eval_roots);

            lazy_pool.append(c_kv + Array(0.0f, mx::bfloat16), k_pe + Array(0.0f, mx::bfloat16));
            std::vector<Array> lazy_roots;
            lazy_pool.retain_append_roots(0, lazy_roots);
            mx::async_eval(lazy_roots);

            vf::bailing::snap_detail::Writer w_eval;
            vf::bailing::snap_detail::Writer w_lazy;
            eval_pool.copy_raw_rows_into(13, 120, w_eval);
            lazy_pool.copy_raw_rows_into(13, 120, w_lazy);
            require(w_eval.finish() == w_lazy.finish(),
                    "bailing async_eval cross-page copy_raw_rows_into must match evaluated bytes");
        }

        // L4: MTP enabled with length crossing the 4096-row page boundary (trunk=4352, MTP=4351).
        {
            auto cross_model = make_bailing_model(kv_mode, 20261288u);
            cross_model->bailing->config.kv_page_rows = 4096;
            cross_model->bailing->config.max_position_embeddings = 8192;
            cross_model->bailing_identity = vf::bailing::compute_identity(*cross_model->bailing, kv_mode);
            const int cross_snap = 4352;  // 17 * 256: crosses 4096 page boundary on both trunk and MTP (-1).
            const int cross_cont = 16;
            const auto cross_prompt = random_prompt(
                static_cast<size_t>(cross_snap + cross_cont),
                static_cast<uint32_t>(cross_model->bailing->config.vocab_size), 123u);
            std::vector<int32_t> i32_cross(cross_prompt.begin(), cross_prompt.end());

            void* cref = nullptr;
            void* cfresh = nullptr;
            check(vf_text_session_new_bounded(cross_model.get(), 8192, &cref, error, sizeof error), "cross ref");
            check(vf_text_session_new_bounded(cross_model.get(), 8192, &cfresh, error, sizeof error), "cross fresh");
            auto& cref_s = *static_cast<vf::Session*>(cref);
            auto& cfresh_s = *static_cast<vf::Session*>(cfresh);
            cref_s.bailing->mtp_enabled = true;
            cfresh_s.bailing->mtp_enabled = true;
            for (int off = 0; off < cross_snap; off += 1024) {
                const int take = std::min(1024, cross_snap - off);
                (void)vf::bailing::forward_prefill(
                    *cross_model->bailing, *cref_s.bailing,
                    {i32_cross.data() + off, static_cast<size_t>(take)},
                    vf::precision::exact, false, false);
            }
            const Snapshot csnap = capture(cref, cross_snap);
            require(csnap.blocks.size() == 17, "expected 17 blocks for 4352-token cross-4096 snapshot");
            check(restore(cfresh, csnap), "bailing cross-4096 MTP restore");
            require(capture(cfresh, cross_snap) == csnap, "bailing cross-4096 MTP re-export differs");
            Array cl_ref = vf::bailing::forward_prefill(
                *cross_model->bailing, *cref_s.bailing,
                {i32_cross.data() + cross_snap, static_cast<size_t>(cross_cont)}, vf::precision::exact);
            Array cl_got = vf::bailing::forward_prefill(
                *cross_model->bailing, *cfresh_s.bailing,
                {i32_cross.data() + cross_snap, static_cast<size_t>(cross_cont)}, vf::precision::exact);
            mx::eval({cl_ref, cl_got});
            require(mx::array_equal(mx::view(cl_ref, mx::uint32), mx::view(cl_got, mx::uint32)).item<bool>(),
                    "bailing cross-4096 MTP post-restore logits differ");
            int32_t ctok = mx::argmax(cl_ref, -1).item<int32_t>();
            auto cd_ref = vf::bailing::forward_mtp_draft(
                *cross_model->bailing, *cref_s.bailing, cref_s.bailing->last_hidden(), ctok,
                cref_s.bailing->position() - 1, vf::precision::exact);
            auto cd_got = vf::bailing::forward_mtp_draft(
                *cross_model->bailing, *cfresh_s.bailing, cfresh_s.bailing->last_hidden(), ctok,
                cfresh_s.bailing->position() - 1, vf::precision::exact);
            require(cd_ref.draft_token == cd_got.draft_token,
                    "bailing cross-4096 MTP draft token differs");
            vf_text_session_free(cfresh);
            vf_text_session_free(cref);
        }
    }
    std::printf("PASS bailing (bf16 + q8_0, mtp off/on, tail, cross-4096, async_eval, want_readout, rejections + abort)\n");
}

// ---------------------------------------------------------------------------------------
// Inkling-2: looped transformer with paged global KV, SWA rings, SConv, and DSpark MTP.

Array inkling2_rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.15f) {
    size_t count = 1;
    for (int d : shape) count *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (float& v : buf) v = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array inkling2_rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.15f) {
    return mx::astype(inkling2_rand_f32(shape, rng, scale), mx::bfloat16);
}

vf::inkling2::ExpertBank inkling2_nvfp4_bank(int e, int out_dim, int in_dim, std::mt19937& rng) {
    std::vector<Array> ws, ss;
    std::vector<float> amax(static_cast<size_t>(e), 2688.0f * 0.25f);
    for (int i = 0; i < e; ++i) {
        auto q = mx::quantize(inkling2_rand_bf16({out_dim, in_dim}, rng, 0.2f), 16, 4, "nvfp4");
        ws.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        ss.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
    }
    Array wu = mx::stack(ws, 0), su = mx::stack(ss, 0), am(amax.data(), {e}, mx::float32);
    mx::eval({wu, su, am});
    return vf::inkling2::ExpertBank::make_nvfp4(wu, su, am, 2688.0f);
}

vf::inkling2::ExpertBank inkling2_mxfp8_bank(int e, int out_dim, int in_dim, std::mt19937& rng) {
    std::vector<Array> ws, ss;
    for (int i = 0; i < e; ++i) {
        auto q = mx::quantize(inkling2_rand_bf16({out_dim, in_dim}, rng, 0.2f), 32, 8, "mxfp8");
        ws.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        ss.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
    }
    Array wu = mx::stack(ws, 0), su = mx::stack(ss, 0);
    mx::eval({wu, su});
    return vf::inkling2::ExpertBank::make_mxfp8(wu, su);
}

std::unique_ptr<vf::Model> make_inkling2_model(int page_rows, uint32_t seed, int swa_window = -1,
                                               int head_dim = -1, int d_rel = -1, int rel_extent = -1) {
    auto cfg = vf::inkling2::Inkling2Config::mini_synthetic();
    cfg.kv_page_rows = page_rows;
    if (swa_window > 0) {
        cfg.sliding_window_size = swa_window;
    }
    if (head_dim > 0) {
        cfg.head_dim = head_dim;
    }
    if (d_rel > 0) {
        cfg.d_rel = d_rel;
    }
    if (rel_extent > 0) {
        cfg.rel_extent = rel_extent;
    }
    std::mt19937 rng(seed);
    vf::inkling2::Inkling2Model m(cfg);
    const int d = cfg.hidden_size;
    m.embed = inkling2_rand_bf16({cfg.vocab_size, d}, rng, 0.25f);
    m.embed_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    m.norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    m.unembed = inkling2_rand_bf16({cfg.unpadded_vocab_size, d}, rng, 0.15f);
    for (int l = 1; l < cfg.num_hidden_layers; ++l) {
        const mx::Shape sh = cfg.is_global_physical_layer(l) ? mx::Shape{3, d} : mx::Shape{d};
        m.attn_res_attn_queries[static_cast<size_t>(l - 1)] = inkling2_rand_f32(sh, rng, 0.2f);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        m.attn_res_mlp_queries[static_cast<size_t>(l)] = inkling2_rand_f32({d}, rng, 0.2f);
    }
    m.attn_res_output_query = inkling2_rand_f32({d}, rng, 0.2f);
    m.middle_cycle_cross_pass_queries = inkling2_rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);
    m.middle_cycle_cross_pass_kv_queries = inkling2_rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = m.layers[static_cast<size_t>(l)];
        const bool is_global = cfg.is_global_physical_layer(l);
        if (is_global) {
            lw.q_input_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.k_input_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.v_input_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        } else {
            lw.attn_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        }
        lw.mlp_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        lw.attn_sconv.weight = inkling2_rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);
        lw.mlp_sconv.weight = inkling2_rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);
        lw.attn.wq_du = inkling2_rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.wk_dv = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wv_dv = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wr_du = inkling2_rand_bf16({cfg.rel_proj_in_dim(), d}, rng, 0.15f);
        lw.attn.gate_attn = inkling2_rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.attn_sink_proj = inkling2_rand_bf16({cfg.num_attention_heads, d}, rng, 0.2f);
        lw.attn.wo_ud = inkling2_rand_bf16({d, cfg.q_dim()}, rng, 0.15f);
        lw.attn.q_l2_clip_scale = inkling2_rand_bf16({cfg.num_attention_heads, cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        lw.attn.rel_l2_clip_scale = inkling2_rand_bf16({cfg.num_attention_heads, cfg.d_rel}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        lw.attn.rel_logits_proj = inkling2_rand_bf16({cfg.d_rel, cfg.rel_extent}, rng, 0.15f);
        if (is_global) {
            lw.attn.k_sconv_dynamic->static_w = inkling2_rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.k_sconv_dynamic->weight_proj = inkling2_rand_bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
            lw.attn.v_sconv_dynamic->static_w = inkling2_rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.v_sconv_dynamic->weight_proj = inkling2_rand_bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
        } else {
            lw.attn.k_sconv_static->weight = inkling2_rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
            lw.attn.v_sconv_static->weight = inkling2_rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
        }
        if (lw.controllers) {
            auto fill = [&](vf::inkling2::MessageControllerWeights& mc) {
                mc.down_weight = inkling2_rand_bf16({cfg.gate_rank, 2 * d}, rng, 0.15f);
                mc.gain_weight = inkling2_rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
                mc.forget_weight = inkling2_rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
            };
            fill(lw.controllers->attn);
            fill(lw.controllers->k);
            fill(lw.controllers->v);
            fill(lw.controllers->mlp);
        }
        lw.moe.gate_weight = inkling2_rand_bf16({cfg.n_routed_experts, d}, rng, 0.2f);
        lw.moe.gate_bias = inkling2_rand_f32({cfg.n_routed_experts}, rng, 0.1f);
        if (cfg.is_nvfp4_layer(l)) {
            lw.moe.w13 = inkling2_nvfp4_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = inkling2_nvfp4_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        } else {
            lw.moe.w13 = inkling2_mxfp8_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = inkling2_mxfp8_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        }
    }
    if (m.mtp) {
        auto& mtp = *m.mtp;
        mtp.fuse_weight = inkling2_rand_bf16({4, 4}, rng, 0.3f);
        mtp.mask_embed = inkling2_rand_bf16({d}, rng, 0.2f);
        mtp.norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        for (int i = 0; i < cfg.mtp_num_layers; ++i) {
            auto& ml = mtp.layers[static_cast<size_t>(i)];
            ml.dflare_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.input_layernorm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.post_attention_layernorm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.q_proj = inkling2_rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
            ml.k_proj = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.v_proj = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.k_proj_ctx = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.v_proj_ctx = inkling2_rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.o_proj = inkling2_rand_bf16({d, cfg.q_dim()}, rng, 0.15f);
            ml.q_norm = inkling2_rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.k_norm = inkling2_rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.k_norm_ctx = inkling2_rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.gate_proj = inkling2_rand_bf16({cfg.mtp_intermediate_size, d}, rng, 0.15f);
            ml.up_proj = inkling2_rand_bf16({cfg.mtp_intermediate_size, d}, rng, 0.15f);
            ml.down_proj = inkling2_rand_bf16({d, cfg.mtp_intermediate_size}, rng, 0.15f);
        }
        mtp.markov_dflare_norm = inkling2_rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        mtp.markov_w1 = inkling2_rand_bf16({cfg.vocab_size, cfg.mtp_markov_rank}, rng, 0.2f);
        mtp.markov_rnn_proj_weight = inkling2_rand_bf16({3 * cfg.mtp_markov_rank, 2 * cfg.mtp_markov_rank + 2 * d}, rng, 0.1f);
        mtp.markov_rnn_proj_bias = inkling2_rand_bf16({3 * cfg.mtp_markov_rank}, rng, 0.1f);
        mtp.markov_hidden_out_weight = inkling2_rand_bf16({d, cfg.mtp_markov_rank}, rng, 0.15f);
        mtp.markov_hidden_out_bias = inkling2_rand_bf16({d}, rng, 0.1f);
    }
    m.prepare_derived_weights();
    m.validate();

    auto model = std::make_unique<vf::Model>(false, false);
    model->max_context = static_cast<size_t>(cfg.max_position_embeddings);
    model->inkling2_identity = vf::inkling2::compute_identity(m);
    model->inkling2 = std::move(m);
    model->inkling2_finished = true;
    return model;
}

void test_inkling2() {
    mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    auto model = make_inkling2_model(256, 20261214u);
    auto other = make_inkling2_model(256, 20261288u);
    const auto& cfg = model->inkling2->config;
    const auto prompt = random_prompt(560, static_cast<uint32_t>(cfg.unpadded_vocab_size), 55u);
    std::vector<int32_t> i32_prompt(prompt.begin(), prompt.end());

    for (bool disable_dspark : {false, true}) {
        void* ref = nullptr;
        void* fresh = nullptr;
        check(vf_text_session_new_bounded(model.get(), 1024, &ref, error, sizeof error), "inkling2 ref");
        check(vf_text_session_new_bounded(model.get(), 1024, &fresh, error, sizeof error), "inkling2 fresh");
        auto& ref_s = *static_cast<vf::Session*>(ref);
        auto& fresh_s = *static_cast<vf::Session*>(fresh);
        if (disable_dspark) {
            ref_s.inkling2->disable_dspark();
            fresh_s.inkling2->disable_dspark();
        }
        vf::inkling2::forward_prefill(*model->inkling2, *ref_s.inkling2, {i32_prompt.data(), 256}, vf::precision::exact);
        vf::inkling2::forward_prefill(*model->inkling2, *ref_s.inkling2, {i32_prompt.data() + 256, 256}, vf::precision::exact);
        const Snapshot snap = capture(ref, 512);
        require(snap.blocks.size() == 2, "expected 2 blocks for 512-token inkling2 snapshot");

        check(restore(fresh, snap), "inkling2 restore");
        require(capture(fresh, 512) == snap, "inkling2 re-export bytes differ");

        Array ref_logits = vf::inkling2::forward_prefill(
            *model->inkling2, *ref_s.inkling2, {i32_prompt.data() + 512, 48}, vf::precision::exact);
        Array got_logits = vf::inkling2::forward_prefill(
            *model->inkling2, *fresh_s.inkling2, {i32_prompt.data() + 512, 48}, vf::precision::exact);
        mx::eval({ref_logits, got_logits});
        require(mx::array_equal(mx::view(ref_logits, mx::uint32), mx::view(got_logits, mx::uint32)).item<bool>(),
                "inkling2 post-restore prefill logits differ");

        int32_t tok = mx::argmax(ref_logits, -1).item<int32_t>();
        if (!disable_dspark) {
            auto p_ref = vf::inkling2::forward_mtp_propose(*model->inkling2, *ref_s.inkling2, tok, vf::precision::exact);
            auto p_got = vf::inkling2::forward_mtp_propose(*model->inkling2, *fresh_s.inkling2, tok, vf::precision::exact);
            require(p_ref.draft_tokens == p_got.draft_tokens, "inkling2 DSpark draft tokens differ");
            std::vector<int32_t> verify_ids{tok};
            verify_ids.insert(verify_ids.end(), p_ref.draft_tokens.begin(), p_ref.draft_tokens.end());
            auto v_ref = vf::inkling2::forward_mtp_verify(*model->inkling2, *ref_s.inkling2, verify_ids, vf::precision::exact);
            auto v_got = vf::inkling2::forward_mtp_verify(*model->inkling2, *fresh_s.inkling2, verify_ids, vf::precision::exact);
            require(v_ref.emitted == v_got.emitted && v_ref.accepted_drafts == v_got.accepted_drafts,
                    "inkling2 DSpark verify differs");
        } else {
            std::vector<vf::inkling2::Inkling2Session*> rv{&*ref_s.inkling2}, fv{&*fresh_s.inkling2};
            Array dl_ref = vf::inkling2::forward_decode_batch(*model->inkling2, rv, {&tok, 1}, vf::precision::exact);
            Array dl_got = vf::inkling2::forward_decode_batch(*model->inkling2, fv, {&tok, 1}, vf::precision::exact);
            mx::eval({dl_ref, dl_got});
            require(mx::array_equal(mx::view(dl_ref, mx::uint32), mx::view(dl_got, mx::uint32)).item<bool>(),
                    "inkling2 post-restore decode logits differ");
        }

        // Negative tests: wrong weights, corrupted block, duplicate begin, abort cleanup.
        void* wrong = nullptr;
        check(vf_text_session_new_bounded(other.get(), 1024, &wrong, error, sizeof error), "inkling2 wrong model");
        require(restore(wrong, snap) != 0, "inkling2 must reject mismatched weight identity");
        vf_text_session_free(wrong);

        Snapshot bad = snap;
        bad.blocks[0][16] ^= 0xff;
        require(restore(fresh, bad) != 0, "inkling2 must reject corrupted block");

        void* imp1 = nullptr;
        void* imp2 = nullptr;
        check(vf_text_session_snapshot_begin(fresh, snap.length, snap.anchor.data(), snap.anchor.size(),
                                             0, nullptr, nullptr, nullptr, &imp1, error, sizeof error),
              "inkling2 begin 1");
        require(vf_text_session_snapshot_begin(fresh, snap.length, snap.anchor.data(), snap.anchor.size(),
                                               0, nullptr, nullptr, nullptr, &imp2, error, sizeof error) != 0,
                "inkling2 must reject duplicate active snapshot begin");
        vf_text_session_snapshot_abort(imp1);
        require(fresh_s.inkling2->position() == 0, "abort must reset inkling2 session");
        check(restore(fresh, snap), "inkling2 restore after abort");

        vf_text_session_free(fresh);
        vf_text_session_free(ref);
    }

    // Non-256-aligned tail test (snap_len = 300, kv_page_rows = 512) + cross-format rejection.
    auto tail_model = make_inkling2_model(512, 20261266u);
    void* tref = nullptr;
    void* tfresh = nullptr;
    check(vf_text_session_new_bounded(tail_model.get(), 1024, &tref, error, sizeof error), "inkling2 tail ref");
    check(vf_text_session_new_bounded(tail_model.get(), 1024, &tfresh, error, sizeof error), "inkling2 tail fresh");
    auto& tref_s = *static_cast<vf::Session*>(tref);
    auto& tfresh_s = *static_cast<vf::Session*>(tfresh);
    vf::inkling2::forward_prefill(*tail_model->inkling2, *tref_s.inkling2, {i32_prompt.data(), 300}, vf::precision::exact);
    const Snapshot tsnap = capture(tref, 300);
    require(tsnap.blocks.size() == 1, "expected 1 block for 300-token inkling2 tail snapshot");
    check(restore(tfresh, tsnap), "inkling2 tail restore");
    require(capture(tfresh, 300) == tsnap, "inkling2 tail re-export differs");
    Array tl_ref = vf::inkling2::forward_prefill(*tail_model->inkling2, *tref_s.inkling2, {i32_prompt.data() + 300, 32}, vf::precision::exact);
    Array tl_got = vf::inkling2::forward_prefill(*tail_model->inkling2, *tfresh_s.inkling2, {i32_prompt.data() + 300, 32}, vf::precision::exact);
    mx::eval({tl_ref, tl_got});
    require(mx::array_equal(mx::view(tl_ref, mx::uint32), mx::view(tl_got, mx::uint32)).item<bool>(),
            "inkling2 tail post-restore logits differ");

    // Cross-format rejection: feed a Bailing VFA3 magic into Inkling2 importer.
    Snapshot wrong_magic = tsnap;
    wrong_magic.anchor[0] = 'V';
    wrong_magic.anchor[1] = 'F';
    wrong_magic.anchor[2] = 'A';
    wrong_magic.anchor[3] = '3';
    require(restore(tfresh, wrong_magic) != 0, "inkling2 must reject non-VFA5 anchor magic");

    vf_text_session_free(tfresh);
    vf_text_session_free(tref);

    // Wrapped SWA ring test: sliding_window_size=128 (ring_capacity=144 < snap_len=300) forces wraparound.
    auto wrap_model = make_inkling2_model(256, 20261277u, 128);
    void* wref = nullptr;
    void* wfresh = nullptr;
    check(vf_text_session_new_bounded(wrap_model.get(), 1024, &wref, error, sizeof error), "inkling2 wrap ref");
    check(vf_text_session_new_bounded(wrap_model.get(), 1024, &wfresh, error, sizeof error), "inkling2 wrap fresh");
    auto& wref_s = *static_cast<vf::Session*>(wref);
    auto& wfresh_s = *static_cast<vf::Session*>(wfresh);
    vf::inkling2::forward_prefill(*wrap_model->inkling2, *wref_s.inkling2, {i32_prompt.data(), 300}, vf::precision::exact);
    require(wref_s.inkling2->kv_slot(0).swa_ring.length() == 300, "expected wrapped SWA ring length 300");
    require(wref_s.inkling2->kv_slot(0).swa_ring.ring_capacity() == 144, "expected SWA ring capacity 144");
    const Snapshot wsnap = capture(wref, 300);
    check(restore(wfresh, wsnap), "inkling2 wrapped SWA restore");
    require(capture(wfresh, 300) == wsnap, "inkling2 wrapped SWA re-export differs");
    Array wl_ref = vf::inkling2::forward_prefill(*wrap_model->inkling2, *wref_s.inkling2, {i32_prompt.data() + 300, 32}, vf::precision::exact);
    Array wl_got = vf::inkling2::forward_prefill(*wrap_model->inkling2, *wfresh_s.inkling2, {i32_prompt.data() + 300, 32}, vf::precision::exact);
    mx::eval({wl_ref, wl_got});
    require(mx::array_equal(mx::view(wl_ref, mx::uint32), mx::view(wl_got, mx::uint32)).item<bool>(),
            "inkling2 wrapped SWA post-restore prefill logits differ");
    int32_t wtok = mx::argmax(wl_ref, -1).item<int32_t>();
    auto wp_ref = vf::inkling2::forward_mtp_propose(*wrap_model->inkling2, *wref_s.inkling2, wtok, vf::precision::exact);
    auto wp_got = vf::inkling2::forward_mtp_propose(*wrap_model->inkling2, *wfresh_s.inkling2, wtok, vf::precision::exact);
    require(wp_ref.draft_tokens == wp_got.draft_tokens, "inkling2 wrapped SWA DSpark draft tokens differ");
    std::vector<int32_t> wverify{wtok};
    wverify.insert(wverify.end(), wp_ref.draft_tokens.begin(), wp_ref.draft_tokens.end());
    auto wv_ref = vf::inkling2::forward_mtp_verify(*wrap_model->inkling2, *wref_s.inkling2, wverify, vf::precision::exact);
    auto wv_got = vf::inkling2::forward_mtp_verify(*wrap_model->inkling2, *wfresh_s.inkling2, wverify, vf::precision::exact);
    require(wv_ref.emitted == wv_got.emitted && wv_ref.accepted_drafts == wv_got.accepted_drafts,
            "inkling2 wrapped SWA DSpark verify differs");
    vf_text_session_free(wfresh);
    vf_text_session_free(wref);

    // Rotated 4-bit KV v2 snapshot roundtrip, v1 backward compatibility, and cross-version rejection.
    {
        auto rot4_model = make_inkling2_model(256, 20261299u, 64, 128, 16, 64);
        const auto& rcfg = rot4_model->inkling2->config;
        const auto rprompt = random_prompt(1088, static_cast<uint32_t>(rcfg.unpadded_vocab_size), 99u);
        std::vector<int32_t> i32_rp(rprompt.begin(), rprompt.end());

        void* rref = nullptr;
        void* rfresh = nullptr;
        void* v1ref = nullptr;
        check(vf_text_session_new_bounded(rot4_model.get(), 2048, &rref, error, sizeof error), "rot4 ref");
        check(vf_text_session_new_bounded(rot4_model.get(), 2048, &rfresh, error, sizeof error), "rot4 fresh");
        check(vf_text_session_new_bounded(rot4_model.get(), 2048, &v1ref, error, sizeof error), "v1 ref");
        auto& rref_s = *static_cast<vf::Session*>(rref);
        auto& rfresh_s = *static_cast<vf::Session*>(rfresh);
        auto& v1ref_s = *static_cast<vf::Session*>(v1ref);

        // Prefill 1024 tokens (4 pages): Page 0 BF16, Pages 1..2 rot4, Page 3 BF16.
        vf::inkling2::forward_prefill(*rot4_model->inkling2, *rref_s.inkling2,
                                      {i32_rp.data(), 1024}, vf::precision::k_inkling2_rot4_kv);
        require(rref_s.inkling2->has_rot4_pages(), "expected rot4 sealed pages before v2 snapshot");
        const Snapshot v2_snap = capture(rref, 1024);
        require(v2_snap.blocks.size() == 4, "expected 4 blocks for 1024-token v2 snapshot");
        require(v2_snap.blocks[1].size() < v2_snap.blocks[0].size() / 2,
                "v2 rot4 block must be much smaller than BF16 block");

        // Restore v2 snapshot and verify bit-exact re-export, zero BF16 bloat, and 0-ULP decode parity.
        check(restore(rfresh, v2_snap), "v2 rot4 snapshot restore");
        require(rfresh_s.inkling2->has_rot4_pages(), "restored v2 session must keep rot4 pages");
        require(capture(rfresh, 1024) == v2_snap, "v2 rot4 snapshot re-export bytes differ");

        int32_t dtok = i32_rp[1024];
        std::vector<vf::inkling2::Inkling2Session*> rv{&*rref_s.inkling2}, fv{&*rfresh_s.inkling2};
        Array dl_ref = vf::inkling2::forward_decode_batch(*rot4_model->inkling2, rv, {&dtok, 1},
                                                          vf::precision::k_inkling2_rot4_kv);
        Array dl_got = vf::inkling2::forward_decode_batch(*rot4_model->inkling2, fv, {&dtok, 1},
                                                          vf::precision::k_inkling2_rot4_kv);
        mx::eval({dl_ref, dl_got});
        require(mx::array_equal(mx::view(dl_ref, mx::uint32), mx::view(dl_got, mx::uint32)).item<bool>(),
                "v2 rot4 post-restore decode logits differ");

        // Cross-version rejection: v1 block mixed with v2 anchor must be rejected.
        vf::inkling2::forward_prefill(*rot4_model->inkling2, *v1ref_s.inkling2,
                                      {i32_rp.data(), 1024}, vf::precision::exact);
        const Snapshot v1_snap = capture(v1ref, 1024);
        Snapshot mixed = v2_snap;
        mixed.blocks[0] = v1_snap.blocks[0];
        require(restore(rfresh, mixed) != 0, "importer must reject v1 block under v2 anchor");

        // C ABI smoke test for k_inkling2_rot4_kv across prefill, decode, and DSpark step.
        void* cabi = nullptr;
        check(vf_text_session_new_bounded(rot4_model.get(), 2048, &cabi, error, sizeof error), "rot4 cabi");
        auto& cabi_s = *static_cast<vf::Session*>(cabi);
        uint32_t seed_tok = 0;
        uint32_t next_tok = 0;
        check(vf_text_forward_p(cabi, rprompt.data(), nullptr, 1024, nullptr, 0, nullptr,
                                static_cast<size_t>(rcfg.unpadded_vocab_size), &seed_tok,
                                vf::precision::k_inkling2_rot4_kv, 0, nullptr, error, sizeof error),
              "C ABI prefill with k_inkling2_rot4_kv");
        require(cabi_s.inkling2->has_rot4_pages(), "C ABI prefill with k_inkling2_rot4_kv must seal rot4 pages");
        const uint64_t simt_before = vf::inkling2::rot4_decode_simt_calls;
        check(vf_text_decode_p(cabi, &seed_tok, nullptr, 1, nullptr, 0, nullptr,
                               static_cast<size_t>(rcfg.unpadded_vocab_size), &next_tok,
                               vf::precision::k_inkling2_rot4_kv, nullptr, error, sizeof error),
              "C ABI decode with k_inkling2_rot4_kv");
        require(vf::inkling2::rot4_decode_simt_calls > simt_before,
                "C ABI decode with k_inkling2_rot4_kv must hit rot4 decode kernel");
        std::array<uint32_t, 8> dspark_out{};
        size_t dspark_count = 0;
        const uint64_t hits_before = vf::inkling2::rot4_decode_simt_calls + vf::inkling2::rot4_decode_nax_calls;
        check(vf_inkling2_dspark_step(cabi, next_tok, 8, vf::precision::k_inkling2_rot4_kv,
                                      dspark_out.data(), &dspark_count, error, sizeof error),
              "C ABI DSpark step with k_inkling2_rot4_kv");
        require(dspark_count >= 1, "C ABI DSpark step with k_inkling2_rot4_kv must emit at least one token");
        require(vf::inkling2::rot4_decode_simt_calls + vf::inkling2::rot4_decode_nax_calls > hits_before,
                "C ABI DSpark step with k_inkling2_rot4_kv must hit rot4 decode kernel");
        vf_text_session_free(cabi);

        // Backward compatibility: restore v1 snapshot then lazily seal on rot4 decode entry.
        check(restore(rfresh, v1_snap), "v1 snapshot restore must still succeed");
        require(!rfresh_s.inkling2->has_rot4_pages(), "restored v1 session starts as BF16");
        std::vector<vf::inkling2::Inkling2Session*> lazy_v{&*rfresh_s.inkling2};
        Array lazy_logits = vf::inkling2::forward_decode_batch(*rot4_model->inkling2, lazy_v, {&dtok, 1},
                                                               vf::precision::k_inkling2_rot4_kv);
        mx::eval(lazy_logits);
        require(mx::all(mx::isfinite(lazy_logits)).item<bool>(), "lazy-sealed v1 session decode must be finite");
        require(rfresh_s.inkling2->has_rot4_pages(), "rot4 decode entry must lazily seal v1 restored pages");

        vf_text_session_free(v1ref);
        vf_text_session_free(rfresh);
        vf_text_session_free(rref);
    }

    std::printf("PASS inkling2 (dspark on/off, tail, wrapped-swa, rejections + abort + cross-format)\n");
}

void test_fastpath_byte_parity() {
    using namespace vf::snapshot;
    namespace qsa = vf::qsa_paged;

    // 1. readable() fastpath (available + row_contiguous), non-contiguous fallback, and async_eval.
    Array base = mx::reshape(mx::arange(0, 2 * 512 * 32, mx::float32), {2, 512, 32});
    Array hot = mx::astype(base, mx::bfloat16);
    mx::eval(hot);
    require(hot.is_available() && hot.flags().row_contiguous, "hot must be available and contiguous");
    Array got_hot = readable(hot);
    require(got_hot.data<uint8_t>() == hot.data<uint8_t>(), "readable fastpath must avoid copy");

    Array transposed = mx::transpose(hot, {1, 0, 2});
    mx::eval(transposed);
    require(!transposed.flags().row_contiguous, "transposed must be non-contiguous");
    Array got_t = readable(transposed);
    Array ref_t = mx::contiguous(transposed);
    mx::eval(ref_t);
    require(got_t.flags().row_contiguous && got_t.nbytes() == ref_t.nbytes() &&
                std::memcmp(got_t.data<uint8_t>(), ref_t.data<uint8_t>(), ref_t.nbytes()) == 0,
            "readable non-contiguous fallback must match contiguous+eval bytes");

    // Trigger async_eval and immediately export via readable() and Writer::array().
    Array async_src = mx::astype(
        mx::matmul(mx::ones({256, 256}, mx::float32), mx::full({256, 256}, 0.25f, mx::float32)),
        mx::bfloat16);
    mx::async_eval(async_src);
    Writer async_w;
    async_w.array(async_src);
    Array async_ref = mx::contiguous(async_src);
    mx::eval(async_ref);
    Writer ref_w;
    ref_w.header(async_ref.dtype(), async_ref.shape());
    ref_w.bytes(async_ref.data<uint8_t>(), async_ref.nbytes());
    require(async_w.data() == ref_w.data(), "async_eval anchor export must match contiguous+eval byte-for-byte");

    // 2. block_record() byte-for-byte parity vs legacy (contiguous+eval + resize + read_cell).
    Array k_raw = mx::astype(
        mx::reshape(mx::arange(0, qsa::heads * 512 * qsa::dim, mx::float32), {qsa::heads, 512, qsa::dim}) * 0.01f,
        mx::bfloat16);
    Array v_raw = mx::astype(
        mx::reshape(mx::arange(0, qsa::heads * 512 * qsa::dim, mx::float32), {qsa::heads, 512, qsa::dim}) * -0.02f,
        mx::bfloat16);
    mx::async_eval({k_raw, v_raw});
    // Batch-eval then readable, matching export_session fastpath.
    std::vector<Array> roots;
    if (!k_raw.is_available()) roots.push_back(k_raw);
    if (!v_raw.is_available()) roots.push_back(v_raw);
    if (!roots.empty()) mx::eval(roots);
    Array k_ready = readable(k_raw);
    Array v_ready = readable(v_raw);

    std::vector<std::optional<Collected>> fields;
    fields.push_back(Collected{got_hot, 1, RowMap{1, 0}});
    fields.emplace_back();
    std::vector<ColdExport> cold{{nullptr, k_ready, v_ready}};
    const auto fast_bytes = block_record(fields, 512, cold);

    // Reference legacy serializer (unconditional contiguous+eval + resize + qsa_paged::read_cell).
    auto legacy_block = [&](int64_t end, bool with_cold) {
        Writer legacy;
        legacy.put<uint32_t>(block_magic);
        legacy.put<uint32_t>(version);
        legacy.put<uint64_t>(static_cast<uint64_t>(end));
        const uint32_t cells = with_cold ? static_cast<uint32_t>(cold.size() * qsa::pages_per_block) : 0u;
        if (cells) {
            legacy.put<uint32_t>(0);
            legacy.put<uint32_t>(cells);
        }
        for (const auto& field : fields) {
            legacy.put<uint8_t>(field ? 1 : 0);
            if (!field) continue;
            Array st = mx::contiguous(field->storage);
            mx::eval(st);
            const int first = field->map.rows(end - block_tokens);
            const int last = field->map.rows(end);
            auto shape = st.shape();
            const int cap = shape[field->axis];
            shape[field->axis] = last - first;
            legacy.header(st.dtype(), shape);
            const auto [outer, inner] = split(shape, field->axis);
            const size_t rb = inner * st.dtype().size();
            const auto* base_p = st.data<uint8_t>();
            for (size_t o = 0; o < outer; ++o) {
                legacy.bytes(base_p + (o * cap + first) * rb, (last - first) * rb);
            }
        }
        if (cells) {
            const size_t padded = (legacy.data().size() + hot_alignment - 1) / hot_alignment * hot_alignment;
            const auto hot_bytes = static_cast<uint32_t>(padded);
            legacy.data().resize(padded + size_t(cells) * qsa::cell_bytes);
            std::memcpy(legacy.data().data() + 2 * sizeof(uint32_t) + sizeof(uint64_t),
                        &hot_bytes, sizeof(hot_bytes));
            Array k_leg = mx::contiguous(k_raw);
            Array v_leg = mx::contiguous(v_raw);
            mx::eval({k_leg, v_leg});
            auto* cell_ptr = legacy.data().data() + padded;
            const int first_page = static_cast<int>(end - block_tokens) / qsa::page_rows;
            for (int i = 0; i < qsa::pages_per_block; ++i) {
                qsa::read_cell(k_leg, v_leg, (first_page + i) * qsa::page_rows, cell_ptr);
                cell_ptr += qsa::cell_bytes;
            }
        }
        return std::move(legacy.data());
    };

    const auto legacy_512 = legacy_block(512, true);
    require(fast_bytes == legacy_512, "fastpath block_record must match legacy serializer byte-for-byte");

    // 3. Reusing one full-size 0xA5-poisoned buffer across consecutive blocks (covering pad_gap)
    // and shrinking reuse into a hot-only record must match the independent legacy serializer.
    std::vector<uint8_t> reused(legacy_512.size(), 0xA5);
    for (int64_t end : {int64_t{256}, int64_t{512}}) {
        std::fill(reused.begin(), reused.end(), uint8_t{0xA5});
        block_record_into(fields, end, cold, reused);
        require(reused == legacy_block(end, true),
                "reused block_record_into must match legacy serializer byte-for-byte");
    }
    block_record_into(fields, 256, {}, reused);
    require(reused == legacy_block(256, false),
            "shrinking reused block_record_into must match legacy hot-only serializer");

    std::printf("PASS fastpath (readable, async_eval, buffer reuse, zero-fill-free cold cells)\n");
}

}  // namespace snapshot_test

int main(int argc, char** argv) {
    using namespace snapshot_test;
    try {
        mx::set_default_device(mx::Device::gpu);
        const auto wanted = [&](std::string_view name) {
            if (argc < 2) {
                return true;
            }
            for (int i = 1; i < argc; ++i) {
                if (name == argv[i]) {
                    return true;
                }
            }
            return false;
        };
        Qwen27 qwen27;
        const Graph dense{"qwen27", &qwen27.model, qwen27_vocab, 1024,
                          random_prompt(2300, qwen27_vocab - 1, 7),
                          [&] {
                              void* session = nullptr;
                              check(vf_text_session_new(&qwen27.model, &session, error, sizeof error), "session");
                              return session;
                          },
                          text_decode, text_speculate};
        if (wanted("qwen27")) {
            test(dense, nullptr);
        }
        if (wanted("qwen4")) {
            trunk_layers = 4;
            void* qwen4 = make_model(geometry("a3b"), true);
            const Graph flash{"qwen4", qwen4, static_cast<size_t>(vf::vocabulary), 1024, ::prompt(2300, 5),
                              [&] {
                                  void* session = nullptr;
                                  check(vf_text_session_new_bounded(qwen4, 4096, &session, error, sizeof error),
                                        "session");
                                  return session;
                              },
                              text_decode, text_speculate};
            test(flash, &dense);
            vf_text_model_free(qwen4);
        }
        if (wanted("glm")) {
            mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
            void* glm = glm_model();
            const Graph graph{"glm", glm, static_cast<size_t>(vf::glm53::vocabulary), 512,
                              random_prompt(1300, glm_eos, 11),
                              [&] {
                                  void* session = nullptr;
                                  check(vf_text_session_new_bounded(glm, 2048, &session, error, sizeof error),
                                        "session");
                                  return session;
                              },
                              glm_decode, glm_speculate};
            test(graph, &dense);
            vf_text_model_free(glm);
        }
        if (wanted("bailing")) {
            test_bailing();
        }
        if (wanted("inkling2")) {
            test_inkling2();
        }
        if (wanted("fastpath")) {
            test_fastpath_byte_parity();
        }
        if (wanted("qwen27") || wanted("packed-head")) {
            auto graph = dense;
            graph.name = "packed Qwen27 head";
            graph.chunk = 256;
            graph.prompt.resize(264);
            auto& weights = qwen27.model.weights;
            const std::string key(vf::head_name);
            weights.tensors.erase(key + ".scales");
            weights.tensors.erase(key + ".biases");
            weights.overrides.erase(key);
            weights.tensors.insert_or_assign(key + ".weight",
                                             qwen27.uniform({qwen27_vocab, qwen27_hidden}, 0.08f));

            std::array<Snapshot, 2> snapshots;
            std::array<Trace, 2> traces;
            for (const bool mtp : {false, true}) {
                void* session = graph.session();
                enable_mtp(session, mtp);
                traces[mtp] = run(graph, session, 0, 256, &snapshots[mtp], mtp);
                vf_text_session_free(session);
            }
            weights.prepare_text_packed_head(key);
            require(weights.packed_projection(key), "expected a packed snapshot test head");
            for (const bool mtp : {false, true}) {
                void* session = graph.session();
                enable_mtp(session, mtp);
                check(restore(session, snapshots[mtp]), "import a snapshot made with the stock head");
                require(capture(session, 256) == snapshots[mtp], "packed head changed snapshot bytes");
                same(run(graph, session, 256, -1, nullptr, mtp), traces[mtp], graph.name);
                vf_text_session_free(session);
            }
            std::puts("Packed Qwen27 head restored stock snapshots and reproduced every readout");
        }
        std::printf("ALL PASSED\n");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "FAILED: %s\n", failure.what());
        return 1;
    }
}
