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
        std::printf("ALL PASSED\n");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "FAILED: %s\n", failure.what());
        return 1;
    }
}
