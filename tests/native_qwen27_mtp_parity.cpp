// Synthetic-weight parity test for the Qwen3.8-27B native MTP path.
//
// A four-layer Dense Qwen trunk (three Gated DeltaNet layers, one full
// attention layer) uses the checkpoint's real widths and mixed affine bit
// widths, the full 248,320-token vocabulary and a complete MTP head. The test
// drives the production C ABI of native/text.cpp. The reference is a session
// without MTP that runs prefill plus one-token decode steps.
//
// Every committed verification row must match the reference token and its
// FP32 logits bit for bit. The scenarios force full acceptance, full
// rejection and alternating rejection through the draft argument, use the
// head's own drafts, and stop at EOS at both rows of a pair.
//
// The runner links native/deepseek41.cpp and the text model dependencies.
// It creates the work directories and runs both row-exact QMV modes.
//   python3 -B tools/run_native_tests.py --suite native_qwen27_mtp_parity

#include "precision_env.hpp"

#include <mlx/mlx.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

namespace vf {
struct VisionSpan;
}

struct MtpLane {
    void* session;
    uint32_t tok0;
    uint32_t draft1;
    int32_t position;
    uint32_t max_rows = 2;
};

struct MtpStep {
    uint32_t tokens[8];
    uint32_t count;
    uint32_t draft;
};

extern "C" {
int vf_text_model_new(const uint8_t* plan, size_t layers, uint32_t eos, size_t top_k,
                      bool normalize_top_k, int group_size, int bits, int mode, bool yarn_4x,
                      bool dense_27b, void** output, char* error, size_t capacity) noexcept;
void vf_text_model_free(void* model) noexcept;
int vf_text_quantization(void* model, const char* name, int group_size, int bits, int mode,
                         char* error, size_t capacity) noexcept;
int vf_text_load_shard(void* model, int fd, const char* path, const char* const* names,
                       size_t count, char* error, size_t capacity) noexcept;
int vf_text_model_check(void* model, char* error, size_t capacity) noexcept;
void vf_text_model_set_routing(void* model, const vf::precision::Routing* routing) noexcept;
int vf_text_session_new(const void* model, void** output, char* error, size_t capacity) noexcept;
void vf_text_session_free(void* session) noexcept;
int vf_text_forward_p(void* session, const uint32_t* ids, const int32_t* positions, size_t length,
                      const vf::VisionSpan* spans, size_t span_count, float* logits, size_t vocab,
                      uint32_t* token_id, uint32_t plan, uint32_t phase,
                      vf::precision::Health* health, char* error, size_t capacity) noexcept;
int vf_text_decode_p(void* session, const uint32_t* ids, const int32_t* positions, size_t length,
                     const vf::VisionSpan* spans, size_t span_count, float* logits, size_t vocab,
                     uint32_t* token_id, uint32_t plan, vf::precision::Health* health,
                     char* error, size_t capacity) noexcept;
int vf_text_mtp_request(void* model, char* error, size_t capacity) noexcept;
int vf_text_mtp_enable(void* session, char* error, size_t capacity) noexcept;
int vf_text_mtp_draft(void* session, uint32_t token, uint32_t* draft, char* error,
                      size_t capacity) noexcept;
int vf_text_verify_mtp2(void* session, uint32_t tok0, uint32_t draft1, int32_t position,
                        uint32_t max_rows, MtpStep* step, float* logits, size_t vocab, uint32_t plan,
                        float* probabilities, char* error, size_t capacity) noexcept;
int vf_qwen27_verify_mtp2_batch(const MtpLane* lanes, size_t count, MtpStep* steps, uint32_t plan,
                                float* probabilities, char* error, size_t capacity) noexcept;
void vf_text_mtp_stats(const void* session, uint64_t* out) noexcept;
void vf_qwen27_row_exact_counts(uint64_t* out) noexcept;
}

// The test is text-only. native/vision.cpp stays out of the link.
const mx::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("image embeddings are not part of this test");
}

namespace {

constexpr int hidden = 5120;
constexpr int intermediate = 17408;
constexpr int vocab = 248320;
constexpr int layers = 4;
constexpr int group = 64;
constexpr int prompt_tokens = 250;  // Verification rows cross the 256-row KV growth.
constexpr int prompt_split = 131;   // Two prefill chunks exercise the head seam.
constexpr int decode_steps = 40;

char error[512];

void check(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string(what) + ": " + error);
    }
}

struct Builder {
    std::unordered_map<std::string, mx::array> tensors;
    std::vector<std::pair<std::string, int>> overrides;
    uint64_t seed = 1;

    mx::array key() { return mx::random::key(seed++); }

    mx::array uniform(const mx::Shape& shape, float low, float high) {
        return mx::astype(mx::random::uniform(mx::array(low), mx::array(high), shape, mx::float32, key()),
                          mx::bfloat16);
    }

    void vector(const std::string& name, int size, float low, float high) {
        tensors.insert_or_assign(name, uniform({size}, low, high));
    }

    // Random affine codes whose dequantized rows keep the activation scale.
    void quantized(const std::string& prefix, int out, int in, int bits, float gain = 1.0f) {
        const float levels = static_cast<float>((1 << bits) - 1);
        const float code_std = std::sqrt(((levels + 1) * (levels + 1) - 1) / 12.0f);
        const float base = gain / (std::sqrt(static_cast<float>(in)) * code_std);
        auto codes = mx::random::bits({out, in * bits / 32}, 4, key());
        auto scales = mx::random::uniform(mx::array(0.5f * base), mx::array(1.5f * base),
                                          {out, in / group}, mx::float32, key());
        auto offsets = mx::random::uniform(mx::array(-0.1f), mx::array(0.1f), {out, in / group},
                                           mx::float32, key());
        auto biases = -scales * (0.5f * levels) + offsets * scales;
        tensors.insert_or_assign(prefix + ".weight", mx::view(codes, mx::uint32));
        tensors.insert_or_assign(prefix + ".scales", mx::astype(scales, mx::bfloat16));
        tensors.insert_or_assign(prefix + ".biases", mx::astype(biases, mx::bfloat16));
        if (bits != 4) {
            overrides.emplace_back(prefix, bits);
        }
    }

    void dense(const std::string& name, int out, int in) {
        const float bound = std::sqrt(3.0f / static_cast<float>(in));
        tensors.insert_or_assign(name, uniform({out, in}, -bound, bound));
    }

    void norms(const std::string& prefix) {
        vector(prefix + ".input_layernorm.weight", hidden, 0.8f, 1.2f);
        vector(prefix + ".post_attention_layernorm.weight", hidden, 0.8f, 1.2f);
    }

    void mlp(const std::string& prefix, int down_bits) {
        quantized(prefix + ".mlp.gate_proj", intermediate, hidden, 4);
        quantized(prefix + ".mlp.up_proj", intermediate, hidden, 4);
        quantized(prefix + ".mlp.down_proj", hidden, intermediate, down_bits, 0.5f);
    }

    void full_attention(const std::string& prefix, int out_bits) {
        const auto name = prefix + ".self_attn";
        quantized(name + ".q_proj", 2 * 24 * 256, hidden, 4);
        quantized(name + ".k_proj", 4 * 256, hidden, 4);
        quantized(name + ".v_proj", 4 * 256, hidden, 4);
        quantized(name + ".o_proj", hidden, 24 * 256, out_bits, 0.5f);
        vector(name + ".q_norm.weight", 256, 0.8f, 1.2f);
        vector(name + ".k_norm.weight", 256, 0.8f, 1.2f);
    }

    void linear_attention(const std::string& prefix) {
        const auto name = prefix + ".linear_attn";
        constexpr int channels = (2 * 16 + 48) * 128;
        quantized(name + ".in_proj_qkv", channels, hidden, 4);
        quantized(name + ".in_proj_z", 48 * 128, hidden, 5);
        quantized(name + ".in_proj_a", 48, hidden, 5);
        quantized(name + ".in_proj_b", 48, hidden, 5);
        quantized(name + ".out_proj", hidden, 48 * 128, 5, 0.5f);
        tensors.insert_or_assign(name + ".conv1d.weight", uniform({channels, 4, 1}, -0.5f, 0.5f));
        vector(name + ".A_log", 48, -1.0f, 1.0f);
        vector(name + ".dt_bias", 48, -0.5f, 0.5f);
        vector(name + ".norm.weight", 128, 0.8f, 1.2f);
    }

    void build() {
        quantized("language_model.model.embed_tokens", vocab, hidden, 4, 8.0f);
        quantized("language_model.lm_head", vocab, hidden, 6, 4.0f);
        vector("language_model.model.norm.weight", hidden, 0.8f, 1.2f);
        for (int i = 0; i < layers; ++i) {
            const auto prefix = "language_model.model.layers." + std::to_string(i);
            norms(prefix);
            if (i % 4 == 3) {
                full_attention(prefix, 5);
            } else {
                linear_attention(prefix);
            }
            mlp(prefix, 5);
        }
        const std::string mtp = "language_model.mtp";
        vector(mtp + ".pre_fc_norm_embedding.weight", hidden, 0.8f, 1.2f);
        vector(mtp + ".pre_fc_norm_hidden.weight", hidden, 0.8f, 1.2f);
        vector(mtp + ".norm.weight", hidden, 0.8f, 1.2f);
        dense(mtp + ".fc.weight", hidden, 2 * hidden);
        norms(mtp + ".layers.0");
        full_attention(mtp + ".layers.0", 4);
        mlp(mtp + ".layers.0", 4);
    }
};

struct Model {
    void* handle = nullptr;
    explicit Model(const std::string& path, const std::vector<std::pair<std::string, int>>& overrides) {
        uint8_t plan[layers];
        for (int i = 0; i < layers; ++i) {
            plan[i] = i % 4 == 3 ? 0 : 1;
        }
        check(vf_text_model_new(plan, layers, 0, 0, false, group, 4, 0, false, true, &handle,
                                error, sizeof error), "model");
        const auto routing = vf::precision::testing::routing_from_env();
        vf_text_model_set_routing(handle, &routing);
        for (const auto& [name, bits] : overrides) {
            check(vf_text_quantization(handle, name.c_str(), group, bits, 0, error, sizeof error),
                  "quantization");
        }
        check(vf_text_mtp_request(handle, error, sizeof error), "mtp request");
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("open " + path);
        }
        const int loaded = vf_text_load_shard(handle, fd, path.c_str(), nullptr, 0, error, sizeof error);
        ::close(fd);
        check(loaded, "load");
        check(vf_text_model_check(handle, error, sizeof error), "check");
    }
    ~Model() { vf_text_model_free(handle); }
};

struct Session {
    void* handle = nullptr;
    int32_t next_position = 0;
    Session(const Model& model, bool mtp) {
        check(vf_text_session_new(model.handle, &handle, error, sizeof error), "session");
        if (mtp) {
            check(vf_text_mtp_enable(handle, error, sizeof error), "mtp enable");
        }
    }
    ~Session() { vf_text_session_free(handle); }

    uint32_t forward(const std::vector<uint32_t>& ids, size_t first, size_t end, float* logits,
                     bool decode = false) {
        std::vector<int32_t> positions;
        for (size_t i = first; i < end; ++i) {
            const auto p = static_cast<int32_t>(next_position + (i - first));
            positions.insert(positions.end(), {p, p, p});
        }
        uint32_t token = 0;
        const size_t readout_vocab = logits ? vocab : 0;
        uint32_t* token_id = logits ? &token : nullptr;
        const int status = decode
            ? vf_text_decode_p(handle, ids.data() + first, positions.data(), end - first, nullptr, 0,
                               logits, readout_vocab, token_id, vf::precision::exact, nullptr,
                               error, sizeof error)
            : vf_text_forward_p(handle, ids.data() + first, positions.data(), end - first, nullptr, 0,
                                logits, readout_vocab, token_id, vf::precision::exact, 0, nullptr,
                                error, sizeof error);
        check(status, decode ? "decode" : "prefill");
        next_position += static_cast<int32_t>(end - first);
        return token;
    }

    uint32_t prefill(const std::vector<uint32_t>& prompt, float* logits) {
        forward(prompt, 0, prompt_split, nullptr);
        return forward(prompt, prompt_split, prompt.size(), logits);
    }
};

// Greedy reference: tokens[k] and logits[k] predict position prompt + k.
struct Reference {
    std::vector<uint32_t> tokens;
    std::vector<std::vector<float>> logits;
};

Reference serial(const Model& model, const std::vector<uint32_t>& prompt) {
    Session session(model, false);
    Reference ref;
    ref.logits.emplace_back(vocab);
    ref.tokens.push_back(session.prefill(prompt, ref.logits.back().data()));
    for (int step = 0; step < decode_steps + 2; ++step) {
        ref.logits.emplace_back(vocab);
        const std::vector<uint32_t> id{ref.tokens.back()};
        ref.tokens.push_back(session.forward(id, 0, 1, ref.logits.back().data(), true));
    }
    return ref;
}

bool same_bits(const float* a, const float* b) {
    return std::memcmp(a, b, sizeof(float) * vocab) == 0;
}

struct Outcome {
    bool pass = true;
    int steps = 0;
    int accepted = 0;
    int stop = -1;  // Emitted tokens before EOS, or -1.
    std::vector<uint32_t> emitted;
};

// Drive verification the way the CLI does. `pick` returns the draft for the
// pair whose first token is reference index k, given the head's proposal.
Outcome run(const Model& model, const std::vector<uint32_t>& prompt, const Reference& ref,
            const std::function<uint32_t(int, uint32_t, int)>& pick, int limit,
            uint32_t eos = UINT32_MAX) {
    Session session(model, true);
    Outcome out;
    std::vector<float> seed(vocab);
    const auto first = session.prefill(prompt, seed.data());
    out.pass &= first == ref.tokens[0] && same_bits(seed.data(), ref.logits[0].data());
    std::vector<float> rows(2 * static_cast<size_t>(vocab));
    std::vector<uint32_t> queue{first};
    uint32_t head = UINT32_MAX;
    int k = 0;  // Reference index of the next token to emit.
    while (static_cast<int>(out.emitted.size()) < limit) {
        if (queue.empty()) {
            const uint32_t last = out.emitted.back();
            if (head == UINT32_MAX) {
                check(vf_text_mtp_draft(session.handle, last, &head, error, sizeof error), "draft");
            }
            const uint32_t draft = pick(k - 1, head, out.steps);
            MtpStep step{};
            check(vf_text_verify_mtp2(session.handle, last, draft, session.next_position, 2, &step,
                                      rows.data(), vocab, 0, nullptr, error, sizeof error), "verify");
            ++out.steps;
            out.accepted += step.count == 2;
            session.next_position += static_cast<int32_t>(step.count);
            for (uint32_t row = 0; row < step.count; ++row) {
                const int index = k + static_cast<int>(row);
                const bool tokens = step.tokens[row] == ref.tokens[index];
                const bool bits = same_bits(rows.data() + row * vocab, ref.logits[index].data());
                if (!tokens || !bits) {
                    std::printf("{\"mismatch\":true,\"step\":%d,\"row\":%u,\"token\":%s,\"logits\":%s}\n",
                                out.steps, row, tokens ? "true" : "false", bits ? "true" : "false");
                    out.pass = false;
                }
                queue.push_back(step.tokens[row]);
            }
            head = step.draft;
        }
        const uint32_t token = queue.front();
        queue.erase(queue.begin());
        if (token == eos) {
            out.stop = static_cast<int>(out.emitted.size());
            break;
        }
        out.emitted.push_back(token);
        ++k;
    }
    uint64_t stats[8];
    vf_text_mtp_stats(session.handle, stats);
    out.pass &= stats[6] == 1 && stats[1] == static_cast<uint64_t>(out.steps) &&
                stats[2] == static_cast<uint64_t>(out.accepted);
    return out;
}

// Serial emission with the CLI's stop rule.
std::vector<uint32_t> serial_emitted(const Reference& ref, int limit, uint32_t eos, int* stop) {
    std::vector<uint32_t> out;
    *stop = -1;
    for (int k = 0; k < limit; ++k) {
        if (ref.tokens[k] == eos) {
            *stop = k;
            break;
        }
        out.push_back(ref.tokens[k]);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: native_qwen27_mtp_parity WORK_DIR\n");
        return 2;
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        const auto path = (std::filesystem::path(argv[1]) / "qwen27_mtp_synthetic.safetensors").string();
        Builder builder;
        builder.build();
        mx::save_safetensors(path, builder.tensors, {{"format", "mlx"}});
        const auto overrides = builder.overrides;
        builder.tensors.clear();
        Model model(path, overrides);

        std::vector<uint32_t> prompt(prompt_tokens);
        for (int i = 0; i < prompt_tokens; ++i) {
            prompt[i] = static_cast<uint32_t>((i * 7919 + 13) % vocab);
        }
        const auto ref = serial(model, prompt);
        const int limit = decode_steps;
        int distinct = 0;
        for (int k = 1; k < limit; ++k) {
            distinct += ref.tokens[k] != ref.tokens[k - 1];
        }

        const auto truth = [&](int k, uint32_t, int) { return ref.tokens[k + 1]; };
        const auto wrong = [&](int k, uint32_t, int) { return (ref.tokens[k + 1] + 1) % vocab; };
        const auto alternate = [&](int k, uint32_t, int step) {
            return step % 2 == 0 ? ref.tokens[k + 1] : (ref.tokens[k + 1] + 1) % vocab;
        };
        const auto natural = [](int, uint32_t head, int) { return head; };

        bool pass = distinct > limit / 4;
        std::printf("{\"case\":\"reference\",\"distinct_transitions\":%d,\"tokens\":%d}\n",
                    distinct, limit);
        struct Case {
            const char* name;
            std::function<uint32_t(int, uint32_t, int)> pick;
        };
        const Case cases[] = {{"accept_all", truth}, {"reject_all", wrong},
                              {"alternate", alternate}, {"head", natural}};
        for (const auto& c : cases) {
            auto out = run(model, prompt, ref, c.pick, limit);
            int stop = 0;
            const auto expected = serial_emitted(ref, limit, UINT32_MAX, &stop);
            const bool ok = out.pass && out.emitted == expected;
            std::printf("{\"case\":\"%s\",\"pass\":%s,\"steps\":%d,\"accepted\":%d,\"tokens\":%zu}\n",
                        c.name, ok ? "true" : "false", out.steps, out.accepted, out.emitted.size());
            pass &= ok;
        }
        // EOS lands on the first row of an accepted pair, the second row, and a rejected row.
        const struct {
            const char* name;
            int index;
            std::function<uint32_t(int, uint32_t, int)> pick;
        } stops[] = {{"eos_accept_row0", 11, truth}, {"eos_accept_row1", 12, truth},
                     {"eos_reject", 9, wrong}, {"eos_head", 17, natural}};
        for (const auto& s : stops) {
            const uint32_t eos = ref.tokens[s.index];
            int expected_stop = 0;
            const auto expected = serial_emitted(ref, limit, eos, &expected_stop);
            auto out = run(model, prompt, ref, s.pick, limit, eos);
            const bool ok = out.pass && out.emitted == expected && out.stop == expected_stop;
            std::printf("{\"case\":\"%s\",\"pass\":%s,\"stop\":%d,\"expected_stop\":%d,\"steps\":%d}\n",
                        s.name, ok ? "true" : "false", out.stop, expected_stop, out.steps);
            pass &= ok;
        }
        // Verify vf_text_load_shard materializes BF16 and packed weights before returning:
        // overwriting the shard file in place before the first forward pass must keep 0-ULP logits.
        {
            Model frozen(path, overrides);
            const int rw = ::open(path.c_str(), O_RDWR);
            if (rw < 0) {
                throw std::runtime_error("reopen for overwrite " + path);
            }
            uint64_t header_len = 0;
            if (::pread(rw, &header_len, sizeof(header_len), 0) != sizeof(header_len)) {
                ::close(rw);
                throw std::runtime_error("read header length " + path);
            }
            const off_t data_start = static_cast<off_t>(8 + header_len);
            struct stat st {};
            if (::fstat(rw, &st) != 0 || st.st_size <= data_start) {
                ::close(rw);
                throw std::runtime_error("stat shard " + path);
            }
            const size_t payload_len = static_cast<size_t>(st.st_size - data_start);
            std::vector<uint8_t> zeros(std::min<size_t>(payload_len, 1u << 20), 0x5au);
            size_t done = 0;
            while (done < payload_len) {
                const size_t chunk = std::min(zeros.size(), payload_len - done);
                if (::pwrite(rw, zeros.data(), chunk, data_start + static_cast<off_t>(done)) !=
                    static_cast<ssize_t>(chunk)) {
                    ::close(rw);
                    throw std::runtime_error("overwrite shard " + path);
                }
                done += chunk;
            }
            ::close(rw);

            const auto frozen_ref = serial(frozen, prompt);
            bool frozen_ok = frozen_ref.tokens == ref.tokens &&
                             frozen_ref.logits.size() == ref.logits.size();
            for (size_t i = 0; frozen_ok && i < ref.logits.size(); ++i) {
                frozen_ok &= same_bits(frozen_ref.logits[i].data(), ref.logits[i].data());
            }
            std::printf("{\"case\":\"post_load_overwrite_materialized\",\"pass\":%s}\n",
                        frozen_ok ? "true" : "false");
            pass &= frozen_ok;
        }
        // Full 248,320-vocab W=1 vs W=4 mixed shortlist tier parity (A, B, full, A).
        {
            const std::vector<std::vector<uint32_t>> tier_prompts{
                std::vector<uint32_t>(32, 42),
                std::vector<uint32_t>(32, 98304 + 7),
                std::vector<uint32_t>(32, 148480 + 11),
                std::vector<uint32_t>(32, 17),
            };
            std::vector<void*> s1(4, nullptr), s4(4, nullptr);
            std::vector<uint32_t> tok1(4, 0), tok4(4, 0), d1(4, 0), d4(4, 0);
            std::vector<int32_t> pos1(4, 32), pos4(4, 32);
            std::vector<int32_t> p32(32 * 3);
            for (int i = 0; i < 32; ++i) p32[3 * i] = p32[3 * i + 1] = p32[3 * i + 2] = i;
            char err[256];
            bool mixed_ok = true;
            for (size_t i = 0; i < 4; ++i) {
                if (vf_text_session_new(model.handle, &s1[i], err, sizeof(err)) != 0 ||
                    vf_text_mtp_enable(s1[i], err, sizeof(err)) != 0 ||
                    vf_text_session_new(model.handle, &s4[i], err, sizeof(err)) != 0 ||
                    vf_text_mtp_enable(s4[i], err, sizeof(err)) != 0) {
                    throw std::runtime_error(err);
                }
                if (vf_text_forward_p(s1[i], tier_prompts[i].data(), p32.data(), 32, nullptr, 0,
                                      nullptr, vocab, &tok1[i], 0, 0, nullptr, err, sizeof(err)) != 0 ||
                    vf_text_forward_p(s4[i], tier_prompts[i].data(), p32.data(), 32, nullptr, 0,
                                      nullptr, vocab, &tok4[i], 0, 0, nullptr, err, sizeof(err)) != 0 ||
                    vf_text_mtp_draft(s1[i], tok1[i], &d1[i], err, sizeof(err)) != 0 ||
                    vf_text_mtp_draft(s4[i], tok4[i], &d4[i], err, sizeof(err)) != 0) {
                    throw std::runtime_error(err);
                }
                mixed_ok &= (tok1[i] == tok4[i] && d1[i] == d4[i]);
            }
            for (int step = 0; mixed_ok && step < 4; ++step) {
                MtpLane lanes[4];
                for (size_t i = 0; i < 4; ++i) {
                    lanes[i] = {s4[i], tok4[i], d4[i], pos4[i], 2};
                }
                MtpStep batch_steps[4]{};
                if (vf_qwen27_verify_mtp2_batch(lanes, 4, batch_steps, 0, nullptr, err, sizeof(err)) != 0) {
                    throw std::runtime_error(err);
                }
                for (size_t i = 0; i < 4; ++i) {
                    MtpStep single{};
                    if (vf_text_verify_mtp2(s1[i], tok1[i], d1[i], pos1[i], 2, &single, nullptr,
                                            vocab, 0, nullptr, err, sizeof(err)) != 0) {
                        throw std::runtime_error(err);
                    }
                    mixed_ok &= (batch_steps[i].count == single.count &&
                                 batch_steps[i].tokens[0] == single.tokens[0] &&
                                 (single.count < 2 || batch_steps[i].tokens[1] == single.tokens[1]) &&
                                 batch_steps[i].draft == single.draft);
                    tok1[i] = single.tokens[single.count - 1];
                    tok4[i] = batch_steps[i].tokens[batch_steps[i].count - 1];
                    d1[i] = single.draft;
                    d4[i] = batch_steps[i].draft;
                    pos1[i] += static_cast<int32_t>(single.count);
                    pos4[i] += static_cast<int32_t>(batch_steps[i].count);
                }
            }
            for (size_t i = 0; i < 4; ++i) {
                vf_text_session_free(s1[i]);
                vf_text_session_free(s4[i]);
            }
            std::printf("{\"case\":\"mixed_shortlist_w4_parity\",\"pass\":%s}\n",
                        mixed_ok ? "true" : "false");
            pass &= mixed_ok;
        }
        std::filesystem::remove(path);
        const bool expect_row_exact =
            vf::precision::testing::routing_from_env().row_exact_qmv != vf::precision::Override::disabled;
        uint64_t shared[5];
        vf_qwen27_row_exact_counts(shared);
        const bool route_ok = expect_row_exact ? (shared[2] > 0) : (shared[2] == 0);
        // Two-row projections served by the shared-weight row_exact_qmv kernel.
        std::printf("{\"row_exact_expected\":%s,\"row_exact_two_row_calls\":%llu,\"route_pass\":%s}\n",
                    expect_row_exact ? "true" : "false",
                    static_cast<unsigned long long>(shared[2]),
                    route_ok ? "true" : "false");
        pass &= route_ok;
        std::printf("{\"status\":\"%s\"}\n", pass ? "pass" : "fail");
        return pass ? 0 : 1;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
