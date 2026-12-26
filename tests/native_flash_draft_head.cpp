// Synthetic C++20 -Werror suite for the gated 3-bit MTP draft lm_head and
// early two-stage F_NOCACHE PLE prefetch on Qwen4-35B-A3B geometry.
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" \
//   native/deepseek41.cpp native/bailing.cpp native/inkling2.cpp tests/native_flash_draft_head.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_flash_draft_head
// target/native_flash_draft_head

#include "text.cpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
namespace mx = mlx::core;
using vf::Array;
using vf::Quant;
using vf::Weights;

int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                 \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

char error_buffer[1024];

void ok(int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string(what) + ": " + error_buffer);
    }
}

Array normal(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype = mx::bfloat16) {
    auto x = mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
    x = mx::astype(x, dtype);
    mx::eval(x);
    return x;
}

void affine(Weights& w, const std::string& name, const mx::Shape& shape, int group, int bits,
            uint64_t seed, float scale = 0.02f) {
    if (shape.size() == 2 && shape[0] > 32768) {
        std::vector<Array> w_parts, s_parts, b_parts;
        for (int r0 = 0; r0 < shape[0]; r0 += 32768) {
            const int r1 = std::min(shape[0], r0 + 32768);
            auto dense = mx::random::normal({r1 - r0, shape[1]}, mx::bfloat16, 0.0f, scale,
                                            mx::random::key(seed + static_cast<uint64_t>(r0)));
            auto packed = mx::quantize(dense, group, bits);
            mx::eval(packed);
            w_parts.push_back(std::move(packed[0]));
            s_parts.push_back(std::move(packed[1]));
            b_parts.push_back(std::move(packed[2]));
        }
        auto pw = mx::concatenate(std::move(w_parts), 0);
        auto ps = mx::concatenate(std::move(s_parts), 0);
        auto pb = mx::concatenate(std::move(b_parts), 0);
        mx::eval(pw, ps, pb);
        mx::synchronize();
        mx::clear_cache();
        w.overrides.insert_or_assign(name, Quant{group, bits});
        w.tensors.insert_or_assign(name + ".weight", std::move(pw));
        w.tensors.insert_or_assign(name + ".scales", std::move(ps));
        w.tensors.insert_or_assign(name + ".biases", std::move(pb));
        return;
    }
    auto dense = mx::random::normal(shape, mx::bfloat16, 0.0f, scale, mx::random::key(seed));
    auto packed = mx::quantize(dense, group, bits);
    mx::eval(packed);
    mx::synchronize();
    mx::clear_cache();
    w.overrides.insert_or_assign(name, Quant{group, bits});
    w.tensors.insert_or_assign(name + ".weight", packed[0]);
    w.tensors.insert_or_assign(name + ".scales", packed[1]);
    w.tensors.insert_or_assign(name + ".biases", packed[2]);
}

void dense(Weights& w, const std::string& name, Array value) {
    w.tensors.insert_or_assign(name, std::move(value));
}

struct Geo {
    int hidden, rank, q_heads, value_heads, experts, top_k, inner, ple_width;
};

constexpr Geo a3b{2048, 256, 16, 32, 256, 8, 512, 128};
constexpr uint32_t eos_token = 248046;
constexpr int num_layers = 2;

void hyper_connection(Weights& w, const std::string& prefix, const Geo& g, bool inject, uint64_t seed) {
    const int width = 4 * g.hidden;
    dense(w, prefix + ".hc_norm.weight", normal({width}, seed, 0.1f));
    affine(w, prefix + ".input_mix_weight_down", {g.rank, width}, 64, 8, seed + 1, 0.02f);
    affine(w, prefix + ".input_mix_weight_up", {width, g.rank}, 64, 8, seed + 2, 0.05f);
    if (inject) {
        affine(w, prefix + ".block_inject_weight", {4, width}, 64, 8, seed + 3, 0.02f);
    }
}

void moe_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto mlp = prefix + ".mlp";
    dense(w, mlp + ".gate.weight", normal({g.experts, g.hidden}, seed, 0.03f));
    affine(w, mlp + ".switch_mlp.gate_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 1);
    affine(w, mlp + ".switch_mlp.up_proj", {g.experts, g.inner, g.hidden}, 64, 4, seed + 2);
    affine(w, mlp + ".switch_mlp.down_proj", {g.experts, g.hidden, g.inner}, 64, 4, seed + 3);
    affine(w, mlp + ".shared_expert.gate_proj", {g.inner, g.hidden}, 128, 8, seed + 4);
    affine(w, mlp + ".shared_expert.up_proj", {g.inner, g.hidden}, 128, 8, seed + 5);
    affine(w, mlp + ".shared_expert.down_proj", {g.hidden, g.inner}, 128, 8, seed + 6);
    affine(w, mlp + ".shared_expert_gate", {1, g.hidden}, 64, 8, seed + 7, 0.05f);
}

void gdn_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".linear_attn";
    const int value_width = g.value_heads * 128;
    const int channels = 2 * 16 * 128 + value_width;
    affine(w, name + ".in_proj_qkv", {channels, g.hidden}, 64, 8, seed);
    affine(w, name + ".in_proj_z", {value_width, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".in_proj_a", {g.value_heads, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".in_proj_b", {g.value_heads, g.hidden}, 64, 8, seed + 3);
    affine(w, name + ".out_proj", {g.hidden, value_width}, 64, 8, seed + 4);
    dense(w, name + ".conv1d.weight", normal({channels, 4, 1}, seed + 5, 0.3f));
    dense(w, name + ".A_log", normal({g.value_heads}, seed + 6, 0.5f, mx::float32));
    dense(w, name + ".dt_bias", normal({g.value_heads}, seed + 7, 0.5f));
    dense(w, name + ".norm.weight",
          mx::astype(mx::add(normal({128}, seed + 8, 0.1f), Array(1.0f)), mx::bfloat16));
}

void qsa_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto name = prefix + ".self_attn";
    affine(w, name + ".q_proj", {2 * g.q_heads * 256, g.hidden}, 64, 8, seed);
    affine(w, name + ".k_proj", {512, g.hidden}, 64, 8, seed + 1);
    affine(w, name + ".v_proj", {512, g.hidden}, 64, 8, seed + 2);
    affine(w, name + ".o_proj", {g.hidden, g.q_heads * 256}, 64, 8, seed + 3);
    dense(w, name + ".q_norm.weight", normal({256}, seed + 4, 0.1f));
    dense(w, name + ".k_norm.weight", normal({256}, seed + 5, 0.1f));
    affine(w, name + ".indexer.index_qk_proj", {640, g.hidden}, 64, 8, seed + 6, 0.03f);
    dense(w, name + ".indexer.q_layernorm.weight", normal({128}, seed + 7, 0.1f));
    dense(w, name + ".indexer.k_layernorm.weight", normal({128}, seed + 8, 0.1f));
}

int ple_layer(Weights& w, const std::string& prefix, const Geo& g, uint64_t seed) {
    const auto ple = prefix + ".ple.";
    const int width = 4 * g.hidden;
    affine(w, ple + "key_proj", {width, g.hidden}, 64, 8, seed);
    affine(w, ple + "value_proj", {g.hidden, g.hidden}, 64, 8, seed + 1);
    for (const auto* leaf : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        dense(w, ple + leaf, normal({width}, seed + 2, 0.1f));
        ++seed;
    }
    dense(w, ple + "conv1d.weight", normal({width, 4, 1}, seed + 5, 0.3f));
    const auto embedding = ple + "ple_embedding";
    const int64_t multipliers[] = {1000003, 2000029, 3000017};
    std::vector<int64_t> sizes, offsets;
    int64_t rows = 0;
    for (int head = 0; head < 16; ++head) {
        sizes.push_back(997 + 13 * head);
        offsets.push_back(rows);
        rows += sizes.back();
    }
    dense(w, embedding + ".layer_multipliers", Array(multipliers, {3}, mx::int64));
    dense(w, embedding + ".ngram_heads_vocab_sizes", Array(sizes.data(), {16}, mx::int64));
    dense(w, embedding + ".ngram_heads_offsets", Array(offsets.data(), {16}, mx::int64));
    dense(w, embedding + ".weight_scale", Array(1.0f, mx::bfloat16));
    const int shard_rows = static_cast<int>(((rows + 511) / 512 * 512) / 128);
    for (int shard = 0; shard < 128; ++shard) {
        affine(w, embedding + ".ngram_embedding.shards." + std::to_string(shard),
               {shard_rows, g.ple_width}, 32, 4, seed + 100 + shard, 0.5f);
    }
    return shard_rows;
}

void mtp_head(Weights& w, const Geo& g, uint64_t seed) {
    affine(w, "mtp.fc_embedding", {g.hidden, g.hidden}, 64, 8, seed);
    affine(w, "mtp.fc_hidden", {g.hidden, g.hidden}, 64, 8, seed + 1);
    dense(w, "mtp.pre_fc_norm_embedding.weight", normal({g.hidden}, seed + 2, 0.1f));
    dense(w, "mtp.pre_fc_norm_hidden.weight", normal({4 * g.hidden}, seed + 3, 0.1f));
    hyper_connection(w, "mtp.hyper_connection_mixer", g, false, seed + 10);
    hyper_connection(w, "mtp.layers.0.attn_hyper_connection", g, true, seed + 20);
    hyper_connection(w, "mtp.layers.0.mlp_hyper_connection", g, true, seed + 30);
    qsa_layer(w, "mtp.layers.0", g, seed + 40);
    moe_layer(w, "mtp.layers.0", g, seed + 60);
}

struct SynthPleStream {
    uint64_t prefetches_launched = 0;
    uint64_t prefetches_hit = 0;
    uint64_t fallback_reads = 0;
    int shard_rows = 8;
    int head_width = 128;
    std::vector<uint64_t> cached_keys;
    std::vector<std::vector<uint64_t>> inflight_keys;
};

std::vector<uint64_t> compute_keys(const SynthPleStream& st, const vf::ple_detail::Hash* hash,
                                   const uint32_t* tokens, size_t count, uint32_t eos,
                                   const uint32_t* history_two) {
    const vf::ple_detail::HashTables tables{*hash, st.shard_rows};
    std::array<uint32_t, 2> history{history_two[0], history_two[1]};
    std::vector<uint64_t> keys;
    keys.reserve(count * vf::ple_detail::heads);
    for (size_t i = 0; i < count; ++i) {
        vf::ple_detail::hash_token(tokens[i], eos, tables, history, [&](int32_t shard, int32_t row) {
            keys.push_back((static_cast<uint64_t>(shard) << 32) | static_cast<uint32_t>(row));
        });
    }
    return keys;
}

bool synth_pack_rows(const void* tables, const vf::ple_detail::Hash* hash, const uint32_t* tokens,
                     size_t count, uint32_t eos, uint32_t* history_two,
                     uint8_t* weight, uint8_t* scales, uint8_t* biases) {
    auto* st = const_cast<SynthPleStream*>(static_cast<const SynthPleStream*>(tables));
    const auto needed = compute_keys(*st, hash, tokens, count, eos, history_two);
    bool hit_any = false;
    for (const auto& entry : st->inflight_keys) {
        for (uint64_t k : entry) {
            if (std::find(needed.begin(), needed.end(), k) != needed.end()) {
                hit_any = true;
            }
            st->cached_keys.push_back(k);
        }
    }
    st->inflight_keys.clear();
    if (hit_any) {
        ++st->prefetches_hit;
    }
    for (uint64_t k : needed) {
        if (std::find(st->cached_keys.begin(), st->cached_keys.end(), k) == st->cached_keys.end()) {
            ++st->fallback_reads;
            st->cached_keys.push_back(k);
        }
    }
    const size_t rows = count * vf::ple_detail::heads;
    const size_t w_bytes = rows * (st->head_width * 4 / 32) * 4;
    const size_t g_bytes = rows * (st->head_width / 32) * 2;
    std::memset(weight, 0x22, w_bytes);
    std::memset(scales, 0x3c, g_bytes);
    std::memset(biases, 0x00, g_bytes);
    for (size_t i = 0; i < count; ++i) {
        history_two[0] = history_two[1];
        history_two[1] = tokens[i];
    }
    return true;
}

void synth_prefetch_rows(const void* tables, const vf::ple_detail::Hash* hash, const uint32_t* tokens,
                         size_t count, uint32_t eos, const uint32_t* history_two) {
    auto* st = const_cast<SynthPleStream*>(static_cast<const SynthPleStream*>(tables));
    const auto keys = compute_keys(*st, hash, tokens, count, eos, history_two);
    const bool already_inflight = std::all_of(keys.begin(), keys.end(), [&](uint64_t k) {
        if (std::find(st->cached_keys.begin(), st->cached_keys.end(), k) != st->cached_keys.end()) {
            return true;
        }
        return std::any_of(st->inflight_keys.begin(), st->inflight_keys.end(), [&](const auto& entry) {
            return std::find(entry.begin(), entry.end(), k) != entry.end();
        });
    });
    if (already_inflight) {
        return;
    }
    ++st->prefetches_launched;
    st->inflight_keys.push_back(keys);
}

void* make_model(bool mtp, int head_bits = 6, SynthPleStream* stream_ple = nullptr,
                 bool draft_head_allowed = true) {
    std::vector<uint8_t> plan;
    for (int i = 0; i < num_layers; ++i) {
        const bool is_qsa = (i % 2 == 1);
        plan.push_back(static_cast<uint8_t>((is_qsa ? 0 : 1) | (i == 0 ? 2 : 0)));
    }
    void* handle = nullptr;
    ok(vf_text_model_new(plan.data(), plan.size(), eos_token, a3b.top_k, true, 64, 8, 0,
                         false, false, &handle, error_buffer, sizeof(error_buffer)),
       "model");
    auto& model = *static_cast<vf::Model*>(handle);
    vf_text_flash_batch_defaults(handle);
    vf_flash_mtp_draft_head_policy(handle, draft_head_allowed);
    auto& w = model.weights;
    affine(w, vf::embedding_name, {vf::vocabulary, a3b.hidden}, 64, 8, 11, 1.0f);
    affine(w, vf::head_name, {vf::vocabulary, a3b.hidden}, 64, head_bits, 12, 0.03f);
    hyper_connection(w, vf::mixer_name, a3b, false, 20);
    int ple_shard_rows = 0;
    for (int i = 0; i < num_layers; ++i) {
        const auto prefix = "language_model.model.layers." + std::to_string(i);
        const uint64_t seed = 1000 + 100 * static_cast<uint64_t>(i);
        hyper_connection(w, prefix + ".attn_hyper_connection", a3b, true, seed);
        hyper_connection(w, prefix + ".mlp_hyper_connection", a3b, true, seed + 10);
        if (i % 2 == 1) {
            qsa_layer(w, prefix, a3b, seed + 20);
        } else {
            gdn_layer(w, prefix, a3b, seed + 20);
        }
        if (i == 0) {
            ple_shard_rows = ple_layer(w, prefix, a3b, seed + 40);
        }
        moe_layer(w, prefix, a3b, seed + 60);
    }
    mtp_head(w, a3b, 9000);
    if (stream_ple) {
        stream_ple->shard_rows = ple_shard_rows;
        vf_text_set_ple_stream_layer(handle, 0, stream_ple, static_cast<size_t>(ple_shard_rows),
                                     a3b.ple_width, 32, 4, UINT32_MAX, false,
                                     synth_pack_rows, synth_prefetch_rows, true);
    }
    if (mtp) {
        ok(vf_text_mtp_request(handle, error_buffer, sizeof(error_buffer)), "mtp request");
    }
    ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "model check");
    return handle;
}

std::vector<uint32_t> make_prompt(int length, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> ids(length);
    for (auto& id : ids) {
        id = rng() % 248000;
    }
    ids[length / 3] = eos_token;
    return ids;
}

std::vector<int32_t> make_positions(int first, int count) {
    std::vector<int32_t> p;
    for (int i = 0; i < count; ++i) {
        p.insert(p.end(), 3, first + i);
    }
    return p;
}

uint32_t prefill(void* session, const std::vector<uint32_t>& ids) {
    uint32_t seed = 0;
    const auto pos = make_positions(0, static_cast<int>(ids.size()));
    ok(vf_text_forward_p(session, ids.data(), pos.data(), ids.size(), nullptr, 0, nullptr,
                         vf::vocabulary, &seed, vf::precision::exact, 0, nullptr, error_buffer, sizeof(error_buffer)),
       "prefill");
    return seed;
}

std::vector<uint32_t> decode_plain(void* model, const std::vector<uint32_t>& prompt, int count) {
    void* session = nullptr;
    ok(vf_text_session_new_bounded(model, prompt.size() + count + 16, &session,
                                   error_buffer, sizeof(error_buffer)),
       "session plain");
    std::vector<uint32_t> out;
    uint32_t tok = prefill(session, prompt);
    out.push_back(tok);
    int pos = static_cast<int>(prompt.size());
    const auto steps_before = vf::flash_decode_eval::counts.steps;
    for (int i = 1; i < count; ++i) {
        const auto p = make_positions(pos, 1);
        uint32_t next = 0;
        ok(vf_text_decode_p(session, &tok, p.data(), 1, nullptr, 0, nullptr, vf::vocabulary, &next,
                            vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
           "plain decode");
        out.push_back(next);
        tok = next;
        ++pos;
    }
    if (count > 1) {
        CHECK(vf::flash_decode_eval::counts.steps > steps_before,
              "plain Flash decode did not enter flash_decode_eval path");
    }
    vf_text_session_free(session);
    return out;
}

std::vector<uint32_t> decode_mtp(void* model, const std::vector<uint32_t>& prompt, int count) {
    void* session = nullptr;
    ok(vf_text_session_new_bounded(model, prompt.size() + count + 16, &session,
                                   error_buffer, sizeof(error_buffer)),
       "session mtp");
    ok(vf_text_mtp_enable(session, error_buffer, sizeof(error_buffer)), "mtp enable");
    std::vector<uint32_t> out;
    uint32_t tok = prefill(session, prompt);
    out.push_back(tok);
    uint32_t draft = 0;
    ok(vf_text_mtp_draft(session, tok, &draft, error_buffer, sizeof(error_buffer)), "mtp draft");
    int pos = static_cast<int>(prompt.size());
    while (static_cast<int>(out.size()) < count) {
        const int rem = count - static_cast<int>(out.size());
        if (rem >= 2) {
            vf::MtpStep step{};
            ok(vf_text_verify_mtp2(session, tok, draft, pos,
                                   static_cast<uint32_t>(std::min(rem, 8)), &step, nullptr, 0, 0, nullptr,
                                   error_buffer, sizeof(error_buffer)),
               "mtp verify");
            for (uint32_t k = 0; k < step.count; ++k) {
                out.push_back(step.tokens[k]);
            }
            tok = step.tokens[step.count - 1];
            draft = step.draft;
            pos += static_cast<int>(step.count);
        } else {
            const auto p = make_positions(pos, 1);
            uint32_t next = 0;
            ok(vf_text_decode_p(session, &tok, p.data(), 1, nullptr, 0, nullptr, vf::vocabulary, &next,
                                vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
               "tail decode");
            out.push_back(next);
            ++pos;
        }
    }
    vf_text_session_free(session);
    return out;
}

std::vector<std::vector<uint32_t>> decode_mtp_batch2(
    void* model, const std::vector<uint32_t>& p0, const std::vector<uint32_t>& p1, int steps) {
    std::array<void*, 2> sessions{};
    std::array<uint32_t, 2> tok{};
    std::array<uint32_t, 2> draft{};
    std::array<int, 2> pos{};
    std::vector<std::vector<uint32_t>> out(2);
    const std::array<const std::vector<uint32_t>*, 2> prompts{&p0, &p1};
    for (int n = 0; n < 2; ++n) {
        ok(vf_text_session_new_bounded(model, prompts[n]->size() + 2 * steps + 16, &sessions[n],
                                       error_buffer, sizeof(error_buffer)),
           "batch session");
        ok(vf_text_mtp_enable(sessions[n], error_buffer, sizeof(error_buffer)), "batch mtp enable");
        tok[n] = prefill(sessions[n], *prompts[n]);
        out[n].push_back(tok[n]);
        ok(vf_text_mtp_draft(sessions[n], tok[n], &draft[n], error_buffer, sizeof(error_buffer)),
           "batch draft");
        pos[n] = static_cast<int>(prompts[n]->size());
    }
    for (int s = 0; s < steps; ++s) {
        std::array<vf::MtpLane, 2> lanes{
            vf::MtpLane{static_cast<vf::Session*>(sessions[0]), tok[0], draft[0], pos[0], 2},
            vf::MtpLane{static_cast<vf::Session*>(sessions[1]), tok[1], draft[1], pos[1], 2},
        };
        std::array<vf::MtpStep, 2> res{};
        ok(vf_flash_verify_mtp2_batch(lanes.data(), 2, res.data(), 0, nullptr, error_buffer, sizeof(error_buffer)),
           "batch verify");
        for (int n = 0; n < 2; ++n) {
            for (uint32_t k = 0; k < res[n].count; ++k) {
                out[n].push_back(res[n].tokens[k]);
            }
            tok[n] = res[n].tokens[res[n].count - 1];
            draft[n] = res[n].draft;
            pos[n] += static_cast<int>(res[n].count);
        }
    }
    for (auto* s : sessions) {
        vf_text_session_free(s);
    }
    return out;
}

void test_draft_shortlist_state() {
    using namespace vf::flash_mtp;
    DraftShortlist english, other;
    const std::array broad{uint32_t(shortlist_b)};
    const std::array chinese{uint32_t(shortlist_a)};
    const std::array narrow{uint32_t{17}};
    const std::array special{uint32_t(first_special)};
    std::array<uint32_t, 64> suffix{};
    suffix.fill(narrow[0]);
    english.prefill(broad, 0);
    english.prefill(std::span(suffix).first(63), 1);
    english.prefill(special, 64);
    CHECK(english.tier() == DraftTier::full, "special or chunk boundary dropped a recent wide token");
    english.prefill(narrow, 65);
    CHECK(english.tier() == DraftTier::a, "older prompt text locked the tier");
    other.prefill(chinese, 0);
    CHECK(other.tier() == DraftTier::b && english.tier() == DraftTier::a, "prompt tiers crossed lanes");

    english.commit(chinese, 66);
    CHECK(english.tier() == DraftTier::b, "A did not widen to B");
    english.commit(broad, 67);
    CHECK(english.tier() == DraftTier::full, "B did not widen to full");
    other.commit(narrow, 1);
    CHECK(other.tier() == DraftTier::b, "another lane changed the streak");

    std::array<uint32_t, 23> streak{};
    streak.fill(chinese[0]);
    english.commit(streak, 68);
    english.commit(streak, 68);
    english.commit(special, 91);
    CHECK(english.tier() == DraftTier::full, "replayed or special tokens advanced the B streak");
    english.commit(chinese, 92);
    CHECK(english.tier() == DraftTier::b, "full did not narrow to B");
    streak.fill(narrow[0]);
    english.commit(streak, 93);
    CHECK(english.tier() == DraftTier::b, "B narrowed too early");
    english.commit(narrow, 116);
    CHECK(english.tier() == DraftTier::a, "B did not narrow to A");
    english.commit(broad, 117);
    CHECK(english.tier() == DraftTier::full && other.tier() == DraftTier::b, "A did not widen independently");
    std::puts("PASS: draft_shortlist_state");
}

void test_draft_shortlist_readout(const vf::Model& model) {
    using namespace vf::flash_mtp;
    const auto head = shortlist_head(model.weights, vf::head_name);
    const auto x = normal({1, a3b.hidden}, 802, 0.25f);
    auto full = model.weights.linear(x, vf::head_name);
    mx::eval(full, head.weight, head.scales, head.biases);
    CHECK(model.flash_mtp->shortlist && !model.flash_mtp->draft_head, "shared Q4 head did not opt in");
    const std::array tensors{&head.weight, &head.scales, &head.biases};
    for (int end : {shortlist_a, shortlist_b}) {
        // Let prior readouts release their temporary buffers before sampling.
        mx::synchronize();
        const auto active = mx::get_active_memory();
        std::vector<Array> views;
        views.reserve(2 * tensors.size());
        for (const auto* tensor : tensors) {
            views.push_back(mx::slice(*tensor, {0, 0}, {end, tensor->shape(1)}));
            views.push_back(mx::slice(*tensor, {shortlist_tail, 0}, {shortlist_vocab, tensor->shape(1)}));
        }
        mx::eval(views);
        mx::synchronize();
        CHECK(mx::get_active_memory() == active, "shortlist slices added resident bytes");
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto* tensor = tensors[i];
            const auto& early = views[2 * i];
            const auto& tail = views[2 * i + 1];
            CHECK(early.data_shared_ptr() == tensor->data_shared_ptr() &&
                  tail.data_shared_ptr() == tensor->data_shared_ptr() &&
                  tail.offset() == tensor->offset() + int64_t(shortlist_tail) * tensor->shape(1) *
                                   static_cast<int64_t>(tensor->itemsize()),
                  "shortlist slice copied weights or lost its offset");
        }
        const auto prefix = shortlist_logits(x, head, 0, end);
        const auto tail = shortlist_logits(x, head, shortlist_tail, shortlist_vocab);
        for (const auto& [actual, first, upper] :
             {std::tuple{prefix, 0, end}, std::tuple{tail, shortlist_tail, shortlist_vocab}}) {
            const auto expected = mx::slice(full, {0, first}, {1, upper});
            CHECK(mx::array_equal(mx::view(actual, mx::uint16), mx::view(expected, mx::uint16)).item<bool>(),
                  "shortlist logits changed BF16 bits");
        }
        auto selected = shortlist_argmax(prefix, tail);
        const auto prefix_max = mx::astype(mx::max(prefix), mx::float32).item<float>();
        const auto tail_max = mx::astype(mx::max(tail), mx::float32).item<float>();
        const uint32_t expected = tail_max > prefix_max
            ? shortlist_tail + mx::argmax(tail, 1).item<uint32_t>() : mx::argmax(prefix, 1).item<uint32_t>();
        CHECK(selected.item<uint32_t>() == expected, "shortlist argmax did not restore the global ID");
        const auto full_id = mx::argmax(full, 1).item<uint32_t>();
        if (full_id < uint32_t(end) || full_id >= uint32_t(shortlist_tail)) {
            CHECK(expected == full_id, "retained full-vocabulary winner changed");
        }
        std::optional<Array> predicted;
        const auto tier = end == shortlist_a ? DraftTier::a : DraftTier::b;
        CHECK(vf::flash_mtp_draft_readout(model, x, tier, &predicted).item<uint32_t>() == expected &&
              predicted.has_value(), "single-stream draft did not use its shortlist tier");
    }
    const Array prefix({1.f, 5.f, 5.f}, {1, 3}, mx::float32);
    const Array tie({5.f, 5.f}, {1, 2}, mx::float32);
    const Array tail_wins({5.f, 6.f}, {1, 2}, mx::float32);
    CHECK(shortlist_argmax(prefix, tie).item<uint32_t>() == 1, "tie did not choose the lower ID");
    CHECK(shortlist_argmax(prefix, tail_wins).item<uint32_t>() == shortlist_tail + 1, "tail offset lost");
    std::optional<Array> full_input;
    CHECK(vf::flash_mtp_draft_readout(model, x, DraftTier::full, &full_input).item<uint32_t>() ==
          mx::argmax(full, 1).item<uint32_t>() && !full_input.has_value(), "full tier retained its projection input");
    setenv("VESPERFORGE_MTP_FULL_VOCAB", "1", 1);
    std::optional<Array> bypassed;
    CHECK(vf::flash_mtp_draft_readout(model, x, DraftTier::a, &bypassed).item<uint32_t>() ==
          mx::argmax(full, 1).item<uint32_t>() && !bypassed.has_value(), "stock readout switch did not bypass slices");
    unsetenv("VESPERFORGE_MTP_FULL_VOCAB");
    std::puts("PASS: draft_shortlist_readout");
}

void test_draft_shortlist_sessions(void* model) {
    using namespace vf::flash_mtp;
    const std::vector<uint32_t> prompt_a(16, 17), prompt_b(16, shortlist_a);
    setenv("VESPERFORGE_MTP_FULL_VOCAB", "1", 1);
    const auto stock_a = decode_mtp(model, prompt_a, 8);
    const auto stock_b = decode_mtp(model, prompt_b, 8);
    unsetenv("VESPERFORGE_MTP_FULL_VOCAB");
    CHECK(decode_mtp(model, prompt_a, 8) == stock_a, "A changed committed target IDs");
    CHECK(decode_mtp(model, prompt_b, 8) == stock_b, "B changed committed target IDs");

    void* opaque = nullptr;
    ok(vf_text_session_new_bounded(model, 48, &opaque, error_buffer, sizeof(error_buffer)), "shortlist session");
    ok(vf_text_mtp_enable(opaque, error_buffer, sizeof(error_buffer)), "shortlist enable");
    auto& session = *static_cast<vf::Session*>(opaque);
    prefill(opaque, prompt_a);
    CHECK(session.flash_mtp->shortlist.tier() == DraftTier::a, "prefill did not seed the prompt tier");
    uint64_t mark = 0;
    ok(vf_text_session_savepoint(opaque, false, &mark, error_buffer, sizeof(error_buffer)), "shortlist savepoint");
    const uint32_t token = shortlist_a;
    const auto pos = make_positions(static_cast<int>(prompt_a.size()), 1);
    uint32_t next = 0;
    ok(vf_text_decode_p(opaque, &token, pos.data(), 1, nullptr, 0, nullptr, vf::vocabulary, &next,
                        vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)), "widen shortlist");
    CHECK(session.flash_mtp->shortlist.tier() == DraftTier::b, "plain commit did not widen the tier");
    ok(vf_text_session_rollback(opaque, mark, error_buffer, sizeof(error_buffer)), "shortlist rollback");
    CHECK(!session.flash_mtp->valid && session.flash_mtp->shortlist.tier() == DraftTier::full,
          "rollback retained the discarded draft tier");
    ok(vf_text_session_reset(opaque, error_buffer, sizeof(error_buffer)), "shortlist reset");
    prefill(opaque, prompt_b);
    CHECK(session.flash_mtp->valid && session.flash_mtp->shortlist.tier() == DraftTier::b,
          "reset retained the previous prompt tier");
    vf_text_session_free(opaque);
    std::puts("PASS: draft_shortlist_target_parity");
}

void test_draft_head_policy_and_zero_ulp() {
    const auto p0 = make_prompt(32, 101);
    const auto p1 = make_prompt(40, 202);
    constexpr int decode_count = 16;

    // 2048 * 3 / 32 = 192 u32 (768 B) + 32 scales (64 B) + 32 biases (64 B) = 896 B/row.
    constexpr uint64_t bytes_per_row_3b = 896;
    constexpr uint64_t expected_248k_bytes = uint64_t{vf::vocabulary} * bytes_per_row_3b;

    // 1) Baseline --no-mtp (6-bit lm_head) and default MTP (auto-enables 3-bit 248K draft head).
    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    unsetenv("VESPERFORGE_PLE_PREFETCH_EARLY");

    void* plain_model = make_model(false, 6);
    const uint64_t base_bytes = vf_text_model_weight_bytes(plain_model);
    const auto plain_tokens0 = decode_plain(plain_model, p0, decode_count);
    const auto plain_tokens1 = decode_plain(plain_model, p1, decode_count);
    vf_text_model_free(plain_model);
    mx::synchronize();
    mx::clear_cache();

    void* default_mtp = make_model(true, 6);
    std::array<uint64_t, 6> default_stats{};
    vf_flash_mtp_draft_head_stats(default_mtp, default_stats.data());
    const uint64_t default_bytes = vf_text_model_weight_bytes(default_mtp);
    CHECK(default_stats[0] == 1 && default_stats[1] == 3 && default_stats[2] == vf::vocabulary &&
          default_stats[3] == 64 && default_stats[4] == expected_248k_bytes,
          "default 6-bit checkpoint should enable full 248K 3-bit draft head");
    CHECK(default_bytes == base_bytes + expected_248k_bytes,
          "default 3-bit total weight bytes mismatch: %llu vs %llu",
          (unsigned long long)default_bytes, (unsigned long long)(base_bytes + expected_248k_bytes));

    const auto mtp_default_tokens = decode_mtp(default_mtp, p0, decode_count);
    CHECK(mtp_default_tokens == plain_tokens0, "default 3-bit MTP W=1 output differs from --no-mtp");
    vf_flash_mtp_draft_head_stats(default_mtp, default_stats.data());
    CHECK(default_stats[5] > 0, "default 3-bit draft head was not invoked on W=1");
    const uint64_t calls_after_w1 = default_stats[5];
    const auto mtp_default_batch = decode_mtp_batch2(default_mtp, p0, p1, 4);
    CHECK(std::equal(mtp_default_batch[0].begin(), mtp_default_batch[0].end(), plain_tokens0.begin()),
          "default 3-bit MTP W=2 lane 0 differs");
    CHECK(std::equal(mtp_default_batch[1].begin(), mtp_default_batch[1].end(), plain_tokens1.begin()),
          "default 3-bit MTP W=2 lane 1 differs");
    vf_flash_mtp_draft_head_stats(default_mtp, default_stats.data());
    CHECK(default_stats[5] == calls_after_w1 + 2, "W>1 batch draft must use shared lm_head");
    vf_text_model_free(default_mtp);
    mx::synchronize();
    mx::clear_cache();

    // 2) VESPERFORGE_MTP_DRAFT_HEAD_BITS=0 disables the 3-bit draft head (0 B extra).
    setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "0", 1);
    void* off_mtp = make_model(true, 6);
    std::array<uint64_t, 6> off_stats{};
    vf_flash_mtp_draft_head_stats(off_mtp, off_stats.data());
    CHECK(off_stats[0] == 0 && off_stats[4] == 0, "BITS=0 should disable draft head");
    CHECK(vf_text_model_weight_bytes(off_mtp) == base_bytes, "BITS=0 should add 0 B");
    CHECK(decode_mtp(off_mtp, p0, decode_count) == plain_tokens0, "BITS=0 W=1 differs");
    const auto off_batch = decode_mtp_batch2(off_mtp, p0, p1, 4);
    CHECK(std::equal(off_batch[0].begin(), off_batch[0].end(), plain_tokens0.begin()), "BITS=0 W=2 lane 0");
    CHECK(std::equal(off_batch[1].begin(), off_batch[1].end(), plain_tokens1.begin()), "BITS=0 W=2 lane 1");
    vf_text_model_free(off_mtp);
    mx::synchronize();
    mx::clear_cache();

    // 3) Tight-memory policy fallback (draft_head_allowed=false) keeps 0 B shared lm_head.
    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    void* tight_mtp = make_model(true, 6, nullptr, false);
    std::array<uint64_t, 6> tight_stats{};
    vf_flash_mtp_draft_head_stats(tight_mtp, tight_stats.data());
    CHECK(tight_stats[0] == 0 && tight_stats[4] == 0, "tight-memory policy should disable draft head");
    CHECK(vf_text_model_weight_bytes(tight_mtp) == base_bytes, "tight-memory policy should add 0 B");
    CHECK(decode_mtp(tight_mtp, p0, decode_count) == plain_tokens0, "tight-memory W=1 differs");
    vf_text_model_free(tight_mtp);
    mx::synchronize();
    mx::clear_cache();

    // 4) <=4-bit shared lm_head defaults to 0 B shared lm_head, while BITS=3 forces it on.
    void* plain_4b = make_model(false, 4);
    const uint64_t base_4b_bytes = vf_text_model_weight_bytes(plain_4b);
    const auto plain_4b_tokens = decode_plain(plain_4b, p0, decode_count);
    vf_text_model_free(plain_4b);
    mx::synchronize();
    mx::clear_cache();

    void* default_4b = make_model(true, 4);
    std::array<uint64_t, 6> stats_4b{};
    vf_flash_mtp_draft_head_stats(default_4b, stats_4b.data());
    CHECK(stats_4b[0] == 0 && stats_4b[4] == 0, "4-bit lm_head should default to 0 B shared head");
    CHECK(vf_text_model_weight_bytes(default_4b) == base_4b_bytes, "4-bit lm_head changed bytes");
    CHECK(decode_mtp(default_4b, p0, decode_count) == plain_4b_tokens, "4-bit default W=1 differs");
    test_draft_shortlist_readout(*static_cast<const vf::Model*>(default_4b));
    test_draft_shortlist_sessions(default_4b);
    {
        using namespace vf::flash_mtp;
        const auto& m = *static_cast<const vf::Model*>(default_4b);
        const auto head = shortlist_head(m.weights, vf::head_name);
        const auto x4 = mx::astype(mx::random::normal({4, 2048}, mx::float32, 0.0f, 1.0f, mx::random::key(909)),
                                   mx::bfloat16);
        mx::eval(x4);
        {
            vf::precision::Context ctx{};
            ctx.phase = vf::precision::Phase::decode;
            ctx.default_row_exact_qmv = true;
            vf::precision::Scope scope(ctx);
            const uint64_t calls_before = vf::row_exact_qmv::calls[4];
            for (const int end : {shortlist_a, shortlist_b}) {
                const auto p4 = shortlist_logits(x4, head, 0, end, &m.weights, true);
                const auto t4 = shortlist_logits(x4, head, shortlist_tail, shortlist_vocab, &m.weights, true);
                const auto ids4 = shortlist_argmax_rows(p4, t4);
                mx::eval(p4, t4, ids4);
                CHECK(ids4.shape() == mx::Shape{4}, "batched shortlist_argmax_rows shape mismatch");
                const auto* got = ids4.data<uint32_t>();
                for (int r = 0; r < 4; ++r) {
                    const auto xr = mx::slice(x4, {r, 0}, {r + 1, 2048});
                    const auto p1 = shortlist_logits(xr, head, 0, end, &m.weights, false);
                    const auto t1 = shortlist_logits(xr, head, shortlist_tail, shortlist_vocab, &m.weights, false);
                    const auto id1 = shortlist_argmax(p1, t1);
                    mx::eval(p1, t1, id1);
                    CHECK(mx::array_equal(mx::view(mx::slice(p4, {r, 0}, {r + 1, end}), mx::uint16),
                                          mx::view(p1, mx::uint16)).item<bool>(),
                          "W=4 exact_lanes shortlist prefix differs from W=1");
                    CHECK(mx::array_equal(mx::view(mx::slice(t4, {r, 0}, {r + 1, t1.shape(1)}), mx::uint16),
                                          mx::view(t1, mx::uint16)).item<bool>(),
                          "W=4 exact_lanes shortlist tail differs from W=1");
                    CHECK(got[r] == id1.item<uint32_t>(), "W=4 shortlist argmax differs from W=1");
                }
            }
            CHECK(vf::row_exact_qmv::calls[4] > calls_before,
                  "W=4 exact_lanes shortlist_logits did not dispatch row_exact_qmv");
        }
        // Direct flash_mtp_draft_tokens parity vs flash_mtp_draft_token across all tier branches
        // (uniform a/a, mixed a/b, mixed a/b/full/a) and mixed heights count in {1, 2},
        // checking both draft IDs and head attention K/V state bit for bit.
        {
            vf::precision::Context ctx{};
            ctx.phase = vf::precision::Phase::decode;
            ctx.default_row_exact_qmv = true;
            vf::precision::Scope scope(ctx);
            const std::vector<std::pair<std::vector<DraftTier>, std::vector<int>>> configs{
                {{DraftTier::a, DraftTier::a}, {2, 1}},
                {{DraftTier::a, DraftTier::b}, {1, 2}},
                {{DraftTier::a, DraftTier::b, DraftTier::full, DraftTier::a}, {2, 1, 2, 1}},
            };
            const int stream_w = vf::flash_mtp::streams * 2048;
            for (size_t ci = 0; ci < configs.size(); ++ci) {
                const auto& [tiers, counts] = configs[ci];
                const size_t w_lanes = tiers.size();
                std::vector<State> b_states, s_states;
                b_states.reserve(w_lanes);
                s_states.reserve(w_lanes);
                std::vector<State*> b_refs;
                std::vector<Array> h_in, t_in;
                for (size_t i = 0; i < w_lanes; ++i) {
                    b_states.emplace_back(32);
                    s_states.emplace_back(32);
                    const auto h = mx::astype(
                        mx::random::normal({counts[i], stream_w}, mx::float32, 0.0f, 0.5f,
                                           mx::random::key(static_cast<uint64_t>(500 + ci * 16 + i))),
                        mx::bfloat16);
                    std::vector<uint32_t> tok_vals(counts[i]);
                    for (int r = 0; r < counts[i]; ++r) {
                        tok_vals[r] = static_cast<uint32_t>(100 + ci * 31 + i * 7 + r);
                    }
                    const auto t = Array(tok_vals.data(), {counts[i]}, mx::uint32);
                    mx::eval(h, t);
                    h_in.push_back(h);
                    t_in.push_back(t);
                }
                for (size_t i = 0; i < w_lanes; ++i) {
                    b_refs.push_back(&b_states[i]);
                }
                const auto b_drafts = vf::flash_mtp_draft_tokens(m, b_refs, h_in, t_in, tiers);
                mx::eval(b_drafts);
                const auto* b_ids = b_drafts.data<uint32_t>();
                for (size_t i = 0; i < w_lanes; ++i) {
                    const auto s_draft = vf::flash_mtp_draft_token(m, s_states[i], h_in[i], t_in[i], tiers[i]);
                    mx::eval(s_draft);
                    CHECK(b_ids[i] == s_draft.item<uint32_t>(),
                          "direct flash_mtp_draft_tokens mismatch on config %zu lane %zu", ci, i);
                    CHECK(b_states[i].attention.kv_length == s_states[i].attention.kv_length,
                          "head kv_length mismatch on config %zu lane %zu", ci, i);
                    const int kv_len = s_states[i].attention.kv_length;
                    auto bk = mx::slice(*b_states[i].attention.keys, {0, 0, 0}, {2, kv_len, 256});
                    auto sk = mx::slice(*s_states[i].attention.keys, {0, 0, 0}, {2, kv_len, 256});
                    auto bv = mx::slice(*b_states[i].attention.values, {0, 0, 0}, {2, kv_len, 256});
                    auto sv = mx::slice(*s_states[i].attention.values, {0, 0, 0}, {2, kv_len, 256});
                    mx::eval(bk, sk, bv, sv);
                    CHECK(mx::array_equal(mx::view(bk, mx::uint16), mx::view(sk, mx::uint16)).item<bool>(),
                          "head K cache mismatch on config %zu lane %zu", ci, i);
                    CHECK(mx::array_equal(mx::view(bv, mx::uint16), mx::view(sv, mx::uint16)).item<bool>(),
                          "head V cache mismatch on config %zu lane %zu", ci, i);
                }
            }
        }
        // W=4 mixed-tier (A, B, full, A) verify+draft parity vs independent W=1 sessions.
        const std::array<std::vector<uint32_t>, 4> prompts{
            std::vector<uint32_t>(16, 17),
            std::vector<uint32_t>(16, shortlist_a + 3),
            std::vector<uint32_t>(16, shortlist_b + 5),
            std::vector<uint32_t>(16, 42),
        };
        std::array<void*, 4> s1{}, s4{};
        std::array<uint32_t, 4> tok1{}, tok4{}, d1{}, d4{};
        std::array<int32_t, 4> pos1{}, pos4{};
        for (int i = 0; i < 4; ++i) {
            ok(vf_text_session_new_bounded(default_4b, 64, &s1[i], error_buffer, sizeof(error_buffer)), "s1");
            ok(vf_text_mtp_enable(s1[i], error_buffer, sizeof(error_buffer)), "s1 mtp");
            ok(vf_text_session_new_bounded(default_4b, 64, &s4[i], error_buffer, sizeof(error_buffer)), "s4");
            ok(vf_text_mtp_enable(s4[i], error_buffer, sizeof(error_buffer)), "s4 mtp");
            tok1[i] = prefill(s1[i], prompts[i]);
            tok4[i] = prefill(s4[i], prompts[i]);
            pos1[i] = pos4[i] = static_cast<int32_t>(prompts[i].size());
            ok(vf_text_mtp_draft(s1[i], tok1[i], &d1[i], error_buffer, sizeof(error_buffer)), "d1");
            ok(vf_text_mtp_draft(s4[i], tok4[i], &d4[i], error_buffer, sizeof(error_buffer)), "d4");
            CHECK(tok1[i] == tok4[i] && d1[i] == d4[i], "initial draft mismatch");
        }
        for (int step = 0; step < 6; ++step) {
            std::array<vf::MtpLane, 4> lanes{};
            for (int i = 0; i < 4; ++i) {
                lanes[i] = {static_cast<vf::Session*>(s4[i]), tok4[i], d4[i], pos4[i]};
            }
            std::array<vf::MtpStep, 4> batch_steps{};
            ok(vf_flash_verify_mtp2_batch(lanes.data(), lanes.size(), batch_steps.data(), 0, nullptr,
                                          error_buffer, sizeof(error_buffer)),
               "W=4 mixed shortlist verify");
            for (int i = 0; i < 4; ++i) {
                vf::MtpStep single{};
                ok(vf_text_verify_mtp2(s1[i], tok1[i], d1[i], pos1[i], 2, &single, nullptr, vf::vocabulary,
                                       0, nullptr, error_buffer, sizeof(error_buffer)),
                   "W=1 mixed shortlist verify");
                CHECK(batch_steps[i].count == single.count &&
                      batch_steps[i].tokens[0] == single.tokens[0] &&
                      (single.count < 2 || batch_steps[i].tokens[1] == single.tokens[1]) &&
                      batch_steps[i].draft == single.draft,
                      "W=4 mixed-tier draft/verify differs from W=1 at step %d lane %d", step, i);
                tok1[i] = single.tokens[single.count - 1];
                tok4[i] = batch_steps[i].tokens[batch_steps[i].count - 1];
                d1[i] = single.draft;
                d4[i] = batch_steps[i].draft;
                pos1[i] += static_cast<int32_t>(single.count);
                pos4[i] += static_cast<int32_t>(batch_steps[i].count);
            }
        }
        for (int i = 0; i < 4; ++i) {
            vf_text_session_free(s1[i]);
            vf_text_session_free(s4[i]);
        }
        std::puts("PASS: batched_shortlist_and_draft_parity");
    }
    vf_text_model_free(default_4b);
    mx::synchronize();
    mx::clear_cache();

    setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "3", 1);
    void* forced_4b = make_model(true, 4);
    vf_flash_mtp_draft_head_stats(forced_4b, stats_4b.data());
    CHECK(stats_4b[0] == 1 && stats_4b[1] == 3 && stats_4b[4] == expected_248k_bytes,
          "BITS=3 should force 3-bit draft head on 4-bit lm_head");
    CHECK(decode_mtp(forced_4b, p0, decode_count) == plain_4b_tokens, "forced 3-bit on 4-bit W=1 differs");
    vf_text_model_free(forced_4b);
    mx::synchronize();
    mx::clear_cache();

    // 5) Two-stage / cross-step PLE prefetch end-to-end (early on vs early off).
    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    unsetenv("VESPERFORGE_PLE_PREFETCH_EARLY");
    SynthPleStream early_ple;
    void* early_model = make_model(true, 6, &early_ple);
    const auto early_plain = decode_plain(early_model, p0, 8);
    const auto early_mtp = decode_mtp(early_model, p0, 8);
    CHECK(early_plain == early_mtp, "early PLE prefetch MTP W=1 differs from plain");
    const auto early_batch = decode_mtp_batch2(early_model, p0, p1, 3);
    CHECK(std::equal(early_batch[0].begin(), early_batch[0].end(), early_plain.begin()),
          "early PLE prefetch W=2 lane 0 differs");
    CHECK(early_ple.prefetches_launched > 0 && early_ple.prefetches_hit > 0,
          "early PLE prefetch was not exercised: launched=%llu hits=%llu",
          (unsigned long long)early_ple.prefetches_launched,
          (unsigned long long)early_ple.prefetches_hit);
    vf_text_model_free(early_model);
    mx::synchronize();
    mx::clear_cache();

    setenv("VESPERFORGE_PLE_PREFETCH_EARLY", "0", 1);
    SynthPleStream late_ple;
    void* late_model = make_model(true, 6, &late_ple);
    const auto late_plain = decode_plain(late_model, p0, 8);
    const auto late_mtp = decode_mtp(late_model, p0, 8);
    CHECK(late_plain == early_plain, "PREFETCH_EARLY=0 plain differs");
    CHECK(late_mtp == early_plain, "PREFETCH_EARLY=0 MTP differs");
    vf_text_model_free(late_model);
    mx::synchronize();
    mx::clear_cache();

    unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    unsetenv("VESPERFORGE_PLE_PREFETCH_EARLY");

    // 6) Unpacked hidden=2560 (6-bit lm_head has 480 packed uint32 cols, 480 % 64 != 0).
    // build_draft_head must inspect unpacked hidden width (2560) rather than packed cols.
    {
        Weights w2560;
        affine(w2560, vf::head_name, {vf::vocabulary, 2560}, 64, 6, 777, 0.03f);
        CHECK(w2560.get(std::string(vf::head_name) + ".weight").shape(1) == 480,
              "expected 480 packed uint32 cols for hidden=2560 6-bit");
        auto dh2560 = vf::flash_mtp::build_draft_head(w2560, vf::head_name, true, 2560);
        // 2560 * 3 / 32 * 4 = 960 B + 40 * 2 * 2 = 160 B -> 1120 B/row.
        constexpr uint64_t expected_2560_bytes = uint64_t{vf::vocabulary} * 1120;
        CHECK(dh2560.has_value() && dh2560->bits == 3 && dh2560->vocab == vf::vocabulary &&
              dh2560->group_size == 64 && dh2560->bytes == expected_2560_bytes,
              "hidden=2560 6-bit lm_head should default-enable 3-bit draft head");

        // Negative guards: IQ4_NL, non-floating unquantized weight, and mismatched hidden_size.
        Weights w_iq4;
        w_iq4.iq4_nl.insert(std::string(vf::head_name));
        w_iq4.tensors.emplace(std::string(vf::head_name) + ".weight", mx::zeros({64, 128}, mx::uint8));
        Weights w_int;
        w_int.tensors.emplace(std::string(vf::head_name) + ".weight", mx::zeros({64, 2048}, mx::int8));
        CHECK(!vf::flash_mtp::build_draft_head(w_iq4, vf::head_name, true, 2048).has_value(),
              "IQ4_NL lm_head must return nullopt");
        CHECK(!vf::flash_mtp::build_draft_head(w_int, vf::head_name, true, 2048).has_value(),
              "non-floating unquantized lm_head must return nullopt");
        CHECK(!vf::flash_mtp::build_draft_head(w2560, vf::head_name, true, 2048).has_value(),
              "mismatched expected_hidden must return nullopt");
        setenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS", "3", 1);
        CHECK(!vf::flash_mtp::build_draft_head(w_iq4, vf::head_name, true, 2048).has_value(),
              "IQ4_NL lm_head must still return nullopt when BITS=3");
        CHECK(!vf::flash_mtp::build_draft_head(w_int, vf::head_name, true, 2048).has_value(),
              "non-floating lm_head must still return nullopt when BITS=3");
        CHECK(!vf::flash_mtp::build_draft_head(w2560, vf::head_name, true, 2048).has_value(),
              "mismatched expected_hidden must still return nullopt when BITS=3");
        unsetenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    }
    mx::synchronize();
    mx::clear_cache();

    std::printf("   draft_head 248K 3-bit=%.2f MiB | early_ple launched=%llu hits=%llu fallback=%llu\n",
                static_cast<double>(expected_248k_bytes) / (1 << 20),
                (unsigned long long)early_ple.prefetches_launched,
                (unsigned long long)early_ple.prefetches_hit,
                (unsigned long long)early_ple.fallback_reads);
}

struct ScopedShortlistEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedShortlistEnv(const char* name, const char* value) : key(name) {
        if (const char* old = std::getenv(name)) prev = old;
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedShortlistEnv() {
        if (prev) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

bool bytes_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
           std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

Array bf16_from_u16(const std::vector<uint16_t>& bits, const mx::Shape& shape) {
    Array out = mx::view(Array(bits.data(), shape, mx::uint16), mx::bfloat16);
    mx::eval(out);
    mx::synchronize();
    return out;
}

void test_shortlist_argmax_fused_kernel() {
    using namespace vf::flash_mtp;
    const uint32_t toff = static_cast<uint32_t>(shortlist_tail);

    // (a) Extreme raw uint16_t values (0x7f7f, -0.0, 0x0001, +Inf, -Inf, qNaN), tie-break,
    // multi-iteration tail loop (tv=384 > 256), float16/float32 fused hits, and <8 fallback.
    {
        ScopedShortlistEnv on("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX", "1");
        // Row 0: qNaN at 0 + 0x7f7f tie with tail -> lowest qNaN index (0) wins.
        // Row 1: -0.0 vs +0.0 tie -> lower prefix index (0) wins.
        // Row 2: all-qNaN prefix vs finite tail -> lowest qNaN prefix index (0) wins.
        // Row 3: finite prefix (0x0001) vs all-qNaN tail -> prefix index (9) wins.
        // Row 4: 0x0001 subnormal beaten by tail 0x3f80 -> tail index (toff + 11) wins.
        // Row 5: finite 0x7f7f at 17 + qNaN at 100 -> qNaN index (100) wins.
        // Row 6: finite 0x7f7f tie across tiles (17, 2050) and tail (5) -> lowest index (17) wins.
        // Row 7: +Inf tie across prefix (33, 2049) and tail (270) -> lowest prefix index (33) wins.
        // Row 8: finite prefix beaten by +Inf in tail second iteration (300) -> toff + 300 wins.
        // Row 9: all -Inf prefix and all -Inf tail -> lowest prefix index (0) wins.
        // Row 10: all -Inf prefix vs -Inf tail with one -1e30 at tail 280 -> toff + 280 wins.
        // Row 11: multi-iteration tail tie (19 vs 275) beating prefix -> lowest tail index (toff + 19) wins.
        const int rows = 12, pv = 2051, tv = 384;
        std::vector<uint16_t> pb(static_cast<size_t>(rows * pv), 0xc000u);
        std::vector<uint16_t> tb(static_cast<size_t>(rows * tv), 0xc000u);
        pb[0] = 0x7fc0u; pb[17] = 0x7f7fu; pb[2050] = 0x7f7fu; tb[5] = 0x7f7fu;
        std::fill(pb.begin() + pv, pb.begin() + 2 * pv, 0x8000u);
        pb[pv + 7] = 0x0000u;
        std::fill(tb.begin() + tv, tb.begin() + 2 * tv, 0x0000u);
        std::fill(pb.begin() + 2 * pv, pb.begin() + 3 * pv, 0x7fc0u);
        tb[2 * tv + 3] = 0x3f80u;
        pb[3 * pv + 9] = 0x0001u;
        std::fill(tb.begin() + 3 * tv, tb.begin() + 4 * tv, 0x7fc0u);
        std::fill(pb.begin() + 4 * pv, pb.begin() + 5 * pv, 0x0001u);
        tb[4 * tv + 11] = 0x3f80u;
        pb[5 * pv + 17] = 0x7f7fu; pb[5 * pv + 100] = 0x7fc0u;
        pb[6 * pv + 17] = 0x7f7fu; pb[6 * pv + 2050] = 0x7f7fu; tb[6 * tv + 5] = 0x7f7fu;
        pb[7 * pv + 33] = 0x7f80u; pb[7 * pv + 2049] = 0x7f80u; tb[7 * tv + 270] = 0x7f80u;
        pb[8 * pv + 4] = 0x7f7fu; tb[8 * tv + 300] = 0x7f80u;
        std::fill(pb.begin() + 9 * pv, pb.begin() + 10 * pv, 0xff80u);
        std::fill(tb.begin() + 9 * tv, tb.begin() + 10 * tv, 0xff80u);
        std::fill(pb.begin() + 10 * pv, pb.begin() + 11 * pv, 0xff80u);
        std::fill(tb.begin() + 10 * tv, tb.begin() + 11 * tv, 0xff80u);
        tb[10 * tv + 280] = 0xff7fu;
        pb[11 * pv + 12] = 0x4000u; tb[11 * tv + 19] = 0x4100u; tb[11 * tv + 275] = 0x4100u;

        const std::array<uint32_t, 12> expected_ids{
            0u, 0u, 0u, 9u, toff + 11u, 100u, 17u, 33u, toff + 300u, 0u, toff + 280u, toff + 19u};

        Array pref = bf16_from_u16(pb, {rows, pv});
        Array tail = bf16_from_u16(tb, {rows, tv});
        const auto* pp = reinterpret_cast<const uint16_t*>(pref.data<void>());
        CHECK(pp[0] == 0x7fc0u && pp[17] == 0x7f7fu && pp[pv] == 0x8000u &&
                  pp[3 * pv + 9] == 0x0001u && pp[7 * pv + 33] == 0x7f80u &&
                  pp[9 * pv] == 0xff80u,
              "shortlist extreme bit readback failed");

        const uint64_t before = shortlist_argmax_dispatch_count();
        Array got = shortlist_argmax_rows(pref, tail);
        Array ref = shortlist_argmax_rows_stock(pref, tail, toff);
        CHECK(shortlist_argmax_dispatch_count() == before + 1,
              "shortlist_argmax_rows did not dispatch fused kernel");
        CHECK(bytes_equal(got, ref), "shortlist_argmax_rows extreme parity failed");
        Array got_c = mx::contiguous(got);
        mx::eval(got_c);
        mx::synchronize();
        const uint32_t* got_ids = got_c.data<uint32_t>();
        for (int r = 0; r < rows; ++r) {
            CHECK(got_ids[r] == expected_ids[static_cast<size_t>(r)],
                  "shortlist_argmax_rows explicit expected ID mismatch");
        }

        // float16 and float32 fused dispatch hits + 0-ULP parity.
        for (mx::Dtype dt : {mx::float16, mx::float32}) {
            Array pd = mx::astype(
                mx::random::normal({3, 2060}, mx::float32, 0.f, 2.5f, mx::random::key(601)), dt);
            Array td = mx::astype(
                mx::random::normal({3, 300}, mx::float32, 0.f, 2.5f, mx::random::key(602)), dt);
            mx::eval(pd, td);
            const uint64_t dt_before = shortlist_argmax_dispatch_count();
            Array dt_got = shortlist_argmax_rows(pd, td);
            Array dt_ref = shortlist_argmax_rows_stock(pd, td, toff);
            CHECK(shortlist_argmax_dispatch_count() == dt_before + 1,
                  "float16/float32 shortlist did not dispatch fused kernel");
            CHECK(bytes_equal(dt_got, dt_ref), "float16/float32 shortlist parity failed");
        }

        // Shared path via qwen27_mtp::shortlist_argmax_rows.
        const uint64_t q_before = shortlist_argmax_dispatch_count();
        Array q_got = vf::qwen27_mtp::shortlist_argmax_rows(pref, tail);
        Array q_ref = shortlist_argmax_rows_stock(pref, tail, static_cast<uint32_t>(vf::qwen27_mtp::shortlist_tail));
        CHECK(shortlist_argmax_dispatch_count() == q_before + 1,
              "qwen27_mtp::shortlist_argmax_rows did not share fused kernel");
        CHECK(bytes_equal(q_got, q_ref), "qwen27_mtp::shortlist_argmax_rows extreme parity failed");

        // Small (<8) fallback.
        const uint64_t s_before = shortlist_argmax_dispatch_count();
        Array p5 = bf16_from_u16({0x3f80u, 0x4000u, 0x3f80u, 0x4000u, 0x0000u}, {1, 5});
        Array t5 = bf16_from_u16({0x4000u, 0x4040u, 0x0000u, 0x8000u, 0x0001u}, {1, 5});
        CHECK(bytes_equal(shortlist_argmax_rows(p5, t5), shortlist_argmax_rows_stock(p5, t5, toff)),
              "small (<8) shortlist fallback parity failed");
        CHECK(shortlist_argmax_dispatch_count() == s_before,
              "small (<8) shortlist must not dispatch fused kernel");
    }

    // (b) 8-block qNaN poisoned pool physical address reuse + memcmp == 0.
    {
        ScopedShortlistEnv on("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX", "1");
        mx::synchronize();
        mx::clear_cache();
        const int rows = 4, pv = 4096, tv = 32;
        std::set<const void*> poisoned;
        {
            std::vector<Array> blocks;
            blocks.reserve(8);
            const std::vector<uint32_t> qnan(static_cast<size_t>(rows), 0x7fc00000u);
            for (int i = 0; i < 8; ++i) {
                Array a(qnan.data(), {rows}, mx::uint32);
                mx::eval(a);
                blocks.push_back(std::move(a));
            }
            mx::synchronize();
            for (const auto& blk : blocks) poisoned.insert(blk.data<void>());
        }
        mx::synchronize();
        Array pref = mx::astype(mx::random::normal({rows, pv}, mx::float32, 0.f, 3.0f, mx::random::key(611)), mx::bfloat16);
        Array tail = mx::astype(mx::random::normal({rows, tv}, mx::float32, 0.f, 3.0f, mx::random::key(612)), mx::bfloat16);
        mx::eval(pref, tail);
        mx::synchronize();
        Array got = shortlist_argmax_rows(pref, tail);
        mx::eval(got);
        mx::synchronize();
        CHECK(poisoned.count(got.data<void>()) > 0, "shortlist_argmax_rows did not reuse poisoned buffer");
        CHECK(bytes_equal(got, shortlist_argmax_rows_stock(pref, tail, toff)),
              "shortlist_argmax_rows poisoned pool parity failed");
    }

    // (c) Lazy non-contiguous slices (stride 2 and offset-1 stride-1).
    {
        ScopedShortlistEnv on("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX", "1");
        Array p_big = mx::astype(mx::random::normal({2, 64}, mx::float32, 0.f, 2.0f, mx::random::key(621)), mx::bfloat16);
        Array t_big = mx::astype(mx::random::normal({2, 32}, mx::float32, 0.f, 2.0f, mx::random::key(622)), mx::bfloat16);
        mx::eval(p_big, t_big);

        Array p_s2 = mx::slice(p_big, {0, 0}, {2, 64}, {1, 2});
        Array t_s2 = mx::slice(t_big, {0, 0}, {2, 32}, {1, 2});
        CHECK(!p_s2.is_available() && !t_s2.is_available(), "shortlist stride-2 slices must be lazy");
        Array got_s2 = shortlist_argmax_rows(p_s2, t_s2);
        mx::eval(p_s2, t_s2, got_s2);
        CHECK(!p_s2.flags().row_contiguous && !t_s2.flags().row_contiguous,
              "shortlist stride-2 slices must stay non-contiguous");
        CHECK(bytes_equal(got_s2, shortlist_argmax_rows_stock(p_s2, t_s2, toff)),
              "shortlist stride-2 parity failed");

        Array p_off = mx::slice(p_big, {0, 1}, {2, 35});
        Array t_off = mx::slice(t_big, {0, 1}, {2, 18});
        CHECK(!p_off.is_available() && !t_off.is_available(), "shortlist offset-1 slices must be lazy");
        Array got_off = shortlist_argmax_rows(p_off, t_off);
        mx::eval(p_off, t_off, got_off);
        CHECK(!p_off.flags().row_contiguous && !t_off.flags().row_contiguous,
              "shortlist offset-1 slices must stay non-contiguous");
        CHECK(bytes_equal(got_off, shortlist_argmax_rows_stock(p_off, t_off, toff)),
              "shortlist offset-1 parity failed");

        // Contiguous 1D offset-1 reshaped views with 2-byte alignment (ptr % 8 == 2).
        Array p_flat = mx::astype(mx::random::normal({1 + 2 * 64}, mx::float32, 0.f, 2.0f, mx::random::key(623)), mx::bfloat16);
        Array t_flat = mx::astype(mx::random::normal({1 + 2 * 24}, mx::float32, 0.f, 2.0f, mx::random::key(624)), mx::bfloat16);
        Array p_1d = mx::reshape(mx::slice(p_flat, {1}, {1 + 2 * 64}), {2, 64});
        Array t_1d = mx::reshape(mx::slice(t_flat, {1}, {1 + 2 * 24}), {2, 24});
        mx::eval(p_1d, t_1d);
        CHECK(p_1d.flags().row_contiguous && t_1d.flags().row_contiguous,
              "shortlist 1D offset-1 reshaped views must be row_contiguous");
        CHECK((reinterpret_cast<uintptr_t>(p_1d.data<void>()) % 8u) == 2u &&
              (reinterpret_cast<uintptr_t>(t_1d.data<void>()) % 8u) == 2u,
              "shortlist 1D offset-1 reshaped views must have ptr mod 8 == 2");
        const uint64_t b1d = shortlist_argmax_dispatch_count();
        Array got_1d = shortlist_argmax_rows(p_1d, t_1d);
        CHECK(shortlist_argmax_dispatch_count() == b1d + 1,
              "shortlist 1D offset-1 must dispatch fused kernel");
        CHECK(bytes_equal(got_1d, shortlist_argmax_rows_stock(p_1d, t_1d, toff)),
              "shortlist 1D offset-1 parity failed");
    }

    // (d) Env=0, CPU same-device parity, and single-factor negative guards (0 hits).
    {
        Array pref = mx::astype(mx::random::normal({2, 64}, mx::float32, 0.f, 2.0f, mx::random::key(631)), mx::bfloat16);
        Array tail = mx::astype(mx::random::normal({2, 16}, mx::float32, 0.f, 2.0f, mx::random::key(632)), mx::bfloat16);
        mx::eval(pref, tail);
        {
            ScopedShortlistEnv off("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX", "0");
            const uint64_t before = shortlist_argmax_dispatch_count();
            Array got = shortlist_argmax_rows(pref, tail);
            CHECK(shortlist_argmax_dispatch_count() == before, "env=0 must record zero shortlist dispatches");
            CHECK(bytes_equal(got, shortlist_argmax_rows_stock(pref, tail, toff)), "env=0 shortlist parity failed");
        }
        {
            ScopedShortlistEnv on("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX", "1");
            const uint64_t before = shortlist_argmax_dispatch_count();
            // Mismatched dtypes and int32 dtype must fall back with 0 hits.
            Array tail_f32 = mx::astype(tail, mx::float32);
            CHECK(bytes_equal(shortlist_argmax_rows(pref, tail_f32),
                              shortlist_argmax_rows_stock(pref, tail_f32, toff)),
                  "mixed dtype shortlist fallback failed");
            Array pref_i32 = mx::arange(16, mx::int32);
            pref_i32 = mx::reshape(pref_i32, {2, 8});
            CHECK(bytes_equal(shortlist_argmax_rows(pref_i32, pref_i32),
                              shortlist_argmax_rows_stock(pref_i32, pref_i32, toff)),
                  "int32 shortlist fallback failed");
            CHECK(shortlist_argmax_dispatch_count() == before,
                  "negative guards must record zero shortlist dispatches");

            mx::set_default_device(mx::Device::cpu);
            CHECK(bytes_equal(shortlist_argmax_rows(pref, tail),
                              shortlist_argmax_rows_stock(pref, tail, toff)),
                  "CPU shortlist fallback parity failed");
            mx::set_default_device(mx::Device::gpu);
            CHECK(shortlist_argmax_dispatch_count() == before,
                  "CPU path must record zero shortlist dispatches");
        }
    }
    std::puts("PASS: shortlist_argmax_fused_kernel");
}

void test_k_centered_norm_rope_transpose_kernel() {
    struct ScopedEnv {
        std::string name;
        std::optional<std::string> prev;
        ScopedEnv(std::string n, const char* val) : name(std::move(n)) {
            if (const char* old = std::getenv(name.c_str())) {
                prev = std::string(old);
            }
            ::setenv(name.c_str(), val, 1);
        }
        ~ScopedEnv() {
            if (prev) {
                ::setenv(name.c_str(), prev->c_str(), 1);
            } else {
                ::unsetenv(name.c_str());
            }
        }
    };
    auto bytes_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(mx::view(a, mx::uint16));
        Array bc = mx::contiguous(mx::view(b, mx::uint16));
        mx::eval({ac, bc});
        return ac.shape() == bc.shape() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    constexpr int kh = vf::attention_detail::kv_heads;
    constexpr int hd = vf::attention_detail::full_head_dim;
    auto pure_stock_ref = [](const Array& keys, const Array& w, const Array& positions,
                             const vf::attention_detail::RotaryEmbedding& rotary) {
        const int count = keys.shape(0);
        Array k = mx::reshape(mx::contiguous(keys), {count, kh, hd});
        Array normed = vf::attention_detail::centered_norm_stock(k, w);
        return mx::transpose(vf::attention_detail::rope(normed, positions, rotary), {1, 0, 2});
    };
    Array kw_bf16 = mx::astype(
        mx::random::normal({hd}, mx::float32, 0.0f, 0.25f, mx::random::key(8301u)),
        mx::bfloat16);
    Array kw_f32 = mx::random::normal({hd}, mx::float32, 0.0f, 0.25f, mx::random::key(8302u));
    mx::eval({kw_bf16, kw_f32});

    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        for (const Array& kw : {kw_bf16, kw_f32}) {
            for (int rows : {1, 7, 64}) {
                Array k_in = mx::astype(
                    mx::random::normal({rows, kh * hd}, mx::float32, 0.0f, 1.5f,
                                       mx::random::key(8310u + static_cast<uint32_t>(rows) + (yarn ? 100u : 0u))),
                    mx::bfloat16);
                std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u);
                for (int r = 0; r < rows; ++r) {
                    pv[static_cast<size_t>(3 * r + 0)] = 300 + r;
                    pv[static_cast<size_t>(3 * r + 1)] = 301 + r * 2;
                    pv[static_cast<size_t>(3 * r + 2)] = 302 + r * 3;
                }
                Array pos(pv.data(), {rows, 3}, mx::int32);
                mx::eval({k_in, pos});

                Array got(0.0f);
                {
                    ScopedEnv en("VESPERFORGE_FLASH_MTP_FUSED_K_ROPE", "1");
                    const uint64_t c0 = vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count();
                    got = vf::flash_mtp::k_centered_norm_rope_transpose(k_in, kw, pos, rotary);
                    mx::eval(got);
                    CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c0 + 1,
                          "k_centered_norm_rope_transpose must dispatch fused kernel");
                }
                Array ref(0.0f);
                {
                    ScopedEnv dis("VESPERFORGE_FLASH_MTP_FUSED_K_ROPE", "0");
                    const uint64_t c0 = vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count();
                    ref = vf::flash_mtp::k_centered_norm_rope_transpose(k_in, kw, pos, rotary);
                    mx::eval(ref);
                    CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c0,
                          "k_centered_norm_rope_transpose disabled must record zero dispatches");
                }
                Array stock_ref = pure_stock_ref(k_in, kw, pos, rotary);
                mx::eval(stock_ref);
                CHECK(bytes_eq(got, ref), "k_centered_norm_rope_transpose 0-ULP mismatch");
                CHECK(bytes_eq(got, stock_ref),
                      "k_centered_norm_rope_transpose pure MLX stock 0-ULP mismatch");
            }
        }
    }

    // Negative zero input with positive weights must match bit for bit.
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 8;
        std::vector<uint16_t> nz_bits(static_cast<size_t>(rows * kh * hd), 0x8000u);
        Array k_nz = mx::view(Array(nz_bits.data(), {rows, kh * hd}, mx::uint16), mx::bfloat16);
        Array pw = mx::astype(
            mx::abs(mx::random::normal({hd}, mx::float32, 0.0f, 0.5f, mx::random::key(8399u))) +
                Array(0.5f),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u);
        for (int r = 0; r < rows; ++r) {
            pv[static_cast<size_t>(3 * r + 0)] = 19 + r;
            pv[static_cast<size_t>(3 * r + 1)] = 20 + r;
            pv[static_cast<size_t>(3 * r + 2)] = 21 + r;
        }
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({k_nz, pw, pos});
        ScopedEnv en("VESPERFORGE_FLASH_MTP_FUSED_K_ROPE", "1");
        const uint64_t c0 = vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count();
        Array got = vf::flash_mtp::k_centered_norm_rope_transpose(k_nz, pw, pos, rotary);
        Array ref = vf::flash_mtp::k_centered_norm_rope_transpose_stock(k_nz, pw, pos, rotary);
        Array stock_ref = pure_stock_ref(k_nz, pw, pos, rotary);
        CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c0 + 1,
              "k_centered_norm_rope_transpose negative zero must dispatch");
        CHECK(bytes_eq(got, ref), "k_centered_norm_rope_transpose negative zero bit mismatch");
        CHECK(bytes_eq(got, stock_ref),
              "k_centered_norm_rope_transpose negative zero pure MLX stock bit mismatch");
    }

    // Lazy non-contiguous view (+1) and fallback guards (+0) under ScopedEnv("1").
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 12;
        Array base = mx::astype(
            mx::random::normal({kh * hd, rows}, mx::float32, 0.0f, 1.0f, mx::random::key(8405u)),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u);
        for (int r = 0; r < rows; ++r) {
            pv[static_cast<size_t>(3 * r + 0)] = 7 + r;
            pv[static_cast<size_t>(3 * r + 1)] = 8 + r;
            pv[static_cast<size_t>(3 * r + 2)] = 9 + r;
        }
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({base, pos});
        ScopedEnv en("VESPERFORGE_FLASH_MTP_FUSED_K_ROPE", "1");
        Array lazy_t = mx::transpose(base, {1, 0});
        const uint64_t c0 = vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count();
        Array got = vf::flash_mtp::k_centered_norm_rope_transpose(lazy_t, kw_bf16, pos, rotary);
        Array ref_eval = vf::flash_mtp::k_centered_norm_rope_transpose_stock(mx::contiguous(lazy_t), kw_bf16, pos, rotary);
        Array stock_ref = pure_stock_ref(lazy_t, kw_bf16, pos, rotary);
        mx::eval({got, ref_eval, stock_ref});
        CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c0 + 1,
              "k_centered_norm_rope_transpose lazy transpose must hit");
        CHECK(bytes_eq(got, ref_eval), "k_centered_norm_rope_transpose lazy transpose 0-ULP mismatch");
        CHECK(bytes_eq(got, stock_ref),
              "k_centered_norm_rope_transpose lazy transpose pure MLX stock 0-ULP mismatch");

        Array k_f32 = mx::astype(lazy_t, mx::float32);
        const uint64_t c1 = vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count();
        Array fb_f32 = vf::flash_mtp::k_centered_norm_rope_transpose(k_f32, kw_bf16, pos, rotary);
        mx::eval(fb_f32);
        CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c1,
              "k_centered_norm_rope_transpose float32 input must fall back with 0 hits");

        mx::set_default_device(mx::Device::cpu);
        Array fb_cpu = vf::flash_mtp::k_centered_norm_rope_transpose(
            mx::contiguous(lazy_t), kw_bf16, pos, rotary);
        mx::eval(fb_cpu);
        mx::set_default_device(mx::Device::gpu);
        CHECK(vf::flash_mtp::k_centered_norm_rope_transpose_dispatch_count() == c1,
              "k_centered_norm_rope_transpose CPU device must fall back with 0 hits");
    }
    std::puts("PASS: k_centered_norm_rope_transpose_kernel");
}

void test_verify_rows_batch_prep_index_and_gate() {
    using namespace vf::attention_detail;
    const std::string prefix = "l0.self_attn";

    auto bytes_eq = [](Array a, Array b) {
        a = mx::contiguous(a);
        b = mx::contiguous(b);
        mx::eval({a, b});
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };
    auto opt_bytes_eq = [&](const std::optional<Array>& a, const std::optional<Array>& b) {
        if (a.has_value() != b.has_value()) return false;
        return !a || bytes_eq(*a, *b);
    };
    auto bf16_to_f32 = [](uint16_t u) -> float {
        uint32_t bits = static_cast<uint32_t>(u) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto is_bf16_nan = [](uint16_t u) { return (u & 0x7F80u) == 0x7F80u && (u & 0x007Fu) != 0; };
    auto all_finite_bf16 = [&](Array a) {
        a = mx::contiguous(mx::view(mx::contiguous(a), mx::uint16));
        mx::eval(a);
        const auto* p = a.data<uint16_t>();
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(bf16_to_f32(p[i]))) return false;
        }
        return true;
    };
    auto make_weights = [&](uint64_t seed) {
        Weights w;
        dense(w, prefix + ".q_norm.weight", normal({full_head_dim}, seed + 1, 0.1f));
        dense(w, prefix + ".k_norm.weight", normal({full_head_dim}, seed + 2, 0.1f));
        dense(w, prefix + ".indexer.q_layernorm.weight", normal({index_head_dim}, seed + 3, 0.1f));
        dense(w, prefix + ".indexer.k_layernorm.weight", normal({index_head_dim}, seed + 4, 0.1f));
        return w;
    };
    auto make_cache = [&](int past, uint64_t seed) {
        vf::AttentionCache c;
        const int cap = past + 64;
        c.keys = mx::zeros({kv_heads, cap, full_head_dim}, mx::bfloat16);
        c.values = mx::zeros({kv_heads, cap, full_head_dim}, mx::bfloat16);
        if (past > 0) {
            c.keys = mx::slice_update(*c.keys, normal({kv_heads, past, full_head_dim}, seed + 10, 0.25f),
                                      {0, 0, 0}, {kv_heads, past, full_head_dim});
            c.values = mx::slice_update(*c.values, normal({kv_heads, past, full_head_dim}, seed + 11, 0.25f),
                                        {0, 0, 0}, {kv_heads, past, full_head_dim});
        }
        c.kv_length = past;
        const int blocks = past / block_size;
        const int tail = past % block_size;
        if (blocks > 0) {
            c.index_keys = mx::zeros({blocks + 64, index_head_dim}, mx::bfloat16);
            c.index_keys = mx::slice_update(*c.index_keys, normal({blocks, index_head_dim}, seed + 12, 0.25f),
                                            {0, 0}, {blocks, index_head_dim});
            c.index_bank_rows = blocks;
        } else {
            c.index_keys.reset();
            c.index_bank_rows = 0;
        }
        if (tail > 0) {
            c.index_tail = normal({tail, index_head_dim}, seed + 13, 0.25f);
            std::vector<int32_t> tp(static_cast<size_t>(tail) * 3);
            for (int i = 0; i < tail; ++i) {
                tp[3 * i + 0] = past - tail + i;
                tp[3 * i + 1] = past - tail + i;
                tp[3 * i + 2] = past - tail + i;
            }
            c.index_tail_positions = Array(tp.data(), {tail, 3}, mx::int32);
        }
        mx::eval({*c.keys, *c.values});
        if (c.index_keys) mx::eval(*c.index_keys);
        if (c.index_tail) mx::eval({*c.index_tail, *c.index_tail_positions});
        return c;
    };
    auto clone_cache = [](const vf::AttentionCache& src) {
        vf::AttentionCache dst = src;
        if (src.keys) dst.keys = mx::copy(*src.keys);
        if (src.values) dst.values = mx::copy(*src.values);
        if (src.index_keys) dst.index_keys = mx::copy(*src.index_keys);
        if (src.index_tail) dst.index_tail = mx::copy(*src.index_tail);
        if (src.index_tail_positions) dst.index_tail_positions = mx::copy(*src.index_tail_positions);
        dst.index_keys_f32.reset();
        dst.index_f32_rows = 0;
        if (dst.keys && dst.values) mx::eval({*dst.keys, *dst.values});
        if (dst.index_keys) mx::eval(*dst.index_keys);
        if (dst.index_tail) mx::eval({*dst.index_tail, *dst.index_tail_positions});
        return dst;
    };
    auto check_cache_index_eq = [&](const vf::AttentionCache& a, const vf::AttentionCache& b) {
        if (a.kv_length != b.kv_length || a.index_bank_rows != b.index_bank_rows ||
            a.index_keys.has_value() != b.index_keys.has_value()) {
            return false;
        }
        if (a.index_keys && !bytes_eq(index_prefix(a), index_prefix(b))) return false;
        return opt_bytes_eq(a.index_tail, b.index_tail) &&
               opt_bytes_eq(a.index_tail_positions, b.index_tail_positions);
    };
    auto make_inputs = [](int rows, int q_heads, uint64_t seed) -> FullInputs {
        return {
            normal({rows, q_heads * 2 * full_head_dim}, seed + 1, 0.4f),
            normal({rows, kv_heads * full_head_dim}, seed + 2, 0.4f),
            normal({rows, kv_heads * full_head_dim}, seed + 3, 0.4f),
            normal({rows, (index_heads + 1) * index_head_dim}, seed + 4, 0.4f),
        };
    };
    auto make_positions = [](int start, int rows) {
        std::vector<int32_t> p(static_cast<size_t>(rows) * 3);
        for (int r = 0; r < rows; ++r) {
            p[3 * r + 0] = start + r;
            p[3 * r + 1] = start + r;
            p[3 * r + 2] = start + r;
        }
        Array a(p.data(), {rows, 3}, mx::int32);
        mx::eval(a);
        return a;
    };

    // 1. Matrix parity + all 3 dispatch counters + rollbacks across pool=4 and dense boundaries.
    for (int q_heads : {16, 24}) {
        const RotaryEmbedding rotary(q_heads == 24);
        const Weights w = make_weights(9100u + static_cast<uint64_t>(q_heads) * 17u);
        for (int past : {2050, 2500, 2501, 2502, 2503}) {
            for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
                const uint64_t seed = 95000u + static_cast<uint64_t>(q_heads) * 500u +
                                      static_cast<uint64_t>(past) * 13u + static_cast<uint64_t>(rows);
                auto base = make_cache(past, seed);
                auto ref_cache = clone_cache(base);
                auto test_cache = clone_cache(base);
                const FullInputs in = make_inputs(rows, q_heads, seed + 50u);
                const Array pos = make_positions(past, rows);

                std::vector<Array> ref_outs;
                std::vector<vf::AttentionCache> ref_frontiers;
                for (int r = 0; r < rows; ++r) {
                    auto out_r = full_attention_state(w, prefix, in.segment(r, 1),
                                                      mx::slice(pos, {r, 0}, {r + 1, 3}),
                                                      ref_cache, rotary, true, true, true);
                    mx::eval(out_r);
                    ref_outs.push_back(out_r);
                    if (r + 1 < rows) ref_frontiers.push_back(clone_cache(ref_cache));
                }
                Array ref_all = mx::concatenate(ref_outs, 0);
                mx::eval(ref_all);

                const uint64_t d0 = vf::flash_batch_qk_prep::dispatches[rows];
                const uint64_t idx0 = vf::attention_detail::index_keys_fuse_calls.load();
                const uint64_t gate0 = vf::flash_batch_qsa::gate_calls;
                std::vector<vf::transaction::AttentionMark> marks(static_cast<size_t>(rows - 1));
                Array got = vf::flash_mtp::full_attention_rows(
                    w, prefix, in, pos, test_cache, rotary, true,
                    [&](int r, const vf::AttentionCache& c) {
                        marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
                    });
                mx::eval(got);

                if (past + 1 >= vf::flash_mtp::pair_dense_limit + 1) {
                    CHECK(vf::flash_batch_qk_prep::dispatches[rows] == d0 + 1,
                          "verify rows=%d qh=%d past=%d must dispatch single batched qk prep",
                          rows, q_heads, past);
                } else {
                    CHECK(vf::flash_batch_qk_prep::dispatches[rows] == d0,
                          "dense past=%d rows=%d must not dispatch batched qk prep", past, rows);
                }
                const bool forms_block = ((past % block_size) + rows) >= block_size;
                CHECK(vf::attention_detail::index_keys_fuse_calls.load() == idx0 + (forms_block ? 1u : 0u),
                      "index_keys_fuse_calls mismatch past=%d rows=%d forms_block=%d",
                      past, rows, forms_block ? 1 : 0);
                CHECK(vf::flash_batch_qsa::gate_calls == gate0 + 1,
                      "rows_gate must dispatch flash_batch_qsa::gate_output rows=%d qh=%d", rows, q_heads);
                CHECK(bytes_eq(got, ref_all),
                      "verify rows=%d qh=%d past=%d output 0-ULP mismatch", rows, q_heads, past);
                CHECK(check_cache_index_eq(test_cache, ref_cache),
                      "verify rows=%d qh=%d past=%d final cache state mismatch", rows, q_heads, past);

                // Gate fallback control check (VESPERFORGE_FLASH_BATCH_QSA_GATE=0).
                if (past == 2503 && rows == 8 && q_heads == 16) {
                    struct GateEnvGuard {
                        std::optional<std::string> prev;
                        GateEnvGuard() {
                            if (const char* v = std::getenv("VESPERFORGE_FLASH_BATCH_QSA_GATE")) prev = v;
                            setenv("VESPERFORGE_FLASH_BATCH_QSA_GATE", "0", 1);
                        }
                        ~GateEnvGuard() {
                            if (prev) setenv("VESPERFORGE_FLASH_BATCH_QSA_GATE", prev->c_str(), 1);
                            else unsetenv("VESPERFORGE_FLASH_BATCH_QSA_GATE");
                        }
                    } disable_gate;
                    auto fb_cache = clone_cache(base);
                    const uint64_t g_fb0 = vf::flash_batch_qsa::gate_calls;
                    Array fb_out = vf::flash_mtp::full_attention_rows(
                        w, prefix, in, pos, fb_cache, rotary, true, [](int, const vf::AttentionCache&) {});
                    mx::eval(fb_out);
                    CHECK(vf::flash_batch_qsa::gate_calls == g_fb0,
                          "disabled gate_output must not increment gate_calls");
                    CHECK(bytes_eq(fb_out, ref_all), "disabled gate_output 0-ULP mismatch");
                }

                // Rollback across prior_tail + raw concatenation boundaries (past=2501, 2502, 2503).
                if ((past == 2501 || past == 2502 || past == 2503) && (rows == 2 || rows == 5 || rows == 8)) {
                    const FullInputs cont_in = make_inputs(4, q_heads, seed + 400u);
                    for (int r = 0; r + 1 < rows; ++r) {
                        auto rb = clone_cache(test_cache);
                        vf::transaction::restore(rb, marks[static_cast<size_t>(r)]);
                        auto rf = clone_cache(ref_frontiers[static_cast<size_t>(r)]);
                        CHECK(check_cache_index_eq(rb, rf),
                              "rollback frontier past=%d r=%d rows=%d mismatch", past, r, rows);
                        const Array cpos = make_positions(rb.kv_length, 4);
                        for (int s = 0; s < 4; ++s) {
                            auto o1 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                                           mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                                           rb, rotary, true, true, true);
                            auto o2 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                                           mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                                           rf, rotary, true, true, true);
                            CHECK(bytes_eq(o1, o2), "post-rollback step %d past=%d r=%d rows=%d mismatch",
                                  s, past, r, rows);
                        }
                    }
                }
            }
        }
    }

    // 2. Empty-index transition (past=1, rows=4: b == 0 -> 1) rollback + continuation.
    {
        const RotaryEmbedding rotary(false);
        const Weights w = make_weights(9600u);
        constexpr int past = 1;
        constexpr int rows = 4;
        constexpr int q_heads = 16;
        auto base = make_cache(past, 96100u);
        auto ref_cache = clone_cache(base);
        auto test_cache = clone_cache(base);
        const FullInputs in = make_inputs(rows, q_heads, 96200u);
        const Array pos = make_positions(past, rows);
        std::vector<Array> ref_outs;
        std::vector<vf::AttentionCache> ref_frontiers;
        for (int r = 0; r < rows; ++r) {
            auto o = full_attention_state(w, prefix, in.segment(r, 1),
                                          mx::slice(pos, {r, 0}, {r + 1, 3}),
                                          ref_cache, rotary, true, true, true);
            mx::eval(o);
            ref_outs.push_back(o);
            if (r + 1 < rows) ref_frontiers.push_back(clone_cache(ref_cache));
        }
        std::vector<vf::transaction::AttentionMark> marks(static_cast<size_t>(rows - 1));
        Array got = vf::flash_mtp::full_attention_rows(
            w, prefix, in, pos, test_cache, rotary, true,
            [&](int r, const vf::AttentionCache& c) {
                marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
            });
        CHECK(bytes_eq(got, mx::concatenate(ref_outs, 0)), "past=1 rows=4 output 0-ULP mismatch");
        CHECK(check_cache_index_eq(test_cache, ref_cache), "past=1 rows=4 final cache mismatch");
        const FullInputs cont_in = make_inputs(4, q_heads, 96300u);
        for (int r = 0; r + 1 < rows; ++r) {
            auto rb = clone_cache(test_cache);
            vf::transaction::restore(rb, marks[static_cast<size_t>(r)]);
            auto rf = clone_cache(ref_frontiers[static_cast<size_t>(r)]);
            CHECK(check_cache_index_eq(rb, rf), "past=1 rows=4 rollback r=%d mismatch", r);
            const Array cpos = make_positions(rb.kv_length, 4);
            for (int s = 0; s < 4; ++s) {
                auto o1 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                               mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                               rb, rotary, true, true, true);
                auto o2 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                               mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                               rf, rotary, true, true, true);
                CHECK(bytes_eq(o1, o2), "past=1 rows=4 post-rollback step %d r=%d mismatch", s, r);
            }
        }
    }

    // 3. Paged KV cache (cache.paged != nullptr) + Pool::truncate rollback parity.
    {
        struct MemBacking {
            Array keys;
            Array values;
            static bool fault(void* ctx, const vf::qsa_paged::CellRequest* reqs, size_t count,
                              uint8_t* const* outs) {
                auto& b = *static_cast<MemBacking*>(ctx);
                const auto* kp = b.keys.data<uint8_t>();
                const auto* vp = b.values.data<uint8_t>();
                const size_t total_rows = static_cast<size_t>(b.keys.shape(1));
                const size_t head_stride = total_rows * vf::qsa_paged::row_bytes;
                const size_t page_row_bytes = vf::qsa_paged::page_rows * vf::qsa_paged::row_bytes;
                for (size_t i = 0; i < count; ++i) {
                    const size_t page = static_cast<size_t>(reqs[i].block_index) *
                                            vf::qsa_paged::pages_per_block +
                                        reqs[i].cell_index;
                    const size_t row0 = page * vf::qsa_paged::page_rows;
                    if (row0 + vf::qsa_paged::page_rows > total_rows) return false;
                    uint8_t* dst = outs[i];
                    for (int h = 0; h < vf::qsa_paged::heads; ++h) {
                        std::memcpy(dst + static_cast<size_t>(h) * page_row_bytes,
                                    kp + static_cast<size_t>(h) * head_stride + row0 * vf::qsa_paged::row_bytes,
                                    page_row_bytes);
                        std::memcpy(dst + vf::qsa_paged::plane_bytes + static_cast<size_t>(h) * page_row_bytes,
                                    vp + static_cast<size_t>(h) * head_stride + row0 * vf::qsa_paged::row_bytes,
                                    page_row_bytes);
                    }
                }
                return true;
            }
        };
        const RotaryEmbedding rotary(false);
        const Weights w = make_weights(9700u);
        constexpr int cold_len = 2496;  // 78 * 32
        constexpr int extra = 5;
        constexpr int past = cold_len + extra;  // 2501
        constexpr int rows = 8;
        constexpr int q_heads = 16;

        auto res_base = make_cache(past, 97100u);
        auto backing = std::make_shared<MemBacking>(MemBacking{
            mx::contiguous(mx::slice(*res_base.keys, {0, 0, 0}, {kv_heads, cold_len, full_head_dim})),
            mx::contiguous(mx::slice(*res_base.values, {0, 0, 0}, {kv_heads, cold_len, full_head_dim})),
        });
        mx::eval({backing->keys, backing->values});

        vf::AttentionCache paged_cache;
        paged_cache.kv_length = past;
        paged_cache.index_keys = mx::copy(*res_base.index_keys);
        paged_cache.index_bank_rows = res_base.index_bank_rows;
        paged_cache.index_tail = mx::copy(*res_base.index_tail);
        paged_cache.index_tail_positions = mx::copy(*res_base.index_tail_positions);
        paged_cache.paged = std::make_shared<vf::qsa_paged::Pool>(
            96, cold_len, 0u, &MemBacking::fault, backing);
        paged_cache.paged->append(
            mx::slice(*res_base.keys, {0, cold_len, 0}, {kv_heads, past, full_head_dim}),
            mx::slice(*res_base.values, {0, cold_len, 0}, {kv_heads, past, full_head_dim}),
            cold_len);
        mx::eval({*paged_cache.index_keys, *paged_cache.index_tail, *paged_cache.index_tail_positions});

        const FullInputs in = make_inputs(rows, q_heads, 97200u);
        const Array pos = make_positions(past, rows);
        auto res_ref = clone_cache(res_base);
        std::vector<vf::transaction::AttentionMark> res_marks(static_cast<size_t>(rows - 1));
        Array res_out = vf::flash_mtp::full_attention_rows(
            w, prefix, in, pos, res_ref, rotary, true,
            [&](int r, const vf::AttentionCache& c) {
                res_marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
            });
        std::vector<vf::transaction::AttentionMark> paged_marks(static_cast<size_t>(rows - 1));
        Array paged_out = vf::flash_mtp::full_attention_rows(
            w, prefix, in, pos, paged_cache, rotary, true,
            [&](int r, const vf::AttentionCache& c) {
                paged_marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
            });
        CHECK(bytes_eq(paged_out, res_out), "paged KV verify rows=8 output 0-ULP mismatch");
        CHECK(check_cache_index_eq(paged_cache, res_ref), "paged KV verify rows=8 cache mismatch");

        // Rollback via Pool::truncate to r=2 (past+3=2504) and continue 4 steps.
        vf::transaction::restore(paged_cache, paged_marks[2]);
        vf::transaction::restore(res_ref, res_marks[2]);
        CHECK(check_cache_index_eq(paged_cache, res_ref), "paged KV rollback r=2 mismatch");
        const FullInputs cont_in = make_inputs(4, q_heads, 97300u);
        const Array cpos = make_positions(paged_cache.kv_length, 4);
        for (int s = 0; s < 4; ++s) {
            auto o1 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                           mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                           paged_cache, rotary, true, true, true);
            auto o2 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                           mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                           res_ref, rotary, true, true, true);
            CHECK(bytes_eq(o1, o2), "paged KV post-rollback step %d mismatch", s);
        }
    }

    // 4. CPU device fallback: 0 dispatches across all 3 paths + 0-ULP + rollback.
    {
        mx::set_default_device(mx::Device::cpu);
        const RotaryEmbedding rotary(false);
        const Weights w = make_weights(9800u);
        constexpr int past = 2501;
        constexpr int rows = 5;
        constexpr int q_heads = 16;
        auto base = make_cache(past, 98100u);
        auto ref_cache = clone_cache(base);
        auto test_cache = clone_cache(base);
        const FullInputs in = make_inputs(rows, q_heads, 98200u);
        const Array pos = make_positions(past, rows);

        const uint64_t qk0 = vf::flash_batch_qk_prep::dispatches[rows];
        const uint64_t idx0 = vf::attention_detail::index_keys_fuse_calls.load();
        const uint64_t gate0 = vf::flash_batch_qsa::gate_calls;

        std::vector<Array> ref_outs;
        std::vector<vf::AttentionCache> ref_frontiers;
        for (int r = 0; r < rows; ++r) {
            auto o = full_attention_state(w, prefix, in.segment(r, 1),
                                          mx::slice(pos, {r, 0}, {r + 1, 3}),
                                          ref_cache, rotary, true, true, true);
            mx::eval(o);
            ref_outs.push_back(o);
            if (r + 1 < rows) ref_frontiers.push_back(clone_cache(ref_cache));
        }
        std::vector<vf::transaction::AttentionMark> marks(static_cast<size_t>(rows - 1));
        Array got = vf::flash_mtp::full_attention_rows(
            w, prefix, in, pos, test_cache, rotary, true,
            [&](int r, const vf::AttentionCache& c) {
                marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
            });
        mx::eval(got);
        CHECK(vf::flash_batch_qk_prep::dispatches[rows] == qk0 &&
                  vf::attention_detail::index_keys_fuse_calls.load() == idx0 &&
                  vf::flash_batch_qsa::gate_calls == gate0,
              "CPU device must record 0 GPU dispatches across all 3 paths");
        CHECK(bytes_eq(got, mx::concatenate(ref_outs, 0)), "CPU verify rows 0-ULP mismatch");
        CHECK(check_cache_index_eq(test_cache, ref_cache), "CPU verify rows final cache mismatch");
        vf::transaction::restore(test_cache, marks[2]);
        CHECK(check_cache_index_eq(test_cache, ref_frontiers[2]), "CPU rollback r=2 mismatch");
        mx::set_default_device(mx::Device::gpu);
    }

    // 5. TrellisNaxRowsSplit producer must qualify for fused append_index_keys.
    {
        const RotaryEmbedding rotary(false);
        Weights w = make_weights(9850u);
        constexpr int n = (index_heads + 1) * index_head_dim;  // 640
        constexpr int k = 4096;
        const int width = static_cast<int>(vf::TrellisCode::T3);
        constexpr int rows = 8;
        constexpr int past = 2500;  // prior_tail_rows == 0
        std::mt19937 rng(98501u);
        std::vector<uint32_t> words(static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
        for (auto& word : words) word = rng();
        std::vector<float> rscale(static_cast<size_t>(n), 0.05f);
        std::vector<uint32_t> isign(static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        const std::string tkey = prefix + ".indexer.index_qk_proj";
        dense(w, tkey + ".tq_words", Array(words.data(), {n, (k * width) / 256}, mx::uint32));
        dense(w, tkey + ".tq_rscale", Array(rscale.data(), {n}, mx::float32));
        dense(w, tkey + ".tq_isign", Array(isign.data(), {k / 128, 4}, mx::uint32));
        dense(w, tkey + ".tq_osign", Array(osign.data(), {n / 128, 4}, mx::uint32));
        const std::array<const char*, 1> keys{tkey.c_str()};
        const std::array<uint32_t, 1> widths{static_cast<uint32_t>(width)};
        w.register_trellis_codes(keys, widths);
        w.finalize_trellis();
        const auto* tr = w.trellis_linear(tkey);
        CHECK(tr != nullptr, "trellis index_qk_proj registered");
        if (tr != nullptr) {
            const Array x = normal({rows, k}, 98502u, 0.3f);
            const Array lazy_index = vf::trellis::project_linear(*tr, x);
            const bool is_split = lazy_index.status() == mx::array::Status::unscheduled &&
                                  lazy_index.has_primitive() &&
                                  std::string_view(lazy_index.primitive().name()) == "TrellisNaxRowsSplit";
            auto base = make_cache(past, 98503u);
            auto test_cache = clone_cache(base);
            auto ref_cache = clone_cache(base);
            FullInputs in = make_inputs(rows, 16, 98504u);
            in.index = lazy_index;
            const Array pos = make_positions(past, rows);
            const uint64_t idx0 = vf::attention_detail::index_keys_fuse_calls.load();
            Array got = vf::flash_mtp::full_attention_rows(
                w, prefix, in, pos, test_cache, rotary, true, [](int, const vf::AttentionCache&) {});
            mx::eval(got);
            if (is_split) {
                CHECK(vf::attention_detail::index_keys_fuse_calls.load() == idx0 + 1,
                      "TrellisNaxRowsSplit producer must trigger fused append_index_keys");
            }
            FullInputs ref_in = in;
            ref_in.index = mx::copy(lazy_index);
            mx::eval(ref_in.index);
            Array ref = vf::flash_mtp::full_attention_rows(
                w, prefix, ref_in, pos, ref_cache, rotary, true, [](int, const vf::AttentionCache&) {});
            CHECK(bytes_eq(got, ref), "TrellisNaxRowsSplit verify rows 0-ULP mismatch");
        }
    }

    // 6. Non-contiguous strided inputs, isolated NaN/special-value checks, trailing-row poison rollback,
    //    and MLX allocator pool 0x7FC0u pre-poisoning.
    {
        const RotaryEmbedding rotary(true);
        const Weights w = make_weights(9900u);
        constexpr int past = 2503;
        constexpr int rows = 8;
        constexpr int q_heads = 16;

        // 6a. Pre-poison MLX allocator pool with 0x7FC0u (qNaN) before running verify rows.
        {
            std::vector<Array> poison_bufs;
            for (int k = 0; k < 6; ++k) {
                std::vector<uint16_t> nan_fill(static_cast<size_t>(rows * q_heads * full_head_dim), 0x7FC0u);
                poison_bufs.push_back(mx::view(
                    Array(nan_fill.data(), {rows, q_heads, full_head_dim}, mx::uint16), mx::bfloat16));
            }
            mx::eval(poison_bufs);
            mx::synchronize();
            poison_bufs.clear();
            auto p_ref = make_cache(past, 99050u);
            auto p_got = clone_cache(p_ref);
            const FullInputs pin = make_inputs(rows, q_heads, 99060u);
            const Array pos = make_positions(past, rows);
            std::vector<Array> ro;
            for (int r = 0; r < rows; ++r) {
                auto o = full_attention_state(w, prefix, pin.segment(r, 1),
                                              mx::slice(pos, {r, 0}, {r + 1, 3}),
                                              p_ref, rotary, true, true, true);
                mx::eval(o);
                ro.push_back(o);
            }
            Array p_out = vf::flash_mtp::full_attention_rows(
                w, prefix, pin, pos, p_got, rotary, true, [](int, const vf::AttentionCache&) {});
            CHECK(all_finite_bf16(p_out), "pool-poisoned verify rows produced non-finite output");
            CHECK(bytes_eq(p_out, mx::concatenate(ro, 0)), "pool-poisoned verify rows 0-ULP mismatch");
        }

        // 6b. Non-contiguous strided inputs.
        const FullInputs big = make_inputs(16, q_heads, 99100u);
        const FullInputs strided{
            mx::slice(big.q, {0, 0}, {16, big.q.shape(1)}, {2, 1}),
            mx::slice(big.k, {0, 0}, {16, big.k.shape(1)}, {2, 1}),
            mx::slice(big.v, {0, 0}, {16, big.v.shape(1)}, {2, 1}),
            mx::slice(big.index, {0, 0}, {16, big.index.shape(1)}, {2, 1}),
        };
        const Array pos = make_positions(past, rows);
        auto c_ref = make_cache(past, 99200u);
        auto c_got = clone_cache(c_ref);
        std::vector<Array> ref_outs;
        for (int r = 0; r < rows; ++r) {
            auto o = full_attention_state(w, prefix, strided.segment(r, 1),
                                          mx::slice(pos, {r, 0}, {r + 1, 3}),
                                          c_ref, rotary, true, true, true);
            mx::eval(o);
            ref_outs.push_back(o);
        }
        Array got = vf::flash_mtp::full_attention_rows(
            w, prefix, strided, pos, c_got, rotary, true, [](int, const vf::AttentionCache&) {});
        CHECK(bytes_eq(got, mx::concatenate(ref_outs, 0)), "strided verify rows 0-ULP mismatch");

        // 6c. Isolated NaN/special-value slots: Q[0]=qNaN on (row 0, head 0), gate specials on (row 1, head 1).
        {
            FullInputs nan_in = make_inputs(rows, q_heads, 99300u);
            Array q_u16 = mx::contiguous(mx::view(nan_in.q, mx::uint16));
            mx::eval(q_u16);
            std::vector<uint16_t> qb(q_u16.size());
            std::memcpy(qb.data(), q_u16.data<uint16_t>(), q_u16.nbytes());
            const size_t row_stride = static_cast<size_t>(q_heads * 2 * full_head_dim);
            const size_t head_stride = static_cast<size_t>(2 * full_head_dim);
            qb[0] = 0x7FC0u;  // (row 0, head 0) Q[0] = qNaN
            const size_t r1h1_gate = row_stride + head_stride + full_head_dim;
            qb[r1h1_gate + 1] = 0x7FC0u;  // (row 1, head 1) gate[1] = qNaN
            qb[r1h1_gate + 2] = 0x8000u;  // (row 1, head 1) gate[2] = -0.0
            qb[r1h1_gate + 3] = 0x7F80u;  // (row 1, head 1) gate[3] = +Inf
            qb[r1h1_gate + 4] = 0xFF80u;  // (row 1, head 1) gate[4] = -Inf
            nan_in.q = mx::view(Array(qb.data(), nan_in.q.shape(), mx::uint16), mx::bfloat16);
            mx::eval(nan_in.q);
            auto n_ref = make_cache(past, 99400u);
            auto n_got = clone_cache(n_ref);
            std::vector<Array> n_outs;
            for (int r = 0; r < rows; ++r) {
                auto o = full_attention_state(w, prefix, nan_in.segment(r, 1),
                                              mx::slice(pos, {r, 0}, {r + 1, 3}),
                                              n_ref, rotary, true, true, true);
                mx::eval(o);
                n_outs.push_back(o);
            }
            Array n_ref_all = mx::contiguous(mx::view(mx::contiguous(mx::concatenate(n_outs, 0)), mx::uint16));
            Array n_got_all = mx::contiguous(mx::view(
                mx::contiguous(vf::flash_mtp::full_attention_rows(
                    w, prefix, nan_in, pos, n_got, rotary, true, [](int, const vf::AttentionCache&) {})),
                mx::uint16));
            mx::eval({n_ref_all, n_got_all});
            const auto* pr = n_ref_all.data<uint16_t>();
            const auto* pg = n_got_all.data<uint16_t>();
            bool iso_ok = true;
            for (int r = 0; r < rows; ++r) {
                for (int h = 0; h < q_heads; ++h) {
                    const bool poisoned_r0h0 = (r == 0 && h == 0);
                    for (int d = 0; d < full_head_dim; ++d) {
                        const size_t idx = (static_cast<size_t>(r) * q_heads + h) * full_head_dim + d;
                        const bool poisoned_gate_nan = (r == 1 && h == 1 && d == 1);
                        if (poisoned_r0h0 || poisoned_gate_nan) {
                            iso_ok &= (pg[idx] == pr[idx]) || (is_bf16_nan(pg[idx]) && is_bf16_nan(pr[idx]));
                        } else {
                            iso_ok &= std::isfinite(bf16_to_f32(pg[idx])) && (pg[idx] == pr[idx]);
                        }
                    }
                }
            }
            CHECK(iso_ok, "isolated NaN/special-value parity or non-poisoned finiteness failed");
        }

        // 6d. Trailing rejected row (r=7) poisoned with NaN/Inf: rows 0..6 stay finite/0-ULP,
        //     and rollback across block_size=4 boundary leaves cache & next 4 steps clean.
        {
            FullInputs clean_in = make_inputs(rows, q_heads, 99500u);
            FullInputs poison_in = clean_in;
            auto poison_last_row = [](Array a, uint16_t val) {
                Array u = mx::contiguous(mx::view(mx::contiguous(a), mx::uint16));
                mx::eval(u);
                std::vector<uint16_t> buf(u.size());
                std::memcpy(buf.data(), u.data<uint16_t>(), u.nbytes());
                const size_t cols = static_cast<size_t>(a.shape(1));
                const size_t off = static_cast<size_t>(a.shape(0) - 1) * cols;
                std::fill(buf.begin() + static_cast<ptrdiff_t>(off),
                          buf.begin() + static_cast<ptrdiff_t>(off + cols), val);
                Array out = mx::view(Array(buf.data(), a.shape(), mx::uint16), mx::bfloat16);
                mx::eval(out);
                return out;
            };
            poison_in.q = poison_last_row(clean_in.q, 0x7FC0u);
            poison_in.k = poison_last_row(clean_in.k, 0x7F80u);
            poison_in.v = poison_last_row(clean_in.v, 0x7FC0u);
            poison_in.index = poison_last_row(clean_in.index, 0x7FC0u);

            auto base_c = make_cache(past, 99550u);
            auto clean_c = clone_cache(base_c);
            auto poison_c = clone_cache(base_c);
            std::vector<vf::transaction::AttentionMark> clean_marks(static_cast<size_t>(rows - 1));
            std::vector<vf::transaction::AttentionMark> poison_marks(static_cast<size_t>(rows - 1));
            Array clean_out = vf::flash_mtp::full_attention_rows(
                w, prefix, clean_in, pos, clean_c, rotary, true,
                [&](int r, const vf::AttentionCache& c) {
                    clean_marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
                });
            Array poison_out = vf::flash_mtp::full_attention_rows(
                w, prefix, poison_in, pos, poison_c, rotary, true,
                [&](int r, const vf::AttentionCache& c) {
                    poison_marks[static_cast<size_t>(r)] = vf::transaction::capture(c);
                });
            Array clean_prefix = mx::slice(clean_out, {0, 0}, {rows - 1, clean_out.shape(1)});
            Array poison_prefix = mx::slice(poison_out, {0, 0}, {rows - 1, poison_out.shape(1)});
            CHECK(all_finite_bf16(poison_prefix), "trailing-row poison leaked into rows 0..6");
            CHECK(bytes_eq(poison_prefix, clean_prefix), "trailing-row poison altered rows 0..6 bits");

            const FullInputs cont_in = make_inputs(4, q_heads, 99600u);
            for (int rb_r : {2, 5}) {
                auto c1 = clone_cache(clean_c);
                auto c2 = clone_cache(poison_c);
                vf::transaction::restore(c1, clean_marks[static_cast<size_t>(rb_r)]);
                vf::transaction::restore(c2, poison_marks[static_cast<size_t>(rb_r)]);
                CHECK(check_cache_index_eq(c1, c2), "trailing-row poison rollback r=%d cache mismatch", rb_r);
                const Array cpos = make_positions(c1.kv_length, 4);
                for (int s = 0; s < 4; ++s) {
                    auto o1 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                                   mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                                   c1, rotary, true, true, true);
                    auto o2 = full_attention_state(w, prefix, cont_in.segment(s, 1),
                                                   mx::slice(cpos, {s, 0}, {s + 1, 3}),
                                                   c2, rotary, true, true, true);
                    CHECK(all_finite_bf16(o2) && bytes_eq(o1, o2),
                          "trailing-row poison contaminated post-rollback step %d r=%d", s, rb_r);
                }
            }
        }
    }
    std::puts("PASS: verify_rows_batch_prep_index_and_gate");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(size_t{128} << 20);
        test_draft_shortlist_state();
        test_draft_head_policy_and_zero_ulp();
        test_shortlist_argmax_fused_kernel();
        test_k_centered_norm_rope_transpose_kernel();
        test_verify_rows_batch_prep_index_and_gate();
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
