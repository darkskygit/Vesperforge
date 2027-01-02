// Synthetic GPU parity and timing for the Qwen27 verification ABI.
// Compile text.cpp through this translation unit to inspect the logical cache state:
//   clang++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp native/bailing.cpp tests/native_qwen27_batch_mtp.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Foundation -framework Metal -o native_qwen27_batch_mtp
// Run again with VESPERFORGE_HOST_VERIFY_READOUT=1 to cover host readout.

#include "text.cpp"
#include "metal_pipeline_counter.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>

const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("image embeddings are outside this test");
}

namespace {

namespace mx = mlx::core;
using vf::Array;
constexpr int hidden = vf::qwen35::hidden_size;
constexpr int vocab = 1024;
constexpr int group = 64;
char error[512];

void require(bool ok, const std::string& description) {
    if (!ok) {
        throw std::runtime_error(description);
    }
}

void check(int status) {
    if (status != 0) {
        throw std::runtime_error(error);
    }
}

struct Fixture {
    vf::Model model{false, true};
    uint64_t seed = 13;

    Array uniform(const mx::Shape& shape, float bound) {
        return mx::astype(mx::random::uniform(Array(-bound), Array(bound), shape, mx::float32,
                                             mx::random::key(seed++)), mx::bfloat16);
    }

    void tensor(const std::string& name, Array value) {
        model.weights.tensors.emplace(name, std::move(value));
    }

    void gamma(const std::string& name, int size) {
        tensor(name, uniform({size}, 0.2f) + Array(1.0f, mx::bfloat16));
    }

    void quant(const std::string& name, int out, int in, int bits, float gain = 1.0f) {
        const float levels = static_cast<float>((1 << bits) - 1);
        const float scale = gain * std::sqrt(12.0f / in) / levels;
        auto scales = uniform({out, in / group}, 0.4f * scale) + Array(scale, mx::bfloat16);
        tensor(name + ".weight", mx::view(mx::random::bits({out, in * bits / 32}, 4,
                                                          mx::random::key(seed++)), mx::uint32));
        tensor(name + ".scales", scales);
        tensor(name + ".biases", scales * Array(-0.5f * levels, mx::bfloat16));
        model.weights.overrides.emplace(name, vf::Quant{group, bits});
    }

    void mxfp4(const std::string& name) {
        auto& weights = model.weights;
        const auto quant = weights.quant(name);
        auto dense = mx::dequantize(weights.get(name + ".weight"), weights.get(name + ".scales"),
                                    weights.biases(name), quant.group_size, quant.bits);
        auto packed = mx::quantize(dense, 32, 4, "mxfp4");
        weights.tensors.insert_or_assign(name + ".weight", packed[0]);
        weights.tensors.insert_or_assign(name + ".scales", packed[1]);
        weights.tensors.erase(name + ".biases");
        weights.overrides.insert_or_assign(name, vf::Quant{32, 4});
        weights.modes.emplace(name, vf::QuantMode::mxfp4);
        mx::eval(packed);
    }

    void block(const std::string& prefix, bool linear, int bits, int intermediate) {
        gamma(prefix + ".input_layernorm.weight", hidden);
        gamma(prefix + ".post_attention_layernorm.weight", hidden);
        quant(prefix + ".mlp.gate_proj", intermediate, hidden, bits);
        quant(prefix + ".mlp.up_proj", intermediate, hidden, bits);
        quant(prefix + ".mlp.down_proj", hidden, intermediate, bits, 0.5f);
        if (linear) {
            const auto name = prefix + ".linear_attn";
            constexpr int channels = (2 * 16 + 48) * 128;
            quant(name + ".in_proj_qkv", channels, hidden, bits);
            quant(name + ".in_proj_z", 48 * 128, hidden, bits);
            quant(name + ".in_proj_a", 48, hidden, bits);
            quant(name + ".in_proj_b", 48, hidden, bits);
            quant(name + ".out_proj", hidden, 48 * 128, bits, 0.5f);
            tensor(name + ".conv1d.weight", uniform({channels, 4, 1}, 0.4f));
            tensor(name + ".A_log", uniform({48}, 0.8f));
            tensor(name + ".dt_bias", uniform({48}, 0.4f));
            gamma(name + ".norm.weight", 128);
        } else {
            const auto name = prefix + ".self_attn";
            quant(name + ".q_proj", 2 * vf::qwen35::query_width, hidden, bits);
            quant(name + ".k_proj", 4 * 256, hidden, bits);
            quant(name + ".v_proj", 4 * 256, hidden, bits);
            quant(name + ".o_proj", hidden, vf::qwen35::query_width, bits, 0.5f);
            gamma(name + ".q_norm.weight", 256);
            gamma(name + ".k_norm.weight", 256);
        }
    }

    explicit Fixture(int bits, bool benchmark = false, bool dense_fusion = true) : Fixture() {
        quant("language_model.model.embed_tokens", vocab, hidden, bits, 8.0f);
        quant("language_model.lm_head", vocab, hidden, bits, 4.0f);
        gamma(vf::qwen35::norm_name, hidden);
        const int layers = benchmark ? 12 : 2;
        const int intermediate = benchmark ? vf::qwen35::intermediate_size : 1024;
        for (int i = 0; i < layers; ++i) {
            const bool linear = benchmark ? i % 4 != 3 : i == 0;
            auto prefix = "language_model.model.layers." + std::to_string(i);
            block(prefix, linear, bits, intermediate);
            model.layers.push_back({std::move(prefix), linear, false});
        }
        mtp_head(bits, intermediate, dense_fusion);
        evaluate();
    }

    // An empty model, for tests that need only some of the weights.
    Fixture() {
        model.eos = vocab - 1;
        model.mtp_requested = true;
        model.weights.pair_exact_four = true;
    }

    void mtp_head(int bits, int intermediate, bool dense_fusion) {
        const std::string mtp = "language_model.mtp";
        gamma(mtp + ".norm.weight", hidden);
        gamma(mtp + ".pre_fc_norm_embedding.weight", hidden);
        gamma(mtp + ".pre_fc_norm_hidden.weight", hidden);
        if (dense_fusion) {
            tensor(mtp + ".fc.weight", uniform({hidden, 2 * hidden}, std::sqrt(3.0f / (2 * hidden))));
        } else {
            quant(mtp + ".fc", hidden, 2 * hidden, bits);
        }
        block(mtp + ".layers.0", false, bits, intermediate);
    }

    // Add later layers whose projection formats the first two layers do not use.
    void mix_formats() {
        for (const auto& [index, linear, bits] : {std::tuple{2, true, 6}, std::tuple{3, false, 8}}) {
            auto prefix = "language_model.model.layers." + std::to_string(index);
            block(prefix, linear, bits, 1024);
            model.layers.push_back({std::move(prefix), linear, false});
        }
        evaluate();
    }

    void evaluate() {
        std::vector<Array> roots;
        for (const auto& [name, value] : model.weights.tensors) {
            roots.push_back(value);
        }
        mx::eval(std::move(roots));
    }
};

void same_bits(const Array& actual, const Array& expected, const std::string& description) {
    require(actual.shape() == expected.shape() && actual.dtype() == expected.dtype(),
            description + " shape or dtype");
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    if (std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) != 0) {
        size_t differences = 0;
        for (size_t byte = 0; byte < a.nbytes(); byte += a.itemsize()) {
            differences += std::memcmp(a.data<uint8_t>() + byte, b.data<uint8_t>() + byte,
                                       a.itemsize()) != 0;
        }
        throw std::runtime_error(description + " bit mismatch (" + std::to_string(differences) + ")");
    }
}

void same_cache(const vf::qwen35::Cache& a, const vf::qwen35::Cache& b, const std::string& description) {
    require(a.length == b.length, description + " KV length");
    if (a.length > 0) {
        const auto prefix = [length = a.length](const Array& buf) {
            return mx::slice(buf, {0, 0, 0}, {buf.shape(0), length, buf.shape(2)});
        };
        same_bits(prefix(*a.keys), prefix(*b.keys), description + " keys");
        same_bits(prefix(*a.values), prefix(*b.values), description + " values");
    }
    require(a.delta.conv_tail.has_value() == b.delta.conv_tail.has_value() &&
            a.delta.recurrent.has_value() == b.delta.recurrent.has_value(),
            description + " GDN state presence");
    if (a.delta.conv_tail) {
        same_bits(*a.delta.conv_tail, *b.delta.conv_tail, description + " conv tail");
        same_bits(*a.delta.recurrent, *b.delta.recurrent, description + " recurrent state");
    }
}

void same_state(const vf::Session& a, const vf::Session& b, const std::string& description) {
    for (size_t layer = 0; layer < a.layers.size(); ++layer) {
        same_cache(a.layers[layer].dense, b.layers[layer].dense,
                   description + " layer=" + std::to_string(layer));
    }
    same_bits(*a.mtp->pending, *b.mtp->pending, description + " head pending");
    same_cache(a.mtp->kv, b.mtp->kv, description + " head");
    require(a.mtp->pending_position == b.mtp->pending_position &&
            a.mtp->valid == b.mtp->valid && a.mtp->consumed == b.mtp->consumed,
            description + " head timeline");
    uint64_t stats_a[8], stats_b[8];
    vf_text_mtp_stats(&a, stats_a);
    vf_text_mtp_stats(&b, stats_b);
    require(std::equal(std::begin(stats_a), std::end(stats_a), std::begin(stats_b)),
            description + " head counters");
}

std::vector<int32_t> positions(int first, int count) {
    std::vector<int32_t> out;
    for (int p = first; p < first + count; ++p) {
        out.insert(out.end(), {p, p, p});
    }
    return out;
}

void check_prefill_tail(const vf::Model& model) {
    vf::Session long_lane(model, 256), tail_lane(model, 256);
    const uint32_t long_tokens[]{9, 17, 25};
    const uint32_t tail_token = 31;
    const auto long_positions = positions(0, 3);
    const auto tail_positions = positions(0, 1);
    const VfCohortSegment segments[]{
        {&long_lane, long_tokens, long_positions.data(), 3, 0},
        {&tail_lane, &tail_token, tail_positions.data(), 1, 0},
    };
    const auto projections = vf::dense_stock_m4_projection_calls;
    check(vf_text_cohort_prefill_p(segments, 2, nullptr, nullptr, nullptr, nullptr,
                                   vf::precision::exact, error, sizeof error));
    // Four packed rows take all eight GDN and all seven GQA/MLP projections together.
    require(vf::dense_stock_m4_projection_calls - projections == 15, "ragged prefill projection count");
    require(long_lane.layers[1].dense.length == 3 && tail_lane.layers[1].dense.length == 1,
            "ragged prefill KV lengths");
    require(long_lane.layers[0].dense.delta.recurrent && tail_lane.layers[0].dense.delta.recurrent,
            "ragged prefill recurrent state");
    std::puts("ragged prefill (3+1 rows): 15 shared stock projections");
}

void check_prefill_sampled_cohort_parity(const vf::Model& model) {
    const size_t mask_word_count = (static_cast<size_t>(vocab) + 31) / 32;
    std::vector<uint32_t> mask_b(mask_word_count, 0);
    std::vector<uint32_t> mask_d(mask_word_count, 0);
    for (int id : {5, 11, 23, 37, 53}) {
        mask_b[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    }
    for (int id : {7, 19, 41, 61}) {
        mask_d[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
    }

    const std::vector<uint32_t> prompts[4]{
        {3, 9, 17, 25, 31},
        {4, 12, 20, 28},
        {6, 14, 22},
        {8, 16, 24, 32, 40, 48},
    };
    vf::sampling::Params params[4]{};
    // Lane 0: temperature + top_p + top_k sampling.
    params[0].temperature = 0.8f;
    params[0].top_p_q20 = static_cast<uint32_t>(0.9 * vf::sampling::top_p_one);
    params[0].top_k = 16;
    params[0].seed = 101;
    params[0].abs_pos = static_cast<uint64_t>(prompts[0].size());
    // Lane 1: temperature + grammar mask.
    params[1].temperature = 0.6f;
    params[1].top_p_q20 = static_cast<uint32_t>(0.95 * vf::sampling::top_p_one);
    params[1].seed = 202;
    params[1].abs_pos = static_cast<uint64_t>(prompts[1].size());
    params[1].flags = vf::sampling::flag_mask;
    // Lane 2: greedy lane mixed into the same sampled cohort.
    params[2].temperature = 0.0f;
    params[2].top_p_q20 = vf::sampling::top_p_one;
    params[2].abs_pos = static_cast<uint64_t>(prompts[2].size());
    // Lane 3: greedy constrained lane.
    params[3].temperature = 0.0f;
    params[3].top_p_q20 = vf::sampling::top_p_one;
    params[3].abs_pos = static_cast<uint64_t>(prompts[3].size());
    params[3].flags = vf::sampling::flag_mask;

    const uint32_t* masks[4]{nullptr, mask_b.data(), nullptr, mask_d.data()};
    const size_t mask_words[4]{0, mask_word_count, 0, mask_word_count};

    // Single-lane reference seeds.
    uint32_t solo_seeds[4]{};
    for (int i = 0; i < 4; ++i) {
        vf::Session s(model, 256);
        const auto pos = positions(0, static_cast<int>(prompts[i].size()));
        const VfCohortSegment seg{
            &s, prompts[i].data(), pos.data(), static_cast<uint32_t>(prompts[i].size()), vf_cohort_emit_seed,
        };
        check(vf_text_cohort_prefill_p(&seg, 1, &solo_seeds[i], &params[i], &masks[i], &mask_words[i],
                                       vf::precision::exact, error, sizeof error));
    }

    // Two-step cohort prefill: non-terminal prefix chunk (null sampling) then terminal sampled chunk.
    vf::Session cohort[4]{{model, 256}, {model, 256}, {model, 256}, {model, 256}};
    std::vector<int32_t> pos_prefix[4], pos_tail[4];
    VfCohortSegment prefix_segs[4]{}, tail_segs[4]{};
    for (int i = 0; i < 4; ++i) {
        const int prefix = 2;
        const int tail = static_cast<int>(prompts[i].size()) - prefix;
        pos_prefix[i] = positions(0, prefix);
        pos_tail[i] = positions(prefix, tail);
        prefix_segs[i] = {&cohort[i], prompts[i].data(), pos_prefix[i].data(), static_cast<uint32_t>(prefix), 0};
        tail_segs[i] = {
            &cohort[i], prompts[i].data() + prefix, pos_tail[i].data(),
            static_cast<uint32_t>(tail), vf_cohort_emit_seed,
        };
    }
    check(vf_text_cohort_prefill_p(prefix_segs, 4, nullptr, nullptr, nullptr, nullptr,
                                   vf::precision::exact, error, sizeof error));
    uint32_t cohort_seeds[4]{};
    check(vf_text_cohort_prefill_p(tail_segs, 4, cohort_seeds, params, masks, mask_words,
                                   vf::precision::exact, error, sizeof error));
    for (int i = 0; i < 4; ++i) {
        require(cohort_seeds[i] == solo_seeds[i], "sampled cohort prefill seed diverged from single-lane");
    }
    require(((mask_b[cohort_seeds[1] >> 5] >> (cohort_seeds[1] & 31)) & 1u) != 0,
            "sampled constrained cohort seed violated grammar mask");
    require(((mask_d[cohort_seeds[3] >> 5] >> (cohort_seeds[3] & 31)) & 1u) != 0,
            "greedy constrained cohort seed violated grammar mask");
    std::puts("sampled cohort prefill parity (4 mixed lanes): exact match");
}

struct Run {
    std::vector<std::unique_ptr<vf::Session>> sessions;
    std::vector<vf::MtpLane> lanes;
    std::vector<vf::MtpStep> steps;

    Run(const vf::Model& model, int width, bool pre_norm, int prompt_length, bool mixed_options,
        int context = 2048, bool use_mtp = true) : steps(width) {
        for (int n = 0; n < width; ++n) {
            auto& session = *sessions.emplace_back(std::make_unique<vf::Session>(model, context));
            if (use_mtp) {
                check(vf_text_mtp_enable(&session, error, sizeof error));
                session.mtp->options.pre_norm_hidden = pre_norm;
                if (mixed_options) {
                    session.mtp->options.causal_pair_sdpa = n % 2 == 0;
                    session.mtp->options.draft_vocab = pre_norm ? 768 - 128 * n : (n % 2 == 0 ? 0 : 383);
                }
            }
            const int length = prompt_length + 2 * n;
            std::vector<uint32_t> prompt(length);
            for (int p = 0; p < length; ++p) {
                prompt[p] = (p * 119 + n * 17 + 13) % vocab;
            }
            const auto pos = positions(0, length);
            uint32_t token = 0, draft = 0;
            check(vf_text_forward_p(&session, prompt.data(), pos.data(), prompt.size(), nullptr, 0,
                                    nullptr, vocab, &token, vf::precision::exact, 0, nullptr, error, sizeof error));
            if (use_mtp) {
                check(vf_text_mtp_draft(&session, token, &draft, error, sizeof error));
            }
            lanes.push_back({&session, token, draft, length});
        }
    }

    void verify(bool batch) {
        if (batch) {
            check(vf_qwen27_verify_mtp2_batch(lanes.data(), lanes.size(), steps.data(), 0, nullptr, error, sizeof error));
        } else {
            for (size_t n = 0; n < lanes.size(); ++n) {
                const auto& lane = lanes[n];
                check(vf_text_verify_mtp2(lane.session, lane.tok0, lane.draft1, lane.position, 2,
                                          &steps[n], nullptr, 0, 0, nullptr, error, sizeof error));
            }
        }
    }

    void advance() {
        for (size_t n = 0; n < lanes.size(); ++n) {
            auto& lane = lanes[n];
            const auto& step = steps[n];
            lane.position += step.count;
            lane.tok0 = step.tokens[step.count - 1];
            lane.draft1 = step.draft;
        }
    }
};

void check_nax_mtp(vf::Model& model) {
    constexpr auto plan = vf::precision::c_verify_nax_qmv;
    for (const int width : {1, 2, 3, 4}) {
        Run verify(model, width, false, 15, false);
        Run plain(model, width, false, 15, false, 2048, false);
        std::array<uint64_t, 9> before{}, after{};
        std::array<float, 4 * vf::flash_mtp::max_verify_rows> probabilities{};
        vf_nax_verify_qmv_counts(before.data());
        if (width == 1) {
            const auto& lane = verify.lanes.front();
            check(vf_text_verify_mtp2(lane.session, lane.tok0, lane.draft1, lane.position, 2,
                                      verify.steps.data(), nullptr, 0, plan, probabilities.data(), error, sizeof error));
        } else {
            check(vf_qwen27_verify_mtp2_batch(verify.lanes.data(), width, verify.steps.data(), plan,
                                              probabilities.data(), error, sizeof error));
        }
        vf_nax_verify_qmv_counts(after.data());
        require(after[2 * width] > before[2 * width], "MTP did not use the NAX projection for every row");
        for (int n = 0; n < width; ++n) {
            const auto& step = verify.steps[n];
            require(step.count >= 1 && step.count <= 2, "invalid NAX MTP commit count");
            auto& lane = plain.lanes[n];
            for (uint32_t row = 0; row < step.count; ++row) {
                auto pos = positions(lane.position++, 1);
                vf::precision::Health health{};
                uint32_t next;
                check(vf_text_decode_p(lane.session, &lane.tok0, pos.data(), 1, nullptr, 0, nullptr,
                                       vocab, &next, plan, &health, error, sizeof error));
                require(next == step.tokens[row], "NAX MTP changed the committed token");
                const auto observed = probabilities[n * vf::flash_mtp::max_verify_rows + row];
                require(health.finite && std::abs(observed - std::exp(health.top1_logit - health.lse)) <= 1e-6f,
                        "NAX MTP probability differs from plain decode");
                lane.tok0 = next;
            }
        }
    }
}

void check_invalid_batch(const vf::Model& model) {
    Run batch(model, 2, false, 15, false), reference(model, 2, false, 15, false);
    const auto expect_error = [&](std::span<const vf::MtpLane> lanes) {
        require(vf_qwen27_verify_mtp2_batch(lanes.data(), lanes.size(), batch.steps.data(), 0, nullptr,
                                            error, sizeof error) != 0,
                "invalid MTP batch was accepted");
    };
    expect_error({});
    auto invalid = batch.lanes;
    invalid[1].session = invalid[0].session;
    expect_error(invalid);
    invalid[1] = batch.lanes[1];
    ++invalid[1].position;
    expect_error(invalid);
    invalid[1] = batch.lanes[1];
    invalid[1].draft1 = vocab;
    expect_error(invalid);
    invalid[1] = batch.lanes[1];
    invalid[1].session->mtp->consumed = false;
    expect_error(invalid);
    invalid[1].session->mtp->consumed = true;
    for (uint32_t bad_cap : {0u, 1u}) {
        vf::MtpStep single{};
        const auto& lane0 = batch.lanes[0];
        require(vf_text_verify_mtp2(lane0.session, lane0.tok0, lane0.draft1, lane0.position, bad_cap,
                                    &single, nullptr, 0, 0, nullptr, error, sizeof error) != 0 &&
                single.count == 0,
                "single-lane Qwen27 MTP accepted max_rows < 2");
        auto mixed = batch.lanes;
        mixed[0].max_rows = 2;
        mixed[1].max_rows = bad_cap;
        std::fill(batch.steps.begin(), batch.steps.end(), vf::MtpStep{});
        expect_error(mixed);
        require(batch.steps[0].count == 0 && batch.steps[1].count == 0,
                "rejected mixed Qwen27 batch reported committed tokens");
    }
    for (size_t n = 0; n < batch.sessions.size(); ++n) {
        same_state(*batch.sessions[n], *reference.sessions[n], "invalid batch left lane unchanged");
    }
    std::puts("invalid batch rejected before changing an earlier lane");
}

void check_nonfinite_batch(vf::Model& model) {
    const auto name = std::string(vf::embedding_name) + ".scales";
    const auto scales = model.weights.get(name);
    for (const int width : {1, 4}) {
        Run batch(model, width, false, 15, false), serial(model, width, false, 15, false);
        const int bad_lane = width - 1;
        uint32_t poison = 0;
        while (std::any_of(batch.lanes.begin(), batch.lanes.end(), [&](const auto& lane) {
            return poison == lane.tok0 || poison == lane.draft1;
        })) {
            ++poison;
        }
        require(poison < vocab, "no unused token for fault injection");
        batch.lanes[bad_lane].draft1 = poison;
        const int row = static_cast<int>(poison);
        const float value = width == 1 ? std::numeric_limits<float>::quiet_NaN()
                                       : std::numeric_limits<float>::infinity();
        const auto bad = mx::full({1, scales.shape(1)}, value, scales.dtype());
        auto poisoned = mx::slice_update(scales, bad, {row, 0}, {row + 1, scales.shape(1)});
        mx::eval(poisoned);
        model.weights.tensors.insert_or_assign(name, poisoned);
        batch.verify(true);
        model.weights.tensors.insert_or_assign(name, scales);

        for (int n = 0; n < width; ++n) {
            const auto& lane = batch.lanes[n];
            auto& observed = *lane.session;
            auto& reference = *serial.sessions[n];
            const auto& got = batch.steps[n];
            const auto label = "non-finite width=" + std::to_string(width) + " lane=" + std::to_string(n);
            if (n == bad_lane) {
                require(got.count == 0 && got.draft == UINT32_MAX && !vf_text_mtp_ready(&observed), label);
                reference.mtp->invalidate();
                for (size_t layer = 0; layer < model.layers.size(); ++layer) {
                    same_cache(observed.layers[layer].dense, reference.layers[layer].dense, label);
                }
                same_cache(observed.mtp->kv, reference.mtp->kv, label + " head");
            } else {
                vf::MtpStep expected{};
                check(vf_text_verify_mtp2(&reference, lane.tok0, lane.draft1, lane.position, 2,
                                           &expected, nullptr, 0, 0, nullptr, error, sizeof error));
                require(got.count == expected.count && got.draft == expected.draft &&
                        std::equal(std::begin(got.tokens), std::end(got.tokens), std::begin(expected.tokens)),
                        label + " output");
                same_state(observed, reference, label);
            }
            const uint32_t input = got.count ? got.tokens[got.count - 1] : lane.tok0;
            const auto pos = positions(lane.position + got.count, 1);
            std::vector<float> actual_logits(vocab), expected_logits(vocab);
            uint32_t actual_token = 0, expected_token = 0;
            check(vf_text_forward_p(&observed, &input, pos.data(), 1, nullptr, 0, actual_logits.data(),
                                    vocab, &actual_token, vf::precision::exact, 0, nullptr, error, sizeof error));
            check(vf_text_forward_p(&reference, &input, pos.data(), 1, nullptr, 0, expected_logits.data(),
                                    vocab, &expected_token, vf::precision::exact, 0, nullptr, error, sizeof error));
            require(actual_token == expected_token &&
                    std::memcmp(actual_logits.data(), expected_logits.data(), vocab * sizeof(float)) == 0,
                    label + " resumed logits");
        }
        std::printf("non-finite width=%d rollback and healthy lanes match at 0 ULP\n", width);
    }
}

vf::MtpStep probe(const vf::MtpLane& lane, uint32_t draft) {
    vf::Session session(lane.session->model, lane.session->context_len);
    session.limit_snapshot_capacity = lane.session->limit_snapshot_capacity;
    session.layers = lane.session->layers;
    session.mtp = lane.session->mtp;
    session.fold_suppressed = lane.session->fold_suppressed;
    session.stop_ids = lane.session->stop_ids;
    vf::MtpStep step{};
    check(vf_text_verify_mtp2(&session, lane.tok0, draft, lane.position, 2, &step,
                              nullptr, 0, 0, nullptr, error, sizeof error));
    return step;
}

void compare(const Run& batch, const Run& serial, int tick) {
    for (size_t n = 0; n < batch.lanes.size(); ++n) {
        const auto describe = "width=" + std::to_string(batch.lanes.size()) +
            " step=" + std::to_string(tick) + " lane=" + std::to_string(n);
        const auto& a = batch.steps[n];
        const auto& b = serial.steps[n];
        require(a.count == b.count && a.tokens[0] == b.tokens[0] && a.tokens[1] == b.tokens[1],
                describe + " committed tokens");
        require(a.draft == b.draft, describe + " next draft");
        same_state(*batch.sessions[n], *serial.sessions[n], describe);
    }
}

void require_no_pipeline(const std::string& description) {
    const auto built = pipeline_counter::take();
    for (const auto& name : built) {
        std::fprintf(stderr, "%s built %s\n", description.c_str(), name.c_str());
    }
    require(built.empty(), description + " built a Metal pipeline");
}

// Keep the KV buffers of the first lanes alive across a step. The step then copies each buffer
// before its append, as it does when a finished command buffer has not released it yet.
std::vector<Array> hold_kv(const Run& run, size_t width) {
    std::vector<Array> held;
    const auto hold = [&](const vf::qwen35::Cache& cache) {
        if (cache.keys) {
            held.push_back(*cache.keys);
            held.push_back(*cache.values);
        }
    };
    for (size_t n = 0; n < width; ++n) {
        const auto& session = *run.sessions[n];
        for (const auto& layer : session.layers) {
            hold(layer.dense);
        }
        if (session.mtp) {
            hold(session.mtp->kv);
        }
    }
    require(!held.empty(), "a lane must hold KV buffers");
    return held;
}

// Call after the decode prewarm and before any step, which could build a copy pipeline by chance.
void check_held_append() {
    using namespace vf::qwen35;
    const auto block = mx::ones({kv_heads, 2, head_dim}, mx::bfloat16);
    mx::eval(block);
    // A context limit below 64 rows allocates a buffer that MLX copies with another pipeline.
    for (const int limit : {0, 32}) {
        std::optional<Array> cache;
        append_kv(cache, block, 0, limit);
        mx::eval(*cache);
        pipeline_counter::take();
        const Array held = *cache;
        append_kv(cache, block, 2, limit);
        mx::eval(*cache);
        require(cache->buffer().ptr() != held.buffer().ptr(), "a held KV buffer must be copied");
        require_no_pipeline("the append to a held KV buffer of " + std::to_string(held.shape(1)) + " rows");
    }
}

// Draft while a GPU command that reads the head KV still runs. The append must stay in place.
void check_inflight_draft(const vf::Model& model) {
    constexpr int rows = 15;
    std::vector<uint32_t> prompt(rows);
    for (int p = 0; p < rows; ++p) {
        prompt[p] = (p * 119 + 13) % vocab;
    }
    const auto pos = positions(0, rows);
    vf::Session busy(model, 2048), idle(model, 2048);
    uint32_t token = 0;
    for (auto* session : {&busy, &idle}) {
        check(vf_text_mtp_enable(session, error, sizeof error));
        check(vf_text_forward_p(session, prompt.data(), pos.data(), prompt.size(), nullptr, 0, nullptr, vocab,
                                &token, vf::precision::exact, 0, nullptr, error, sizeof error));
    }
    // This draft builds every pipeline, so the next one appends long before the command below ends.
    uint32_t busy_draft = 0, idle_draft = 0;
    check(vf_text_mtp_draft(&idle, token, &idle_draft, error, sizeof error));
    const auto weight = mx::full({2048, 2048}, 1.0f / 2048, mx::float32);
    mx::eval(weight);
    mx::synchronize();

    auto& kv = busy.mtp->kv;
    const void* const keys = kv.keys->buffer().ptr();
    const void* const values = kv.values->buffer().ptr();
    require(kv.keys->data_shared_ptr().use_count() == 1 && kv.values->data_shared_ptr().use_count() == 1,
            "the prefill must release the head KV");
    // The reads need the last product, so their command holds the KV until all the work is done.
    auto product = weight;
    for (int n = 0; n < 256; ++n) {
        product = mx::matmul(product, weight);
    }
    const auto scale = mx::astype(mx::max(product), mx::bfloat16);
    const auto read = mx::sum(*kv.keys * scale) + mx::sum(*kv.values * scale);
    vf::async_eval(read);
    require(!read.is_available() && kv.keys->data_shared_ptr().use_count() > 1 &&
            kv.values->data_shared_ptr().use_count() > 1, "a running command must hold the head KV");

    check(vf_text_mtp_draft(&busy, token, &busy_draft, error, sizeof error));
    require(kv.keys->buffer().ptr() == keys && kv.values->buffer().ptr() == values,
            "the draft copied a head KV buffer that a running command held");
    require(busy_draft == idle_draft, "in-flight draft token");
    same_state(busy, idle, "in-flight draft");

    // The draft call returns only a token. Fold its pair again on a copy of each head for the logits.
    const auto logits = [&](const vf::Session& session) {
        auto head = *session.mtp;
        --head.kv.length;
        const int32_t p = head.pending_position;
        const int32_t row[] = {p, p, p};
        return vf::qwen27_mtp::draft_scores(model.weights, vf::qwen27_mtp::qwen27, model.rotary, head,
                                            {*head.pending, Array(&token, {1}, mx::uint32),
                                             Array(row, {1, 3}, mx::int32)});
    };
    same_bits(logits(busy), logits(idle), "in-flight draft logits");
    std::puts("in-flight draft: head KV kept in place, logits match at 0 ULP");
}

// The plan of a batch and the plan of a single lane.
struct TailPlan {
    std::string name;
    vf::precision::Plan batch, lane;
};

// One verification step: the draft of each running lane.
using TailStep = std::vector<uint32_t>;

void tail_step(Run& run, const TailStep& drafts, const TailPlan& plan) {
    const size_t width = drafts.size();
    for (size_t n = 0; n < width; ++n) {
        run.lanes[n].draft1 = drafts[n];
    }
    check(vf_qwen27_verify_mtp2_batch(run.lanes.data(), width, run.steps.data(),
                                      width == 1 ? plan.lane : plan.batch, nullptr, error, sizeof error));
    for (size_t n = 0; n < width; ++n) {
        const auto& step = run.steps[n];
        require(step.count == 1 || step.count == 2, "a pair must commit one or two tokens");
        auto& lane = run.lanes[n];
        lane.position += step.count;
        lane.tok0 = step.tokens[step.count - 1];
    }
}

void check_narrow_tail(const vf::Model& model, const TailPlan& plan) {
    constexpr size_t width = 4;
    std::vector<TailStep> history;
    Run run(model, width, false, 15, false);
    std::array<int, 3> commits{};
    // Replay the steps so far on fresh sessions and verify once more under the same plan. The first
    // committed token of each lane is then the draft that the real step accepts.
    const auto step = [&](size_t lanes, size_t accepted) {
        Run probe(model, width, false, 15, false);
        for (const auto& drafts : history) {
            tail_step(probe, drafts, plan);
        }
        tail_step(probe, TailStep(lanes, 0), plan);
        TailStep drafts(lanes);
        for (size_t n = 0; n < lanes; ++n) {
            const auto next = probe.steps[n].tokens[0];
            drafts[n] = n < accepted ? next : (next + 1) % vocab;
        }
        const auto held = lanes < width ? hold_kv(run, lanes) : std::vector<Array>{};
        tail_step(run, drafts, plan);
        history.push_back(drafts);
        for (size_t n = 0; n < lanes; ++n) {
            require(run.steps[n].count == (n < accepted ? 2u : 1u), plan.name + " lane " + std::to_string(n) +
                    " committed an unexpected number of tokens");
            ++commits[run.steps[n].count];
        }
    };
    step(width, width);
    step(width, 0);
    pipeline_counter::take();
    for (const size_t lanes : {3, 2, 1}) {
        commits = {};
        for (const size_t accepted : {lanes, size_t{1}, size_t{0}}) {
            step(lanes, accepted);
            require_no_pipeline(plan.name + " W=" + std::to_string(lanes) + " verification with " +
                                std::to_string(accepted) + " accepted drafts");
        }
        require(commits[1] > 0 && commits[2] > 0,
                plan.name + " W=" + std::to_string(lanes) + " must cover accepted and rejected drafts");
    }
    auto& last = run.lanes.front();
    const auto pos = positions(last.position, 1);
    uint32_t next = 0;
    const auto held = hold_kv(run, 1);
    check(vf_text_decode_p(last.session, &last.tok0, pos.data(), 1, nullptr, 0, nullptr, vocab, &next,
                           plan.lane, nullptr, error, sizeof error));
    require_no_pipeline(plan.name + " W=1 single-row decode");
}

// Lanes that finish at different times shrink the batch. After load and full-width steps, the
// narrower steps must not build a Metal pipeline.
void check_narrow_tail_pipelines() {
    pipeline_counter::install();
    Fixture fixture(4);
    fixture.mix_formats();
    auto& model = fixture.model;
    const auto statistics = [] {
        return std::tuple{vf::row_exact_qmv::calls, vf::qwen35::qk_norm_rope_kernel_calls,
                          vf::gdn::decode_calls, vf::gdn_multistep::calls, vf::gdn_multistep::replay_calls};
    };
    const auto before = statistics();
    vf::prewarm_qwen27_decode(model);
    mx::synchronize();
    require(statistics() == before, "the first decode prewarm changed request statistics");
    require(!pipeline_counter::take().empty(), "the pipeline counter saw no pipeline");
    const auto active = mx::get_active_memory();
    vf::prewarm_qwen27_decode(model);
    mx::synchronize();
    require(statistics() == before, "the second decode prewarm changed request statistics");
    require_no_pipeline("the second decode prewarm");
    require(mx::get_active_memory() <= active, "decode prewarm kept scratch arrays");
    check_held_append();

    // Run NAX first, so the exact steps cannot build a pipeline that one NAX lane is missing.
    if (vf::nax_verify_qmv::available()) {
        // The scheduler drops NAX projections for one lane.
        check_narrow_tail(model, {"NAX", vf::precision::c_verify_nax_sdpa | vf::precision::c_verify_nax_qmv,
                                  vf::precision::c_verify_nax_sdpa});
    }
    check_narrow_tail(model, {"exact", vf::precision::exact, vf::precision::exact});
    std::puts("PASS: widths 3, 2 and 1 reuse the pipelines of load and width 4");
}

// Sampled and constrained lanes decode one row each on the exact plan, with or without MTP weights.
void check_narrow_decode_pipelines() {
    pipeline_counter::install();
    Fixture fixture(4);
    fixture.model.mtp_requested = false;
    fixture.mix_formats();
    vf::prewarm_qwen27_decode(fixture.model);
    mx::synchronize();
    check_held_append();
    Run run(fixture.model, 4, false, 15, false, 2048, false);
    const auto decode = [&](size_t width) {
        std::vector<uint32_t> next(width);
        if (width == 1) {
            auto& lane = run.lanes.front();
            const auto pos = positions(lane.position, 1);
            check(vf_text_decode_p(lane.session, &lane.tok0, pos.data(), 1, nullptr, 0, nullptr, vocab,
                                   next.data(), vf::precision::exact, nullptr, error, sizeof error));
        } else {
            std::vector<vf::DecodeLane> lanes;
            for (size_t n = 0; n < width; ++n) {
                lanes.push_back({run.lanes[n].session, run.lanes[n].tok0, run.lanes[n].position});
            }
            check(vf_text_decode_batch_p(lanes.data(), width, next.data(), nullptr, vf::precision::exact,
                                         nullptr, error, sizeof error));
        }
        for (size_t n = 0; n < width; ++n) {
            ++run.lanes[n].position;
            run.lanes[n].tok0 = next[n];
        }
    };
    decode(4);
    require(!pipeline_counter::take().empty(), "the pipeline counter saw no pipeline");
    for (const size_t width : {3, 2, 1}) {
        const auto held = hold_kv(run, width);
        decode(width);
        require_no_pipeline("W=" + std::to_string(width) + " decode without MTP");
    }
    std::puts("PASS: decode without MTP reuses the pipelines of load and width 4");
}

// The synthetic vocabulary of the other fixtures is too small for the shortlist slices.
void check_shortlist_prewarm() {
    using namespace vf::qwen27_mtp;
    pipeline_counter::install();
    Fixture fixture;
    auto& model = fixture.model;
    const std::string head(qwen27.head);
    fixture.quant(head, shortlist_vocab, hidden, 4);
    fixture.mtp_head(4, 1024, true);
    fixture.evaluate();
    require(shortlist_weights(model.weights, head), "the packed head must take the shortlist");
    vf::prewarm_qwen27_decode(model);
    mx::synchronize();
    require(!pipeline_counter::take().empty(), "the pipeline counter saw no pipeline");
    vf::precision::Context context;
    context.phase = vf::precision::Phase::decode;
    context.default_row_exact_qmv = true;
    const vf::precision::Scope scope(context);
    for (const int lanes : {3, 2, 4}) {
        const auto x = mx::zeros({lanes, hidden}, mx::bfloat16);
        auto tail = shortlist_slice_project(model.weights, head, x, shortlist_tail, shortlist_vocab, true, false);
        require(tail.shape() == mx::Shape{lanes, shortlist_vocab - shortlist_tail}, "shortlist tail shape");
        mx::eval(tail);
        require_no_pipeline("W=" + std::to_string(lanes) + " shortlist tail");
        // Four lanes draft at full width, before the batch shrinks.
        if (lanes == 4) {
            continue;
        }
        for (const int end : {shortlist_a, shortlist_b}) {
            mx::eval(shortlist_slice_project(model.weights, head, x, 0, end, true, true));
            require_no_pipeline("W=" + std::to_string(lanes) + " shortlist prefix " + std::to_string(end));
        }
    }
    std::puts("PASS: narrow draft shortlists reuse the pipelines of load");
}

void check_context_growth(vf::Model& model) {
    constexpr int prompt = 15;
    constexpr int initial = prompt + 2;
    constexpr int grown = 30;
    vf_text_model_set_max_context(&model, grown);
    Run batch(model, 1, false, prompt, false, initial);
    Run serial(model, 1, false, prompt, false, grown);
    auto& session = *batch.sessions[0];
    const auto kv_rows = [&] { return session.layers[1].dense.keys->shape(1); };
    const auto head_rows = [&] { return session.mtp->kv.keys->shape(1); };
    require(kv_rows() == initial && head_rows() == initial, "KV buffers start at the leased capacity");
    batch.verify(true);
    serial.verify(false);
    compare(batch, serial, 0);
    batch.advance();
    serial.advance();
    const int position = batch.lanes[0].position;
    require(vf_text_session_set_context_limit(&session, initial - 1, position, error, sizeof error) != 0 &&
            vf_text_session_set_context_limit(&session, grown + 1, position, error, sizeof error) != 0,
            "invalid growth was accepted");
    require(session.context_len == initial && session.mtp->kv.max_capacity == initial,
            "invalid growth changed the session");

    check(vf_text_session_set_context_limit(&session, grown, position, error, sizeof error));
    require(kv_rows() == initial && head_rows() == initial, "raising the limit allocated buffers eagerly");
    for (int tick = 1; tick <= 3; ++tick) {
        batch.verify(true);
        serial.verify(false);
        compare(batch, serial, tick);
        batch.advance();
        serial.advance();
    }
    require(batch.lanes[0].position > initial && kv_rows() == grown && head_rows() == grown,
            "verification must cross the old bound inside the new capacity");
    require(vf::kv_capacity(66'000, 70'096) == 70'096, "large prompts stay within the lease");
    std::puts("context growth crosses the old KV bound at 0 ULP");
}

int parity(const vf::Model& model, int width, bool pre_norm) {
    const int prompt = width == 4 ? 253 : 15;
    Run serial(model, width, pre_norm, prompt, true);
    Run batch(model, width, pre_norm, prompt, true);
    int terminal_second_rows = 0;
    const auto calls = vf::mtp_batch_steps_by_width[width];
    for (int tick = 0; tick < 6; ++tick) {
        for (int n = 0; n < width; ++n) {
            auto& lane = serial.lanes[n];
            const auto first = probe(lane, 0).tokens[0];
            const bool accept = tick != 1 && (tick != 2 || n % 2 == 0);
            if (tick < 5) {
                lane.draft1 = batch.lanes[n].draft1 = accept ? first : (first + 1) % vocab;
            }
            if (tick == 3) {
                serial.sessions[n]->stop_ids = batch.sessions[n]->stop_ids = {first};
            } else if (tick == 4) {
                const auto second = probe(lane, first).tokens[1];
                if (second != first) {
                    serial.sessions[n]->stop_ids = batch.sessions[n]->stop_ids = {second};
                    ++terminal_second_rows;
                }
            }
        }
        serial.verify(false);
        const auto projections = vf::row_exact_qmv::calls[2 * width];
        batch.verify(true);
        if (width > 1) {
            const uint64_t expected = 15 + model.weights.affine(std::string(vf::qwen27_mtp::qwen27.head));
            require(vf::row_exact_qmv::calls[2 * width] >= projections + expected,
                    "verification did not share its affine projections");
        }
        compare(batch, serial, tick);
        for (int n = 0; n < width; ++n) {
            if (tick < 4) {
                const bool expect_accept = tick == 0 || (tick == 2 && n % 2 == 0);
                require(serial.steps[n].count == (expect_accept ? 2 : 1), "forced acceptance");
            }
            if (tick == 4) {
                require(serial.steps[n].count == 2, "second-row terminal must keep both rows");
            }
            serial.sessions[n]->stop_ids.clear();
            batch.sessions[n]->stop_ids.clear();
        }
        serial.advance();
        batch.advance();
    }
    for (int n = 0; n < width; ++n) {
        const auto decode = [](const vf::MtpLane& lane, uint32_t& next, std::vector<float>& logits) {
            const auto pos = positions(lane.position, 1);
            check(vf_text_decode_p(lane.session, &lane.tok0, pos.data(), 1, nullptr, 0, logits.data(),
                                   logits.size(), &next, vf::precision::exact, nullptr, error, sizeof error));
        };
        uint32_t a{}, b{};
        std::vector<float> logits(vocab), reference(vocab);
        decode(batch.lanes[n], a, logits);
        decode(serial.lanes[n], b, reference);
        require(a == b && std::memcmp(logits.data(), reference.data(), vocab * sizeof(float)) == 0,
                "continuing decode logits or token");
        same_state(*batch.sessions[n], *serial.sessions[n], "continuing decode");
    }
    require(vf::mtp_batch_steps_by_width[width] == calls + 6, "batch dispatch count");
    std::printf("parity width=%d pre_norm_hidden=%d: 0-ULP (%d second-row stops)\n",
                width, pre_norm, terminal_second_rows);
    return terminal_second_rows;
}

void benchmark(const vf::Model& model) {
    constexpr int ticks = 24;
    Run serial(model, 4, false, 96, false), batch(model, 4, false, 96, false);
    const auto one_tick = [](Run& run, bool batched) {
        const auto start = std::chrono::steady_clock::now();
        run.verify(batched);
        const auto end = std::chrono::steady_clock::now();
        run.advance();
        return std::chrono::duration<double, std::milli>(end - start).count();
    };
    for (int i = 0; i < 4; ++i) {
        one_tick(serial, false);
        one_tick(batch, true);
    }
    std::vector<double> serial_ms, batch_ms;
    for (int i = 0; i < ticks; ++i) {
        if (i % 2 == 0) {
            serial_ms.push_back(one_tick(serial, false));
            batch_ms.push_back(one_tick(batch, true));
        } else {
            batch_ms.push_back(one_tick(batch, true));
            serial_ms.push_back(one_tick(serial, false));
        }
    }
    std::sort(serial_ms.begin(), serial_ms.end());
    std::sort(batch_ms.begin(), batch_ms.end());
    const double a = (serial_ms[ticks / 2 - 1] + serial_ms[ticks / 2]) / 2;
    const double b = (batch_ms[ticks / 2 - 1] + batch_ms[ticks / 2]) / 2;
    std::printf("Q4 synthetic %zu layers, median of %d ticks: serial %.3f ms, batch %.3f ms, %.3fx\n",
                model.layers.size(), ticks, a, b, a / b);
}

void check_constrained_mtp_parity_and_lossy_rollback(vf::Model& model) {
    constexpr size_t mask_words = (vocab + 31u) / 32u;
    struct SimpleGrammar {
        uint32_t forbidden = UINT32_MAX;
        int step = 0;
        uint64_t fills = 0;
        bool allows(uint32_t tok) const { return tok < vocab && tok != forbidden; }
        void write_mask(uint32_t* out, size_t n) {
            ++fills;
            std::fill_n(out, n, 0u);
            for (uint32_t t = 0; t < vocab; ++t) {
                if (allows(t)) out[t / 32u] |= (1u << (t % 32u));
            }
        }
    };

    // 1. Discover unconstrained next token on a fresh MTP session, then forbid it on step 0.
    Run probe(model, 1, false, 10, false);
    vf::MtpStep unconst_step{};
    check(vf_text_verify_mtp2(probe.lanes[0].session, probe.lanes[0].tok0, probe.lanes[0].draft1,
                              probe.lanes[0].position, 2, &unconst_step, nullptr, 0,
                              vf::precision::exact, nullptr, error, sizeof error));
    require(unconst_step.count >= 1, "unconstrained probe produced no token");
    const uint32_t forbid_tok = unconst_step.tokens[0];

    // 2. Reject logits or probabilities readout when grammar oracle is attached.
    {
        Run bad(model, 1, false, 10, false);
        SimpleGrammar g{forbid_tok, 0, 0};
        vf::GreedyGrammarOracle oracle{
            &g,
            [](void*, int, uint32_t) { return true; },
            [](void*, int, uint32_t*, size_t) { return true; },
            [](void*, int, uint32_t) { return true; },
        };
        vf::MtpStep step{};
        float probs[vf::flash_mtp::max_verify_rows]{};
        require(vf_text_verify_mtp2_constrained(
                    bad.lanes[0].session, bad.lanes[0].tok0, bad.lanes[0].draft1, bad.lanes[0].position,
                    2, &step, nullptr, 0, vf::precision::exact, probs, &oracle, error, sizeof error) != 0,
                "constrained MTP must reject probabilities readout");
        std::vector<float> logits(2 * vocab);
        require(vf_text_verify_mtp2_constrained(
                    bad.lanes[0].session, bad.lanes[0].tok0, bad.lanes[0].draft1, bad.lanes[0].position,
                    2, &step, logits.data(), vocab, vf::precision::exact, nullptr, &oracle, error, sizeof error) != 0,
                "constrained MTP must reject logits readout");
    }

    // 3. Multi-step parity: vf_text_verify_mtp2_constrained vs plain masked forward.
    Run constrained(model, 1, false, 10, false);
    Run reference(model, 1, false, 10, false);
    SimpleGrammar gc{forbid_tok, 0, 0};
    SimpleGrammar gr{forbid_tok, 0, 0};
    vf::GreedyGrammarOracle oracle{
        &gc,
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<SimpleGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
        [](void* ctx, int, uint32_t* out, size_t n) -> bool {
            static_cast<SimpleGrammar*>(ctx)->write_mask(out, n);
            return true;
        },
        [](void* ctx, int, uint32_t tok) -> bool {
            auto& s = *static_cast<SimpleGrammar*>(ctx);
            if (!s.allows(tok)) return false;
            ++s.step;
            return true;
        },
    };

    std::vector<uint32_t> got, gold;
    uint32_t cur = constrained.lanes[0].tok0;
    uint32_t draft = constrained.lanes[0].draft1;
    int32_t pos = constrained.lanes[0].position;
    auto& ref_sess = *reference.sessions[0];
    uint32_t ref_cur = cur;
    int32_t ref_pos = pos;
    std::vector<uint32_t> mask(mask_words);

    for (int step_idx = 0; step_idx < 4; ++step_idx) {
        vf::MtpStep step{};
        check(vf_text_verify_mtp2_constrained(
            constrained.lanes[0].session, cur, draft, pos, 2, &step, nullptr, 0,
            vf::precision::exact, nullptr, &oracle, error, sizeof error));
        require(step.count == 1 || step.count == 2, "constrained MTP step must commit 1 or 2 tokens");
        for (uint32_t k = 0; k < step.count; ++k) {
            got.push_back(step.tokens[k]);
            gr.write_mask(mask.data(), mask_words);
            vf::sampling::Params p{};
            p.temperature = 0.0f;
            p.flags = vf::sampling::flag_mask;
            vf::SampledReadout sr{p, mask, {}};
            const auto* prev = vf::sampled_readout;
            vf::sampled_readout = &sr;
            const int32_t p3[3] = {ref_pos, ref_pos, ref_pos};
            uint32_t next = 0;
            vf::forward(ref_sess, {&ref_cur, 1}, p3, {}, {}, vocab, &next, true);
            vf::sampled_readout = prev;
            gold.push_back(next);
            ref_cur = next;
            ++ref_pos;
            ++gr.step;
        }
        pos += static_cast<int32_t>(step.count);
        cur = step.tokens[step.count - 1];
        draft = step.draft;
    }
    require(got == gold, "vf_text_verify_mtp2_constrained must match plain masked forward 0-ULP");
    require(gc.fills >= 1, "expected at least one lazy mask fallback on forbidden token");

    // 4. Lossy candidate plan non-finite rollback returns count == 0 and leaves MTP cleanly.
    {
        const auto emb_scales_name = std::string(vf::embedding_name) + ".scales";
        const auto orig_scales = model.weights.get(emb_scales_name);
        Run lossy(model, 1, false, 10, false), ref_lossy(model, 1, false, 10, false);
        uint32_t poison = 0;
        while (poison == lossy.lanes[0].tok0 || poison == lossy.lanes[0].draft1) ++poison;
        lossy.lanes[0].draft1 = poison;
        const auto bad = mx::full({1, orig_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(), orig_scales.dtype());
        auto poisoned = mx::slice_update(orig_scales, bad, {static_cast<int>(poison), 0},
                                         {static_cast<int>(poison) + 1, orig_scales.shape(1)});
        mx::eval(poisoned);
        model.weights.tensors.insert_or_assign(emb_scales_name, poisoned);

        SimpleGrammar g_nf{UINT32_MAX, 0, 0};
        vf::GreedyGrammarOracle nf_oracle{
            &g_nf,
            [](void*, int, uint32_t) { return true; },
            [](void*, int, uint32_t* out, size_t n) {
                std::fill_n(out, n, 0xffffffffu);
                return true;
            },
            [](void*, int, uint32_t) { return true; },
        };
        vf::MtpStep nf_step{};
        const int rc = vf_text_verify_mtp2_constrained(
            lossy.lanes[0].session, lossy.lanes[0].tok0, lossy.lanes[0].draft1, lossy.lanes[0].position,
            2, &nf_step, nullptr, 0, vf::precision::c_verify_nax_sdpa, nullptr, &nf_oracle,
            error, sizeof error);
        model.weights.tensors.insert_or_assign(emb_scales_name, orig_scales);
        require(rc == 0 && nf_step.count == 0 && nf_step.draft == UINT32_MAX &&
                !vf_text_mtp_ready(lossy.lanes[0].session),
                "lossy candidate constrained MTP non-finite must return count=0 and leave_mtp");
        for (size_t layer = 0; layer < model.layers.size(); ++layer) {
            same_cache(lossy.sessions[0]->layers[layer].dense, ref_lossy.sessions[0]->layers[layer].dense,
                       "lossy constrained MTP non-finite trunk rollback");
        }
    }
    std::printf("PASS check_constrained_mtp_parity_and_lossy_rollback (tokens=%zu fills=%llu lossy_rollback=PASS)\n",
                got.size(), static_cast<unsigned long long>(gc.fills));
}

} // namespace

void check_shortlist() {
    using namespace vf::qwen27_mtp;
    require(shortlist_tail == 247936 && (shortlist_vocab - shortlist_tail) == 384 &&
            (shortlist_vocab - shortlist_tail) % 128 == 0,
            "shortlist_tail must leave 384 (3 x 128) tail rows");

    // 1) Dual-tier adaptive hysteresis state machine.
    DraftShortlist sl;
    const std::vector<uint32_t> ascii_prompt(32, 42);
    sl.prefill(ascii_prompt, 0);
    require(sl.tier() == DraftTier::a, "ASCII prompt did not start in tier A");
    const uint32_t special = first_special + 1;
    sl.commit({&special, 1}, 32);
    require(sl.tier() == DraftTier::a, "special token must stay in tier A");
    const uint32_t b_tok = shortlist_a + 10;
    sl.commit({&b_tok, 1}, 33);
    require(sl.tier() == DraftTier::b, "tier B token did not promote to tier B");
    const uint32_t full_tok = shortlist_b + 10;
    sl.commit({&full_tok, 1}, 34);
    require(sl.tier() == DraftTier::full, "full token did not promote to full");
    const std::vector<uint32_t> ascii_run(24, 17);
    sl.commit(ascii_run, 35);
    require(sl.tier() == DraftTier::a, "24 tier-A tokens did not demote back to tier A");

    // 2) GPU 0-ULP parity on 248320 x 5120 affine lm_head (W=1 vs W=4 exact_lanes + tail=247936).
    vf::Weights weights;
    const std::string head(qwen27.head);
    const auto dense = mx::astype(
        mx::random::normal({shortlist_vocab, 512}, mx::float32, 0.0f, 0.05f, mx::random::key(314)),
        mx::bfloat16);
    auto packed = mx::quantize(dense, 64, 4);
    mx::eval(packed);
    weights.tensors.emplace(head + ".weight", packed[0]);
    weights.tensors.emplace(head + ".scales", packed[1]);
    weights.tensors.emplace(head + ".biases", packed[2]);
    weights.overrides.emplace(head, vf::Quant{64, 4});
    require(shortlist_weights(weights, head), "248320-row affine lm_head must qualify for shortlist");

    const auto x4 = mx::astype(
        mx::random::normal({4, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(271)),
        mx::bfloat16);
    {
        vf::precision::Context ctx{};
        ctx.phase = vf::precision::Phase::decode;
        ctx.default_row_exact_qmv = true;
        vf::precision::Scope scope(ctx);
        const uint64_t calls_before = vf::row_exact_qmv::calls[4];
        const auto full4 = weights.linear(x4, head, true);
        mx::eval(x4, full4);
        for (const int end : {shortlist_a, shortlist_b}) {
            const auto p4 = shortlist_slice_project(weights, head, x4, 0, end, true, true);
            const auto t4 = shortlist_slice_project(weights, head, x4, shortlist_tail, shortlist_vocab,
                                                    true, false);
            const auto ids4 = shortlist_argmax_rows(p4, t4);
            mx::eval(p4, t4, ids4);
            require(ids4.shape() == mx::Shape{4}, "shortlist_argmax_rows shape mismatch");
            require(mx::array_equal(mx::view(p4, mx::uint16),
                                    mx::view(mx::slice(full4, {0, 0}, {4, end}), mx::uint16)).item<bool>(),
                    "W=4 shortlist prefix differs from full exact linear");
            require(mx::array_equal(mx::view(t4, mx::uint16),
                                    mx::view(mx::slice(full4, {0, shortlist_tail}, {4, shortlist_vocab}),
                                             mx::uint16)).item<bool>(),
                    "W=4 shortlist tail differs from full exact linear");
            const auto* got = ids4.data<uint32_t>();
            for (int r = 0; r < 4; ++r) {
                const auto xr = mx::slice(x4, {r, 0}, {r + 1, 512});
                const auto p1 = shortlist_slice_project(weights, head, xr, 0, end, false, true);
                const auto t1 = shortlist_slice_project(weights, head, xr, shortlist_tail, shortlist_vocab,
                                                        false, false);
                const auto id1 = shortlist_argmax(p1, t1);
                mx::eval(p1, t1, id1);
                require(mx::array_equal(mx::view(mx::slice(p4, {r, 0}, {r + 1, end}), mx::uint16),
                                        mx::view(p1, mx::uint16)).item<bool>(),
                        "W=4 prefix differs from W=1");
                require(mx::array_equal(mx::view(mx::slice(t4, {r, 0}, {r + 1, 384}), mx::uint16),
                                        mx::view(t1, mx::uint16)).item<bool>(),
                        "W=4 tail differs from W=1");
                require(got[r] == id1.item<uint32_t>(), "W=4 shortlist argmax differs from W=1");
            }
        }
        require(vf::row_exact_qmv::calls[4] > calls_before,
                "W=4 shortlist_slice_project did not dispatch row_exact_qmv");
    }
    const Array tie_p({1.f, 5.f, 5.f}, {1, 3}, mx::float32);
    const Array tie_t({5.f, 5.f}, {1, 2}, mx::float32);
    const Array win_t({5.f, 6.f}, {1, 2}, mx::float32);
    require(shortlist_argmax(tie_p, tie_t).item<uint32_t>() == 1, "tie did not prefer lower prefix ID");
    require(shortlist_argmax(tie_p, win_t).item<uint32_t>() == shortlist_tail + 1, "tail offset mismatch");
    std::puts("PASS: qwen27_shortlist");
}

struct ScopedEnvVar {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnvVar(const char* name, const char* value) : key(name) {
        if (const char* old = std::getenv(name)) prev = old;
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedEnvVar() {
        if (prev) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

void check_verify_fence() {
    constexpr char setting[] = "VESPERFORGE_QWEN27_VERIFY_FENCE";
    const ScopedEnvVar default_fence(setting, nullptr);
    constexpr int layers = 64;
    constexpr int eval_group = 8;
    vf::precision::Context context{};
    context.phase = vf::precision::Phase::decode;
    context.plan = vf::precision::c_verify_nax_sdpa;
    const vf::precision::Scope scope(context);

    struct Case {
        const char* name;
        size_t width;
        int rows;
    };
    // Four query rows cross 64 MiB between 84 and 85 split-K blocks.
    for (const auto& test : {Case{"MTP", 2, 2}, Case{"DFlash2", 1, 4}}) {
        constexpr int max_len_below = 84 * vf::qwen27_pair_sdpa::nax_block_k;
        const int past_below = max_len_below - test.rows;
        require(!vf::qwen27_verify_fence(layers, test.width, test.rows, past_below),
                std::string(test.name) + " below 64 MiB");
        require(vf::qwen27_verify_fence(layers, test.width, test.rows, past_below + 1),
                std::string(test.name) + " above 64 MiB");
    }
    for (int rows : {2, 4, 8}) {
        for (int past : {8192, 32768}) {
            require(!vf::qwen27_verify_fence(layers, 4, rows, past), "short verify fence");
        }
        require(vf::qwen27_verify_fence(layers, 4, rows, 32769), "long verify fence");
    }

    const auto evaluate = [&](size_t width, int rows, bool fenced) {
        const bool fence = vf::qwen27_verify_fence(layers, width, rows, 200000);
        require(fence == fenced, "verify fence override");
        vf::qwen35::DecodeEvaluation pending(eval_group, layers, width, fence);
        const auto initial = mx::astype(mx::arange(64), mx::bfloat16);
        const Array scale(0.5f, mx::bfloat16);
        auto hidden = initial;
        std::vector<Array> roots;
        for (int layer = 1; layer <= layers; ++layer) {
            auto saved = hidden * scale;
            pending.keep(saved);
            roots.push_back(saved);
            hidden = saved + initial;
            require(pending.submit(layer, hidden) == (layer < layers && layer % eval_group == 0),
                    "verify group submission");
        }
        pending.finish(hidden);
        roots.push_back(hidden);
        return mx::stack(roots);
    };
    for (int rows : {2, 4}) {
        auto fenced = evaluate(4, rows, true);
        const ScopedEnvVar disable_fence(setting, "0");
        same_bits(fenced, evaluate(4, rows, false), "verify fence states and output");
    }
    context.plan = vf::precision::exact;
    const vf::precision::Scope exact(context);
    require(!vf::qwen27_verify_fence(layers, 4, 8, 200000), "Exact verify fence");
    std::puts("PASS: qwen27_verify_fence");
}

bool memcmp_same(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
           std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

Array bf16_bits(const std::vector<uint16_t>& raw, const mx::Shape& shape) {
    Array out = mx::view(Array(raw.data(), shape, mx::uint16), mx::bfloat16);
    mx::eval(out);
    mx::synchronize();
    return out;
}

void check_k_norm_rope_transpose_kernel() {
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

    constexpr int kh = vf::qwen35::kv_heads;
    constexpr int hd = vf::qwen35::head_dim;
    Array kw = mx::astype(
        mx::random::normal({hd}, mx::float32, 1.0f, 0.25f, mx::random::key(8101u)),
        mx::bfloat16);
    mx::eval(kw);

    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        for (int rows : {1, 7, 64}) {
            Array k_in = mx::astype(
                mx::random::normal({rows, kh * hd}, mx::float32, 0.0f, 1.5f,
                                   mx::random::key(8110u + static_cast<uint32_t>(rows) + (yarn ? 100u : 0u))),
                mx::bfloat16);
            std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u);
            for (int r = 0; r < rows; ++r) {
                pv[static_cast<size_t>(3 * r + 0)] = 200 + r;
                pv[static_cast<size_t>(3 * r + 1)] = 201 + r * 2;
                pv[static_cast<size_t>(3 * r + 2)] = 202 + r * 3;
            }
            Array pos(pv.data(), {rows, 3}, mx::int32);
            mx::eval({k_in, pos});

            Array got(0.0f);
            {
                ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "1");
                const uint64_t c0 = vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count();
                got = vf::qwen27_mtp::k_norm_rope_transpose(k_in, kw, pos, rotary);
                mx::eval(got);
                require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c0 + 1,
                        "k_norm_rope_transpose must dispatch fused kernel");
            }
            Array ref(0.0f);
            {
                ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "0");
                const uint64_t c0 = vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count();
                ref = vf::qwen27_mtp::k_norm_rope_transpose(k_in, kw, pos, rotary);
                mx::eval(ref);
                require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c0,
                        "k_norm_rope_transpose disabled must record zero dispatches");
            }
            require(bytes_eq(got, ref), "k_norm_rope_transpose 0-ULP mismatch");
        }
    }

    // Negative zero input with positive weights must match bit for bit.
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 8;
        std::vector<uint16_t> nz_bits(static_cast<size_t>(rows * kh * hd), 0x8000u);
        Array k_nz = mx::view(Array(nz_bits.data(), {rows, kh * hd}, mx::uint16), mx::bfloat16);
        Array pw = mx::astype(
            mx::abs(mx::random::normal({hd}, mx::float32, 0.0f, 0.5f, mx::random::key(8199u))) +
                Array(0.5f),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u, 17);
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({k_nz, pw, pos});
        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "1");
        const uint64_t c0 = vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count();
        Array got = vf::qwen27_mtp::k_norm_rope_transpose(k_nz, pw, pos, rotary);
        Array ref = vf::qwen27_mtp::k_norm_rope_transpose_stock(k_nz, pw, pos, rotary);
        require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c0 + 1,
                "k_norm_rope_transpose negative zero test must dispatch");
        require(bytes_eq(got, ref), "k_norm_rope_transpose negative zero bit mismatch");
    }

    // Lazy non-contiguous view (+1) and fallback guards (+0) under ScopedEnv("1").
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 12;
        Array base = mx::astype(
            mx::random::normal({kh * hd, rows}, mx::float32, 0.0f, 1.0f, mx::random::key(8205u)),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u, 5);
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({base, pos});
        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "1");
        Array lazy_t = mx::transpose(base, {1, 0});
        const uint64_t c0 = vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count();
        Array got = vf::qwen27_mtp::k_norm_rope_transpose(lazy_t, kw, pos, rotary);
        Array ref = vf::qwen27_mtp::k_norm_rope_transpose_stock(lazy_t, kw, pos, rotary);
        require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c0 + 1,
                "k_norm_rope_transpose lazy transpose must hit");
        require(bytes_eq(got, ref), "k_norm_rope_transpose lazy transpose 0-ULP mismatch");

        Array k_f32 = mx::astype(lazy_t, mx::float32);
        const uint64_t c1 = vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count();
        Array fb_f32 = vf::qwen27_mtp::k_norm_rope_transpose(k_f32, kw, pos, rotary);
        mx::eval(fb_f32);
        require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c1,
                "k_norm_rope_transpose float32 input must fall back with 0 hits");

        mx::set_default_device(mx::Device::cpu);
        Array fb_cpu = vf::qwen27_mtp::k_norm_rope_transpose(mx::contiguous(lazy_t), kw, pos, rotary);
        mx::eval(fb_cpu);
        mx::set_default_device(mx::Device::gpu);
        require(vf::qwen27_mtp::k_norm_rope_transpose_dispatch_count() == c1,
                "k_norm_rope_transpose CPU device must fall back with 0 hits");
    }
    std::puts("PASS: k_norm_rope_transpose_kernel");
}

void check_q_norm_rope_kernel() {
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
    struct ScopedDevice {
        mx::Device prev;
        explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) {
            mx::set_default_device(d);
        }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };
    auto bytes_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(mx::view(a, mx::uint16));
        Array bc = mx::contiguous(mx::view(b, mx::uint16));
        mx::eval({ac, bc});
        return ac.shape() == bc.shape() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    constexpr int qh = vf::qwen35::query_heads;
    constexpr int hd = vf::qwen35::head_dim;
    constexpr int qg_cols = 2 * vf::qwen35::query_width;
    // Stock MLX query path, written out here so that it shares no code with the header.
    auto stock_q = [](const Array& qg, const Array& weight, const Array& positions,
                      const vf::attention_detail::RotaryEmbedding& rotary) {
        const int rows = qg.shape(0);
        auto parts = mx::split(mx::reshape(qg, {rows, qh, 2 * hd}), 2, -1);
        auto normed = mx::fast::rms_norm(parts[0], weight, vf::attention_detail::eps);
        auto angles = mx::expand_dims(
            mx::astype(mx::take(positions, rotary.axes, 1), mx::float32) * rotary.inv_freq, 1);
        auto cosine = mx::cos(angles);
        auto sine = mx::sin(angles);
        auto first = mx::slice(normed, {0, 0, 0}, {rows, qh, 32});
        auto second = mx::slice(normed, {0, 0, 32}, {rows, qh, 64});
        auto pass = mx::slice(normed, {0, 0, 64}, {rows, qh, hd});
        if (rotary.yarn) {
            cosine = mx::astype(cosine * rotary.attention_scale, mx::bfloat16);
            sine = mx::astype(sine * rotary.attention_scale, mx::bfloat16);
        } else {
            first = mx::astype(first, mx::float32);
            second = mx::astype(second, mx::float32);
        }
        auto rotated = mx::concatenate(
            {mx::astype(first * cosine - second * sine, mx::bfloat16),
             mx::astype(second * cosine + first * sine, mx::bfloat16), pass}, -1);
        return mx::expand_dims(rotated, 2);
    };
    Array qw = mx::astype(
        mx::random::normal({hd}, mx::float32, 1.0f, 0.25f, mx::random::key(8301u)),
        mx::bfloat16);
    mx::eval(qw);

    // 1. Toggle env=1/env=0 and YaRN=false/true across rows {1, 4, 7}.
    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        for (int rows : {1, 4, 7}) {
            Array qg_in = mx::astype(
                mx::random::normal({rows, qg_cols}, mx::float32, 0.0f, 1.5f,
                                   mx::random::key(8310u + static_cast<uint32_t>(rows) + (yarn ? 100u : 0u))),
                mx::bfloat16);
            std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u);
            for (int r = 0; r < rows; ++r) {
                pv[static_cast<size_t>(3 * r + 0)] = 200 + r;
                pv[static_cast<size_t>(3 * r + 1)] = 201 + r * 2;
                pv[static_cast<size_t>(3 * r + 2)] = 202 + r * 3;
            }
            Array pos(pv.data(), {rows, 3}, mx::int32);
            mx::eval({qg_in, pos});

            Array stock = stock_q(qg_in, qw, pos, rotary);
            mx::eval(stock);

            {
                ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
                const uint64_t c0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
                Array got = vf::qwen27_mtp::q_norm_rope(qg_in, qw, pos, rotary);
                mx::eval(got);
                require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c0 + 1,
                        "q_norm_rope env=1 must dispatch fused kernel");
                require(bytes_eq(got, stock), "q_norm_rope 0-ULP mismatch vs independent stock");
            }
            {
                ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "0");
                const uint64_t c0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
                Array ref = vf::qwen27_mtp::q_norm_rope(qg_in, qw, pos, rotary);
                mx::eval(ref);
                require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c0,
                        "q_norm_rope env=0 must record zero dispatches");
                require(bytes_eq(ref, stock), "q_norm_rope env=0 must match independent stock");
            }
        }
    }

    // A lazy transposed [2, 3] position array holds six elements, which MLX binds in the
    // constant address space. The kernel must still read them in row order.
    for (bool yarn : {false, true}) {
        const vf::attention_detail::RotaryEmbedding rotary(yarn);
        Array qg_in = mx::astype(
            mx::random::normal({2, qg_cols}, mx::float32, 0.0f, 1.5f, mx::random::key(8350u)),
            mx::bfloat16);
        const int32_t by_axis[6] = {901, 17, 40, 1203, 6, 77};
        Array base(by_axis, {3, 2}, mx::int32);
        mx::eval({qg_in, base});
        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
        Array pos = mx::transpose(base, {1, 0});
        require(!pos.is_available(), "q_norm_rope transposed positions must be unevaluated");
        const uint64_t c0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
        Array got = vf::qwen27_mtp::q_norm_rope(qg_in, qw, pos, rotary);
        Array ref = stock_q(qg_in, qw, pos, rotary);
        mx::eval({got, ref, pos});
        require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c0 + 1,
                "q_norm_rope transposed positions must dispatch");
        require(!pos.flags().row_contiguous, "q_norm_rope positions must remain non-contiguous");
        require(bytes_eq(got, ref), "q_norm_rope transposed positions 0-ULP mismatch");
    }

    // 2. Finite extremes (row 0), -0.0 with positive weights (row 1), and qNaN (row 2) in separate rows.
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 3;
        std::vector<uint16_t> qg_bits(static_cast<size_t>(rows * qg_cols), 0x3f80u);
        for (int c = 0; c < qg_cols; ++c) {
            qg_bits[static_cast<size_t>(c)] = (c % 2 == 0) ? 0x4400u : 0xc400u;
            qg_bits[static_cast<size_t>(qg_cols + c)] = 0x8000u;
        }
        qg_bits[static_cast<size_t>(2 * qg_cols + 5)] = 0x7fc0u;
        Array qg_special = mx::view(Array(qg_bits.data(), {rows, qg_cols}, mx::uint16), mx::bfloat16);
        Array pw = mx::astype(
            mx::abs(mx::random::normal({hd}, mx::float32, 0.0f, 0.5f, mx::random::key(8399u))) +
                Array(0.5f),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u, 0);
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({qg_special, pw, pos});

        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
        const uint64_t c0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
        Array got = vf::qwen27_mtp::q_norm_rope(qg_special, pw, pos, rotary);
        Array ref = stock_q(qg_special, pw, pos, rotary);
        mx::eval({got, ref});
        require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c0 + 1,
                "q_norm_rope special rows must dispatch");
        require(bytes_eq(got, ref), "q_norm_rope -0.0 and qNaN 0-ULP mismatch");

        Array row0 = mx::slice(got, {0, 0, 0, 0}, {1, qh, 1, hd});
        mx::eval(row0);
        require(mx::all(mx::isfinite(row0)).item<bool>(), "q_norm_rope finite row 0 must stay finite");

        Array row1_pass = mx::contiguous(mx::view(mx::slice(got, {1, 0, 0, 64}, {2, qh, 1, hd}), mx::uint16));
        mx::eval(row1_pass);
        const uint16_t* p = row1_pass.data<uint16_t>();
        bool all_neg_zero = true;
        for (size_t i = 0; i < row1_pass.size(); ++i) {
            all_neg_zero &= (p[i] == 0x8000u);
        }
        require(all_neg_zero, "q_norm_rope -0.0 row with positive weight must keep 0x8000");
    }

    // 3. True non-contiguous lazy transpose negative case (no length-1 axes).
    {
        const vf::attention_detail::RotaryEmbedding rotary(false);
        constexpr int rows = 4;
        Array base = mx::astype(
            mx::random::normal({qg_cols, rows}, mx::float32, 0.0f, 1.0f, mx::random::key(8405u)),
            mx::bfloat16);
        std::vector<int32_t> pv(static_cast<size_t>(rows) * 3u, 5);
        Array pos(pv.data(), {rows, 3}, mx::int32);
        mx::eval({base, pos});

        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
        Array ctrl_c = mx::contiguous(mx::transpose(base, {1, 0}));
        mx::eval(ctrl_c);
        const uint64_t c_ctrl = vf::qwen27_mtp::q_norm_rope_dispatch_count();
        Array got_ctrl = vf::qwen27_mtp::q_norm_rope(ctrl_c, qw, pos, rotary);
        mx::eval(got_ctrl);
        require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c_ctrl + 1,
                "q_norm_rope contiguous control must hit");

        Array lazy_t = mx::transpose(base, {1, 0});
        require(!lazy_t.is_available(), "q_norm_rope lazy transpose must be unevaluated");
        const uint64_t c_t = vf::qwen27_mtp::q_norm_rope_dispatch_count();
        Array got_t = vf::qwen27_mtp::q_norm_rope(lazy_t, qw, pos, rotary);
        Array ref_t = stock_q(lazy_t, qw, pos, rotary);
        mx::eval({got_t, ref_t, lazy_t});
        require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c_t,
                "q_norm_rope lazy non-contiguous transpose must record 0 hits");
        require(!lazy_t.flags().row_contiguous,
                "q_norm_rope lazy transpose must remain non-contiguous");
        require(bytes_eq(got_t, ref_t), "q_norm_rope lazy transpose fallback 0-ULP mismatch");

        // FP32 negative guard.
        Array qg_f32 = mx::astype(ctrl_c, mx::float32);
        mx::eval(qg_f32);
        const uint64_t c_f32 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
        Array fb_f32 = vf::qwen27_mtp::q_norm_rope(qg_f32, qw, pos, rotary);
        mx::eval(fb_f32);
        require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c_f32,
                "q_norm_rope float32 input must record 0 hits");

        // Direct CPU negative case (env=1, +0 hits, matches independent CPU stock).
        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array qg_cpu = mx::astype(
                mx::random::normal({2, qg_cols}, mx::float32, 0.0f, 1.0f, mx::random::key(8411u)),
                mx::bfloat16);
            Array qw_cpu = mx::astype(
                mx::random::normal({hd}, mx::float32, 1.0f, 0.2f, mx::random::key(8412u)),
                mx::bfloat16);
            std::vector<int32_t> pv_cpu(6u, 3);
            Array pos_cpu(pv_cpu.data(), {2, 3}, mx::int32);
            mx::eval({qg_cpu, qw_cpu, pos_cpu});
            const uint64_t c_cpu = vf::qwen27_mtp::q_norm_rope_dispatch_count();
            Array got_cpu = vf::qwen27_mtp::q_norm_rope(qg_cpu, qw_cpu, pos_cpu, rotary);
            Array ref_cpu = stock_q(qg_cpu, qw_cpu, pos_cpu, rotary);
            mx::eval({got_cpu, ref_cpu});
            require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == c_cpu,
                    "q_norm_rope CPU device must record 0 hits");
            require(bytes_eq(got_cpu, ref_cpu),
                    "q_norm_rope CPU must match independent CPU stock");
        }
    }

    // 4. Real production attend_projected (W=1) with real SDPA hits q_norm_rope and full_gate_output.
    {
        vf::Weights weights;
        const std::string attn = "language_model.mtp.layers.0.self_attn";
        weights.tensors.emplace(attn + ".q_norm.weight", qw);
        vf::qwen27_mtp::State state;
        constexpr int kv_len = 32;
        state.kv.length = kv_len;
        state.kv.keys = mx::astype(
            mx::random::normal({vf::qwen35::kv_heads, kv_len, hd}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(8421u)),
            mx::bfloat16);
        state.kv.values = mx::astype(
            mx::random::normal({vf::qwen35::kv_heads, kv_len, hd}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(8422u)),
            mx::bfloat16);
        Array qg = mx::astype(
            mx::random::normal({1, qg_cols}, mx::float32, 0.0f, 1.0f, mx::random::key(8423u)),
            mx::bfloat16);
        const int32_t pos_vals[3] = {kv_len, kv_len, kv_len};
        Array pos(pos_vals, {1, 3}, mx::int32);
        mx::eval({*state.kv.keys, *state.kv.values, qg, pos});
        const vf::attention_detail::RotaryEmbedding rotary(false);

        Array ref_out(0.0f);
        {
            ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "0");
            auto parts = mx::split(mx::reshape(qg, {1, qh, 2 * hd}), 2, -1);
            auto q = vf::attention_detail::rope(
                mx::fast::rms_norm(parts[0], qw, vf::attention_detail::eps), pos, rotary);
            auto attended = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0),
                mx::expand_dims(*state.kv.keys, 0),
                mx::expand_dims(*state.kv.values, 0), 1.0f / 16.0f, -1, "");
            attended = mx::transpose(mx::squeeze(attended, 0), {1, 0, 2});
            ref_out = mx::reshape(attended * mx::sigmoid(parts[1]), {1, vf::qwen35::query_width});
            mx::eval(ref_out);
        }
        {
            ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
            const uint64_t q0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
            const uint64_t g0 = vf::qwen35::full_gate_kernel_calls;
            Array got_out = vf::qwen27_mtp::attend_projected(weights, attn, rotary, state, qg, pos);
            mx::eval(got_out);
            require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == q0 + 1,
                    "attend_projected must dispatch fused q_norm_rope");
            require(vf::qwen35::full_gate_kernel_calls == g0 + 1,
                    "attend_projected must dispatch fused full_gate_output");
            require(bytes_eq(got_out, ref_out),
                    "attend_projected fused SDPA output 0-ULP mismatch");
        }
    }

    // 5. Batched lanes with one or two folded rows, their own K/V lengths and positions, and a
    //    lazy query projection. Each lane must match stock attention before the output projection.
    {
        constexpr int input_width = 64;
        constexpr int capacity = 1280;
        vf::Weights weights;
        const std::string attn = "language_model.mtp.layers.0.self_attn";
        weights.tensors.emplace(attn + ".q_norm.weight", qw);
        Array q_proj = mx::astype(
            mx::random::normal({qg_cols, input_width}, mx::float32, 0.0f, 0.125f,
                               mx::random::key(8501u)),
            mx::bfloat16);
        mx::eval(q_proj);
        weights.tensors.emplace(attn + ".q_proj.weight", q_proj);
        constexpr std::array<int, 4> fold_rows{1, 2, 2, 1};
        constexpr std::array<int, 4> kv_lengths{17, 1100, 32, 45};
        std::array<vf::qwen27_mtp::State, 4> states;
        std::vector<vf::qwen27_mtp::DraftLane> all_lanes;
        for (int n = 0; n < 4; ++n) {
            const auto key = static_cast<uint32_t>(8510 + 2 * n);
            auto& kv = states[static_cast<size_t>(n)].kv;
            kv.length = kv_lengths[static_cast<size_t>(n)];
            kv.keys = mx::astype(
                mx::random::normal({vf::qwen35::kv_heads, capacity, hd}, mx::float32, 0.0f, 0.5f,
                                   mx::random::key(key)),
                mx::bfloat16);
            kv.values = mx::astype(
                mx::random::normal({vf::qwen35::kv_heads, capacity, hd}, mx::float32, 0.0f, 0.5f,
                                   mx::random::key(key + 1u)),
                mx::bfloat16);
            const int count = fold_rows[static_cast<size_t>(n)];
            std::vector<int32_t> pv;
            for (int r = 0; r < count; ++r) {
                const int32_t at = kv.length - count + r;
                pv.insert(pv.end(), {at, at + 3 * n + 1, at + 7 * n + 2});
            }
            Array pos(pv.data(), {count, 3}, mx::int32);
            mx::eval({*kv.keys, *kv.values, pos});
            all_lanes.push_back({&states[static_cast<size_t>(n)],
                                 {mx::zeros({count, hidden}, mx::bfloat16),
                                  mx::zeros({count}, mx::uint32), pos}});
        }
        ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE", "1");
        for (bool yarn : {false, true}) {
            const vf::attention_detail::RotaryEmbedding rotary(yarn);
            for (int width : {1, 2, 4}) {
                const std::string tag = "W=" + std::to_string(width) + (yarn ? " YaRN" : "");
                Array input = mx::astype(
                    mx::random::normal({width, input_width}, mx::float32, 0.0f, 1.0f,
                                       mx::random::key(8530u + static_cast<uint32_t>(width))),
                    mx::bfloat16);
                mx::eval(input);
                const std::span<const vf::qwen27_mtp::DraftLane> lanes(
                    all_lanes.data(), static_cast<size_t>(width));

                Array qg = weights.linear(input, attn + ".q_proj", true);
                require(!qg.is_available(), "attend_draft_lanes q_proj must be unevaluated");
                const uint64_t q0 = vf::qwen27_mtp::q_norm_rope_dispatch_count();
                const uint64_t g0 = vf::qwen35::full_gate_lanes_kernel_calls;
                namespace sdpa = vf::qwen27_pair_sdpa;
                vf::precision::Context context;
                context.phase = vf::precision::Phase::decode;
                const auto exact_calls = sdpa::nax_calls;
                const auto simt_calls = sdpa::counts.calls;
                auto got = [&] {
                    const vf::precision::Scope scope(context);
                    return vf::qwen27_mtp::attend_draft_lanes(weights, attn, rotary, lanes, qg);
                }();
                require(sdpa::nax_calls == exact_calls && sdpa::counts.calls == simt_calls,
                        "Exact draft attention must keep stock SDPA " + tag);
                require(vf::qwen27_mtp::q_norm_rope_dispatch_count() == q0 + 1,
                        "attend_draft_lanes must dispatch q_norm_rope once " + tag);
                require(vf::qwen35::full_gate_lanes_kernel_calls == g0 + (width > 1),
                        "attend_draft_lanes must dispatch full_gate_output_lanes once " + tag);
                mx::eval(got);
                require(got.shape() == mx::Shape{width, vf::qwen35::query_width},
                        "attend_draft_lanes output shape " + tag);

                Array qg_ref = weights.linear(input, attn + ".q_proj", true);
                mx::eval(qg_ref);
                const bool check_nax = width != 2 && sdpa::nax_available();
                const auto attend_nax = [&](const Array& query_gate) {
                    context.plan = vf::precision::c_verify_nax_sdpa;
                    const vf::precision::Scope scope(context);
                    auto expected_calls = sdpa::nax_calls;
                    ++expected_calls[static_cast<size_t>(width)];
                    auto result = vf::qwen27_mtp::attend_draft_lanes(weights, attn, rotary, lanes, query_gate);
                    require(sdpa::nax_calls == expected_calls, "Auto must dispatch one NAX SDPA " + tag);
                    return result;
                };
                std::optional<Array> nax;
                if (check_nax) {
                    nax = attend_nax(qg);
                    const int elements = width * qg_cols;
                    auto backing = mx::concatenate({mx::zeros({2}, mx::bfloat16),
                                                     mx::reshape(qg_ref, {elements})}, 0);
                    mx::eval(backing);
                    auto offset_qg = mx::reshape(mx::slice(backing, {2}, {elements + 2}), qg_ref.shape());
                    mx::eval(offset_qg);
                    require(offset_qg.offset() == 4u && offset_qg.flags().row_contiguous,
                            "expected a contiguous query gate at offset 4 " + tag);
                    require(bytes_eq(*nax, attend_nax(offset_qg)), "NAX query gate offset parity " + tag);
                    if (width == 4) {
                        for (const uint16_t bits : {0x7fc0, 0x7f80, 0xff80, 0x0001}) {
                            auto poison = mx::full({1, qg_cols}, Array(bits, mx::uint16), mx::uint16);
                            auto poisoned_qg = mx::slice_update(qg_ref, mx::view(poison, mx::bfloat16),
                                                                {0, 0}, {1, qg_cols});
                            auto poisoned = attend_nax(poisoned_qg);
                            const mx::Shape end{width, vf::qwen35::query_width};
                            require(bytes_eq(mx::slice(*nax, {1, 0}, end), mx::slice(poisoned, {1, 0}, end)),
                                    "NAX must isolate exceptional query gates by lane " + tag);
                        }
                    }
                }
                for (int n = 0; n < width; ++n) {
                    const auto& lane = lanes[static_cast<size_t>(n)];
                    const auto& kv = lane.state->kv;
                    const int last = lane.pairs.positions.shape(0) - 1;
                    auto qg_row = mx::contiguous(mx::slice(qg_ref, {n, 0}, {n + 1, qg_cols}));
                    auto pos = mx::contiguous(
                        mx::slice(lane.pairs.positions, {last, 0}, {last + 1, 3}));
                    auto keys = mx::slice(*kv.keys, {0, 0, 0},
                                          {vf::qwen35::kv_heads, kv.length, hd});
                    auto values = mx::slice(*kv.values, {0, 0, 0},
                                            {vf::qwen35::kv_heads, kv.length, hd});
                    auto attended = mx::fast::scaled_dot_product_attention(
                        stock_q(qg_row, qw, pos, rotary), mx::expand_dims(keys, 0),
                        mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "");
                    attended = mx::transpose(mx::squeeze(attended, 0), {1, 0, 2});
                    auto gate = mx::split(mx::reshape(qg_row, {1, qh, 2 * hd}), 2, -1)[1];
                    auto ref = mx::reshape(attended * mx::sigmoid(gate), {1, vf::qwen35::query_width});
                    require(bytes_eq(mx::slice(got, {n, 0}, {n + 1, vf::qwen35::query_width}), ref),
                            "attend_draft_lanes 0-ULP mismatch " + tag + " lane " + std::to_string(n));
                    if (nax) {
                        auto fp32_attended = mx::fast::scaled_dot_product_attention(
                            mx::astype(stock_q(qg_row, qw, pos, rotary), mx::float32),
                            mx::expand_dims(mx::astype(keys, mx::float32), 0),
                            mx::expand_dims(mx::astype(values, mx::float32), 0), 1.0f / 16.0f, -1, "");
                        auto fp32_ref = mx::reshape(mx::squeeze(fp32_attended, 2) * mx::sigmoid(gate),
                                                    {1, vf::qwen35::query_width});
                        auto nax_row = mx::slice(*nax, {n, 0}, {n + 1, vf::qwen35::query_width});
                        auto delta = mx::astype(nax_row, mx::float32) - fp32_ref;
                        require(mx::max(mx::abs(delta)).item<float>() <= 0.01f &&
                                    mx::sqrt(mx::mean(mx::square(delta))).item<float>() <= 0.001f,
                                "NAX draft attention FP32 tolerance " + tag + " lane " + std::to_string(n));
                    }
                }
            }
        }
    }
    std::puts("PASS: q_norm_rope_kernel");
}

void check_draft_lanes_fold_batch() {
    using namespace vf::qwen27_mtp;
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
    auto u32_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        return ac.shape() == bc.shape() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    auto slice_off4_bf16 = [](const Array& src) {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array pad = mx::zeros({2}, mx::bfloat16);
        Array backing = mx::concatenate({pad, flat}, 0);
        mx::eval(backing);
        Array view = mx::reshape(mx::slice(backing, {2}, {2 + static_cast<int>(src.size())}), src.shape());
        mx::eval(view);
        require(view.flags().row_contiguous && view.offset() == 4u,
                "expected 4-byte offset contiguous BF16 slice");
        return view;
    };
    auto slice_off4_32 = [](const Array& src) {
        Array flat = mx::reshape(mx::contiguous(src), {static_cast<int>(src.size())});
        Array pad = mx::zeros({1}, src.dtype());
        Array backing = mx::concatenate({pad, flat}, 0);
        mx::eval(backing);
        Array view = mx::reshape(mx::slice(backing, {1}, {1 + static_cast<int>(src.size())}), src.shape());
        mx::eval(view);
        require(view.flags().row_contiguous && view.offset() == 4u,
                "expected 4-byte offset contiguous 32-bit slice");
        return view;
    };

    // 1) 1D flat 4-byte offset slices (offset() == 4u) for k_norm_rope_transpose + draft_lanes.
    {
        constexpr int kh = vf::qwen35::kv_heads;
        constexpr int hd = vf::qwen35::head_dim;
        const vf::attention_detail::RotaryEmbedding rotary(false);
        Array kw = slice_off4_bf16(mx::astype(
            mx::random::normal({hd}, mx::float32, 1.0f, 0.25f, mx::random::key(9201u)), mx::bfloat16));
        Array k_in = slice_off4_bf16(mx::astype(
            mx::random::normal({6, kh * hd}, mx::float32, 0.0f, 1.2f, mx::random::key(9202u)), mx::bfloat16));
        std::vector<int32_t> pv(18);
        for (int r = 0; r < 6; ++r) {
            pv[3 * r + 0] = 300 + r;
            pv[3 * r + 1] = 301 + r * 2;
            pv[3 * r + 2] = 302 + r * 3;
        }
        Array pos = slice_off4_32(Array(pv.data(), {6, 3}, mx::int32));
        Array got(0.0f), ref(0.0f);
        {
            ScopedEnv en("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "1");
            const uint64_t c0 = k_norm_rope_transpose_dispatch_count();
            got = k_norm_rope_transpose(k_in, kw, pos, rotary);
            mx::eval(got);
            require(k_norm_rope_transpose_dispatch_count() == c0 + 1,
                    "offset==4u k_norm_rope_transpose must hit fused kernel");
        }
        {
            ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE", "0");
            ref = k_norm_rope_transpose(k_in, kw, pos, rotary);
            mx::eval(ref);
        }
        require(bytes_eq(got, ref), "offset==4u k_norm_rope_transpose 0-ULP mismatch");
    }

    auto make_states = [](int width, uint64_t& seed) {
        std::vector<State> states(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            states[static_cast<size_t>(i)].valid = true;
            const int len = 12 + i * 3;
            states[static_cast<size_t>(i)].kv.keys = mx::astype(
                mx::random::uniform(Array(-0.5f), Array(0.5f), {4, len + 8, 256},
                                    mx::float32, mx::random::key(seed++)), mx::bfloat16);
            states[static_cast<size_t>(i)].kv.values = mx::astype(
                mx::random::uniform(Array(-0.5f), Array(0.5f), {4, len + 8, 256},
                                    mx::float32, mx::random::key(seed++)), mx::bfloat16);
            states[static_cast<size_t>(i)].kv.length = len;
            mx::eval(*states[static_cast<size_t>(i)].kv.keys, *states[static_cast<size_t>(i)].kv.values);
        }
        return states;
    };

    auto make_pairs = [&](const std::vector<State>& states, const std::vector<int>& heights,
                          uint64_t& seed, bool off4) {
        std::vector<Pairs> out;
        out.reserve(heights.size());
        for (size_t i = 0; i < heights.size(); ++i) {
            const int h = heights[i];
            Array hid = mx::astype(
                mx::random::uniform(Array(-0.5f), Array(0.5f), {h, hidden},
                                    mx::float32, mx::random::key(seed++)), mx::bfloat16);
            std::vector<uint32_t> toks(static_cast<size_t>(h));
            for (int j = 0; j < h; ++j) {
                toks[static_cast<size_t>(j)] = static_cast<uint32_t>((i * 29 + j * 7 + 5) % vocab);
            }
            Array tok(toks.data(), {h}, mx::uint32);
            Array pos = position_rows(states[i].kv.length, h);
            mx::eval(hid, tok, pos);
            if (off4) {
                hid = slice_off4_bf16(hid);
                tok = slice_off4_32(tok);
                pos = slice_off4_32(pos);
            }
            out.push_back(Pairs{std::move(hid), std::move(tok), std::move(pos)});
        }
        return out;
    };

    auto run_draft = [](const vf::Model& model, std::vector<State>& states,
                        const std::vector<Pairs>& pairs_vec) {
        vf::precision::Context ctx;
        ctx.phase = vf::precision::Phase::decode;
        ctx.default_row_exact_qmv = true;
        const vf::precision::Scope scope(ctx);
        std::vector<DraftLane> dl;
        dl.reserve(states.size());
        for (size_t i = 0; i < states.size(); ++i) {
            dl.push_back(DraftLane{&states[i], pairs_vec[i], DraftTier::full});
        }
        Array proposals = draft_lanes(model.weights, qwen27, model.rotary, dl);
        std::vector<Array> roots{proposals};
        for (const auto& s : states) {
            roots.push_back(*s.kv.keys);
            roots.push_back(*s.kv.values);
        }
        mx::eval(roots);
        return proposals;
    };

    // Check 1b: 1D flat offset()==4u draft_lanes with hit counters + 0-ULP vs ENV=0.
    {
        Fixture fixture(4, false, false);
        uint64_t seed = 9300;
        const std::vector<int> heights{1, 1, 1, 1};
        auto base_states = make_states(4, seed);
        auto pairs_vec = make_pairs(base_states, heights, seed, true);

        auto st_on = base_states;
        uint64_t k_hits_on = 0, qmv_hits_on = 0;
        Array prop_on(0u);
        {
            ScopedEnv en("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "1");
            const uint64_t k0 = k_norm_rope_transpose_dispatch_count();
            const uint64_t q0 = vf::row_exact_qmv::calls[4];
            prop_on = run_draft(fixture.model, st_on, pairs_vec);
            k_hits_on = k_norm_rope_transpose_dispatch_count() - k0;
            qmv_hits_on = vf::row_exact_qmv::calls[4] - q0;
        }
        auto st_off = base_states;
        uint64_t k_hits_off = 0, qmv_hits_off = 0;
        Array prop_off(0u);
        {
            ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "0");
            const uint64_t k0 = k_norm_rope_transpose_dispatch_count();
            const uint64_t q0 = vf::row_exact_qmv::calls[4];
            prop_off = run_draft(fixture.model, st_off, pairs_vec);
            k_hits_off = k_norm_rope_transpose_dispatch_count() - k0;
            qmv_hits_off = vf::row_exact_qmv::calls[4] - q0;
        }
        require(k_hits_on == 1 && k_hits_off == 4,
                "fold_batch must batch k_norm_rope_transpose to 1 dispatch vs 4");
        require(qmv_hits_on == qmv_hits_off + 3,
                "fold_batch must route fc, k_proj, and v_proj through row_exact_qmv");
        require(u32_eq(prop_on, prop_off), "offset==4u draft_lanes proposal 0-ULP mismatch");
        for (size_t i = 0; i < 4; ++i) {
            const int len = st_on[i].kv.length;
            require(len == st_off[i].kv.length, "offset==4u kv length mismatch");
            require(bytes_eq(mx::slice(*st_on[i].kv.keys, {0, 0, 0}, {4, len, 256}),
                             mx::slice(*st_off[i].kv.keys, {0, 0, 0}, {4, len, 256})),
                    "offset==4u kv keys 0-ULP mismatch");
            require(bytes_eq(mx::slice(*st_on[i].kv.values, {0, 0, 0}, {4, len, 256}),
                             mx::slice(*st_off[i].kv.values, {0, 0, 0}, {4, len, 256})),
                    "offset==4u kv values 0-ULP mismatch");
        }
    }

    // Check 2: Mixed heights ({1,2,1,1}, {1,1,1,1}, {2,2,2,2}, {2,1,2,1}, W=1..4), Q4/Q8 + Dense FC.
    const std::vector<std::vector<int>> height_cases{
        {1}, {2}, {1, 1}, {1, 2}, {2, 1}, {1, 2, 1}, {1, 1, 1, 1},
        {1, 2, 1, 1}, {2, 1, 2, 1}, {2, 2, 2, 2}};
    for (int bits : {4, 8}) {
        for (bool dense_fc : {false, true}) {
            Fixture fixture(bits, false, dense_fc);
            uint64_t seed = 9400 + static_cast<uint64_t>(bits * 100 + (dense_fc ? 50 : 0));
            for (const auto& heights : height_cases) {
                const int w = static_cast<int>(heights.size());
                auto base_states = make_states(w, seed);
                auto pairs_vec = make_pairs(base_states, heights, seed, false);
                auto st_on = base_states;
                auto st_off = base_states;
                Array prop_on(0u), prop_off(0u);
                {
                    ScopedEnv en("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "1");
                    prop_on = run_draft(fixture.model, st_on, pairs_vec);
                }
                {
                    ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "0");
                    prop_off = run_draft(fixture.model, st_off, pairs_vec);
                }
                require(u32_eq(prop_on, prop_off), "mixed height draft_lanes proposal 0-ULP mismatch");
                for (int i = 0; i < w; ++i) {
                    const int len = st_on[static_cast<size_t>(i)].kv.length;
                    require(bytes_eq(mx::slice(*st_on[static_cast<size_t>(i)].kv.keys, {0, 0, 0}, {4, len, 256}),
                                     mx::slice(*st_off[static_cast<size_t>(i)].kv.keys, {0, 0, 0}, {4, len, 256})),
                            "mixed height draft_lanes kv keys 0-ULP mismatch");
                    require(bytes_eq(mx::slice(*st_on[static_cast<size_t>(i)].kv.values, {0, 0, 0}, {4, len, 256}),
                                     mx::slice(*st_off[static_cast<size_t>(i)].kv.values, {0, 0, 0}, {4, len, 256})),
                            "mixed height draft_lanes kv values 0-ULP mismatch");
                }
            }
        }
    }

    // Check 3: Lane 1 poison (qNaN / +-Inf / BF16 subnormal 0x0001 / -0.0f) zero cross-lane contamination.
    {
        Fixture fixture(4, false, false);
        uint64_t seed = 9700;
        for (const std::vector<int>& heights : {std::vector<int>{1, 1, 1, 1}, std::vector<int>{1, 2, 1, 1}}) {
            auto base_states = make_states(4, seed);
            auto clean_pairs = make_pairs(base_states, heights, seed, false);
            auto poison_pairs = clean_pairs;
            const int ph = heights[1];
            std::vector<uint16_t> bad_bits(static_cast<size_t>(ph * hidden), 0x3f80u);
            bad_bits[0] = 0x7fc0u; // qNaN
            bad_bits[1] = 0x7f80u; // +Inf
            bad_bits[2] = 0xff80u; // -Inf
            bad_bits[3] = 0x0001u; // BF16 subnormal
            bad_bits[4] = 0x8000u; // -0.0f
            Array bad_u16(bad_bits.data(), {ph, hidden}, mx::uint16);
            poison_pairs[1].hidden = mx::view(bad_u16, mx::bfloat16);
            mx::eval(poison_pairs[1].hidden);

            auto st_clean = base_states;
            auto st_poison = base_states;
            ScopedEnv en("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "1");
            Array prop_clean = run_draft(fixture.model, st_clean, clean_pairs);
            Array prop_poison = run_draft(fixture.model, st_poison, poison_pairs);
            for (const int lane : {0, 2, 3}) {
                require(u32_eq(mx::slice(prop_poison, {lane}, {lane + 1}),
                               mx::slice(prop_clean, {lane}, {lane + 1})),
                        "poisoned lane 1 contaminated healthy lane proposal");
                const int len = st_clean[static_cast<size_t>(lane)].kv.length;
                require(bytes_eq(mx::slice(*st_poison[static_cast<size_t>(lane)].kv.keys, {0, 0, 0}, {4, len, 256}),
                                 mx::slice(*st_clean[static_cast<size_t>(lane)].kv.keys, {0, 0, 0}, {4, len, 256})),
                        "poisoned lane 1 contaminated healthy lane kv keys");
                require(bytes_eq(mx::slice(*st_poison[static_cast<size_t>(lane)].kv.values, {0, 0, 0}, {4, len, 256}),
                                 mx::slice(*st_clean[static_cast<size_t>(lane)].kv.values, {0, 0, 0}, {4, len, 256})),
                        "poisoned lane 1 contaminated healthy lane kv values");
            }
        }
    }

    // Check 4: Peak VRAM <= baseline and CPU fallback 0-ULP.
    {
        Fixture fixture(4, false, false);
        uint64_t seed = 9800;
        const std::vector<int> heights{1, 1, 1, 1};
        auto base_states = make_states(4, seed);
        auto pairs_vec = make_pairs(base_states, heights, seed, false);

        auto measure_peak = [&](const char* env_val) {
            ScopedEnv env("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", env_val);
            auto warm_st = base_states;
            (void)run_draft(fixture.model, warm_st, pairs_vec);
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            auto st = base_states;
            (void)run_draft(fixture.model, st, pairs_vec);
            mx::synchronize();
            return mx::get_peak_memory();
        };
        const size_t peak_off = measure_peak("0");
        const size_t peak_on = measure_peak("1");
        require(peak_on <= peak_off, "fold_batch must not increase peak VRAM");

        // CPU fallback 0-ULP check.
        mx::set_default_device(mx::Device::cpu);
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        auto st_cpu_on = base_states;
        auto st_cpu_off = base_states;
        Array prop_cpu_on(0u), prop_cpu_off(0u);
        {
            ScopedEnv en("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "1");
            prop_cpu_on = run_draft(fixture.model, st_cpu_on, pairs_vec);
        }
        {
            ScopedEnv dis("VESPERFORGE_QWEN27_MTP_FOLD_BATCH", "0");
            prop_cpu_off = run_draft(fixture.model, st_cpu_off, pairs_vec);
        }
        require(u32_eq(prop_cpu_on, prop_cpu_off), "CPU fallback draft_lanes proposal 0-ULP mismatch");
    }

    std::puts("PASS: draft_lanes_fold_batch");
}

void check_fuse_norms_kernel() {
    using namespace vf::qwen27_mtp;
    const float eps = vf::attention_detail::eps;
    const std::array<uint16_t, 12> ext{
        0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0080u, 0x3f80u,
        0xbf80u, 0x42c8u, 0xc2c8u, 0x7f7fu, 0xff7fu, 0x7fc0u};

    // (a) Extreme uint16_t patterns (0x7f7f, -0.0, 0x0001, qNaN), narrow deterministic hit (D=256),
    // and wide rows (D=4096, D=5120) with pure-finite row 1 isolated from row 0 qNaN.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        const std::array<uint16_t, 11> finite_ext{
            0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x0080u, 0x3f80u,
            0xbf80u, 0x42c8u, 0xc2c8u, 0x7f7fu, 0xff7fu};
        for (int d : {256, 4096, 5120}) {
            const int rows = 3;
            std::vector<uint16_t> eb(static_cast<size_t>(rows * d), 0x3f80u);
            std::vector<uint16_t> hb(static_cast<size_t>(rows * d), 0xbf80u);
            std::vector<uint16_t> web(static_cast<size_t>(d), 0x3f80u);
            std::vector<uint16_t> whb(static_cast<size_t>(d), 0x3f80u);
            for (int c = 0; c < d; ++c) {
                eb[size_t(d) + size_t(c)] = static_cast<uint16_t>(0x3d00u + ((c * 13) % 48));
                hb[size_t(d) + size_t(c)] = static_cast<uint16_t>(0xbd00u + ((c * 17) % 48));
                web[size_t(c)] = static_cast<uint16_t>(0x3f00u + ((c * 7) % 32));
                whb[size_t(c)] = static_cast<uint16_t>(0x3f00u + ((c * 11) % 32));
            }
            for (size_t i = 0; i < ext.size(); ++i) {
                eb[i] = ext[i];
                hb[i] = ext[(i + 4) % ext.size()];
            }
            for (size_t i = 0; i < finite_ext.size(); ++i) {
                eb[size_t(d) + i] = finite_ext[i];
                hb[size_t(d) + i] = finite_ext[(i + 3) % finite_ext.size()];
                web[i] = finite_ext[i % 9];
                whb[i] = finite_ext[(i + 3) % 9];
            }
            const size_t slots[] = {8, 15, 24, 31, 48, 63, 79, 96, 127};
            for (size_t s = 0; s < 9; ++s) {
                eb[size_t(d) + slots[s]] = finite_ext[s % 10];
                hb[size_t(d) + slots[s]] = finite_ext[(s + 2) % 10];
            }
            if (d > 4096) {
                const size_t wide_slots[] = {4096, 4097, 4103, 4352, 4607, 5119};
                for (size_t s = 0; s < 6; ++s) {
                    if (wide_slots[s] < static_cast<size_t>(d)) {
                        eb[size_t(d) + wide_slots[s]] = finite_ext[(s + 5) % 10];
                        hb[size_t(d) + wide_slots[s]] = finite_ext[(s + 7) % 10];
                    }
                }
            }
            // Row 2: bounded finite values without BF16_MAX so wide tail sums affect prefix norms.
            const size_t r2 = size_t(2) * size_t(d);
            std::fill(eb.begin() + static_cast<std::ptrdiff_t>(r2),
                      eb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d)), 0x3f80u);
            std::fill(hb.begin() + static_cast<std::ptrdiff_t>(r2),
                      hb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d)), 0x3f80u);
            if (d > 4096) {
                std::fill(eb.begin() + static_cast<std::ptrdiff_t>(r2 + 4096u),
                          eb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d)), 0x4000u);
                std::fill(hb.begin() + static_cast<std::ptrdiff_t>(r2 + 4096u),
                          hb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d)), 0x4080u);
            } else {
                std::fill(hb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d / 2)),
                          hb.begin() + static_cast<std::ptrdiff_t>(r2 + size_t(d)), 0x4000u);
            }
            web[16] = 0x3f80u;
            whb[16] = 0x3f80u;

            Array e = bf16_bits(eb, {rows, d});
            Array h = bf16_bits(hb, {rows, d});
            Array we = bf16_bits(web, {d});
            Array wh = bf16_bits(whb, {d});
            const auto* ep = reinterpret_cast<const uint16_t*>(e.data<void>());
            require(ep[1] == 0x8000u && ep[2] == 0x0001u && ep[9] == 0x7f7fu && ep[11] == 0x7fc0u,
                    "fuse_norms extreme bit readback");
            const uint64_t before = fuse_norms_dispatch_count();
            Array got = fuse_norms_bf16(e, h, we, wh, eps);
            Array ref = fuse_norms_stock(e, h, we, wh, eps);
            require(memcmp_same(got, ref), "fuse_norms extreme parity");
            Array ref_f32 = mx::contiguous(mx::astype(ref, mx::float32));
            mx::eval(ref_f32);
            mx::synchronize();
            const float* rp = ref_f32.data<float>();
            const float r2_e = rp[size_t(2) * size_t(2 * d) + 16u];
            const float r2_h = rp[size_t(2) * size_t(2 * d) + size_t(d) + 16u];
            require(std::isfinite(r2_e) && std::isfinite(r2_h) &&
                        r2_e != 0.0f && r2_h != 0.0f && r2_e != r2_h,
                    "fuse_norms bounded row 2 halves must be finite, nonzero, and distinct");
            const uint64_t delta = fuse_norms_dispatch_count() - before;
            const int tg = vf::qwen35::residual_rms_norm_tg(d);
            const bool qualified = (tg <= 512 || fuse_norms_1024_launches()) &&
                (d <= 4096 || vf::qwen35::residual_rms_norm_wide_qualified(d));
            require(delta == (qualified ? 1u : 0u), "fuse_norms dispatch count mismatch");
        }
    }

    // (b) 8-block qNaN poisoned pool physical address reuse + memcmp == 0.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        mx::synchronize();
        mx::clear_cache();
        const int rows = 4, d = 256;
        std::set<const void*> poisoned;
        {
            std::vector<Array> blocks;
            blocks.reserve(8);
            const std::vector<uint16_t> qnan(static_cast<size_t>(rows * 2 * d), 0x7fc0u);
            for (int i = 0; i < 8; ++i) {
                blocks.push_back(bf16_bits(qnan, {rows, 2 * d}));
            }
            for (const auto& blk : blocks) poisoned.insert(blk.data<void>());
        }
        mx::synchronize();
        Array e = mx::astype(mx::random::normal({rows, d}, mx::float32, 0.f, 1.2f, mx::random::key(411)), mx::bfloat16);
        Array h = mx::astype(mx::random::normal({rows, d}, mx::float32, 0.f, 1.5f, mx::random::key(412)), mx::bfloat16);
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(413)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(414)), mx::bfloat16);
        mx::eval(e, h, we, wh);
        mx::synchronize();
        Array got = fuse_norms_bf16(e, h, we, wh, eps);
        mx::eval(got);
        mx::synchronize();
        require(poisoned.count(got.data<void>()) > 0, "fuse_norms did not reuse poisoned buffer");
        require(memcmp_same(got, fuse_norms_stock(e, h, we, wh, eps)), "fuse_norms poisoned pool parity");
    }

    // (c) Lazy non-contiguous slices (stride 2 and offset-1 stride-1).
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        const int rows = 3, d = 128;
        Array big_e = mx::astype(mx::random::normal({rows, 2 * d + 2}, mx::float32, 0.f, 1.0f, mx::random::key(421)), mx::bfloat16);
        Array big_h = mx::astype(mx::random::normal({rows, 2 * d + 2}, mx::float32, 0.f, 1.0f, mx::random::key(422)), mx::bfloat16);
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(423)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(424)), mx::bfloat16);
        mx::eval(big_e, big_h, we, wh);

        Array e_s2 = mx::slice(big_e, {0, 0}, {rows, 2 * d}, {1, 2});
        Array h_s2 = mx::slice(big_h, {0, 0}, {rows, 2 * d}, {1, 2});
        require(!e_s2.is_available() && !h_s2.is_available(), "stride-2 slices must be lazy");
        Array got_s2 = fuse_norms_bf16(e_s2, h_s2, we, wh, eps);
        mx::eval(e_s2, h_s2, got_s2);
        require(!e_s2.flags().row_contiguous && !h_s2.flags().row_contiguous,
                "stride-2 slices must stay non-contiguous");
        require(memcmp_same(got_s2, fuse_norms_stock(e_s2, h_s2, we, wh, eps)), "fuse_norms stride-2 parity");

        Array e_off = mx::slice(big_e, {0, 1}, {rows, d + 1});
        Array h_off = mx::slice(big_h, {0, 1}, {rows, d + 1});
        require(!e_off.is_available() && !h_off.is_available(), "offset-1 slices must be lazy");
        Array got_off = fuse_norms_bf16(e_off, h_off, we, wh, eps);
        mx::eval(e_off, h_off, got_off);
        require(!e_off.flags().row_contiguous && !h_off.flags().row_contiguous,
                "offset-1 slices must stay non-contiguous");
        require(memcmp_same(got_off, fuse_norms_stock(e_off, h_off, we, wh, eps)), "fuse_norms offset-1 parity");

        // Contiguous 1D offset-1 reshaped views with 2-byte alignment (ptr % 8 == 2).
        const int flat_n = rows * d;
        Array e_flat = mx::astype(mx::random::normal({1 + flat_n}, mx::float32, 0.f, 1.0f, mx::random::key(425)), mx::bfloat16);
        Array h_flat = mx::astype(mx::random::normal({1 + flat_n}, mx::float32, 0.f, 1.0f, mx::random::key(426)), mx::bfloat16);
        Array e_1d = mx::reshape(mx::slice(e_flat, {1}, {1 + flat_n}), {rows, d});
        Array h_1d = mx::reshape(mx::slice(h_flat, {1}, {1 + flat_n}), {rows, d});
        mx::eval(e_1d, h_1d);
        require(e_1d.flags().row_contiguous && h_1d.flags().row_contiguous,
                "1D offset-1 reshaped views must be row_contiguous");
        require((reinterpret_cast<uintptr_t>(e_1d.data<void>()) % 8u) == 2u &&
                (reinterpret_cast<uintptr_t>(h_1d.data<void>()) % 8u) == 2u,
                "1D offset-1 reshaped views must have ptr % 8 == 2");
        const uint64_t b1d = fuse_norms_dispatch_count();
        Array got_1d = fuse_norms_bf16(e_1d, h_1d, we, wh, eps);
        require(fuse_norms_dispatch_count() == b1d + 1, "1D offset-1 fuse_norms must dispatch fused kernel");
        require(memcmp_same(got_1d, fuse_norms_stock(e_1d, h_1d, we, wh, eps)), "fuse_norms 1D offset-1 parity");
    }

    // (d) Env=0, CPU same-device parity, and single-factor negative guards (0 hits).
    {
        const int rows = 2, d = 128;
        Array e = mx::astype(mx::random::normal({rows, d}, mx::float32, 0.f, 1.0f, mx::random::key(431)), mx::bfloat16);
        Array h = mx::astype(mx::random::normal({rows, d}, mx::float32, 0.f, 1.0f, mx::random::key(432)), mx::bfloat16);
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(433)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(434)), mx::bfloat16);
        mx::eval(e, h, we, wh);

        {
            ScopedEnvVar off("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "0");
            const uint64_t before = fuse_norms_dispatch_count();
            Array got = fuse_norms_bf16(e, h, we, wh, eps);
            require(fuse_norms_dispatch_count() == before, "env=0 must not dispatch fuse_norms");
            require(memcmp_same(got, fuse_norms_stock(e, h, we, wh, eps)), "env=0 fuse_norms parity");
        }
        {
            ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
            const uint64_t before = fuse_norms_dispatch_count();
            // Negative guards: D < 8, non-4-aligned D=10, FP32 dtype.
            Array e4 = mx::zeros({1, 4}, mx::bfloat16);
            Array w4 = mx::ones({4}, mx::bfloat16);
            require(memcmp_same(fuse_norms_bf16(e4, e4, w4, w4, eps),
                                fuse_norms_stock(e4, e4, w4, w4, eps)), "D=4 fallback parity");
            Array e10 = mx::ones({1, 10}, mx::bfloat16);
            Array w10 = mx::ones({10}, mx::bfloat16);
            require(memcmp_same(fuse_norms_bf16(e10, e10, w10, w10, eps),
                                fuse_norms_stock(e10, e10, w10, w10, eps)), "D=10 fallback parity");
            Array ef = mx::astype(e, mx::float32);
            Array hf = mx::astype(h, mx::float32);
            Array wef = mx::astype(we, mx::float32);
            Array whf = mx::astype(wh, mx::float32);
            require(memcmp_same(fuse_norms_bf16(ef, hf, wef, whf, eps),
                                fuse_norms_stock(ef, hf, wef, whf, eps)), "FP32 fallback parity");
            require(fuse_norms_dispatch_count() == before, "negative guards must record zero hits");

            mx::set_default_device(mx::Device::cpu);
            require(memcmp_same(fuse_norms_bf16(e, h, we, wh, eps),
                                fuse_norms_stock(e, h, we, wh, eps)), "CPU fallback parity");
            mx::set_default_device(mx::Device::gpu);
            require(fuse_norms_dispatch_count() == before, "CPU path must record zero hits");
        }
    }
    std::puts("PASS: qwen27_mtp_fuse_norms");
}

void check_fuse_norms_lanes_kernel() {
    using namespace vf::qwen27_mtp;
    const float eps = vf::attention_detail::eps;
    const auto stock_lanes = [eps](const Array& e, std::span<const Array> hiddens,
                                   const Array& we, const Array& wh) {
        std::vector<Array> owned(hiddens.begin(), hiddens.end());
        return fuse_norms_stock(e, mx::concatenate(std::move(owned), 0), we, wh, eps);
    };

    // (a) 1D 4B-offset slices (ptr % 8 == 4) for packed_bfloat4 alignment safety.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        const int d = 128;
        const std::array<int, 3> lane_rows{1, 2, 3};
        const int total_rows = 6;
        auto make_4b_view = [&](int r, uint64_t key) {
            const int n = r * d;
            Array flat = mx::astype(
                mx::random::normal({2 + n}, mx::float32, 0.f, 1.0f, mx::random::key(key)),
                mx::bfloat16);
            Array view = mx::reshape(mx::slice(flat, {2}, {2 + n}), {r, d});
            mx::eval(view);
            require(view.flags().row_contiguous, "1D 4B-offset view must be row_contiguous");
            require((reinterpret_cast<uintptr_t>(view.data<void>()) % 8u) == 4u,
                    "1D 4B-offset view must have ptr % 8 == 4");
            return view;
        };
        Array e_4b = make_4b_view(total_rows, 501);
        std::vector<Array> h_4b;
        for (size_t i = 0; i < lane_rows.size(); ++i) {
            h_4b.push_back(make_4b_view(lane_rows[i], 502 + i));
        }
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(510)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(511)), mx::bfloat16);
        mx::eval(we, wh);
        const uint64_t before = fuse_norms_lanes_dispatch_count();
        Array got = fuse_norms_bf16_lanes(e_4b, h_4b, we, wh, eps);
        require(fuse_norms_lanes_dispatch_count() == before + 1,
                "1D 4B-offset fuse_norms_lanes must dispatch fused kernel");
        require(memcmp_same(got, stock_lanes(e_4b, h_4b, we, wh)),
                "1D 4B-offset fuse_norms_lanes parity");
    }

    // (b) Minimum size() >= 8 device slots (D=8, 1-row lanes across 2, 3, and 4 lanes).
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        const int d = 8;
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(520)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(521)), mx::bfloat16);
        mx::eval(we, wh);
        for (int num_lanes : {2, 3, 4}) {
            Array e = mx::astype(mx::random::normal({num_lanes, d}, mx::float32, 0.f, 1.0f, mx::random::key(522 + num_lanes)), mx::bfloat16);
            std::vector<Array> segs;
            for (int i = 0; i < num_lanes; ++i) {
                segs.push_back(mx::astype(
                    mx::random::normal({1, d}, mx::float32, 0.f, 1.0f, mx::random::key(530 + num_lanes * 8 + i)),
                    mx::bfloat16));
                require(segs.back().size() == 8, "minimum lane slot size must be 8");
            }
            mx::eval(e);
            mx::eval(segs);
            const uint64_t before = fuse_norms_lanes_dispatch_count();
            Array got = fuse_norms_bf16_lanes(e, segs, we, wh, eps);
            require(fuse_norms_lanes_dispatch_count() == before + 1,
                    "D=8 fuse_norms_lanes must dispatch fused kernel");
            require(memcmp_same(got, stock_lanes(e, segs, we, wh)),
                    "D=8 fuse_norms_lanes parity");
        }
    }

    // (c) Cross-row and cross-lane qNaN / +/-Inf / -0.0f isolation across D={256, 4096, 5120}.
    {
        ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
        const std::array<uint16_t, 6> poison{0x7fc0u, 0x7f80u, 0xff80u, 0x8000u, 0x7f7fu, 0xff7fu};
        for (int d : {256, 4096, 5120}) {
            // 4 lanes with rows {2, 2, 1, 2} -> total 7 rows.
            const std::array<int, 4> counts{2, 2, 1, 2};
            const int total = 7;
            std::vector<uint16_t> eb(static_cast<size_t>(total * d), 0x3f80u);
            std::vector<uint16_t> web(static_cast<size_t>(d), 0x3f80u);
            std::vector<uint16_t> whb(static_cast<size_t>(d), 0x3f80u);
            for (int c = 0; c < d; ++c) {
                web[size_t(c)] = static_cast<uint16_t>(0x3f00u + ((c * 7) % 32));
                whb[size_t(c)] = static_cast<uint16_t>(0x3f00u + ((c * 11) % 32));
            }
            for (size_t i = 0; i < poison.size(); ++i) {
                eb[i] = poison[i];
            }
            // Row 4 (lane 2 row 0): all -0.0f in embed.
            std::fill(eb.begin() + static_cast<std::ptrdiff_t>(4 * d),
                      eb.begin() + static_cast<std::ptrdiff_t>(5 * d), 0x8000u);
            if (d > 4096) {
                std::fill(eb.begin() + static_cast<std::ptrdiff_t>(6 * d + 4096),
                          eb.begin() + static_cast<std::ptrdiff_t>(7 * d), 0x4000u);
            }

            std::vector<Array> segs;
            for (int lane = 0; lane < 4; ++lane) {
                const int r = counts[lane];
                std::vector<uint16_t> hb(static_cast<size_t>(r * d), 0x3f80u);
                if (lane == 0) {
                    // Lane 0 row 0 poisoned with qNaN/+Inf/-Inf/-0.0f; row 1 pure finite.
                    for (size_t i = 0; i < poison.size(); ++i) hb[i] = poison[i];
                    for (int c = 0; c < d; ++c) {
                        hb[size_t(d) + size_t(c)] = static_cast<uint16_t>(0x3d80u + ((c * 13) % 32));
                    }
                } else if (lane == 1) {
                    // Lane 1 row 0 poisoned with +Inf/-Inf; row 1 pure finite.
                    hb[0] = 0x7f80u;
                    hb[1] = 0xff80u;
                    for (int c = 0; c < d; ++c) {
                        hb[size_t(d) + size_t(c)] = static_cast<uint16_t>(0xbd80u + ((c * 17) % 32));
                    }
                } else if (lane == 2) {
                    // Lane 2 row 0 all -0.0f.
                    std::fill(hb.begin(), hb.end(), 0x8000u);
                } else {
                    // Lane 3 rows 0 & 1 pure finite, distinct wide tail.
                    for (int c = 0; c < d; ++c) {
                        hb[size_t(c)] = static_cast<uint16_t>(0x3e00u + ((c * 5) % 24));
                        hb[size_t(d) + size_t(c)] = static_cast<uint16_t>(0x3e80u + ((c * 9) % 24));
                    }
                    if (d > 4096) {
                        std::fill(hb.begin() + static_cast<std::ptrdiff_t>(d + 4096),
                                  hb.end(), 0x4080u);
                    }
                }
                segs.push_back(bf16_bits(hb, {r, d}));
            }
            Array e = bf16_bits(eb, {total, d});
            Array we = bf16_bits(web, {d});
            Array wh = bf16_bits(whb, {d});

            const uint64_t before = fuse_norms_lanes_dispatch_count();
            Array got = fuse_norms_bf16_lanes(e, segs, we, wh, eps);
            Array ref = stock_lanes(e, segs, we, wh);
            require(memcmp_same(got, ref), "fuse_norms_lanes cross-row/lane isolation parity");

            Array got_f32 = mx::contiguous(mx::astype(got, mx::float32));
            mx::eval(got_f32);
            mx::synchronize();
            const float* gp = got_f32.data<float>();
            for (int clean_row : {1, 3, 5, 6}) {
                const float ve = gp[size_t(clean_row) * size_t(2 * d) + 16u];
                const float vh = gp[size_t(clean_row) * size_t(2 * d) + size_t(d) + 16u];
                require(std::isfinite(ve) && std::isfinite(vh) && ve != 0.0f && vh != 0.0f,
                        "clean row must stay finite and nonzero after adjacent lane/row NaN/Inf");
            }
            const int tg = vf::qwen35::residual_rms_norm_tg(d);
            const bool qualified = (tg <= 512 || fuse_norms_lanes_1024_launches()) &&
                (d <= 4096 || vf::qwen35::residual_rms_norm_wide_qualified(d));
            require(fuse_norms_lanes_dispatch_count() - before == (qualified ? 1u : 0u),
                    "fuse_norms_lanes dispatch count mismatch");
        }
    }

    // (d) observe() continuation and draft_lanes() multi-lane 0-ULP + ENV=0 / CPU fallback.
    {
        const int d = 128;
        Array e = mx::astype(mx::random::normal({3, d}, mx::float32, 0.f, 1.0f, mx::random::key(561)), mx::bfloat16);
        Array h0 = mx::astype(mx::random::normal({1, d}, mx::float32, 0.f, 1.0f, mx::random::key(562)), mx::bfloat16);
        Array h1 = mx::astype(mx::random::normal({2, d}, mx::float32, 0.f, 1.0f, mx::random::key(563)), mx::bfloat16);
        Array we = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(564)), mx::bfloat16);
        Array wh = mx::astype(mx::random::normal({d}, mx::float32, 0.f, 0.5f, mx::random::key(565)), mx::bfloat16);
        mx::eval(e, h0, h1, we, wh);
        const std::array<Array, 2> segs{h0, h1};

        {
            ScopedEnvVar off("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "0");
            const uint64_t before = fuse_norms_lanes_dispatch_count();
            Array got = fuse_norms_bf16_lanes(e, segs, we, wh, eps);
            require(fuse_norms_lanes_dispatch_count() == before, "env=0 must not dispatch fuse_norms_lanes");
            require(memcmp_same(got, stock_lanes(e, segs, we, wh)), "env=0 fuse_norms_lanes parity");
        }
        {
            ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
            const uint64_t before = fuse_norms_lanes_dispatch_count();
            // Negative guards: D=4, D=10, FP32, and >4 lanes.
            Array e4 = mx::zeros({2, 4}, mx::bfloat16);
            Array h4 = mx::zeros({1, 4}, mx::bfloat16);
            Array w4 = mx::ones({4}, mx::bfloat16);
            const std::array<Array, 2> s4{h4, h4};
            require(memcmp_same(fuse_norms_bf16_lanes(e4, s4, w4, w4, eps),
                                stock_lanes(e4, s4, w4, w4)), "D=4 lanes fallback parity");
            Array e5 = mx::astype(mx::random::normal({5, d}, mx::float32, 0.f, 1.0f, mx::random::key(566)), mx::bfloat16);
            const std::array<Array, 5> s5{h0, h0, h0, h0, h0};
            require(memcmp_same(fuse_norms_bf16_lanes(e5, s5, we, wh, eps),
                                stock_lanes(e5, s5, we, wh)), "5-lane fallback parity");
            Array ef = mx::astype(e, mx::float32);
            const std::array<Array, 2> sf{mx::astype(h0, mx::float32), mx::astype(h1, mx::float32)};
            require(memcmp_same(fuse_norms_bf16_lanes(ef, sf, mx::astype(we, mx::float32),
                                                      mx::astype(wh, mx::float32), eps),
                                stock_lanes(ef, sf, mx::astype(we, mx::float32),
                                            mx::astype(wh, mx::float32))), "FP32 lanes fallback parity");
            require(fuse_norms_lanes_dispatch_count() == before,
                    "negative guards must record zero lanes hits");

            mx::set_default_device(mx::Device::cpu);
            require(memcmp_same(fuse_norms_bf16_lanes(e, segs, we, wh, eps),
                                stock_lanes(e, segs, we, wh)), "CPU lanes fallback parity");
            mx::set_default_device(mx::Device::gpu);
            require(fuse_norms_lanes_dispatch_count() == before, "CPU lanes path must record zero hits");
        }

        // End-to-end observe() continuation chunk 0-ULP parity (ENV=1 vs ENV=0).
        Fixture fixture(4);
        const auto& w = fixture.model.weights;
        const auto& rotary = fixture.model.rotary;
        Array h_init = fixture.uniform({4, hidden}, 1.0f);
        Array h_cont = fixture.uniform({6, hidden}, 1.0f);
        const uint32_t t_init_raw[4] = {11u, 22u, 33u, 44u};
        const uint32_t t_cont_raw[6] = {55u, 66u, 77u, 88u, 99u, 111u};
        Array t_init(t_init_raw, {4}, mx::uint32);
        Array t_cont(t_cont_raw, {6}, mx::uint32);
        Array p_init = position_rows(0, 4);
        Array p_cont = position_rows(4, 6);
        mx::eval(h_init, h_cont, t_init, t_cont, p_init, p_cont);

        State st_fused, st_stock;
        {
            ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
            observe(w, qwen27, rotary, st_fused, h_init, t_init, p_init, 3);
            const uint64_t b_obs = fuse_norms_lanes_dispatch_count();
            observe(w, qwen27, rotary, st_fused, h_cont, t_cont, p_cont, 9);
            mx::synchronize();
            const bool wide_ok = (vf::qwen35::residual_rms_norm_tg(hidden) <= 512 ||
                                  fuse_norms_lanes_1024_launches()) &&
                                 vf::qwen35::residual_rms_norm_wide_qualified(hidden);
            require(fuse_norms_lanes_dispatch_count() - b_obs == (wide_ok ? 1u : 0u),
                    "observe() continuation must dispatch zero-concat fuse_norms_lanes");
        }
        {
            ScopedEnvVar off("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "0");
            const uint64_t b_obs = fuse_norms_lanes_dispatch_count();
            observe(w, qwen27, rotary, st_stock, h_init, t_init, p_init, 3);
            observe(w, qwen27, rotary, st_stock, h_cont, t_cont, p_cont, 9);
            mx::synchronize();
            require(fuse_norms_lanes_dispatch_count() == b_obs,
                    "env=0 observe() continuation must not dispatch fuse_norms_lanes");
        }
        same_cache(st_fused.kv, st_stock.kv, "observe() continuation zero-concat KV");
        same_bits(*st_fused.pending, *st_stock.pending, "observe() continuation pending");
        require(st_fused.stats.folded_rows == 9 && st_stock.stats.folded_rows == 9,
                "observe() continuation folded_rows mismatch");

        // End-to-end draft_lanes() W=4 multi-lane 0-ULP parity (ENV=1 vs ENV=0).
        {
            const uint64_t b_dl = fuse_norms_lanes_dispatch_count();
            Run batch_fused(fixture.model, 4, false, 15, false);
            Run batch_stock(fixture.model, 4, false, 15, false);
            {
                ScopedEnvVar on("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "1");
                batch_fused.verify(true);
            }
            const bool wide_ok = (vf::qwen35::residual_rms_norm_tg(hidden) <= 512 ||
                                  fuse_norms_lanes_1024_launches()) &&
                                 vf::qwen35::residual_rms_norm_wide_qualified(hidden);
            require(fuse_norms_lanes_dispatch_count() - b_dl >= (wide_ok ? 1u : 0u),
                    "draft_lanes() must dispatch zero-concat fuse_norms_lanes");
            {
                ScopedEnvVar off("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS", "0");
                const uint64_t b_off = fuse_norms_lanes_dispatch_count();
                batch_stock.verify(true);
                require(fuse_norms_lanes_dispatch_count() == b_off,
                        "env=0 draft_lanes() must not dispatch fuse_norms_lanes");
            }
            for (size_t n = 0; n < 4; ++n) {
                same_state(*batch_fused.sessions[n], *batch_stock.sessions[n],
                           "draft_lanes() zero-concat lane=" + std::to_string(n));
                require(batch_fused.steps[n].draft == batch_stock.steps[n].draft,
                        "draft_lanes() zero-concat draft token mismatch");
            }
        }
    }
    std::puts("PASS: qwen27_mtp_fuse_norms_lanes");
}

void check_batch_decode_resumes_mtp(vf::Model& model) {
    Run batch(model, 4, false, 15, false);
    Run serial(model, 4, false, 15, false);
    batch.verify(true);
    serial.verify(false);
    batch.advance();
    serial.advance();

    // Run two plain W=4 decode steps so both consumed and unconsumed head states fold in batch.
    for (int step = 0; step < 2; ++step) {
        std::array<vf::DecodeLane, 4> decode_lanes{};
        std::array<uint32_t, 4> next_batch{};
        for (int n = 0; n < 4; ++n) {
            decode_lanes[n] = {batch.lanes[n].session, batch.lanes[n].tok0, batch.lanes[n].position};
        }
        check(vf_text_decode_batch_p(decode_lanes.data(), 4, next_batch.data(), nullptr,
                                     vf::precision::exact, nullptr, error, sizeof error));
        for (int n = 0; n < 4; ++n) {
            uint32_t next_serial = 0;
            const auto pos = positions(serial.lanes[n].position, 1);
            check(vf_text_forward_p(serial.lanes[n].session, &serial.lanes[n].tok0, pos.data(), 1,
                                    nullptr, 0, nullptr, vocab, &next_serial, vf::precision::exact,
                                    0, nullptr, error, sizeof error));
            require(next_batch[n] == next_serial, "plain batch decode token mismatch");
            require(vf_text_mtp_ready(batch.lanes[n].session), "batch decode must keep MTP ready");
            batch.lanes[n].tok0 = next_batch[n];
            batch.lanes[n].position += 1;
            serial.lanes[n].tok0 = next_serial;
            serial.lanes[n].position += 1;
        }
    }

    // Drop back to W=1 on lane 0 and verify resumed MTP matches serial decode at 0 ULP across 2*vocab logits.
    uint32_t draft_batch = 0;
    uint32_t draft_serial = 0;
    check(vf_text_mtp_draft(batch.lanes[0].session, batch.lanes[0].tok0, &draft_batch, error, sizeof error));
    check(vf_text_mtp_draft(serial.lanes[0].session, serial.lanes[0].tok0, &draft_serial, error, sizeof error));
    require(draft_batch == draft_serial, "resumed MTP draft mismatch");

    vf::MtpStep got{};
    vf::MtpStep expected{};
    std::vector<float> got_logits(2 * vocab), expected_logits(2 * vocab);
    check(vf_text_verify_mtp2(batch.lanes[0].session, batch.lanes[0].tok0, draft_batch,
                              batch.lanes[0].position, 2, &got, got_logits.data(), vocab,
                              0, nullptr, error, sizeof error));
    check(vf_text_verify_mtp2(serial.lanes[0].session, serial.lanes[0].tok0, draft_serial,
                              serial.lanes[0].position, 2, &expected, expected_logits.data(), vocab,
                              0, nullptr, error, sizeof error));
    require(got.count == expected.count && got.draft == expected.draft &&
            std::equal(std::begin(got.tokens), std::end(got.tokens), std::begin(expected.tokens)),
            "resumed W=1 MTP verify output mismatch");
    require(std::memcmp(got_logits.data(), expected_logits.data(), 2 * vocab * sizeof(float)) == 0,
            "resumed W=1 MTP 2*vocab logits mismatch");
    same_state(*batch.lanes[0].session, *serial.lanes[0].session, "resumed W=1 MTP");

    // Verify W=4 with C_VERIFY_NAX_QMV keeps MTP ready and resumes W=1 at 0 ULP across 2*vocab logits.
    {
        vf_nax_verify_qmv_counts(nullptr);
        require(vf_nax_verify_qmv_wide_calls() == vf::nax_verify_qmv::wide_calls,
                "vf_nax_verify_qmv_wide_calls must match thread-local wide_calls");
        Run wide(model, 4, false, 15, false);
        wide.verify(true);
        wide.advance();
        Run wide_ref(model, 4, false, 15, false);
        wide_ref.verify(true);
        wide_ref.advance();
        for (int n = 0; n < 4; ++n) {
            wide_ref.lanes[n].session->leave_mtp();
        }
        std::array<vf::DecodeLane, 4> decode_lanes{};
        std::array<vf::DecodeLane, 4> ref_lanes{};
        std::array<uint32_t, 4> next_wide{};
        std::array<uint32_t, 4> next_ref{};
        std::array<float, 4> margins_wide{};
        std::array<float, 4> margins_ref{};
        for (int n = 0; n < 4; ++n) {
            decode_lanes[n] = {wide.lanes[n].session, wide.lanes[n].tok0, wide.lanes[n].position};
            ref_lanes[n] = {wide_ref.lanes[n].session, wide_ref.lanes[n].tok0, wide_ref.lanes[n].position};
        }
        check(vf_text_decode_batch_p(decode_lanes.data(), 4, next_wide.data(), margins_wide.data(),
                                     vf::precision::c_verify_nax_qmv, nullptr, error, sizeof error));
        check(vf_text_decode_batch_p(ref_lanes.data(), 4, next_ref.data(), margins_ref.data(),
                                     vf::precision::c_verify_nax_qmv, nullptr, error, sizeof error));
        require(next_wide == next_ref &&
                std::memcmp(margins_wide.data(), margins_ref.data(), sizeof(margins_wide)) == 0,
                "W=4 NAX QMV decode scores mismatch against no-MTP reference");
        for (int n = 0; n < 4; ++n) {
            require(vf_text_mtp_ready(wide.lanes[n].session), "W=4 NAX QMV decode must keep MTP ready");
        }
        uint32_t wide_draft = 0;
        check(vf_text_mtp_draft(wide.lanes[0].session, next_wide[0], &wide_draft, error, sizeof error));
        vf::MtpStep wide_step{};
        std::vector<float> wide_logits(2 * vocab);
        check(vf_text_verify_mtp2(wide.lanes[0].session, next_wide[0], wide_draft,
                                  wide.lanes[0].position + 1, 2, &wide_step, wide_logits.data(), vocab,
                                  0, nullptr, error, sizeof error));
        require(wide_step.count >= 1 && vf_text_mtp_ready(wide.lanes[0].session),
                "W=1 resume after C_VERIFY_NAX_QMV failed");

        std::vector<float> ref_logits(2 * vocab);
        uint32_t ref_tok0 = 0;
        uint32_t ref_tok1 = 0;
        const auto pos0 = positions(wide_ref.lanes[0].position + 1, 1);
        check(vf_text_forward_p(wide_ref.lanes[0].session, &next_wide[0], pos0.data(), 1,
                                nullptr, 0, ref_logits.data(), vocab, &ref_tok0,
                                vf::precision::exact, 0, nullptr, error, sizeof error));
        const auto pos1 = positions(wide_ref.lanes[0].position + 2, 1);
        check(vf_text_forward_p(wide_ref.lanes[0].session, &wide_draft, pos1.data(), 1,
                                nullptr, 0, ref_logits.data() + vocab, vocab, &ref_tok1,
                                vf::precision::exact, 0, nullptr, error, sizeof error));
        require(std::memcmp(wide_logits.data(), ref_logits.data(), 2 * vocab * sizeof(float)) == 0,
                "W=1 resume after C_VERIFY_NAX_QMV 2*vocab logits mismatch");
    }

    // Verify per-row failure isolation with health and whole-batch invalidation without health.
    const auto scales_name = std::string(vf::embedding_name) + ".scales";
    const auto original_scales = model.weights.get(scales_name);
    for (const bool with_health : {true, false}) {
        Run fault(model, 2, false, 15, false);
        Run ref(model, 2, false, 15, false);
        uint32_t poison = 0;
        while (poison == fault.lanes[0].tok0 || poison == fault.lanes[1].tok0) {
            ++poison;
        }
        require(poison < vocab, "no unused token for batch decode fault injection");
        fault.lanes[1].tok0 = poison;
        const int row = static_cast<int>(poison);
        auto bad = mx::full({1, original_scales.shape(1)}, std::numeric_limits<float>::quiet_NaN(),
                            original_scales.dtype());
        auto poisoned = mx::slice_update(original_scales, bad, {row, 0}, {row + 1, original_scales.shape(1)});
        mx::eval(poisoned);
        model.weights.tensors.insert_or_assign(scales_name, poisoned);

        std::array<vf::DecodeLane, 2> decode_lanes{
            vf::DecodeLane{fault.lanes[0].session, fault.lanes[0].tok0, fault.lanes[0].position},
            vf::DecodeLane{fault.lanes[1].session, fault.lanes[1].tok0, fault.lanes[1].position},
        };
        std::array<uint32_t, 2> next_fault{};
        std::array<vf::precision::Health, 2> health{};
        const int rc = vf_text_decode_batch_p(
            decode_lanes.data(), 2, next_fault.data(), nullptr, vf::precision::exact,
            with_health ? health.data() : nullptr, error, sizeof error);
        model.weights.tensors.insert_or_assign(scales_name, original_scales);

        if (with_health) {
            check(rc);
            require(health[0].finite != 0 && health[1].finite == 0, "expected mixed health flags");
            require(vf_text_mtp_ready(fault.lanes[0].session), "healthy lane must keep MTP ready");
            require(!vf_text_mtp_ready(fault.lanes[1].session), "failed lane must invalidate MTP");
            uint32_t next_ref = 0;
            const auto pos = positions(ref.lanes[0].position, 1);
            check(vf_text_forward_p(ref.lanes[0].session, &ref.lanes[0].tok0, pos.data(), 1,
                                    nullptr, 0, nullptr, vocab, &next_ref, vf::precision::exact,
                                    0, nullptr, error, sizeof error));
            require(next_fault[0] == next_ref, "healthy lane token mismatch under mixed fault");
            uint32_t d_fault = 0, d_ref = 0;
            check(vf_text_mtp_draft(fault.lanes[0].session, next_fault[0], &d_fault, error, sizeof error));
            check(vf_text_mtp_draft(ref.lanes[0].session, next_ref, &d_ref, error, sizeof error));
            require(d_fault == d_ref, "healthy lane resumed draft mismatch under mixed fault");
        } else {
            require(rc != 0, "non-finite batch without health must fail");
            require(!vf_text_mtp_ready(fault.lanes[0].session) && !vf_text_mtp_ready(fault.lanes[1].session),
                    "throwing batch decode must invalidate MTP on all lanes");
        }
    }
    std::puts("PASS: batch decode preserves MTP and resumes W=1 at 0 ULP");
}

void check_wide_decode_parity(vf::Model& model) {
    for (const size_t width : {size_t{5}, size_t{8}}) {
        Run batch(model, width, false, 12, false, 64, false);
        Run ref(model, width, false, 12, false, 64, false);
        std::vector<float> logits(vocab);
        for (int step = 0; step < 2; ++step) {
            std::vector<vf::DecodeLane> lanes;
            lanes.reserve(width);
            for (size_t n = 0; n < width; ++n) {
                lanes.push_back({batch.lanes[n].session, batch.lanes[n].tok0, batch.lanes[n].position});
            }
            std::vector<uint32_t> next_batch(width, 0);
            std::vector<float> margins_batch(width, 0.0f);
            check(vf_text_decode_batch_p(lanes.data(), width, next_batch.data(), margins_batch.data(),
                                         vf::precision::exact, nullptr, error, sizeof error));
            for (size_t n = 0; n < width; ++n) {
                uint32_t next_ref = 0;
                const auto pos = positions(ref.lanes[n].position, 1);
                check(vf_text_forward_p(ref.lanes[n].session, &ref.lanes[n].tok0, pos.data(), 1,
                                        nullptr, 0, logits.data(), vocab, &next_ref, vf::precision::exact,
                                        0, nullptr, error, sizeof error));
                const float margin_ref = vf::top_two_margin(logits);
                require(next_batch[n] == next_ref, "Qwen27 wide plain decode token mismatch");
                require(std::memcmp(&margins_batch[n], &margin_ref, sizeof(float)) == 0,
                        "Qwen27 wide plain decode margin mismatch");
                batch.lanes[n].tok0 = next_batch[n];
                batch.lanes[n].position += 1;
                ref.lanes[n].tok0 = next_ref;
                ref.lanes[n].position += 1;
            }
        }
        std::vector<vf::DecodeLane> lanes;
        std::vector<vf::sampling::Params> params(width);
        std::vector<const uint32_t*> masks(width, nullptr);
        std::vector<size_t> mask_words(width, 0);
        std::vector<const uint32_t*> seen(width, nullptr);
        std::vector<size_t> seen_words(width, 0);
        std::vector<uint32_t> next_sampled(width, 0);
        std::vector<uint8_t> ok_flags(width, 0);
        lanes.reserve(width);
        for (size_t n = 0; n < width; ++n) {
            lanes.push_back({batch.lanes[n].session, batch.lanes[n].tok0, batch.lanes[n].position});
            params[n].seed = 100u + n;
            params[n].abs_pos = static_cast<uint64_t>(batch.lanes[n].position);
            params[n].temperature = (n % 2 == 0) ? 0.0f : 0.8f;
            params[n].top_p_q20 = (n % 2 == 0) ? vf::sampling::top_p_one : 943718u;
            params[n].top_k = (n % 2 == 0) ? 0u : 16u;
        }
        check(vf_text_decode_sampled_batch(
            lanes.data(), width, params.data(), masks.data(), mask_words.data(),
            seen.data(), seen_words.data(), next_sampled.data(), ok_flags.data(),
            0, 1, vf::precision::exact, error, sizeof error));
        for (size_t n = 0; n < width; ++n) {
            require(ok_flags[n] != 0, "Qwen27 wide sampled decode failed lane");
            uint32_t greedy_ref = 0;
            const auto pos = positions(ref.lanes[n].position, 1);
            check(vf_text_forward_p(ref.lanes[n].session, &ref.lanes[n].tok0, pos.data(), 1,
                                    nullptr, 0, logits.data(), vocab, &greedy_ref, vf::precision::exact,
                                    0, nullptr, error, sizeof error));
            uint32_t sampled_ref = 0;
            check(vf_sample_scores_f32(logits.data(), vocab, &params[n], nullptr, 0, nullptr, 0,
                                       &sampled_ref, error, sizeof error));
            require(next_sampled[n] == sampled_ref, "Qwen27 wide sampled decode token mismatch");
        }
    }
    std::puts("PASS: Qwen27 wide plain and sampled decode W=5 and W=8 match W=1 at 0 ULP");
}

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc == 2 && std::string_view(argv[1]) == "--bench") {
            Fixture fixture(4, true);
            benchmark(fixture.model);
        } else if (argc == 2 && std::string_view(argv[1]) == "shortlist") {
            check_shortlist();
        } else if (argc == 2 && std::string_view(argv[1]) == "mtp-nonfinite") {
            Fixture fixture(4);
            check_nonfinite_batch(fixture.model);
            check_prefill_sampled_cohort_parity(fixture.model);
            check_constrained_mtp_parity_and_lossy_rollback(fixture.model);
            check_batch_decode_resumes_mtp(fixture.model);
            check_wide_decode_parity(fixture.model);
        } else if (argc == 2 && std::string_view(argv[1]) == "mtp-nax") {
            if (vf::nax_verify_qmv::available()) {
                Fixture fixture(4);
                check_nax_mtp(fixture.model);
            } else {
                std::puts("skip: this GPU does not support NAX");
            }
        } else if (argc == 2 && std::string_view(argv[1]) == "narrow-tail") {
            check_narrow_tail_pipelines();
        } else if (argc == 2 && std::string_view(argv[1]) == "narrow-decode") {
            check_narrow_decode_pipelines();
        } else if (argc == 2 && std::string_view(argv[1]) == "inflight-draft") {
            Fixture fixture(4);
            check_inflight_draft(fixture.model);
        } else if (argc == 2 && std::string_view(argv[1]) == "shortlist-prewarm") {
            check_shortlist_prewarm();
        } else if (argc == 2 && std::string_view(argv[1]) == "mtp-mxfp4") {
            Fixture fixture(4, false, false);
            fixture.mxfp4("language_model.lm_head");
            fixture.mxfp4("language_model.mtp.fc");
            fixture.mxfp4("language_model.mtp.layers.0.self_attn.k_proj");
            parity(fixture.model, 2, true);
        } else if (argc == 2 && std::string_view(argv[1]) == "context-growth") {
            Fixture fixture(4);
            check_context_growth(fixture.model);
        } else if (argc == 2 && std::string_view(argv[1]) == "fold-batch") {
            check_draft_lanes_fold_batch();
        } else {
            check_verify_fence();
            check_shortlist();
            check_fuse_norms_kernel();
            check_fuse_norms_lanes_kernel();
            check_k_norm_rope_transpose_kernel();
            check_q_norm_rope_kernel();
            check_draft_lanes_fold_batch();
            {
                Fixture growth(4);
                check_context_growth(growth.model);
            }
            Fixture fixture(4);
            check_nonfinite_batch(fixture.model);
            check_prefill_sampled_cohort_parity(fixture.model);
            check_constrained_mtp_parity_and_lossy_rollback(fixture.model);
            check_batch_decode_resumes_mtp(fixture.model);
            check_wide_decode_parity(fixture.model);
            for (int bits : {4, 8}) {
                for (bool dense_fusion : {true, false}) {
                    Fixture fixture(bits, false, dense_fusion);
                    std::printf("Q%d %s FC, %s readout\n", bits, dense_fusion ? "dense" : "affine",
                                vf::host_verify_readout() ? "host" : "device");
                    check_prefill_tail(fixture.model);
                    check_invalid_batch(fixture.model);
                    int terminal_second_rows = 0;
                    for (bool pre_norm : {false, true}) {
                        for (int width = 1; width <= 4; ++width) {
                            terminal_second_rows += parity(fixture.model, width, pre_norm);
                        }
                    }
                    require(terminal_second_rows > 0, "no fixture lane reached a second-row stop");
                }
            }
        }
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
