// Synthetic GPU parity and timing for the Qwen27 verification ABI.
// Compile text.cpp through this translation unit to inspect the logical cache state:
//   clang++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp native/bailing.cpp tests/native_qwen27_batch_mtp.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Foundation -framework Metal -o native_qwen27_batch_mtp
// Run again with VESPERFORGE_HOST_VERIFY_READOUT=1 to cover host readout.

#include "text.cpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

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

    Fixture(int bits, bool benchmark = false, bool dense_fusion = true) {
        model.eos = vocab - 1;
        model.mtp_requested = true;
        model.weights.pair_exact_four = true;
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
    check(vf_text_cohort_prefill_p(segments, 2, nullptr, vf::precision::exact, error, sizeof error));
    // Four packed rows take all eight GDN and all seven GQA/MLP projections together.
    require(vf::dense_stock_m4_projection_calls - projections == 15, "ragged prefill projection count");
    require(long_lane.layers[1].dense.length == 3 && tail_lane.layers[1].dense.length == 1,
            "ragged prefill KV lengths");
    require(long_lane.layers[0].dense.delta.recurrent && tail_lane.layers[0].dense.delta.recurrent,
            "ragged prefill recurrent state");
    std::puts("ragged prefill (3+1 rows): 15 shared stock projections");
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
        } else if (argc == 2 && std::string_view(argv[1]) == "mtp-nax") {
            if (vf::nax_verify_qmv::available()) {
                Fixture fixture(4);
                check_nax_mtp(fixture.model);
            } else {
                std::puts("skip: this GPU does not support NAX");
            }
        } else if (argc == 2 && std::string_view(argv[1]) == "mtp-mxfp4") {
            Fixture fixture(4, false, false);
            fixture.mxfp4("language_model.lm_head");
            fixture.mxfp4("language_model.mtp.fc");
            fixture.mxfp4("language_model.mtp.layers.0.self_attn.k_proj");
            parity(fixture.model, 2, true);
        } else if (argc == 2 && std::string_view(argv[1]) == "context-growth") {
            Fixture fixture(4);
            check_context_growth(fixture.model);
        } else {
            check_shortlist();
            {
                Fixture growth(4);
                check_context_growth(growth.model);
            }
            Fixture fixture(4);
            check_nonfinite_batch(fixture.model);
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
