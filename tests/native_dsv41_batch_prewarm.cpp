// DeepSeek-V4.1 load-time prewarm suite for shrinking decode batches. Counts the Metal compute
// pipelines that the model creates, so a cohort of four that shrinks to one compiles nothing.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_batch_prewarm.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -framework Metal -lobjc \
//     -o /tmp/native_dsv41_batch_prewarm
//   /tmp/native_dsv41_batch_prewarm

#include "deepseek41_fixture.hpp"
#include "metal_pipeline_counter.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;

std::vector<std::string> take_pipelines() {
    mx::synchronize();
    return pipeline_counter::take();
}

int failures = 0;

void require_no_pipelines(const std::string& step) {
    const auto names = take_pipelines();
    if (names.empty()) return;
    ++failures;
    std::printf("FAIL %s created %zu pipelines\n", step.c_str(), names.size());
    for (const auto& name : names) std::printf("    %s\n", name.c_str());
}

Config batch_config() {
    Config cfg = Config::mini_4();
    cfg.hidden_size = 512;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.engram_n_cols = 24;
    cfg.engram_head_dim = 256;
    cfg.dspark_num_stages = 1;
    cfg.dspark_noise_token_id = cfg.vocab_size - 1;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.dspark_ring_size = 32;
    cfg.dspark_n_routed_experts = cfg.moe_experts;
    cfg.dspark_num_experts_per_tok = cfg.moe_topk;
    cfg.validate();
    return cfg;
}

Model batch_model(const Config& cfg) {
    Model model = test::build_mini_model(cfg, 1840u);
    // Attach one DSpark stage with the layout of layer 0.
    const std::string source = model.layer_key(0) + ".";
    const std::string stage = model.key("mtp.0");
    std::vector<std::pair<std::string, Array>> stage_weights;
    for (const auto& [name, tensor] : model.weights.tensors) {
        if (name.starts_with(source)) stage_weights.emplace_back(stage + "." + name.substr(source.size()), tensor);
    }
    const auto add = [&](const std::string& name, const mx::Shape& shape, uint32_t seed) {
        stage_weights.emplace_back(stage + name, test::synth_array(shape, mx::bfloat16, seed, 0.1f));
    };
    add(".main_proj.weight", {cfg.hidden_size, 2 * cfg.hidden_size}, 1841u);
    add(".main_norm.weight", {cfg.hidden_size}, 1842u);
    add(".norm.weight", {cfg.hidden_size}, 1843u);
    add(".markov_head.embed.weight", {cfg.vocab_size, cfg.dspark_markov_rank}, 1844u);
    add(".markov_head.head.weight", {cfg.vocab_size, cfg.dspark_markov_rank}, 1845u);
    add(".confidence_head.proj.weight", {1, cfg.hidden_size + cfg.dspark_markov_rank}, 1846u);
    for (auto& [name, tensor] : stage_weights) insert_tensor(model.weights, name, std::move(tensor));

    for (const std::string& key : {model.layer_key(cfg.engram_layers.front()) + ".engram.wkv",
                                   stage + ".attn.wq_a"}) {
        auto packed = mx::quantize(mx::astype(model.weights.get(key + ".weight"), mx::bfloat16), 32, 8, "mxfp8");
        model.weights.tensors.insert_or_assign(key + ".weight", mx::contiguous(packed[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", mx::contiguous(packed[1]));
        model.weights.overrides.insert_or_assign(key, Quant{32, 8});
        model.weights.modes.insert_or_assign(key, QuantMode::mxfp8);
    }
    return model;
}

EngramBatchInput engram_input(const Config& cfg, EngramTableFormat table, int rows) {
    const int width = cfg.engram_n_cols * cfg.engram_head_dim;
    EngramLayerInput input{.token_mask = mx::ones({rows}, mx::bool_)};
    if (table.affine_bits > 0) {
        const mx::Shape groups{rows, width / table.affine_group_size};
        input.affine_weights = mx::full({rows, width * table.affine_bits / 32}, Array(0x9a9a9a9au), mx::uint32);
        input.affine_scales = mx::full(groups, Array(0.0078125f), mx::bfloat16);
        input.affine_biases = mx::full(groups, Array(-0.0625f), mx::bfloat16);
        input.affine_bits = table.affine_bits;
        input.affine_group_size = table.affine_group_size;
    } else {
        input.fp8_weights = mx::full({rows, width}, Array(48), mx::uint8);
        input.ue8m0_scales = mx::full({rows, width / 32}, Array(120), mx::uint8);
    }
    return {{}, [input](int, int, std::span<const size_t>) { return std::optional<EngramLayerInput>(input); }, {}};
}

void test_shrinking_batch_reuses_pipelines(const char* name, EngramTableFormat table) {
    const Config cfg = batch_config();
    const Model model = batch_model(cfg);
    (void)prewarm_decode(model);
    constexpr int batch_k = 3;
    if (prewarm_request(model, true, table, batch_k) == 0) throw std::runtime_error("request prewarm did not run");
    if (take_pipelines().empty()) throw std::runtime_error("the pipeline counter saw no pipeline");

    (void)prewarm_decode(model);
    (void)prewarm_request(model, true, table, batch_k);
    require_no_pipelines(std::string(name) + " repeated prewarm");

    constexpr int lanes = 4;
    std::vector<std::unique_ptr<Session>> sessions;
    for (int lane = 0; lane < lanes; ++lane) {
        sessions.push_back(std::make_unique<Session>(cfg, 1024));
        std::vector<int32_t> prompt(static_cast<size_t>(40 + 7 * lane));
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<int32_t>(1 + (i * 19 + static_cast<size_t>(lane) * 5) % 250);
        }
        const auto engram = engram_input(cfg, table, static_cast<int>(prompt.size()));
        std::vector<Session*> one{sessions.back().get()};
        std::vector<Array> logits;
        forward_prefill_cohort(model, one, {{.tokens = prompt, .emit_logits = false}}, &engram,
                               vf::precision::exact, true, logits);
    }

    (void)take_pipelines();

    // Drafts share 16 rows with one anchor per lane.
    for (int width = 2; width <= lanes; ++width) {
        for (int rows = width; rows <= std::min(width * batch_k, 16 - width); ++rows) {
            std::vector<DsparkProposeLane> drafts;
            for (int lane = 0; lane < width; ++lane) {
                drafts.push_back({sessions[static_cast<size_t>(lane)].get(), 9u,
                                  rows / width + (lane < rows % width ? 1 : 0)});
            }
            (void)forward_dspark_propose_batch(model, drafts, 0.0f, true);
            require_no_pipelines(std::string(name) + " DSpark W=" + std::to_string(width) + " rows=" +
                                 std::to_string(rows));
        }
    }

    const auto decode = [&](int width) {
        std::vector<Session*> cohort;
        for (int lane = 0; lane < width; ++lane) cohort.push_back(sessions[static_cast<size_t>(lane)].get());
        const auto engram = engram_input(cfg, table, width);
        Array logits(0.0f);
        forward_decode_batch(model, cohort, std::vector<int32_t>(static_cast<size_t>(width), 7), nullptr, &engram,
                             vf::precision::exact, logits);
        mx::eval(logits);
    };
    const auto verify = [&](int width, int rows) {
        const std::vector<int32_t> tokens(static_cast<size_t>(rows), 9);
        const auto engram = engram_input(cfg, table, rows);
        if (width == 1) {
            (void)forward_verify_step(model, *sessions[0], tokens, nullptr, &engram, vf::precision::exact, 1);
            return;
        }
        std::array<VerifyCohortLane, lanes> cohort;
        size_t offset = 0;
        for (int lane = 0; lane < width; ++lane) {
            const size_t count = static_cast<size_t>(rows / width + (lane < rows % width ? 1 : 0));
            cohort[static_cast<size_t>(lane)] = {sessions[static_cast<size_t>(lane)].get(),
                                                 std::span(tokens).subspan(offset, count), {}, 1, {}};
            offset += count;
        }
        (void)forward_verify_cohort(model, std::span(cohort).first(static_cast<size_t>(width)), &engram,
                                    vf::precision::exact);
    };

    for (int width = lanes; width >= 1; --width) {
        const std::string step = std::string(name) + " W=" + std::to_string(width);
        for (int tick = 0; tick < 3; ++tick) decode(width);
        if (width == lanes) {
            for (int rows = width; rows <= MAX_SINGLE_VERIFY_ROWS; ++rows) verify(width, rows);
            (void)take_pipelines();
            continue;
        }
        require_no_pipelines(step + " decode");
        {
            // A snapshot shares the rings, so the next step copies them before it writes.
            std::vector<Array> shared_rings;
            for (int lane = 0; lane < width; ++lane) {
                for (const auto& ring : sessions[static_cast<size_t>(lane)]->swa_rings) {
                    shared_rings.push_back(ring.ring_array());
                }
            }
            decode(width);
            require_no_pipelines(step + " decode with shared rings");
        }
        for (int rows = width; rows <= MAX_SINGLE_VERIFY_ROWS; ++rows) {
            verify(width, rows);
            require_no_pipelines(step + " verify rows=" + std::to_string(rows));
        }
    }
}

}  // namespace

int main() {
    try {
        if (!mx::metal::is_available()) {
            std::puts("SKIP Metal is unavailable");
            return 0;
        }
        pipeline_counter::install();
        // Pipelines outlive a model, so the affine table runs before the FP8 table can cover its rows.
        test_shrinking_batch_reuses_pipelines("affine engram", {.affine_bits = 4, .affine_group_size = 32});
        test_shrinking_batch_reuses_pipelines("fp8 engram", {});
        if (failures > 0) return 1;
        std::puts("PASS shrinking batches reuse pipelines");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
