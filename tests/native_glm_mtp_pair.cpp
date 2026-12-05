// Checkpoint parity test. Compile with the same MLX headers/library as build.rs:
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_mtp_pair.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o native_glm_mtp_pair
// Run on Metal with the shared GPU benchmark lock held. Input is a manifest
// containing one tab-separated "shard <absolute path>" line per indexed shard,
// and one "quant <projection> <group size> <bits>" line per quantization override.
// A quant line with projection "-" supplies the checkpoint's default.
#include "glm_mtp.hpp"
#include "mlx/config.h"
#include "precision_env.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace vf;
namespace glm = glm53;

Weights load_weights(const char* manifest) {
    std::ifstream input(manifest);
    if (!input) {
        throw std::runtime_error("cannot open checkpoint manifest");
    }
    Weights weights;
    for (std::string kind; input >> kind;) {
        if (kind == "shard") {
            std::string shard;
            if (!std::getline(input >> std::ws, shard)) {
                throw std::runtime_error("missing shard path");
            }
            auto [tensors, metadata] = mx::load_safetensors(shard, mx::Device::cpu);
            for (auto& [name, tensor] : tensors) {
                const auto trunk = std::string_view(name).starts_with(glm::trunk);
                const auto nextn = std::string_view(name).starts_with(glm_mtp::prefix);
                if ((trunk && !nextn) || std::string_view(name).starts_with("lm_head.")) {
                    if (!weights.tensors.emplace(name, std::move(tensor)).second) {
                        throw std::runtime_error("duplicate checkpoint tensor " + name);
                    }
                }
            }
        } else if (kind == "quant") {
            std::string name;
            int group, bits;
            if (!(input >> name >> group >> bits)) {
                throw std::runtime_error("invalid quantization entry");
            }
            if (name == "-") {
                weights.defaults = {group, bits};
            } else {
                weights.overrides.emplace(name, Quant{group, bits});
            }
        } else {
            throw std::runtime_error("invalid manifest entry " + kind);
        }
    }
    return weights;
}

Array values(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype = mx::bfloat16) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

glm::Cache seed_cache(int layer, int past) {
    glm::Cache cache(past + 16);
    const auto seed = 1300 + 8 * layer;
    if (glm::sparse(layer)) {
        cache.latent.append(values({past, glm::rank}, seed, 0.2f));
        cache.pools.append(values({past / glm::pool_width, glm::index_dim}, seed + 1, 0.2f));
        if (const int tail = past % glm::pool_width) {
            cache.keys_tail = values({tail, glm::index_dim}, seed + 2, 0.2f);
            cache.gate_tail = values({tail, glm::index_dim}, seed + 3, 0.2f);
        }
    } else {
        cache.conv = values({3, 3 * glm::heads * glm::kda_dim}, seed + 4, 0.2f);
        cache.recurrent = values({glm::heads, glm::kda_dim, glm::kda_dim}, seed + 5, 0.05f,
                                 mx::float32);
    }
    std::vector<Array> roots;
    glm::retain_cache(cache, roots, nullptr);
    mx::eval(std::move(roots));
    return cache;
}

void compare(const Array& actual, const Array& expected, const std::string& name) {
    if (!glm_g6::same_bits(actual, expected)) {
        throw std::runtime_error("bit mismatch: " + name);
    }
}

void compare(const std::optional<Array>& actual, const std::optional<Array>& expected,
             const std::string& name) {
    if (actual.has_value() != expected.has_value()) {
        throw std::runtime_error("presence mismatch: " + name);
    }
    if (actual) {
        compare(*actual, *expected, name);
    }
}

void compare_caches(std::span<const glm::Cache> actual, std::span<const glm::Cache> expected,
                    const char* stage) {
    for (int layer = 0; layer < glm::layers; ++layer) {
        const auto name = std::string(stage) + " layer " + std::to_string(layer);
        const auto& a = actual[layer];
        const auto& b = expected[layer];
        compare(a.conv, b.conv, name + " KDA conv");
        compare(a.recurrent, b.recurrent, name + " KDA recurrent");
        compare(a.keys_tail, b.keys_tail, name + " MLA keys tail");
        compare(a.gate_tail, b.gate_tail, name + " MLA gate tail");
        if (glm::sparse(layer)) {
            if (a.latent.size() != b.latent.size() || a.pools.size() != b.pools.size()) {
                throw std::runtime_error("length mismatch: " + name);
            }
            compare(a.latent.active(), b.latent.active(), name + " MLA latent");
            compare(a.pools.active(), b.pools.active(), name + " MLA pools");
        }
    }
}

constexpr uint32_t schedule_flags = 1 | 2 | 8 | 32 | 64 | glm_schedule::Decode::early_eval_flag;

std::pair<Array, Array> single(Weights& weights, glm::Parameters& params, std::span<glm::Cache> cache,
                               const Array& embedded) {
    glm_schedule::Decode schedule(schedule_flags, 8);
    std::optional<Array> raw;
    auto normed = glm::forward(weights, params, cache, embedded, &schedule, true, &raw);
    auto logits = weights.linear(normed, "lm_head");
    schedule.readout(logits, *raw);
    return {*raw, logits};
}

void parity(Weights& weights, glm::Parameters& params, int past) {
    std::vector<glm::Cache> reference, paired;
    for (int layer = 0; layer < glm::layers; ++layer) {
        // Independent backing buffers let both sides donate their caches.
        reference.push_back(seed_cache(layer, past));
        paired.push_back(seed_cache(layer, past));
    }
    auto inputs = values({3, glm::hidden}, 1200, 0.1f);
    mx::eval(inputs);
    auto [raw0, logits0] = single(weights, params, reference, glm::row_slice(inputs, 0, 1));
    glm_mtp::TrunkMark reference_first, pair_first;
    for (int layer = 0; layer < glm::layers; ++layer) {
        reference_first[layer] = transaction::capture(reference[layer]);
    }
    auto [raw1, logits1] = single(weights, params, reference, glm::row_slice(inputs, 1, 2));

    glm_schedule::Decode schedule(schedule_flags, 8);
    const auto hc_sites_before = glm_hc_decode::counts.sites_by_width[2];
    const auto kda_before = glm_kda_decode::counts.temporal_pairs;
    auto pair = glm_mtp::trunk_pair(weights, params, paired, glm::row_slice(inputs, 0, 2),
                                    schedule, pair_first);
    schedule.readout(pair.raw, pair.scores);
    const auto hc_sites = glm_hc_decode::counts.sites_by_width[2] - hc_sites_before;
    if (hc_sites != 2 * glm::layers) {
        throw std::runtime_error("GLM pair did not exercise all fused HC sites");
    }
    const auto kda_pairs = glm_kda_decode::counts.temporal_pairs - kda_before;
    if (kda_pairs == 0) {
        throw std::runtime_error("GLM pair did not exercise the temporal KDA kernel");
    }
    compare(glm::row_slice(pair.raw, 0, 1), raw0, "raw row 0");
    compare(glm::row_slice(pair.raw, 1, 2), raw1, "raw row 1");
    compare(glm::row_slice(pair.scores, 0, 1), logits0, "logits row 0");
    compare(glm::row_slice(pair.scores, 1, 2), logits1, "logits row 1");
    compare_caches(paired, reference, "accepted pair");

    for (int layer = 0; layer < glm::layers; ++layer) {
        transaction::restore(reference[layer], reference_first[layer]);
        transaction::restore(paired[layer], pair_first[layer]);
    }
    compare_caches(paired, reference, "rejected draft");
    // HC has no persistent cache. The alternate token verifies the restored
    // recurrent and attention state through every HC site in a new forward pass.
    auto alternate = glm::row_slice(inputs, 2, 3);
    auto [expected_raw, expected_scores] = single(weights, params, reference, alternate);
    auto [actual_raw, actual_scores] = single(weights, params, paired, alternate);
    compare(actual_raw, expected_raw, "post-rollback raw");
    compare(actual_scores, expected_scores, "post-rollback logits");
    compare_caches(paired, reference, "after replacement token");

    std::printf("past=%d hc_sites=%llu kda_pairs=%llu raw/logits/accepted/rejected/replacement 0 ULP\n",
                past, static_cast<unsigned long long>(hc_sites),
                static_cast<unsigned long long>(kda_pairs));
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: native_glm_mtp_pair CHECKPOINT_MANIFEST\n";
        return 2;
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        auto weights = load_weights(argv[1]);
        // Exercise the load-time probes before setting the per-decode configuration.
        glm_mtp::prewarm_pair(weights);
        mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        precision::Scope scope(precision::testing::context_from_env());
        glm::Parameters params;
        for (const int past : {65, 2047, 2050, 2051, 197774}) {
            parity(weights, params, past);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
