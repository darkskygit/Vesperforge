// GLM-5.3 single-sequence prefill parity with deterministic trunk weights.
#define main glm_batch_mtp_test_main
#include "native_glm_batch_mtp.cpp"
#undef main

namespace {

// The first four layers cover both attention and both feed-forward paths.
constexpr int trunk_layers = 4;

struct PrefillResult {
    Array seed;
    std::optional<Array> raw;
    std::vector<glm::Cache> cache;
};

PrefillResult run_prefill(SyntheticModel& model, const Array& embedded, bool chain, bool raw) {
    setenv("VESPERFORGE_GLM_HC_PREFILL_CHAIN", chain ? "1" : "0", 1);
    const int rows = embedded.shape(0);
    const auto before_chain = glm_hc_prefill::counts.chain;
    const auto before_sync = glm_schedule::counts.layer_sync;
    const auto before_async = glm_schedule::counts.layer_async;
    std::vector<glm::Cache> cache(trunk_layers, glm::Cache(rows));
    std::optional<Array> hidden;
    auto seed = glm::forward<trunk_layers>(model.weights, model.trunk, cache, embedded, nullptr, false,
                                          raw ? &hidden : nullptr);
    if (hidden) mx::eval(*hidden);
    mx::eval(seed);
    mx::synchronize();

    const auto expected_chain = chain && rows >= glm_hc_prefill::chain_min_rows
        ? 2 * trunk_layers - 1 : 0;
    check(glm_hc_prefill::counts.chain - before_chain == static_cast<uint64_t>(expected_chain),
          "unexpected chain site count for " + std::to_string(rows) + " rows");
    check(glm_schedule::counts.layer_sync - before_sync == 1 &&
          glm_schedule::counts.layer_async - before_async == 1, "paired prefill submission counts");
    check(hidden.has_value() == raw, "raw hidden output presence");
    return {std::move(seed), std::move(hidden), std::move(cache)};
}

void compare_caches(const PrefillResult& expected, const PrefillResult& actual) {
    for (int i = 0; i < trunk_layers; ++i) {
        const auto& a = expected.cache[i];
        const auto& b = actual.cache[i];
        const auto tag = "prefill cache layer " + std::to_string(i);
        check(a.latent.size() == b.latent.size() && a.pools.size() == b.pools.size(), tag);
        if (a.latent.size()) compare_bits(a.latent.active(), b.latent.active(), tag + " latent");
        if (a.pools.size()) compare_bits(a.pools.active(), b.pools.active(), tag + " pools");
        compare_opt_bits(a.conv, b.conv, tag + " conv");
        compare_opt_bits(a.recurrent, b.recurrent, tag + " recurrent");
        compare_opt_bits(a.keys_tail, b.keys_tail, tag + " key tail");
        compare_opt_bits(a.gate_tail, b.gate_tail, tag + " gate tail");
    }
}

void test_forward() {
    auto model = build_synthetic_model();
    model.trunk.pair_prefill_layers = true;
    model.trunk.sort_prefill = true;
    const auto first_runs = glm::prewarm_counts.runs;
    const auto first_failures = glm::prewarm_counts.failures;
    glm::prewarm_decode_done() = false;
    setenv("VESPERFORGE_GLM_DECODE_PREWARM", "1", 1);
    for (int rows : {glm_hc_prefill::chain_min_rows - 1, glm_hc_prefill::chain_min_rows, 4096}) {
        auto embedded = random_bf16({rows, glm::hidden}, 179 + rows, 0.04f);
        if (rows == 4096) {
            auto flat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(embedded)});
            mx::eval(flat);
            embedded = mx::reshape(mx::slice(flat, {2}, {2 + rows * glm::hidden}), embedded.shape());
        }
        mx::eval(embedded);
        if (rows == 4096) {
            check(embedded.offset() == 4 &&
                  reinterpret_cast<uintptr_t>(embedded.data<uint8_t>()) % 16 == 4,
                  "expected a 4-byte offset embedding view");
        }

        const auto control = run_prefill(model, embedded, false, true);
        for (bool raw : {false, true}) {
            const auto chained = run_prefill(model, embedded, true, raw);
            compare_bits(chained.seed, control.seed, "prefill seed");
            if (raw) compare_bits(*chained.raw, *control.raw, "prefill raw hidden");
            compare_caches(control, chained);
        }
        check(glm::prewarm_counts.runs == first_runs + 1 &&
              glm::prewarm_counts.failures == first_failures, "forward prewarm must run once");
        std::printf("PASS forward rows=%d paired=1 raw_hidden=0/1 seed/raw/cache 0 ULP\n", rows);
    }
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        test_forward();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
}
