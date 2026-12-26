// GLM prefill hyper-connection tail readout and fallback checks.
#define main glm_cohort_prefill_test_main
#include "native_glm_cohort_prefill.cpp"
#undef main

namespace {

void test_tail_isolation() {
    using namespace glm53;
    const int rows = glm_hc_prefill::chain_min_rows;
    auto f = hc_fixture(2);
    auto x = random_array({rows, streams, hidden}, 307);
    auto flat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(x)});
    mx::eval(flat);
    x = mx::reshape(mx::slice(flat, {2}, {2 + rows * streams * hidden}), x.shape());
    mx::eval(x);
    check(x.offset() == 4 && reinterpret_cast<uintptr_t>(x.data<uint8_t>()) % 16 == 4,
          "expected a 4-byte offset residual view");

    const auto branch = [](const Array& h) { return h * Array(0.75f, mx::bfloat16); };
    const auto run = [&](const Array& input) {
        PrefillHidden carry{input};
        hyper_prefill_carry(f.w, "hc0_", carry, f.norm, branch);
        hyper_prefill_carry(f.w, "hc1_", carry, f.norm, branch);
        check(carry.pending.has_value(), "the tail check must exercise chained readout");
        const auto tail = carry.last_row();
        return std::pair{tail, carry.value()};
    };
    auto special = mx::astype(Array({std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity()}), mx::bfloat16);
    auto dirty = mx::slice_update(x, mx::reshape(special, {1, 1, 2}), {rows - 2, 0, 0},
                                  {rows - 1, 1, 2});
    const auto [clean_tail, clean_full] = run(x);
    const auto [dirty_tail, dirty_full] = run(dirty);
    const auto last = [&](const Array& a) {
        return mx::slice(a, {rows - 1, 0, 0}, {rows, streams, hidden});
    };
    check(count_differences(clean_tail, last(clean_full)) == 0 &&
          count_differences(dirty_tail, last(dirty_full)) == 0, "tail and full expand differ");
    check(!mx::all(mx::isfinite(dirty_full)).item<bool>() &&
          mx::all(mx::isfinite(dirty_tail)).item<bool>() &&
          count_differences(clean_tail, dirty_tail) == 0, "special values crossed a row boundary");
    check(count_differences(mx::slice(clean_full, {0, 0, 0}, {rows - 2, streams, hidden}),
                            mx::slice(dirty_full, {0, 0, 0}, {rows - 2, streams, hidden})) == 0,
          "special values changed earlier rows");
    std::cout << "PASS HC offset=4 and qNaN/Inf row isolation (0 ULP)\n";
}

void test_cpu_fallback() {
    using namespace glm53;
    mx::StreamContext cpu(mx::Device::cpu);
    auto f = hc_fixture(1);
    const auto x = random_array({glm_hc_prefill::chain_min_rows, streams, hidden}, 309);
    const auto branch = [](const Array& h) { return h * Array(0.75f, mx::bfloat16); };
    const auto before = glm_hc_prefill::counts;
    PrefillHidden carry{x};
    hyper_prefill_carry(f.w, "hc0_", carry, f.norm, branch);
    const auto control = hyper(f.w, "hc0_", x, f.norm, nullptr, branch);
    check(!carry.pending && count_differences(carry.value(), control) == 0 &&
          glm_hc_prefill::counts.calls == before.calls &&
          glm_hc_prefill::counts.chain == before.chain, "CPU must use the stock HC route");
    std::cout << "PASS HC CPU fallback (0 ULP)\n";
}

} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        setenv("VESPERFORGE_GLM_HC_PREFILL_CHAIN", "1", 1);
        test_hc();
        test_tail_isolation();
        test_cpu_fallback();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAILED: %s\n", error.what());
        return 1;
    }
}
