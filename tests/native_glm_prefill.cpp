#include "glm_cohort_prefill.hpp"
#include "glm_q8_prefill_qmm.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Run>
double median_ms(Run run) {
    std::vector<double> times;
    for (int i = -2; i < 9; ++i) {
        const auto start = Clock::now();
        run();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array selector_test_scores(int rows, int pools, int past, bool ties) {
    namespace sel = glm_prefill_select;
    auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    auto pool = mx::arange(pools, mx::int32);
    auto visible = pool < mx::expand_dims(mx::floor_divide(end, Array(sel::width)), 1);
    auto data = ties ? mx::zeros({rows, pools}, mx::bfloat16) :
        mx::astype(mx::random::uniform(-20.f, 3.f, {rows, pools}, mx::float32,
                                      mx::random::key(19)), mx::bfloat16);
    return mx::where(visible, data, Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
}

void test_selector() {
    namespace sel = glm_prefill_select;
    check(sel::probe(), "B1 selector live probe disagrees with stock");
    for (const auto& shape : {std::array{8, 512, 0}, std::array{8, 512, 2043},
                              std::array{8, 40000, 159990}, std::array{8, 65536, 262136},
                              std::array{2048, 512, 0}, std::array{1024, 50000, 198976}}) {
        const auto [rows, pools, past] = shape;
        for (bool ties : {false, true}) {
            auto data = selector_test_scores(rows, pools, past, ties);
            mx::eval(data);
            const int context = past + rows;
            auto candidate = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
            check(candidate.has_value(), "B1 selector rejected a supported shape");
            auto ref = sel::stock(data, past, context);
            auto differences = mx::sum(mx::astype(*candidate != ref, mx::int32)).item<int>();
            std::cout << "B1 rows=" << rows << " pools=" << pools << " ties=" << ties
                      << " differences=" << differences;
            if (pools == 50000) {
                const double stock_ms = median_ms([&] { mx::eval(sel::stock(data, past, context)); });
                const double fast_ms = median_ms([&] { mx::eval(sel::radix(data, past, context)); });
                std::cout << " stock_ms=" << stock_ms << " radix_ms=" << fast_ms;
            }
            std::cout << std::endl;
            check(differences == 0, "B1 selected token indices differ");
        }
    }
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto data = selector_test_scores(8, 512, 2048, false);
    check(!sel::try_select(data, 2048, 8, 512, 4, 512, 2056), "B1 opt-out ignored");
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
}
Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
}

void test_selector_entry() {
    using namespace glm53;
    constexpr int rows = 1024, pools = 50000;
    constexpr int context = pools * pool_width, past = context - rows;
    auto query = random_array({rows, index_heads, index_dim}, 1);
    auto weights = random_array({rows, index_heads}, 2);
    auto bank = random_array({pools, index_dim}, 3);
    mx::eval(query, weights, bank);
    const auto run = [&] { return select_long_nax(query, weights, bank, past, context); };
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto expected = run();
    mx::eval(expected);
    const double stock_ms = median_ms([&] { mx::eval(run()); });
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
    auto actual = run();
    const int differences = count_differences(actual, expected);
    const double fast_ms = median_ms([&] { mx::eval(run()); });
    std::cout << "B1 select_long_nax rows=" << rows << " pools=" << pools
              << " differences=" << differences << " stock_ms=" << stock_ms
              << " radix_ms=" << fast_ms << std::endl;
    check(differences == 0, "B1 select_long_nax entry changed");
}

void test_pipeline() {
    constexpr int layers = 45;
    auto seed = random_array({512, 512}, 20);
    auto weight = random_array({512, 512}, 21, mx::bfloat16, 0.03f);
    mx::eval(seed, weight);
    const auto run = [&](bool rolling) {
        glm53::cohort::LayerPipeline pipeline(true, rolling, 2);
        auto x = seed;
        std::vector<Array> caches;
        caches.reserve(layers + 1);
        for (int i = 0; i < layers; ++i) {
            x = mx::tanh(mx::matmul(x, weight) + seed);
            auto cache = mx::sum(mx::astype(x, mx::float32), 1);
            caches.push_back(cache);
            pipeline.roots().push_back(cache);
            pipeline.roots().push_back(x);
            pipeline.submit(i, i + 1 == layers);
        }
        pipeline.finish();
        caches.push_back(x);
        return caches;
    };
    glm_schedule::counts = {};
    auto expected = run(false);
    const auto paired = glm_schedule::counts;
    glm_schedule::counts = {};
    auto actual = run(true);
    const auto rolling = glm_schedule::counts;
    check(paired.layer_async == 22 && paired.layer_sync == 23 &&
          rolling.layer_async == 45 && rolling.layer_sync == 45, "B2 wrong submission/drain count");
    int differences = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        differences += count_differences(actual[i], expected[i]);
    }
    const double stock_ms = median_ms([&] { run(false); });
    const double fast_ms = median_ms([&] { run(true); });
    std::cout << "B2 synthetic 45 layers differences=" << differences
              << " paired_ms=" << stock_ms << " rolling_ms=" << fast_ms << std::endl;
    check(differences == 0, "B2 output or cache root changed");
}

void test_kda() {
    using namespace glm_kda_prefill;
    constexpr int rows = 1024;
    const std::array<Array, 3> qkv{
        random_array({rows, width}, 31), random_array({rows, width}, 32),
        random_array({rows, width}, 33),
    };
    const auto forget = random_array({rows, width}, 34);
    const auto beta = random_array({rows, heads}, 35);
    const auto gate = random_array({rows, width}, 36);
    const auto weight = random_array({channels, 4, 1}, 37);
    const auto a_log = random_array({heads}, 38);
    const auto dt_bias = random_array({width}, 39);
    const auto norm = random_array({dim}, 40);
    const auto history = random_array({3, channels}, 41);
    const auto recurrent = random_array({heads, dim, dim}, 42, mx::float32, 0.01f);
    mx::eval(qkv[0], qkv[1], qkv[2], forget, beta, gate, weight, a_log, dt_bias, norm, history, recurrent);
    glm53::Parameters params;
    params.kda_prefill_prework = true;
    auto live = [&](const Array& combined, const Array& forget_rows, const Array& beta_rows,
                    const Array& gate_rows, const Array& state,
                    const std::optional<Array>& initial) {
        return glm53::kda_stock(params, {combined, forget_rows, beta_rows, gate_rows}, state,
                                weight, a_log, dt_bias, norm, initial, mx::bfloat16, nullptr);
    };
    const auto& execution = plan(weight, a_log, dt_bias, norm, live);
    check(execution.enabled && execution.split_prework, "B3 live KDA probe failed");
    for (const auto& lanes : {std::vector<Lane>{{history, recurrent, 0, rows}},
                             std::vector<Lane>{{history, recurrent, 0, 260}, {{}, {}, 260, 251},
                                               {{}, recurrent, 511, 257}, {history, {}, 768, 256}}}) {
        auto stock = [&] {
            auto packed = mx::concatenate({qkv[0], qkv[1], qkv[2]}, 1);
            return advance(packed, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto split = [&] {
            return run_cohort_qkv(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto evaluate = [](const Advanced& a) {
            std::vector<Array> roots{a.mixed};
            roots.insert(roots.end(), a.conv.begin(), a.conv.end());
            roots.insert(roots.end(), a.recurrent.begin(), a.recurrent.end());
            mx::eval(roots);
        };
        auto expected = stock();
        auto actual = split();
        int differences = count_differences(actual.mixed, expected.mixed);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            differences += count_differences(actual.conv[i], expected.conv[i]);
            differences += count_differences(actual.recurrent[i], expected.recurrent[i]);
        }
        const double stock_ms = median_ms([&] { evaluate(stock()); });
        const double fast_ms = median_ms([&] { evaluate(split()); });
        std::cout << "B3 rows=" << rows << " lanes=" << lanes.size() << " differences=" << differences
                  << " packed_ms=" << stock_ms << " split_ms=" << fast_ms << std::endl;
        check(differences == 0, "B3 output, convolution tail or recurrent cache changed");
    }
}

void test_hc() {
    using namespace glm_hc_prefill;
    Weights weights;
    const std::string prefix = "hc_";
    const auto fn = random_array({mixes, width}, 61, mx::float32, 0.03f);
    const auto norm = random_array({hidden}, 63, mx::bfloat16, 0.1f) + Array(1.f, mx::bfloat16);
    weights.tensors.emplace(prefix + "fn", fn);
    weights.tensors.emplace(prefix + "scale", mx::ones({3}, mx::float32));
    weights.tensors.emplace(prefix + "base", random_array({mixes}, 64, mx::float32, 0.03f));
    mx::eval(fn, norm, weights.get(prefix + "scale"), weights.get(prefix + "base"));
    for (int rows : {67, 1024, 2048, 4096}) {
        auto residual = random_array({rows, streams, hidden}, 62);
        mx::eval(residual);
        const auto baseline = [&] {
            auto x = mx::reshape(mx::astype(residual, mx::float32), {rows, width});
            return mx::matmul(mx::fast::rms_norm(x, std::nullopt, glm53::eps), mx::transpose(fn));
        };
        const auto stock = [&] { return mx::matmul(normalize(residual, glm53::eps), mx::transpose(fn)); };
        const auto tree = [&] { return stock_tree_scores(residual, fn, glm53::eps); };
        const auto invariant = [&] { return fixed_tree_scores(residual, fn, glm53::eps); };
        auto expected = baseline();
        mx::eval(expected);
        const int tree_diff = count_differences(tree(), expected);
        const int invariant_diff = count_differences(invariant(), expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tree_ms = median_ms([&] { mx::eval(tree()); });
        const double invariant_ms = median_ms([&] { mx::eval(invariant()); });
        std::cout << "B4 rows=" << rows << " partitions=" << stock_tree_partitions(rows)
                  << " tree_differences=" << tree_diff << " invariant_differences=" << invariant_diff
                  << " stock_ms=" << stock_ms << " tree_ms=" << tree_ms
                  << " invariant_ms=" << invariant_ms << std::endl;
        check(tree_diff == 0, "B4 exact FP32 mix scores changed");
        // Check the normal HC entry, including collapse and expansion.
        if (rows == 67) {
            auto before = glm53::prepare_hyper(weights, prefix, residual, norm, nullptr);
            auto expected_output = glm53::finish_hyper(before, before.branch, norm, nullptr);
            const auto output = glm53::hyper(weights, prefix, residual, norm, nullptr,
                                              [](const Array& x) { return x; });
            const int differences = count_differences(output, expected_output);
            std::cout << "B4 hyper entry tree_calls=" << counts.stock_tree
                      << " output_differences=" << differences << std::endl;
            check(counts.stock_tree > 0 && differences == 0, "B4 Auto HC route failed");
        }
    }
}

struct Q8Errors {
    int differences = 0;
    int beyond_one_ulp = 0;
    int sign_flips = 0;
    int max_ulp = 0;
    float max_abs_at_max_ulp = 0;
    float worst_stock = 0;
    float worst_tile = 0;
    float max_abs_err = 0;
    float max_rel_err = 0;
    std::size_t worst = 0;
};

Q8Errors q8_errors(const Array& actual, const Array& expected) {
    auto actual_bits = mx::view(actual, mx::uint16);
    auto expected_bits = mx::view(expected, mx::uint16);
    mx::eval(actual_bits, expected_bits);
    const auto* a = actual_bits.data<uint16_t>();
    const auto* b = expected_bits.data<uint16_t>();
    Q8Errors errors;
    const auto ordered = [](uint16_t value) {
        const int magnitude = value & 0x7fff;
        return value & 0x8000 ? -magnitude : magnitude;
    };
    const auto as_float = [](uint16_t value) { return std::bit_cast<float>(uint32_t(value) << 16); };
    for (std::size_t i = 0; i < actual_bits.size(); ++i) {
        if (a[i] == b[i]) continue;
        const float candidate = as_float(a[i]), reference = as_float(b[i]);
        const auto ulp = std::abs(ordered(a[i]) - ordered(b[i]));
        const auto absolute = std::abs(candidate - reference);
        ++errors.differences;
        errors.sign_flips += (candidate < 0 && reference > 0) || (candidate > 0 && reference < 0);
        errors.beyond_one_ulp += ulp > 1;
        if (ulp > errors.max_ulp) {
            errors.max_ulp = ulp;
            errors.worst = i;
            errors.max_abs_at_max_ulp = absolute;
            errors.worst_stock = reference;
            errors.worst_tile = candidate;
        }
        errors.max_abs_err = std::max(errors.max_abs_err, absolute);
        if (reference != 0) {
            errors.max_rel_err = std::max(errors.max_rel_err, absolute / std::abs(reference));
        } else if (candidate != 0) {
            errors.max_rel_err = std::numeric_limits<float>::infinity();
        }
    }
    return errors;
}

void test_q8() {
    using namespace glm_q8_prefill_qmm;
    check(available(), "B5 Q8 layout/launch live probe failed");
    for (const auto& shape : {std::array{4096, 4096, 8192}, std::array{4096, 8192, 4096},
                              std::array{4096, 4096, 2048}, std::array{4096, 2048, 4096},
                              std::array{133, 2048, 192}}) {
        const auto [rows, k, n] = shape;
        const auto x = random_array({rows, k}, 51);
        auto weights = mx::quantize(random_array({n, k}, 52, mx::bfloat16, 0.015f), group_size, bits);
        mx::eval(x, weights[0], weights[1], weights[2]);
        Weights fixture;
        fixture.defaults = {group_size, bits};
        fixture.tensors.emplace("q8.weight", weights[0]);
        fixture.tensors.emplace("q8.scales", weights[1]);
        fixture.tensors.emplace("q8.biases", weights[2]);
        auto routed = [&] {
            return glm53::cohort::linear_q8_or_stock(fixture, x, "q8", requested());
        };
        unsetenv("VESPERFORGE_GLM_NAX_Q8_PREFILL");
        auto expected = routed();
        auto stock = [&] { return mx::quantized_matmul(x, weights[0], weights[1], weights[2],
                                                      true, group_size, bits); };
        check(count_differences(expected, stock()) == 0, "B5 default route differs from stock");
        setenv("VESPERFORGE_GLM_NAX_Q8_PREFILL", "1", 1);
        auto actual = routed();
        check(count_differences(actual, run(x, weights[0], weights[1], weights[2])) == 0,
              "B5 opted-in route differs from Q8 tile");
        const auto errors = q8_errors(actual, expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tile_ms = median_ms([&] { mx::eval(routed()); });
        // Independent FP64 dot at the largest ULP outlier, on the same BF16
        // activation and BF16-rounded dequantization used by both tiles.
        const int m = errors.worst / n, j = errors.worst % n;
        auto input_row = mx::astype(mx::slice(x, {m, 0}, {m + 1, k}), mx::float32);
        auto packed_row = mx::slice(weights[0], {j, 0}, {j + 1, k / 4});
        auto scale_row = mx::slice(weights[1], {j, 0}, {j + 1, k / group_size});
        auto bias_row = mx::slice(weights[2], {j, 0}, {j + 1, k / group_size});
        auto decoded = mx::astype(mx::dequantize(packed_row, scale_row, bias_row, group_size, bits),
                                  mx::float32);
        mx::eval(input_row, decoded);
        double exact = 0.;
        for (int i = 0; i < k; ++i) {
            exact += double(input_row.data<float>()[i]) * decoded.data<float>()[i];
        }
        std::cout << "B5 M=" << rows << " K=" << k << " N=" << n << " differences=" << errors.differences
                  << " total=" << actual.size() << " max_ulp=" << errors.max_ulp
                  << " beyond_one_ulp=" << errors.beyond_one_ulp << " sign_flips=" << errors.sign_flips
                  << std::scientific << std::setprecision(6)
                  << " max_rel_err=" << errors.max_rel_err << " max_abs_err=" << errors.max_abs_err
                  << " max_abs_at_max_ulp=" << errors.max_abs_at_max_ulp
                  << " worst_stock=" << errors.worst_stock << " worst_tile=" << errors.worst_tile
                  << " worst_fp64=" << exact << std::fixed << std::setprecision(3)
                  << " stock_ms=" << stock_ms << " tile_ms=" << tile_ms << std::endl;
        unsetenv("VESPERFORGE_GLM_NAX_Q8_PREFILL");
    }
}
} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3)
              << "MLX version=" << mx::version() << " stock_nax=" << mx::metal::is_nax_available()
              << std::endl;
    for (const auto& [name, test] : {std::pair{"B1 scores", &test_selector},
                                    std::pair{"B1 NAX entry", &test_selector_entry},
                                    std::pair{"B2", &test_pipeline}, std::pair{"B3", &test_kda},
                                    std::pair{"B4", &test_hc}, std::pair{"B5", &test_q8}}) {
        mx::reset_peak_memory();
        test();
        mx::synchronize();
        std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
    }
}
