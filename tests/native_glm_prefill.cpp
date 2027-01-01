#include "glm_cohort_prefill.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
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

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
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
        auto expected = baseline();
        mx::eval(expected);
        const int tree_diff = count_differences(tree(), expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tree_ms = median_ms([&] { mx::eval(tree()); });
        std::cout << "B4 rows=" << rows << " partitions=" << stock_tree_partitions(rows)
                  << " tree_differences=" << tree_diff
                  << " stock_ms=" << stock_ms << " tree_ms=" << tree_ms << std::endl;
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

void test_linked_mlx_version() {
    check(std::string_view(mx::version()) == "0.32.5",
          "MLX version changed. Revalidate the GLM hyperconnection NAX path.");
}

} // namespace

int main() {
    test_linked_mlx_version();
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3)
              << "MLX version=" << mx::version() << " stock_nax=" << mx::metal::is_nax_available()
              << std::endl;
    for (const auto& [name, test] : {std::pair{"B2", &test_pipeline}, std::pair{"B3", &test_kda},
                                     std::pair{"B4", &test_hc}}) {
        mx::reset_peak_memory();
        test();
        mx::synchronize();
        std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
    }
}
