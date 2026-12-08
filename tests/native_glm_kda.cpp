// Metal 0-ULP tests for GLM KDA. Pass --bench for interleaved A/B timings.
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_kda.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_kda

#include "glm_batch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace decode = vf::glm_kda_decode;
namespace prefill = vf::glm_kda_prefill;
using vf::Array;

int failures = 0;
bool bench = false;

void check(bool ok, const char* description) {
    if (!ok) {
        std::printf("FAIL %s\n", description);
        ++failures;
    }
}

Array normal(mx::Shape shape, int seed, float scale = 1.f, mx::Dtype dtype = mx::bfloat16) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), dtype);
}

int differences(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) return -1;
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, bits), mx::view(b, bits)), mx::int32))
        .item<int>();
}

template<class Stock, class Fused>
void benchmark(Stock stock, Fused fused) {
    if (!bench) return;
    using Clock = std::chrono::steady_clock;
    auto time = [](auto& run) {
        const auto start = Clock::now();
        run();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    std::array<double, 9> baseline{}, candidate{};
    stock();
    fused();
    for (size_t i = 0; i < baseline.size(); ++i) {
        if (i % 2 == 0) {
            baseline[i] = time(stock);
            candidate[i] = time(fused);
        } else {
            candidate[i] = time(fused);
            baseline[i] = time(stock);
        }
    }
    std::sort(baseline.begin(), baseline.end());
    std::sort(candidate.begin(), candidate.end());
    const auto ref = baseline[baseline.size() / 2], fast = candidate[candidate.size() / 2];
    std::printf(" stock_ms=%.3f fused_ms=%.3f delta_pct=%+.2f", ref, fast, 100 * (fast / ref - 1));
}

// Random packed affine G64 tensors with the shapes and bit widths of each
// checkpoint signature. Stock is one mlx::quantized_matmul per lane/projection.
void test_decode(const char* label, const std::array<int, 9>& bits) {
    const std::string prefix = glm::layer_name(0) + ".self_attn.";
    constexpr std::array names{"q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj",
                               "b_proj", "f_b_proj", "g_b_proj", "o_proj"};
    constexpr int h = decode::hidden, w = decode::width, d = decode::dim, hd = decode::heads;
    const std::array out{w, w, w, d, d, hd, w, w, h};
    const std::array in{h, h, h, h, h, h, d, d, w};
    vf::Weights weights;
    for (size_t i = 0; i < names.size(); ++i) {
        const auto name = prefix + names[i];
        auto packed = mx::random::bits({out[i], in[i] * bits[i] / 32}, 4, mx::random::key(10 + i));
        auto scales = mx::astype(mx::random::uniform(
            Array(0.02f / (1 << bits[i])), Array(0.08f / (1 << bits[i])),
            {out[i], in[i] / 64}, mx::float32, mx::random::key(20 + i)), mx::bfloat16);
        auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits[i]) - 1)),
                                 mx::bfloat16);
        mx::eval(packed, scales, biases);
        weights.tensors.emplace(name + ".weight", packed);
        weights.tensors.emplace(name + ".scales", scales);
        weights.tensors.emplace(name + ".biases", biases);
        weights.overrides.emplace(name, vf::Quant{64, bits[i]});
    }
    int seed = 30;
    for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        weights.tensors.emplace(prefix + conv + ".weight", normal({w, 1, 4}, seed++, 0.5f));
    }
    weights.tensors.emplace(prefix + "A_log", normal({hd}, 33, 0.5f, mx::float32));
    weights.tensors.emplace(prefix + "dt_bias", normal({w}, 34, 0.5f, mx::float32));
    weights.tensors.emplace(prefix + "o_norm.weight", normal({d}, 35, 0.5f));
    for (const auto& [name, data] : weights.tensors) mx::eval(data);

    glm::Parameters params;
    const auto& conv_weight = glm::kda_conv_weight(weights, params, 0, prefix);
    mx::eval(conv_weight);
    const vf::glm_schedule::Decode schedule(8 | 32 | 64, 8);
    const auto probes = decode::counts.probes;
    for (int lanes : {1, 2, 3, 4}) {
        auto x = normal({lanes, h}, 100 + lanes);
        std::vector<glm::Cache> initial(lanes);
        for (int lane = 0; lane < lanes; ++lane) {
            initial[lane].conv = normal({3, decode::channels}, 200 + lane);
            initial[lane].recurrent = normal({hd, d, d}, 210 + lane, 0.05f, mx::float32);
            mx::eval(*initial[lane].conv, *initial[lane].recurrent);
        }
        mx::eval(x);
        auto stock = [&] {
            auto caches = initial;
            std::vector<Array> outputs;
            for (int lane = 0; lane < lanes; ++lane) {
                outputs.push_back(glm::kda(weights, params, 0, glm::row_slice(x, lane, lane + 1),
                                           caches[lane], &schedule));
            }
            return std::pair{mx::concatenate(outputs, 0), caches};
        };
        auto batch_entry = [&] {
            auto caches = initial;
            std::vector<std::span<glm::Cache>> spans;
            for (auto& cache : caches) spans.emplace_back(&cache, 1);
            auto output = lanes == 1 ? glm::kda(weights, params, 0, x, caches[0], &schedule)
                                     : glm::batch_kda(weights, params, 0, x, spans, schedule);
            return std::pair{output, caches};
        };
        auto evaluate = [](const auto& result) {
            std::vector<Array> roots{result.first};
            for (const auto& cache : result.second) {
                roots.push_back(*cache.conv);
                roots.push_back(*cache.recurrent);
            }
            mx::eval(roots);
        };
        auto reference = [&] {
            vf::precision::Context stock_context;
            stock_context.routing.glm_decode_kda_v2 = vf::precision::Override::disabled;
            const vf::precision::Scope scope(stock_context);
            return stock();
        };
        const auto expected = reference();
        const auto launches = decode::counts.layers;
        const auto actual = batch_entry();
        check(decode::counts.layers == launches + 1, "decode must dispatch the fused path");
        check(decode::counts.probes == probes + 1, "one independent probe per signature");
        evaluate(expected);
        evaluate(actual);
        const int output = differences(expected.first, actual.first);
        int conv = 0, state = 0;
        for (int lane = 0; lane < lanes; ++lane) {
            conv += differences(*expected.second[lane].conv, *actual.second[lane].conv);
            state += differences(*expected.second[lane].recurrent, *actual.second[lane].recurrent);
        }
        std::printf("decode %s W=%d output_diff=%d conv_diff=%d state_diff=%d",
                    label, lanes, output, conv, state);
        if (decode::counts.layers == launches + 1 && output == 0 && conv == 0 && state == 0) {
            benchmark([&] {
                vf::precision::Context stock_context;
                stock_context.routing.glm_decode_kda_v2 = vf::precision::Override::disabled;
                const vf::precision::Scope scope(stock_context);
                evaluate(batch_entry());
            }, [&] { evaluate(batch_entry()); });
        }
        std::puts("");
        check(output == 0 && conv == 0 && state == 0, "decode is bitwise equal to singleton stock KDA");
    }
}

void test_prefill_entry() {
    using namespace prefill;
    constexpr int steps = 77;
    auto qkv = normal({steps, channels}, 351);
    auto forget = normal({steps, width}, 352);
    auto beta = normal({steps, heads}, 353);
    auto gate = normal({steps, width}, 354);
    auto weight = normal({channels, 4, 1}, 355);
    auto a_log = normal({heads}, 356, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 357, 0.5f, mx::float32);
    auto norm = normal({dim}, 358);
    mx::eval(qkv, forget, beta, gate, weight, a_log, dt_bias, norm);
    glm::Parameters params;
    params.kda_prefill_prework = true;
    auto reference = [&](const Array& combined, const Array& a, const Array& b, const Array& g,
                         const Array& history, const std::optional<Array>& initial) {
        return glm::kda_stock(params, {combined, a, b, g}, history, weight, a_log, dt_bias,
                              norm, initial, mx::bfloat16, nullptr);
    };
    const auto& execution = plan(weight, a_log, dt_bias, norm, reference);
    check(execution.enabled && execution.scan == Scan::percore, "prefill live probe selects percore");
    const std::array<Lane, 1> lanes{Lane{{}, {}, 0, steps}};
    auto run = [&] { return advance(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution); };
    auto fast = run();
    setenv("VESPERFORGE_GLM_KDA_PERCORE", "0", 1);
    auto stock = run();
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE");
    const int output = differences(fast.mixed, stock.mixed);
    const int conv = differences(fast.conv[0], stock.conv[0]);
    const int state = differences(fast.recurrent[0], stock.recurrent[0]);
    std::printf("prefill entry output_diff=%d conv_diff=%d state_diff=%d\n", output, conv, state);
    check(output == 0 && conv == 0 && state == 0, "prefill env fallback is bitwise equal");
}

void test_prefill(int batch, int steps) {
    using namespace prefill;
    const int rows = batch * steps;
    auto q = normal({rows, width}, 301, 0.01f);
    auto k = normal({rows, width}, 302, 0.1f);
    auto v = normal({rows, width}, 303);
    auto forget = normal({rows, width}, 304);
    auto beta = normal({rows, heads}, 305);
    auto a_log = normal({heads}, 306, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 307, 0.5f, mx::float32);
    auto state = normal({batch, heads, dim, dim}, 308, 0.05f, mx::float32);
    std::vector<Lane> lanes;
    for (int lane = 0; lane < batch; ++lane) lanes.push_back({{}, {}, lane * steps, steps});
    auto table = lane_table(lanes);
    mx::eval(q, k, v, forget, beta, a_log, dt_bias, state, table);
    const int groups = percore_groups();
    auto stock = [&] {
        auto [decay, beta_s] = lane_gates(forget, beta, a_log, dt_bias);
        return rows_recurrence(q, k, v, decay, beta_s, state, table, batch, 4);
    };
    auto fused = [&] {
        return percore_recurrence(q, k, v, forget, beta, a_log, dt_bias, state, table, batch, groups);
    };
    const auto [ref_y, ref_state] = stock();
    const auto [y, next] = fused();
    const int output = differences(y, ref_y), recurrent = differences(next, ref_state);
    std::printf("prefill B=%d T=%d groups=%d output_diff=%d state_diff=%d",
                batch, steps, groups, output, recurrent);
    if (output == 0 && recurrent == 0) {
        benchmark([&] { auto [y, s] = stock(); mx::eval(y, s); },
                  [&] { auto [y, s] = fused(); mx::eval(y, s); });
    }
    std::puts("");
    check(output == 0 && recurrent == 0, "prefill y and FP32 state are bitwise equal");
}
} // namespace

int main(int argc, char** argv) {
    bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::printf("MLX %s GPU cores=%d\n", mx::version(), prefill::gpu_core_count());
    test_decode("all-8", {8, 8, 8, 8, 8, 8, 8, 8, 8});
    test_decode("all-6", {6, 6, 6, 6, 6, 6, 6, 6, 6});
    test_decode("layer-20", {6, 8, 6, 8, 8, 8, 8, 8, 8});
    test_decode("all-4", {4, 4, 4, 4, 4, 4, 4, 4, 4});
    test_prefill_entry();
    test_prefill(1, 4096);
    test_prefill(4, 1024);
    test_prefill(1, 1025);
    return failures == 0 ? 0 : 1;
}
