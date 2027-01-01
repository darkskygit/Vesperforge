// Metal 0-ULP tests for GLM KDA. Pass --bench for interleaved A/B timings.
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_kda.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_kda

#include "glm_batch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace decode = vf::glm_kda_decode;
namespace prefill = vf::glm_kda_prefill;
using vf::Array;

int failures = 0;
bool bench = false;

struct ScopedDefaultDevice {
    mx::Device prev;
    explicit ScopedDefaultDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDefaultDevice() { mx::set_default_device(prev); }
};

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
    check(execution.fused_norm_gate, "prefill live probe enables fused norm_gate on CB=128");
    const std::array<Lane, 1> lanes{Lane{{}, {}, 0, steps}};
    auto run = [&] { return advance(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution); };
    const auto fused_before = counts.fused_gate_launches;
    auto fast = run();
    const auto fused_after = counts.fused_gate_launches;
    if (percore_groups(1, true) == heads) {
        check(fused_after == fused_before + 1, "prefill entry W=1 increments fused_gate_launches");
    }
    setenv("VESPERFORGE_GLM_KDA_FUSED_GATE", "0", 1);
    const auto gate_off_before = counts.fused_gate_launches;
    auto gate_off = run();
    const auto gate_off_after = counts.fused_gate_launches;
    unsetenv("VESPERFORGE_GLM_KDA_FUSED_GATE");
    check(gate_off_after == gate_off_before, "VESPERFORGE_GLM_KDA_FUSED_GATE=0 skips fused gate");

    setenv("VESPERFORGE_GLM_KDA_PERCORE", "0", 1);
    auto stock = run();
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE");
    const int output = differences(fast.mixed, stock.mixed);
    const int conv = differences(fast.conv[0], stock.conv[0]);
    const int state = differences(fast.recurrent[0], stock.recurrent[0]);
    const int gate_off_out = differences(fast.mixed, gate_off.mixed);
    const int gate_off_state = differences(fast.recurrent[0], gate_off.recurrent[0]);

    // W=2 always selects groups=64 (CB=128) on every GPU including >=60C.
    auto qkv2 = normal({2 * steps, channels}, 361);
    auto forget2 = normal({2 * steps, width}, 362);
    auto beta2 = normal({2 * steps, heads}, 363);
    auto gate2 = normal({2 * steps, width}, 364);
    mx::eval(qkv2, forget2, beta2, gate2);
    const std::array<Lane, 2> lanes2{Lane{{}, {}, 0, steps}, Lane{{}, {}, steps, steps}};
    auto run2 = [&] { return advance(qkv2, forget2, beta2, gate2, weight, a_log, dt_bias, norm, lanes2, execution); };
    const auto w2_before = counts.fused_gate_launches;
    auto w2_fast = run2();
    const bool w2_inc = counts.fused_gate_launches == w2_before + 1;
    setenv("VESPERFORGE_GLM_KDA_FUSED_GATE", "0", 1);
    const auto w2_off_before = counts.fused_gate_launches;
    auto w2_gate_off = run2();
    const bool w2_off_zero = counts.fused_gate_launches == w2_off_before;
    unsetenv("VESPERFORGE_GLM_KDA_FUSED_GATE");
    setenv("VESPERFORGE_GLM_KDA_PERCORE_NTG", "128", 1);
    const auto w2_ntg_before = counts.fused_gate_launches;
    auto w2_ntg128 = run2();
    const bool w2_ntg_zero = counts.fused_gate_launches == w2_ntg_before;
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE_NTG");
    const int w2_off_diff = differences(w2_fast.mixed, w2_gate_off.mixed) +
                            differences(w2_fast.recurrent[0], w2_gate_off.recurrent[0]) +
                            differences(w2_fast.recurrent[1], w2_gate_off.recurrent[1]);
    const int w2_ntg_diff = differences(w2_fast.mixed, w2_ntg128.mixed) +
                            differences(w2_fast.recurrent[0], w2_ntg128.recurrent[0]) +
                            differences(w2_fast.recurrent[1], w2_ntg128.recurrent[1]);

    std::printf("prefill entry output_diff=%d conv_diff=%d state_diff=%d gate_off_diff=(%d,%d) w2_diff=(%d,%d)\n",
                output, conv, state, gate_off_out, gate_off_state, w2_off_diff, w2_ntg_diff);
    check(output == 0 && conv == 0 && state == 0, "prefill env fallback is bitwise equal");
    check(gate_off_out == 0 && gate_off_state == 0, "fused gate env=0 fallback is bitwise equal");
    check(w2_inc && w2_off_zero && w2_ntg_zero && w2_off_diff == 0 && w2_ntg_diff == 0,
          "prefill entry W=2 fused counter and FUSED_GATE=0/NTG=128 fallbacks are 0-ULP");
}

void test_prefill_qnan_poison_and_isolated_specials() {
    using namespace prefill;
    // 1. Poison the GPU allocator pool with qNaN buffers before launching fused gate.
    {
        constexpr int flat = 256;
        auto qnan_bf16 = mx::full({flat, width}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        auto qnan_f32 = mx::full({4, heads, dim, dim}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
        mx::eval(qnan_bf16, qnan_f32);
        mx::synchronize();
    }
    constexpr int lanes_n = 3;
    constexpr int steps = 77;
    const int flat = lanes_n * steps;
    auto q = normal({flat, width}, 601, 0.01f);
    auto k = normal({flat, width}, 602, 0.1f);
    auto v = normal({flat, width}, 603);
    auto forget = normal({flat, width}, 604);
    auto beta = normal({flat, heads}, 605);
    auto gate = normal({flat, width}, 606);
    auto a_log = normal({heads}, 607, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 608, 0.5f, mx::float32);
    auto norm = normal({dim}, 609);
    auto state = normal({lanes_n, heads, dim, dim}, 610, 0.05f, mx::float32);
    // Isolate Inf and qNaN in lane 0, finite specials (true BF16 subnormal 0x0001 / -0.0 / +0.0) in lane 1,
    // and normal finite data in lane 2 so lane 0 NaNs cannot contaminate lanes 1..2.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float bf16_subnorm = std::ldexp(1.0f, -133);
    auto sub_tile = mx::full({steps / 3, width}, bf16_subnorm, mx::bfloat16);
    mx::eval(sub_tile);
    const uint16_t sub_bits = mx::slice(mx::view(sub_tile, mx::uint16), {0, 0}, {1, 1}).item<uint16_t>();
    check(sub_bits == 0x0001u, "BF16 subnormal tile is non-zero 0x0001");
    const float inf = std::numeric_limits<float>::infinity();
    auto lane0_v = mx::concatenate({
        mx::full({1, width}, inf, mx::bfloat16),
        mx::full({1, width}, -inf, mx::bfloat16),
        mx::full({steps - 2, width}, qnan, mx::bfloat16),
    }, 0);
    auto lane1_v = mx::concatenate({
        sub_tile,
        mx::full({steps / 3, width}, -0.0f, mx::bfloat16),
        mx::full({steps - 2 * (steps / 3), width}, 0.0f, mx::bfloat16),
    }, 0);
    auto lane2_v = mx::slice(v, {2 * steps, 0}, {3 * steps, width});
    v = mx::concatenate({lane0_v, lane1_v, lane2_v}, 0);
    std::vector<Lane> lanes;
    for (int l = 0; l < lanes_n; ++l) lanes.push_back({{}, {}, l * steps, steps});
    auto table = lane_table(lanes);
    mx::eval(q, k, v, forget, beta, gate, a_log, dt_bias, norm, state, table);

    auto [y_ref, s_ref] = percore_recurrence(q, k, v, forget, beta, a_log, dt_bias, state, table, lanes_n, 64);
    auto m_ref = norm_gate(y_ref, gate, norm, table, lanes_n, steps);
    auto [m_fused, s_fused] = percore_recurrence_fused_gate(
        q, k, v, forget, beta, gate, a_log, dt_bias, norm, state, table, lanes_n);
    mx::eval(m_ref, s_ref, m_fused, s_fused);

    auto m_ref_finite = mx::slice(m_ref, {steps, 0}, {flat, width});
    auto m_fused_finite = mx::slice(m_fused, {steps, 0}, {flat, width});
    auto s_ref_finite = mx::slice(s_ref, {1, 0, 0, 0}, {lanes_n, heads, dim, dim});
    auto s_fused_finite = mx::slice(s_fused, {1, 0, 0, 0}, {lanes_n, heads, dim, dim});
    const int finite_m_diff = differences(m_ref_finite, m_fused_finite);
    const int finite_s_diff = differences(s_ref_finite, s_fused_finite);
    const bool finite_no_nan = !mx::any(mx::isnan(mx::astype(m_fused_finite, mx::float32))).item<bool>() &&
                               !mx::any(mx::isnan(s_fused_finite)).item<bool>();
    const bool lane0_has_nan = mx::all(mx::isnan(mx::astype(
        mx::slice(m_fused, {2, 0}, {steps, width}), mx::float32))).item<bool>();
    const bool ok = sub_bits == 0x0001u && finite_m_diff == 0 && finite_s_diff == 0 &&
                    finite_no_nan && lane0_has_nan;
    check(ok, "qNaN poisoned pool and isolated special-value lanes");
    if (ok) {
        std::printf("PASS test_prefill_qnan_poison_and_isolated_specials sub_bits=0x%04x finite_diff=(%d,%d)\n",
                    sub_bits, finite_m_diff, finite_s_diff);
    }
}

void test_prefill_4byte_offset_alignment() {
    using namespace prefill;
    constexpr int batch = 2;
    constexpr int steps = 65;
    const int flat = batch * steps;
    auto offset_view = [](const Array& src) {
        const int pad_elements = 4 / src.itemsize();
        auto padded = mx::concatenate({
            mx::zeros({pad_elements}, src.dtype()),
            mx::reshape(src, {static_cast<int>(src.size())}),
        }, 0);
        mx::eval(padded);
        // Take the shaped view directly so reshape cannot materialize the slice.
        auto view = mx::as_strided(padded, src.shape(), src.strides(), pad_elements);
        mx::eval(view);
        return view;
    };
    auto q = normal({flat, width}, 701, 0.01f);
    auto k = normal({flat, width}, 702, 0.1f);
    auto v = normal({flat, width}, 703);
    auto forget = normal({flat, width}, 704);
    auto beta = normal({flat, heads}, 705);
    auto gate = normal({flat, width}, 706);
    auto a_log = normal({heads}, 707, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 708, 0.5f, mx::float32);
    auto norm = normal({dim}, 709);
    auto state = normal({batch, heads, dim, dim}, 710, 0.05f, mx::float32);
    std::vector<Lane> lanes;
    for (int l = 0; l < batch; ++l) lanes.push_back({{}, {}, l * steps, steps});
    auto table = lane_table(lanes);
    mx::eval(q, k, v, forget, beta, gate, a_log, dt_bias, norm, state, table);

    // 4-byte offset views (2 BF16 elements = 4B, 1 FP32 element = 4B)
    auto q_off = offset_view(q);
    auto k_off = offset_view(k);
    auto v_off = offset_view(v);
    auto f_off = offset_view(forget);
    auto g_off = offset_view(gate);
    auto s_off = offset_view(state);
    auto [decay, beta_s] = lane_gates(forget, beta, a_log, dt_bias);
    mx::eval(decay, beta_s);
    auto decay_off = offset_view(decay);
    mx::eval(q_off, k_off, v_off, g_off, s_off, decay_off);
    const std::array views{q_off, k_off, v_off, f_off, g_off, s_off, decay_off};
    const bool offsets_ok = std::all_of(views.begin(), views.end(), [](const Array& view) {
        return view.flags().row_contiguous && view.offset() == 4 && view.offset() % 16 == 4;
    });
    if (!offsets_ok) {
        std::printf("  offsets: q=%lld k=%lld v=%lld f=%lld g=%lld s=%lld decay=%lld\n",
                    static_cast<long long>(q_off.offset()), static_cast<long long>(k_off.offset()),
                    static_cast<long long>(v_off.offset()),
                    static_cast<long long>(f_off.offset()), static_cast<long long>(g_off.offset()),
                    static_cast<long long>(s_off.offset()), static_cast<long long>(decay_off.offset()));
    }
    check(offsets_ok, "sliced views preserve exact 4-byte buffer offset");

    auto [y_ref, s_ref] = rows_recurrence(q, k, v, decay, beta_s, state, table, batch, 4);
    auto m_ref = norm_gate(y_ref, gate, norm, table, batch, steps);
    auto [y_rows_off, s_rows_off] = rows_recurrence(q_off, k_off, v_off, decay_off, beta_s, s_off, table, batch, 4);
    auto [y_pc_off, s_pc_off] = percore_recurrence(
        q_off, k_off, v_off, f_off, beta, a_log, dt_bias, s_off, table, batch, 64);
    auto [m_fused_off, s_fused_off] = percore_recurrence_fused_gate(
        q_off, k_off, v_off, f_off, beta, g_off, a_log, dt_bias, norm, s_off, table, batch);
    mx::eval(m_ref, s_ref, y_rows_off, s_rows_off, y_pc_off, s_pc_off, m_fused_off, s_fused_off);

    const int d_rows = differences(y_ref, y_rows_off) + differences(s_ref, s_rows_off);
    const int d_pc = differences(y_ref, y_pc_off) + differences(s_ref, s_pc_off);
    const int d_fused = differences(m_ref, m_fused_off) + differences(s_ref, s_fused_off);
    const bool ok = offsets_ok && d_rows == 0 && d_pc == 0 && d_fused == 0;
    check(ok, "4-byte offset packed_float4 and packed_vec inputs are 0-ULP");
    if (ok) {
        std::printf("PASS test_prefill_4byte_offset_alignment offset=4 rows=%d percore=%d fused=%d\n",
                    d_rows, d_pc, d_fused);
    }
}

void test_prefill_causal_and_groups_policy() {
    using namespace prefill;
    // 1. Lane-aware percore_groups_for_cores policy for <=40C and >=60C GPUs.
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE_NTG");
    const bool groups_ok =
        percore_groups_for_cores(1, 20) == 64 &&
        percore_groups_for_cores(4, 20) == 64 &&
        percore_groups_for_cores(1, 40) == 64 &&
        percore_groups_for_cores(4, 40) == 64 &&
        percore_groups_for_cores(1, 64) == 128 &&
        percore_groups_for_cores(2, 64) == 64 &&
        percore_groups_for_cores(3, 64) == 64 &&
        percore_groups_for_cores(4, 64) == 64;
    check(groups_ok, "percore_groups_for_cores selects CB=128 for <=40C and 64C W>=2");

    unsetenv("VESPERFORGE_GLM_KDA_FUSED_WIDE_CORES");
    for (int cores : {64, 80}) {
        check(percore_groups_for_cores(1, cores, false) == 128,
              "high-core W=1 keeps 128 groups without fused gate");
        check(percore_groups_for_cores(1, cores, true) == 64,
              "high-core W=1 selects 64 groups with fused gate");
    }
    setenv("VESPERFORGE_GLM_KDA_FUSED_WIDE_CORES", "0", 1);
    check(percore_groups_for_cores(1, 80, true) == 128,
          "wide-core opt-out restores the unfused W=1 group count");
    setenv("VESPERFORGE_GLM_KDA_PERCORE_NTG", "64", 1);
    check(percore_groups_for_cores(1, 80, true) == 64,
          "explicit 64 groups override wide-core opt-out");
    unsetenv("VESPERFORGE_GLM_KDA_FUSED_WIDE_CORES");
    setenv("VESPERFORGE_GLM_KDA_PERCORE_NTG", "128", 1);
    check(percore_groups_for_cores(1, 80, true) == 128,
          "explicit 128 groups override wide-core fusion");
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE_NTG");

    // 2. Causal isolation across ragged multi-lane batch (W=4) and empty lane guard.
    const std::array<int, 4> lens{64, 77, 127, 130};
    int flat = 0;
    std::vector<Lane> lanes;
    for (int len : lens) {
        lanes.push_back({{}, {}, flat, len});
        flat += len;
    }
    auto q = normal({flat, width}, 801, 0.01f);
    auto k = normal({flat, width}, 802, 0.1f);
    auto v = normal({flat, width}, 803);
    auto forget = normal({flat, width}, 804);
    auto beta = normal({flat, heads}, 805);
    auto gate = normal({flat, width}, 806);
    auto a_log = normal({heads}, 807, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 808, 0.5f, mx::float32);
    auto norm = normal({dim}, 809);
    auto state = normal({4, heads, dim, dim}, 810, 0.05f, mx::float32);
    auto table = lane_table(lanes);
    mx::eval(q, k, v, forget, beta, gate, a_log, dt_bias, norm, state, table);

    auto [m_base, s_base] = percore_recurrence_fused_gate(
        q, k, v, forget, beta, gate, a_log, dt_bias, norm, state, table, 4);

    // Perturb future tokens [cut..end) in lane 1 only.
    const int cut = 37;
    const int lane1_cut = lanes[1].offset + cut;
    const int lane1_end = lanes[1].offset + lanes[1].rows;
    auto v_pert = mx::concatenate({
        mx::slice(v, {0, 0}, {lane1_cut, width}),
        mx::full({lane1_end - lane1_cut, width}, 3.5f, mx::bfloat16),
        mx::slice(v, {lane1_end, 0}, {flat, width}),
    }, 0);
    mx::eval(v_pert);
    auto [m_pert, s_pert] = percore_recurrence_fused_gate(
        q, k, v_pert, forget, beta, gate, a_log, dt_bias, norm, state, table, 4);
    mx::eval(m_base, s_base, m_pert, s_pert);

    // Prefix [0..cut) of lane 1 and all of lanes 0, 2, 3 must be 0-ULP unchanged,
    // while suffix [cut..end) of lane 1 must actually change.
    const int prefix_diff = differences(
        mx::slice(m_base, {lanes[1].offset, 0}, {lane1_cut, width}),
        mx::slice(m_pert, {lanes[1].offset, 0}, {lane1_cut, width}));
    const int suffix_diff = differences(
        mx::slice(m_base, {lane1_cut, 0}, {lane1_end, width}),
        mx::slice(m_pert, {lane1_cut, 0}, {lane1_end, width}));
    const int lane0_diff = differences(
        mx::slice(m_base, {lanes[0].offset, 0}, {lanes[0].offset + lanes[0].rows, width}),
        mx::slice(m_pert, {lanes[0].offset, 0}, {lanes[0].offset + lanes[0].rows, width})) +
        differences(mx::slice(s_base, {0, 0, 0, 0}, {1, heads, dim, dim}),
                    mx::slice(s_pert, {0, 0, 0, 0}, {1, heads, dim, dim}));
    const int lane23_diff = differences(
        mx::slice(m_base, {lanes[2].offset, 0}, {flat, width}),
        mx::slice(m_pert, {lanes[2].offset, 0}, {flat, width})) +
        differences(mx::slice(s_base, {2, 0, 0, 0}, {4, heads, dim, dim}),
                    mx::slice(s_pert, {2, 0, 0, 0}, {4, heads, dim, dim}));
    // Empty lanes guard via advance.
    auto weight = normal({channels, 4, 1}, 811);
    auto qkv = normal({0, channels}, 812);
    Plan dummy_plan{true, true, Scan::percore, 64, false, true};
    auto empty_res = advance(qkv, mx::zeros({0, width}, mx::bfloat16),
                             mx::zeros({0, heads}, mx::bfloat16), mx::zeros({0, width}, mx::bfloat16),
                             weight, a_log, dt_bias, norm, std::span<const Lane>{}, dummy_plan);
    const bool empty_ok = empty_res.mixed.shape() == mx::Shape{0, width} &&
                          empty_res.conv.empty() && empty_res.recurrent.empty();
    const bool ok = groups_ok && prefix_diff == 0 && suffix_diff > 0 &&
                    lane0_diff == 0 && lane23_diff == 0 && empty_ok;
    check(ok, "causal isolation across ragged W=4 lanes and empty guard");
    if (ok) {
        std::printf("PASS test_prefill_causal_and_groups_policy prefix=%d suffix=%d lane0=%d lane23=%d\n",
                    prefix_diff, suffix_diff, lane0_diff, lane23_diff);
    }
}

void test_prefill_cpu_and_env_fallbacks() {
    using namespace prefill;
    constexpr int steps = 77;
    auto qkv = normal({2 * steps, channels}, 901);
    auto forget = normal({2 * steps, width}, 902);
    auto beta = normal({2 * steps, heads}, 903);
    auto gate = normal({2 * steps, width}, 904);
    auto weight = normal({channels, 4, 1}, 905);
    auto a_log = normal({heads}, 906, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 907, 0.5f, mx::float32);
    auto norm = normal({dim}, 908);
    mx::eval(qkv, forget, beta, gate, weight, a_log, dt_bias, norm);

    glm::Parameters params;
    params.kda_prefill_prework = true;
    auto reference = [&](const Array& combined, const Array& a, const Array& b, const Array& g,
                         const Array& history, const std::optional<Array>& initial) {
        return glm::kda_stock(params, {combined, a, b, g}, history, weight, a_log, dt_bias,
                              norm, initial, mx::bfloat16, nullptr);
    };

    // 1. CPU device fallback negative test with RAII ScopedDefaultDevice
    bool cpu_unsupported = false;
    bool cpu_disabled = false;
    {
        ScopedDefaultDevice cpu_guard(mx::Device::cpu);
        cpu_unsupported = !supports(qkv, forget, beta, gate, weight);
        const auto& cpu_plan = plan(weight, a_log, dt_bias, norm, reference);
        cpu_disabled = !cpu_plan.enabled;
    }

    // 2. Non-BF16 dtype negative test
    auto weight_f16 = mx::astype(weight, mx::float16);
    const auto& f16_plan = plan(weight_f16, a_log, dt_bias, norm, reference);
    const bool f16_disabled = !f16_plan.enabled;

    // 3. W=2 default fused (+1), FUSED_GATE=0 (+0, 0-ULP), and NTG=128 (+0, 0-ULP)
    const auto& default_plan = plan(weight, a_log, dt_bias, norm, reference);
    const std::array<Lane, 2> lanes2{Lane{{}, {}, 0, steps}, Lane{{}, {}, steps, steps}};
    const auto before_fused = counts.fused_gate_launches;
    auto fast = advance(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes2, default_plan);
    const bool fused_inc = counts.fused_gate_launches == before_fused + 1;

    setenv("VESPERFORGE_GLM_KDA_FUSED_GATE", "0", 1);
    const auto before_off = counts.fused_gate_launches;
    auto gate_off = advance(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes2, default_plan);
    const bool off_skipped_fused = counts.fused_gate_launches == before_off;
    const auto& gate_off_plan = plan(weight, a_log, dt_bias, norm, reference);
    unsetenv("VESPERFORGE_GLM_KDA_FUSED_GATE");
    const bool gate_off_plan_ok = gate_off_plan.enabled && gate_off_plan.scan == Scan::percore &&
                                  !gate_off_plan.fused_norm_gate;

    setenv("VESPERFORGE_GLM_KDA_PERCORE_NTG", "128", 1);
    const bool ntg_override = percore_groups(4) == 128;
    const auto before_ntg = counts.fused_gate_launches;
    auto ntg128 = advance(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes2, default_plan);
    const bool ntg_skipped_fused = counts.fused_gate_launches == before_ntg;
    unsetenv("VESPERFORGE_GLM_KDA_PERCORE_NTG");

    const int off_diff = differences(fast.mixed, gate_off.mixed) +
                         differences(fast.recurrent[0], gate_off.recurrent[0]) +
                         differences(fast.recurrent[1], gate_off.recurrent[1]);
    const int ntg_diff = differences(fast.mixed, ntg128.mixed) +
                         differences(fast.recurrent[0], ntg128.recurrent[0]) +
                         differences(fast.recurrent[1], ntg128.recurrent[1]);
    const bool ok = cpu_unsupported && cpu_disabled && f16_disabled &&
                    fused_inc && off_skipped_fused && gate_off_plan_ok &&
                    ntg_override && ntg_skipped_fused && off_diff == 0 && ntg_diff == 0;
    check(ok, "CPU device, non-BF16 dtype, W=2 FUSED_GATE=0, and NTG=128 fallbacks");
    if (ok) {
        std::printf("PASS test_prefill_cpu_and_env_fallbacks off_diff=%d ntg_diff=%d\n",
                    off_diff, ntg_diff);
    }
}

void test_prefill_prework_vec4_and_mechanics() {
    using namespace prefill;
    // 1. Device-buffer homogeneity: W=1..4 lane_table, q_scale_device, and lane_meta all >= 8 elements.
    bool dev_buf_ok = q_scale_device().size() >= 8u;
    for (int w = 1; w <= 4; ++w) {
        std::vector<Lane> ls;
        for (int i = 0; i < w; ++i) ls.push_back({{}, {}, i * 64, 64});
        dev_buf_ok = dev_buf_ok && (lane_table(ls).size() >= 8u) && (lane_meta(w).size() >= 8u);
    }
    check(dev_buf_ok, "prework W=1..4 lane_table, q_scale_device, and lane_meta have size >= 8");

    // 2. 1D 4-byte offset slice (offset == 4u && (offset_bytes % 16) == 4) for lane_prework, prepare_qkv, prepare.
    auto shift_bf16 = [](const Array& src) {
        const int n = static_cast<int>(src.size());
        auto pad = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(src, {n})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {2}, {2 + n}), src.shape());
    };
    constexpr int w_lanes = 2;
    constexpr int r0 = 77, r1 = 64, flat = r0 + r1;
    auto combined = normal({flat, channels}, 951);
    auto q_in = mx::contiguous(mx::slice(combined, {0, 0}, {flat, width}));
    auto k_in = mx::contiguous(mx::slice(combined, {0, width}, {flat, 2 * width}));
    auto v_in = mx::contiguous(mx::slice(combined, {0, 2 * width}, {flat, channels}));
    auto hist = normal({w_lanes, 3, channels}, 952);
    auto weight = normal({channels, 4, 1}, 953);
    mx::eval(combined, q_in, k_in, v_in, hist, weight);

    auto comb_off = shift_bf16(combined);
    auto q_off = shift_bf16(q_in);
    auto k_off = shift_bf16(k_in);
    auto v_off = shift_bf16(v_in);
    auto hist_off = shift_bf16(hist);
    auto weight_off = shift_bf16(weight);
    mx::eval(comb_off, q_off, k_off, v_off, hist_off, weight_off);
    const auto is_4b = [](const Array& a) {
        return a.offset() == 4u && (a.offset() % 16u) == 4u;
    };
    const bool off_ok = is_4b(comb_off) && is_4b(q_off) && is_4b(k_off) &&
                        is_4b(v_off) && is_4b(hist_off) && is_4b(weight_off);
    check(off_ok, "prework 1D 4-byte sliced views preserve offset == 4 && offset % 16 == 4");

    const std::array<Lane, 2> lanes2{Lane{{}, {}, 0, r0}, Lane{{}, {}, r0, r1}};
    auto table2 = lane_table(lanes2);
    mx::eval(table2);

    auto ref_c = lane_prework(combined, hist, weight, table2, w_lanes, r0);
    auto off_c = lane_prework(comb_off, hist_off, weight_off, table2, w_lanes, r0);
    auto off_s = prepare_qkv(q_off, k_off, v_off, hist_off, weight_off, table2, w_lanes, r0);
    // Also check against stock MLX graph on lane 0 via prepare() and lane_prework().
    auto hist0 = mx::squeeze(mx::slice(hist, {0, 0, 0}, {1, 3, channels}), 0);
    auto comb0 = mx::slice(combined, {0, 0}, {r0, channels});
    auto win0 = mx::concatenate({hist0, comb0}, 0);
    auto stock0 = stock(win0, weight, r0);
    auto prep0 = prepare(shift_bf16(comb0), shift_bf16(hist0), weight_off);
    mx::eval(ref_c[0], ref_c[1], ref_c[2], ref_c[3],
             off_c[0], off_c[1], off_c[2], off_c[3],
             off_s[0], off_s[1], off_s[2], off_s[3],
             stock0[0], stock0[1], stock0[2],
             prep0[0], prep0[1], prep0[2]);
    int d_off_c = 0, d_off_s = 0, d_stock = 0, d_prep = 0;
    for (int i = 0; i < 4; ++i) {
        d_off_c += differences(ref_c[i], off_c[i]);
        d_off_s += differences(ref_c[i], off_s[i]);
    }
    for (int i = 0; i < 3; ++i) {
        d_stock += differences(mx::slice(ref_c[i], {0, 0, 0}, {r0, heads, dim}), stock0[i]);
        d_prep += differences(prep0[i], stock0[i]);
    }
    check(off_ok && d_off_c == 0 && d_off_s == 0 && d_stock == 0 && d_prep == 0,
          "prework 4-byte offset and stock parity are 0-ULP");

    // 3. Cross-lane and cross-row qNaN / +Inf / -Inf / -0.0f isolation.
    constexpr int sp_rows = 64;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    auto lane0_sp = mx::concatenate({
        mx::full({16, channels}, qnan, mx::bfloat16),
        mx::full({16, channels}, pinf, mx::bfloat16),
        mx::full({16, channels}, ninf, mx::bfloat16),
        normal({16, channels}, 960),
    }, 0);
    auto lane1_sp = mx::concatenate({
        mx::full({16, channels}, -0.0f, mx::bfloat16),
        mx::full({16, channels}, 0.0f, mx::bfloat16),
        normal({32, channels}, 961),
    }, 0);
    auto lane2_sp = normal({sp_rows, channels}, 962);
    auto sp_comb = mx::concatenate({lane0_sp, lane1_sp, lane2_sp}, 0);
    auto sp_hist = mx::zeros({3, 3, channels}, mx::bfloat16);
    const std::array<Lane, 3> sp_lanes{
        Lane{{}, {}, 0, sp_rows},
        Lane{{}, {}, sp_rows, sp_rows},
        Lane{{}, {}, 2 * sp_rows, sp_rows},
    };
    auto sp_table = lane_table(sp_lanes);
    mx::eval(sp_comb, sp_hist, sp_table);

    auto sp_out = lane_prework(sp_comb, sp_hist, weight, sp_table, 3, sp_rows);
    auto sp_qkv = prepare_qkv(
        mx::contiguous(mx::slice(sp_comb, {0, 0}, {3 * sp_rows, width})),
        mx::contiguous(mx::slice(sp_comb, {0, width}, {3 * sp_rows, 2 * width})),
        mx::contiguous(mx::slice(sp_comb, {0, 2 * width}, {3 * sp_rows, channels})),
        sp_hist, weight, sp_table, 3, sp_rows);
    auto sp_stock1 = stock(mx::concatenate({mx::zeros({3, channels}, mx::bfloat16), lane1_sp}, 0), weight, sp_rows);
    auto sp_stock2 = stock(mx::concatenate({mx::zeros({3, channels}, mx::bfloat16), lane2_sp}, 0), weight, sp_rows);
    mx::eval(sp_out[0], sp_out[1], sp_out[2], sp_out[3],
             sp_qkv[0], sp_qkv[1], sp_qkv[2], sp_qkv[3],
             sp_stock1[0], sp_stock1[1], sp_stock1[2],
             sp_stock2[0], sp_stock2[1], sp_stock2[2]);
    int sp_diff = 0;
    bool sp_clean_finite = true;
    for (int i = 0; i < 3; ++i) {
        auto o1 = mx::slice(sp_out[i], {sp_rows, 0, 0}, {2 * sp_rows, heads, dim});
        auto o2 = mx::slice(sp_out[i], {2 * sp_rows, 0, 0}, {3 * sp_rows, heads, dim});
        auto s1 = mx::slice(sp_qkv[i], {sp_rows, 0, 0}, {2 * sp_rows, heads, dim});
        auto s2 = mx::slice(sp_qkv[i], {2 * sp_rows, 0, 0}, {3 * sp_rows, heads, dim});
        sp_diff += differences(o1, sp_stock1[i]) + differences(o2, sp_stock2[i]) +
                   differences(s1, sp_stock1[i]) + differences(s2, sp_stock2[i]);
        auto o12 = mx::astype(mx::slice(sp_out[i], {sp_rows, 0, 0}, {3 * sp_rows, heads, dim}), mx::float32);
        sp_clean_finite = sp_clean_finite &&
            !mx::any(mx::isnan(o12)).item<bool>() && !mx::any(mx::isinf(o12)).item<bool>();
    }
    // Cross-row isolation within lane 0: last 10 rows [54..64) are >= 6 rows past -Inf and must be finite.
    auto lane0_tail_v = mx::astype(mx::slice(sp_out[2], {54, 0, 0}, {sp_rows, heads, dim}), mx::float32);
    const bool cross_row_clean = !mx::any(mx::isnan(lane0_tail_v)).item<bool>() &&
                                 !mx::any(mx::isinf(lane0_tail_v)).item<bool>();
    check(sp_diff == 0 && sp_clean_finite && cross_row_clean,
          "prework cross-lane and cross-row qNaN/+Inf/-Inf/-0.0f isolation");

    // 4. VESPERFORGE_GLM_KDA_FUSED=0 and ScopedDefaultDevice(cpu) fallbacks.
    auto forget = normal({flat, width}, 970);
    auto beta = normal({flat, heads}, 971);
    auto gate = normal({flat, width}, 972);
    auto a_log = normal({heads}, 973, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 974, 0.5f, mx::float32);
    auto norm = normal({dim}, 975);
    mx::eval(forget, beta, gate, a_log, dt_bias, norm);
    glm::Parameters params;
    params.kda_prefill_prework = true;
    auto reference = [&](const Array& c, const Array& a, const Array& b, const Array& g,
                         const Array& h, const std::optional<Array>& initial) {
        return glm::kda_stock(params, {c, a, b, g}, h, weight, a_log, dt_bias,
                              norm, initial, mx::bfloat16, nullptr);
    };
    setenv("VESPERFORGE_GLM_KDA_FUSED", "0", 1);
    const bool env_disabled = !plan(weight, a_log, dt_bias, norm, reference).enabled;
    unsetenv("VESPERFORGE_GLM_KDA_FUSED");
    bool cpu_guard_ok = false;
    {
        ScopedDefaultDevice cpu_guard(mx::Device::cpu);
        cpu_guard_ok = !eligible(comb0, hist0, weight) &&
                       !supports(combined, forget, beta, gate, weight) &&
                       !supports_qkv({q_in, k_in, v_in}, forget, beta, gate, weight) &&
                       !plan(weight, a_log, dt_bias, norm, reference).enabled;
    }
    check(env_disabled && cpu_guard_ok, "VESPERFORGE_GLM_KDA_FUSED=0 and CPU device fallbacks");
    if (dev_buf_ok && off_ok && d_off_c == 0 && d_off_s == 0 && d_stock == 0 && d_prep == 0 &&
        sp_diff == 0 && sp_clean_finite && cross_row_clean && env_disabled && cpu_guard_ok) {
        std::printf("PASS test_prefill_prework_vec4_and_mechanics off=(%d,%d) stock=(%d,%d) sp=%d\n",
                    d_off_c, d_off_s, d_stock, d_prep, sp_diff);
    }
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
    const int groups = percore_groups(batch);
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

void test_decode_state_vec4() {
    using namespace decode;
    auto make_q8 = [](int seed) {
        auto packed = mx::random::bits({width, dim * 8 / 32}, 4, mx::random::key(seed));
        auto scales = mx::astype(
            mx::random::uniform(Array(0.0001f), Array(0.0005f), {width, dim / 64},
                                mx::float32, mx::random::key(seed + 1)),
            mx::bfloat16);
        auto biases = mx::astype(mx::astype(scales, mx::float32) * (-127.5f), mx::bfloat16);
        mx::eval(packed, scales, biases);
        return std::tuple{packed, scales, biases};
    };
    auto [fbw, fbs, fbb] = make_q8(1100);
    auto [gbw, gbs, gbb] = make_q8(1110);
    auto conv_weight = normal({channels, 4}, 1120, 0.5f, mx::bfloat16);
    auto a_log = normal({heads}, 1121, 0.5f, mx::float32);
    auto dt_bias = normal({width}, 1122, 0.5f, mx::float32);
    auto norm = normal({dim}, 1123, 0.5f, mx::bfloat16);
    mx::eval(conv_weight, a_log, dt_bias, norm);
    const Layer layer{
        conv_weight, a_log, dt_bias, norm,
        Projection{fbw, fbs, fbb, vf::Quant{64, 8}},
        Projection{gbw, gbs, gbb, vf::Quant{64, 8}},
    };
    const auto constants = pair_constants(layer);

    auto shift_f32 = [](const Array& src) {
        const int n = static_cast<int>(src.size());
        auto pad = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(src, {n})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {1}, {1 + n}), src.shape());
    };
    auto is_4b = [](const Array& a) {
        return a.flags().row_contiguous && a.offset() == 4u && (a.offset() % 16u) == 4u;
    };
    auto eval_step = [](const Result& r) {
        std::vector<Array> all{r.mixed};
        all.insert(all.end(), r.conv.begin(), r.conv.end());
        all.insert(all.end(), r.state.begin(), r.state.end());
        mx::eval(all);
    };

    // 1. VESPERFORGE_GLM_KDA_STATE_VEC4=0 vs 1 across step W=1..4, step_pair, pairs_w2..w4, second_state.
    int env_diff = 0;
    for (int w_lanes = 1; w_lanes <= max_lanes; ++w_lanes) {
        const Inputs in{normal({w_lanes, channels}, 1200 + w_lanes),
                        normal({w_lanes, dim}, 1210 + w_lanes),
                        normal({w_lanes, dim}, 1220 + w_lanes),
                        normal({w_lanes, heads}, 1230 + w_lanes)};
        std::vector<Array> convs, states;
        for (int l = 0; l < w_lanes; ++l) {
            convs.push_back(normal({3, channels}, 1240 + 8 * w_lanes + l));
            states.push_back(normal({heads, dim, dim}, 1280 + 8 * w_lanes + l, 0.05f, mx::float32));
        }
        mx::eval(in.combined, in.fa, in.ga, in.beta);
        mx::eval(convs);
        mx::eval(states);
        std::vector<Lane> lanes;
        for (int l = 0; l < w_lanes; ++l) lanes.push_back({convs[l], states[l]});

        unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
        auto fast = step(in, lanes, layer, 0, false);
        eval_step(fast);
        setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
        auto ref = step(in, lanes, layer, 0, false);
        eval_step(ref);
        unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
        env_diff += differences(fast.mixed, ref.mixed);
        for (int l = 0; l < w_lanes; ++l) {
            env_diff += differences(fast.conv[l], ref.conv[l]) +
                        differences(fast.state[l], ref.state[l]);
        }
    }

    // step_pair (W=1, TOKENS=2) against VEC4=0 and step_sequential.
    int pair_diff = 0;
    {
        const Inputs in{normal({2, channels}, 1300), normal({2, dim}, 1301),
                        normal({2, dim}, 1302), normal({2, heads}, 1303)};
        auto conv = normal({3, channels}, 1304);
        auto st = normal({heads, dim, dim}, 1305, 0.05f, mx::float32);
        mx::eval(in.combined, in.fa, in.ga, in.beta, conv, st);
        const std::array<Lane, 1> lanes{Lane{conv, st}};
        unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
        auto fast = step(in, lanes, layer, 0, true);
        auto seq = step_sequential(in, lanes[0], layer, 0);
        eval_step(fast);
        eval_step(seq);
        setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
        auto ref = step(in, lanes, layer, 0, true);
        eval_step(ref);
        unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
        pair_diff += differences(fast.mixed, ref.mixed) + differences(fast.mixed, seq.mixed);
        for (int r = 0; r < 2; ++r) {
            pair_diff += differences(fast.conv[r], ref.conv[r]) +
                         differences(fast.state[r], ref.state[r]) +
                         differences(fast.conv[r], seq.conv[r]) +
                         differences(fast.state[r], seq.state[r]);
        }
    }

    // pairs_w2..w4 (fold=0 and fold=1) and second_state against VEC4=0 and step_sequential.
    unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
    const bool pairs_seq_ok = pairs_match(layer, constants, 0);
    int pairs_env_diff = 0;
    for (int count = 2; count <= max_lanes; ++count) {
        const Inputs in{normal({2 * count, channels}, 1320 + count),
                        normal({2 * count, dim}, 1330 + count),
                        normal({2 * count, dim}, 1340 + count),
                        normal({2 * count, heads}, 1350 + count)};
        mx::eval(in.combined, in.fa, in.ga, in.beta);
        std::vector<Array> convs, raw_states, recs;
        for (int l = 0; l < count; ++l) {
            convs.push_back(normal({3, channels}, 1360 + 8 * count + l));
            raw_states.push_back(normal({heads, dim, dim}, 1400 + 8 * count + l, 0.05f, mx::float32));
            recs.push_back(normal({record_size}, 1440 + 8 * count + l, 0.05f, mx::float32));
        }
        mx::eval(convs);
        mx::eval(raw_states);
        mx::eval(recs);
        for (int fold : {0, 1}) {
            std::vector<Array> deferred;
            if (fold) {
                for (int l = 0; l < count; ++l) deferred.push_back(second_state(recs[l]));
            }
            std::vector<Lane> lanes;
            for (int l = 0; l < count; ++l) {
                lanes.push_back({convs[l], fold ? deferred[l] : raw_states[l]});
            }
            unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
            auto fast = step_pairs(in, lanes, layer, constants, 0);
            setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
            auto ref = step_pairs(in, lanes, layer, constants, 0);
            unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
            mx::eval(fast.mixed, ref.mixed);
            pairs_env_diff += differences(fast.mixed, ref.mixed);
            for (int l = 0; l < count; ++l) {
                const auto* rf = deferred_record(fast.second[l].state);
                const auto* rr = deferred_record(ref.second[l].state);
                if (!rf || !rr) {
                    pairs_env_diff = -1;
                    break;
                }
                mx::eval(fast.first[l].conv, ref.first[l].conv,
                         fast.first[l].state, ref.first[l].state, *rf, *rr);
                pairs_env_diff += differences(fast.first[l].conv, ref.first[l].conv) +
                                  differences(fast.first[l].state, ref.first[l].state) +
                                  differences(*rf, *rr);
                // Also compare second_state VEC4=1 vs VEC4=0 on the produced record.
                unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
                auto s2_fast = second_state(*rf);
                setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
                auto s2_ref = second_state(*rf);
                unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
                mx::eval(s2_fast, s2_ref);
                pairs_env_diff += differences(s2_fast, s2_ref);
            }
        }
    }
    check(env_diff == 0 && pair_diff == 0 && pairs_seq_ok && pairs_env_diff == 0,
          "decode VEC4=1 matches VEC4=0 and sequential reference at 0-ULP");

    // 2. +4B non-16B-aligned 1D offset slice views (row_contiguous && offset()==4u) at 0-ULP.
    auto s0 = normal({heads, dim, dim}, 1500, 0.05f, mx::float32);
    auto s1 = normal({heads, dim, dim}, 1501, 0.05f, mx::float32);
    auto rec0 = normal({record_size}, 1502, 0.05f, mx::float32);
    auto rec1 = normal({record_size}, 1503, 0.05f, mx::float32);
    mx::eval(s0, s1, rec0, rec1);
    auto s0_off = shift_f32(s0);
    auto s1_off = shift_f32(s1);
    auto rec0_off = shift_f32(rec0);
    auto rec1_off = shift_f32(rec1);
    mx::eval(s0_off, s1_off, rec0_off, rec1_off);
    const bool off4_ok = is_4b(s0_off) && is_4b(s1_off) && is_4b(rec0_off) && is_4b(rec1_off);
    check(off4_ok, "decode 1D +4B offset views are row_contiguous with offset()==4u");

    int off_diff = 0;
    {
        auto c0 = normal({3, channels}, 1510);
        auto c1 = normal({3, channels}, 1511);
        const Inputs in1{normal({1, channels}, 1512), normal({1, dim}, 1513),
                         normal({1, dim}, 1514), normal({1, heads}, 1515)};
        const Inputs in2{normal({2, channels}, 1516), normal({2, dim}, 1517),
                         normal({2, dim}, 1518), normal({2, heads}, 1519)};
        const Inputs in4{normal({4, channels}, 1520), normal({4, dim}, 1521),
                         normal({4, dim}, 1522), normal({4, heads}, 1523)};
        mx::eval(c0, c1, in1.combined, in1.fa, in1.ga, in1.beta,
                 in2.combined, in2.fa, in2.ga, in2.beta,
                 in4.combined, in4.fa, in4.ga, in4.beta);
        const std::array<Lane, 1> l_al{Lane{c0, s0}};
        const std::array<Lane, 1> l_of{Lane{c0, s0_off}};
        auto st_al = step(in1, l_al, layer, 0, false);
        auto st_of = step(in1, l_of, layer, 0, false);
        eval_step(st_al);
        eval_step(st_of);
        off_diff += differences(st_al.mixed, st_of.mixed) +
                    differences(st_al.state[0], st_of.state[0]);

        auto pr_al = step(in2, l_al, layer, 0, true);
        auto pr_of = step(in2, l_of, layer, 0, true);
        eval_step(pr_al);
        eval_step(pr_of);
        off_diff += differences(pr_al.mixed, pr_of.mixed) +
                    differences(pr_al.state[0], pr_of.state[0]) +
                    differences(pr_al.state[1], pr_of.state[1]);

        auto rec1_s2 = second_state(rec1);
        auto rec1_off_s2 = second_state(rec1_off);
        const std::array<Lane, 2> pl_al{Lane{c0, s0}, Lane{c1, rec1_s2}};
        const std::array<Lane, 2> pl_of{Lane{c0, s0_off}, Lane{c1, rec1_off_s2}};
        auto pp_al = step_pairs(in4, pl_al, layer, constants, 0);
        auto pp_of = step_pairs(in4, pl_of, layer, constants, 0);
        mx::eval(pp_al.mixed, pp_of.mixed);
        off_diff += differences(pp_al.mixed, pp_of.mixed);
        for (int l = 0; l < 2; ++l) {
            const auto* ra = deferred_record(pp_al.second[l].state);
            const auto* ro = deferred_record(pp_of.second[l].state);
            if (!ra || !ro) {
                off_diff = -1;
                break;
            }
            mx::eval(pp_al.first[l].state, pp_of.first[l].state, *ra, *ro);
            off_diff += differences(pp_al.first[l].state, pp_of.first[l].state) +
                        differences(*ra, *ro);
        }

        auto s2_al = second_state(rec0);
        auto s2_of = second_state(rec0_off);
        mx::eval(s2_al, s2_of);
        off_diff += differences(s2_al, s2_of);
    }
    check(off4_ok && off_diff == 0, "decode +4B offset fallback is 0-ULP across step/pair/pairs/second_state");

    // 3. Isolated qNaN / +Inf / -Inf / -0.0 / FP32 subnormal row isolation.
    {
        auto qnan_pool = mx::full({4, heads, dim, dim}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
        mx::eval(qnan_pool);
        mx::synchronize();
    }
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float f32_sub = std::ldexp(1.0f, -149);
    auto sub_tile = mx::full({1, dim / 2, dim}, f32_sub, mx::float32);
    mx::eval(sub_tile);
    const uint32_t sub_bits = mx::slice(mx::view(sub_tile, mx::uint32), {0, 0, 0}, {1, 1, 1}).item<uint32_t>();
    check(sub_bits == 0x00000001u, "FP32 subnormal tile is 0x00000001");

    auto sp_head3 = mx::concatenate({sub_tile, mx::full({1, dim / 2, dim}, -0.0f, mx::float32)}, 1);
    auto sp_state = mx::concatenate({
        mx::full({1, dim, dim}, qnan, mx::float32),
        mx::full({1, dim, dim}, pinf, mx::float32),
        mx::full({1, dim, dim}, ninf, mx::float32),
        sp_head3,
        normal({heads - 4, dim, dim}, 1600, 0.05f, mx::float32),
    }, 0);
    auto sp_rec = mx::concatenate({
        mx::reshape(sp_state, {state_size}),
        normal({3 * width}, 1601, 0.05f, mx::float32),
    }, 0);
    auto sp_conv = normal({3, channels}, 1602);
    auto sp_conv1 = normal({3, channels}, 1603);
    const Inputs sp_in2{normal({2, channels}, 1604), normal({2, dim}, 1605),
                        normal({2, dim}, 1606), normal({2, heads}, 1607)};
    const Inputs sp_in4{normal({4, channels}, 1608), normal({4, dim}, 1609),
                        normal({4, dim}, 1610), normal({4, heads}, 1611)};
    mx::eval(sp_state, sp_rec, sp_conv, sp_conv1,
             sp_in2.combined, sp_in2.fa, sp_in2.ga, sp_in2.beta,
             sp_in4.combined, sp_in4.fa, sp_in4.ga, sp_in4.beta);

    // step_pair special isolation
    const std::array<Lane, 1> sp_l1{Lane{sp_conv, sp_state}};
    unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
    auto sp_pr_fast = step(sp_in2, sp_l1, layer, 0, true);
    auto sp_s2_fast = second_state(sp_rec);
    auto sp_rec_def_fast = second_state(sp_rec);
    const std::array<Lane, 2> sp_l2{Lane{sp_conv, sp_state}, Lane{sp_conv1, sp_rec_def_fast}};
    auto sp_pp_fast = step_pairs(sp_in4, sp_l2, layer, constants, 0);

    setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
    auto sp_pr_ref = step(sp_in2, sp_l1, layer, 0, true);
    auto sp_s2_ref = second_state(sp_rec);
    auto sp_rec_def_ref = second_state(sp_rec);
    const std::array<Lane, 2> sp_l2_ref{Lane{sp_conv, sp_state}, Lane{sp_conv1, sp_rec_def_ref}};
    auto sp_pp_ref = step_pairs(sp_in4, sp_l2_ref, layer, constants, 0);
    unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");

    eval_step(sp_pr_fast);
    eval_step(sp_pr_ref);
    mx::eval(sp_s2_fast, sp_s2_ref, sp_pp_fast.mixed, sp_pp_ref.mixed,
             sp_pp_fast.first[0].state, sp_pp_ref.first[0].state,
             sp_pp_fast.first[1].state, sp_pp_ref.first[1].state);

    // Finite slice: heads [3..64) (includes subnormal/-0.0 in head 3 and normal data in 4..63).
    auto finite_slice = [](const Array& st) {
        return mx::slice(st, {3, 0, 0}, {heads, dim, dim});
    };
    const int sp_diff =
        differences(finite_slice(sp_pr_fast.state[0]), finite_slice(sp_pr_ref.state[0])) +
        differences(finite_slice(sp_pr_fast.state[1]), finite_slice(sp_pr_ref.state[1])) +
        differences(finite_slice(sp_s2_fast), finite_slice(sp_s2_ref)) +
        differences(finite_slice(sp_pp_fast.first[0].state), finite_slice(sp_pp_ref.first[0].state)) +
        differences(finite_slice(sp_pp_fast.first[1].state), finite_slice(sp_pp_ref.first[1].state));
    const bool sp_finite_clean =
        !mx::any(mx::isnan(finite_slice(sp_pr_fast.state[1]))).item<bool>() &&
        !mx::any(mx::isinf(finite_slice(sp_pr_fast.state[1]))).item<bool>() &&
        !mx::any(mx::isnan(finite_slice(sp_s2_fast))).item<bool>() &&
        !mx::any(mx::isinf(finite_slice(sp_s2_fast))).item<bool>() &&
        !mx::any(mx::isnan(finite_slice(sp_pp_fast.first[1].state))).item<bool>() &&
        !mx::any(mx::isinf(finite_slice(sp_pp_fast.first[1].state))).item<bool>();
    const bool sp_head0_nan =
        mx::all(mx::isnan(mx::slice(sp_pr_fast.state[0], {0, 0, 0}, {1, dim, dim}))).item<bool>() &&
        mx::all(mx::isnan(mx::slice(sp_s2_fast, {0, 0, 0}, {1, dim, dim}))).item<bool>();
    const bool sp_ok = sub_bits == 0x00000001u && sp_diff == 0 && sp_finite_clean && sp_head0_nan;
    check(sp_ok, "decode qNaN/+Inf/-Inf/-0.0/subnormal row isolation is 0-ULP");
    if (env_diff == 0 && pair_diff == 0 && pairs_seq_ok && pairs_env_diff == 0 &&
        off4_ok && off_diff == 0 && sp_ok) {
        std::printf("PASS test_decode_state_vec4 env=%d pair=%d pairs=%d off4=%d sp=%d\n",
                    env_diff, pair_diff, pairs_env_diff, off_diff, sp_diff);
    }
}

void test_decode_chain() {
    using namespace decode;
    const std::string prefix = glm::layer_name(0) + ".self_attn.";
    constexpr std::array names{"q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj",
                               "b_proj", "f_b_proj", "g_b_proj", "o_proj"};
    constexpr int h = hidden, w = width, d = dim, hd = heads;
    const std::array out_dims{w, w, w, d, d, hd, w, w, h};
    const std::array in_dims{h, h, h, h, h, h, d, d, w};

    for (const int gate_bits : {4, 6, 8}) {
        const std::array<int, 9> bits{4, 4, 4, 8, 8, 8, gate_bits, gate_bits, 4};
        vf::Weights weights;
        for (size_t i = 0; i < names.size(); ++i) {
            const auto name = prefix + names[i];
            auto packed = mx::random::bits({out_dims[i], in_dims[i] * bits[i] / 32}, 4,
                                           mx::random::key(700 + gate_bits * 20 + i));
            auto scales = mx::astype(mx::random::uniform(
                Array(0.02f / (1 << bits[i])), Array(0.08f / (1 << bits[i])),
                {out_dims[i], in_dims[i] / 64}, mx::float32,
                mx::random::key(720 + gate_bits * 20 + i)), mx::bfloat16);
            auto biases = mx::astype(
                mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits[i]) - 1)), mx::bfloat16);
            mx::eval(packed, scales, biases);
            weights.tensors.emplace(name + ".weight", packed);
            weights.tensors.emplace(name + ".scales", scales);
            weights.tensors.emplace(name + ".biases", biases);
            weights.overrides.emplace(name, vf::Quant{64, bits[i]});
        }
        int seed = 760 + gate_bits * 10;
        for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
            weights.tensors.emplace(prefix + conv + ".weight", normal({w, 1, 4}, seed++, 0.5f));
        }
        weights.tensors.emplace(prefix + "A_log", normal({hd}, seed++, 0.5f, mx::float32));
        weights.tensors.emplace(prefix + "dt_bias", normal({w}, seed++, 0.5f, mx::float32));
        weights.tensors.emplace(prefix + "o_norm.weight", normal({d}, seed++, 0.5f));
        for (const auto& [name, data] : weights.tensors) mx::eval(data);

        glm::Parameters params;
        const auto bound = glm::bind_kda_decode(weights, params, 0, prefix);
        check(bound.has_value(), "bind_kda_decode for step_chain");
        if (!bound) continue;
        check(chain_ready(bound->inputs, bound->layer, bound->fb_mode, params.generation),
              "chain_ready must pass for step_chain");

        for (const int rows : {2, 3, 4, 5}) {
            auto x = normal({rows, h}, 800 + gate_bits * 16 + rows);
            auto conv = normal({3, channels}, 820 + gate_bits * 16 + rows);
            auto recurrent = normal({hd, d, d}, 840 + gate_bits * 16 + rows, 0.05f, mx::float32);
            mx::eval(x, conv, recurrent);

            // Check project(M) against M singleton project(1) calls at 0 ULP.
            const auto proj = project(x, bound->inputs);
            std::vector<Array> c_parts, fa_parts, ga_parts, b_parts;
            for (int r = 0; r < rows; ++r) {
                auto p1 = project(glm::row_slice(x, r, r + 1), bound->inputs);
                c_parts.push_back(std::move(p1.combined));
                fa_parts.push_back(std::move(p1.fa));
                ga_parts.push_back(std::move(p1.ga));
                b_parts.push_back(std::move(p1.beta));
            }
            const int proj_diff =
                differences(proj.combined, mx::concatenate(std::move(c_parts), 0)) +
                differences(proj.fa, mx::concatenate(std::move(fa_parts), 0)) +
                differences(proj.ga, mx::concatenate(std::move(ga_parts), 0)) +
                differences(proj.beta, mx::concatenate(std::move(b_parts), 0));
            check(proj_diff == 0, "kda::project M=2..5 matches singleton project at 0 ULP");

            const Lane lane{conv, recurrent};
            const auto expected = step_sequential(proj, lane, bound->layer, bound->fb_mode);
            for (const int vec4 : {1, 0}) {
                if (vec4 == 0) {
                    setenv("VESPERFORGE_GLM_KDA_STATE_VEC4", "0", 1);
                } else {
                    unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
                }
                const auto ch = step_chain_rows(proj, lane, bound->layer, bound->fb_mode, rows);
                int diff = differences(ch.mixed, expected.mixed);
                for (int c = 1; c <= rows; ++c) {
                    auto conv_c = mx::slice(ch.tail, {c - 1, 0}, {c + 2, channels});
                    auto state_c = materialize_chain_state(ch.state1, ch.factors, c);
                    diff += differences(conv_c, expected.conv[static_cast<size_t>(c - 1)]);
                    diff += differences(state_c, expected.state[static_cast<size_t>(c - 1)]);
                }
                check(diff == 0, "step_chain and materialize_chain_state match step_sequential at 0 ULP");
            }
            unsetenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
        }
        std::printf("PASS test_decode_chain gate_bits=%d M=2..5 vec4={1,0} 0 ULP\n", gate_bits);
    }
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
    test_decode_state_vec4();
    test_decode_chain();
    test_prefill_entry();
    test_prefill_qnan_poison_and_isolated_specials();
    test_prefill_4byte_offset_alignment();
    test_prefill_causal_and_groups_policy();
    test_prefill_cpu_and_env_fallbacks();
    test_prefill_prework_vec4_and_mechanics();
    test_prefill(1, 4096);
    test_prefill(4, 1024);
    test_prefill(1, 1025);
    return failures == 0 ? 0 : 1;
}
