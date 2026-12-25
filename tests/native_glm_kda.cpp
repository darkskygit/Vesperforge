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
    if (percore_groups(1) == heads) {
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
    // Isolate qNaN in lane 0, finite specials (true BF16 subnormal 0x0001 / -0.0 / +0.0) in lane 1,
    // and normal finite data in lane 2 so lane 0 NaNs cannot contaminate lanes 1..2.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float bf16_subnorm = std::ldexp(1.0f, -133);
    auto sub_tile = mx::full({steps / 3, width}, bf16_subnorm, mx::bfloat16);
    mx::eval(sub_tile);
    const uint16_t sub_bits = mx::slice(mx::view(sub_tile, mx::uint16), {0, 0}, {1, 1}).item<uint16_t>();
    check(sub_bits == 0x0001u, "BF16 subnormal tile is non-zero 0x0001");
    auto lane0_v = mx::full({steps, width}, qnan, mx::bfloat16);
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
        mx::slice(m_fused, {0, 0}, {steps, width}), mx::float32))).item<bool>();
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
    auto shift_bf16 = [](const Array& src) {
        const size_t n = src.size();
        auto pad = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(src, {static_cast<int>(n)})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {2}, {2 + static_cast<int>(n)}), src.shape());
    };
    auto shift_f32 = [](const Array& src) {
        const size_t n = src.size();
        auto pad = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(src, {static_cast<int>(n)})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {1}, {1 + static_cast<int>(n)}), src.shape());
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
    auto q_off = shift_bf16(q);
    auto k_off = shift_bf16(k);
    auto f_off = shift_bf16(forget);
    auto g_off = shift_bf16(gate);
    auto s_off = shift_f32(state);
    auto [decay, beta_s] = lane_gates(forget, beta, a_log, dt_bias);
    mx::eval(decay, beta_s);
    auto decay_off = shift_f32(decay);
    mx::eval(q_off, k_off, f_off, g_off, s_off, decay_off);
    const bool offsets_ok = q_off.offset() == 4 && k_off.offset() == 4 && f_off.offset() == 4 &&
                            g_off.offset() == 4 && s_off.offset() == 4 && decay_off.offset() == 4;
    if (!offsets_ok) {
        std::printf("  offsets: q=%lld k=%lld f=%lld g=%lld s=%lld decay=%lld\n",
                    static_cast<long long>(q_off.offset()), static_cast<long long>(k_off.offset()),
                    static_cast<long long>(f_off.offset()), static_cast<long long>(g_off.offset()),
                    static_cast<long long>(s_off.offset()), static_cast<long long>(decay_off.offset()));
    }
    check(offsets_ok, "sliced views preserve exact 4-byte buffer offset");

    auto [y_ref, s_ref] = rows_recurrence(q, k, v, decay, beta_s, state, table, batch, 4);
    auto m_ref = norm_gate(y_ref, gate, norm, table, batch, steps);
    auto [y_rows_off, s_rows_off] = rows_recurrence(q_off, k_off, v, decay_off, beta_s, s_off, table, batch, 4);
    auto [y_pc_off, s_pc_off] = percore_recurrence(
        q_off, k_off, v, f_off, beta, a_log, dt_bias, s_off, table, batch, 64);
    auto [m_fused_off, s_fused_off] = percore_recurrence_fused_gate(
        q_off, k_off, v, f_off, beta, g_off, a_log, dt_bias, norm, s_off, table, batch);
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
    test_prefill_qnan_poison_and_isolated_specials();
    test_prefill_4byte_offset_alignment();
    test_prefill_causal_and_groups_policy();
    test_prefill_cpu_and_env_fallbacks();
    test_prefill(1, 4096);
    test_prefill(4, 1024);
    test_prefill(1, 1025);
    return failures == 0 ? 0 : 1;
}
