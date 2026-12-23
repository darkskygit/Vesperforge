// Flash-Next / Qwen4-35B-A3B prefill MoE kernels against the stock gathered QMM.
// Build on macOS (Apple Silicon) with MLX:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_flash_prefill_moe.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate -o target/native_flash_prefill_moe
// Modes:
//   --check-headers   the gate/up kernel header resolves without MLX includes
//   --verify          the 64-row gate/up kernel equals the stock route (NAX)
//   --reuse-only      plan pair verdicts: requests never probe, and every key field counts
//   --verify-rows     the seg route equals the stock route at row counts off the 64 grid (NAX)
//   --bench-skew      down projection on 128-row against 96-row tiles under uniform and
//                     Zipf routing at the rows where the down tile height changed (NAX)
#include "flash_prefill_seg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <unordered_set>
#include <vector>

namespace {
namespace mx = vf::mx;
namespace seg = vf::flash_prefill_seg;
namespace gp = vf::glm_prefill_moe;
using vf::Array;

struct Geometry {
    const char* name;
    int experts, top_k, hidden, inner;
};

constexpr Geometry geometries[] = {{"qwen4", 256, 8, 2048, 512}, {"flash", 512, 10, 2560, 640}};

void check(bool ok, const std::string& message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

// Deterministic affine 4-bit banks of `experts` [n, k] matrices.
std::array<Array, 3> pack(int experts, int n, int k, uint32_t basis) {
    constexpr int group = 64, bits = 4;
    auto words = mx::arange(experts * n * (k * bits / 32), mx::uint32);
    words = mx::add(mx::multiply(words, Array(1664525u)), Array(basis));
    auto groups = mx::astype(mx::remainder(mx::arange(experts * n * (k / group), mx::int32), Array(29)), mx::float32);
    auto scale = mx::multiply(mx::add(groups, Array(1.0f)), Array(0.002f));
    auto bias = mx::multiply(scale, Array(-7.25f));
    auto out = std::array{mx::reshape(words, {experts, n, k * bits / 32}),
                          mx::reshape(mx::astype(scale, mx::bfloat16), {experts, n, k / group}),
                          mx::reshape(mx::astype(bias, mx::bfloat16), {experts, n, k / group})};
    mx::eval(out[0], out[1], out[2]);
    return out;
}

struct Routes {
    Array ids, rows;
};

// `top_k` distinct experts per token, sorted by expert. With `zipf`, expert e is drawn with
// weight 1 / (e + 1), so a few hot experts take most routes.
Routes route(const Geometry& g, int tokens, bool zipf) {
    std::vector<double> weight(g.experts);
    for (int e = 0; e < g.experts; ++e) {
        weight[e] = zipf ? 1.0 / (e + 1) : 1.0;
    }
    uint64_t state = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(tokens);
    const auto next = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) / static_cast<double>(1ull << 53);
    };
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> left = weight;
        for (int j = 0; j < g.top_k; ++j) {
            double total = 0;
            for (const double w : left) {
                total += w;
            }
            double pick = next() * total;
            int e = 0;
            while (e + 1 < g.experts && (pick -= left[e]) > 0) {
                ++e;
            }
            while (left[e] == 0) {
                --e;
            }
            left[e] = 0;
            pairs.emplace_back(e, t);
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](auto a, auto b) { return a.first < b.first; });
    std::vector<uint32_t> ids, rows;
    for (const auto& [e, t] : pairs) {
        ids.push_back(e);
        rows.push_back(t);
    }
    const mx::Shape shape{static_cast<int>(ids.size())};
    return {Array(ids.data(), shape, mx::uint32), Array(rows.data(), shape, mx::uint32)};
}

Array tokens_of(int rows, int hidden) {
    auto sequence = mx::arange(rows * hidden, mx::float32);
    return mx::reshape(mx::astype(mx::multiply(mx::sin(mx::multiply(sequence, Array(0.0731f))), Array(2.5f)),
                                  mx::bfloat16),
                       {rows, hidden});
}

bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto lhs = mx::contiguous(a);
    auto rhs = mx::contiguous(b);
    mx::eval(lhs, rhs);
    mx::synchronize();
    return std::memcmp(lhs.data<uint8_t>(), rhs.data<uint8_t>(), lhs.nbytes()) == 0;
}

struct ScopedEnv {
    const char* name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(name)) {
            had_prev = true;
            prev = old;
        }
        setenv(name, value, 1);
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

std::array<Array, 3> pack_quant(int experts, int n, int k, int group, int bits, uint32_t basis) {
    const int packed_words = k * bits / 32;
    auto words = mx::arange(experts * n * packed_words, mx::uint32);
    words = mx::add(mx::multiply(words, Array(1664525u)), Array(basis));
    auto groups = mx::astype(mx::remainder(mx::arange(experts * n * (k / group), mx::int32), Array(31)),
                             mx::float32);
    auto scale = mx::multiply(mx::add(groups, Array(1.0f)), Array(0.002f));
    auto bias = mx::multiply(scale, Array(-7.5f));
    std::array<Array, 3> out{
        mx::reshape(words, {experts, n, packed_words}),
        mx::reshape(mx::astype(scale, mx::bfloat16), {experts, n, k / group}),
        mx::reshape(mx::astype(bias, mx::bfloat16), {experts, n, k / group})
    };
    mx::eval(out[0], out[1], out[2]);
    return out;
}

Array isolated_extreme_bf16(int rows, int cols, uint16_t fill_bits, int stride) {
    constexpr std::array<uint16_t, 7> extremes{
        0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc0u, 0x0001u, 0x7f7fu
    };
    std::vector<uint16_t> host(static_cast<size_t>(rows) * static_cast<size_t>(cols), fill_bits);
    for (int r = 0; r < static_cast<int>(extremes.size()) && r < rows; ++r) {
        host[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>((r * stride) % cols)] =
            extremes[static_cast<size_t>(r)];
    }
    auto out = mx::view(Array(host.data(), {rows, cols}, mx::uint16), mx::bfloat16);
    mx::eval(out);
    return out;
}

std::unordered_set<const void*> poison_bf16_pool(const mx::Shape& shape, int count = 8) {
    mx::synchronize();
    mx::clear_cache();
    size_t elems = 1;
    for (const int dim : shape) {
        elems *= static_cast<size_t>(dim);
    }
    std::vector<uint16_t> host(elems, uint16_t{0x7fc0u});
    std::unordered_set<const void*> addrs;
    {
        std::vector<Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            auto buf = mx::view(Array(host.data(), shape, mx::uint16), mx::bfloat16);
            mx::eval(buf);
            addrs.insert(buf.data<void>());
            junk.push_back(std::move(buf));
        }
        mx::synchronize();
    }
    mx::synchronize();
    return addrs;
}

int verify_quant_guards() {
    namespace fp = vf::flash_prefill_moe;
    constexpr int experts = 8;
    constexpr int token_rows = 97;
    constexpr std::array counts{0, 65, 31, 67, 1, 13, 120, 4};
    std::vector<uint32_t> route_vec;
    std::vector<uint32_t> row_vec;
    for (uint32_t e = 0; e < counts.size(); ++e) {
        for (int n = 0; n < counts[e]; ++n) {
            route_vec.push_back(e);
            row_vec.push_back(static_cast<uint32_t>((route_vec.size() * 37 + 9) % token_rows));
        }
    }
    for (uint32_t r = 0; r < 8 && r < row_vec.size(); ++r) {
        row_vec[r] = r;
    }
    const mx::Shape route_shape{static_cast<int>(route_vec.size())};
    const Array ids(route_vec.data(), route_shape, mx::uint32);
    const Array row_map(row_vec.data(), route_shape, mx::uint32);
    mx::eval(ids, row_map);

    int checked = 0;
    for (const auto& g : geometries) {
        const auto x = tokens_of(token_rows, g.hidden);
        mx::eval(x);
        for (const int bits : {4, 5, 6, 8}) {
            for (const int group : {32, 64, 128}) {
                const auto gw = pack_quant(experts, g.inner, g.hidden, group, bits, 33253u);
                const auto uw = pack_quant(experts, g.inner, g.hidden, group, bits, 1013904223u);
                vf::Weights weights;
                weights.overrides.emplace("moe.gate_proj", vf::Quant{group, bits});
                weights.overrides.emplace("moe.up_proj", vf::Quant{group, bits});
                weights.tensors.emplace("moe.gate_proj.weight", gw[0]);
                weights.tensors.emplace("moe.gate_proj.scales", gw[1]);
                weights.tensors.emplace("moe.gate_proj.biases", gw[2]);
                weights.tensors.emplace("moe.up_proj.weight", uw[0]);
                weights.tensors.emplace("moe.up_proj.scales", uw[1]);
                weights.tensors.emplace("moe.up_proj.biases", uw[2]);

                const auto calls_before = fp::usage.calls;
                const auto got = fp::activate(weights, "moe", x, ids, row_map);
                check(got.has_value() && fp::usage.calls == calls_before + 1,
                      "activate did not dispatch supported quant geometry");
                const fp::Packed pg{gw[0], gw[1], gw[2]};
                const fp::Packed pu{uw[0], uw[1], uw[2]};
                const auto expected = fp::reference(x, pg, pu, ids, row_map, {}, group, bits);
                check(same_bits(*got, expected), "activate quant parity mismatch");
                ++checked;
            }
        }
    }

    // Check env switch, CPU fallback, invalid quant guards, extremes, lazy slice and qNaN pool reuse.
    const auto& g = geometries[0];
    constexpr int group = 64;
    constexpr int bits = 6;
    const auto gw = pack_quant(experts, g.inner, g.hidden, group, bits, 33253u);
    const auto uw = pack_quant(experts, g.inner, g.hidden, group, bits, 1013904223u);
    vf::Weights weights;
    weights.overrides.emplace("moe.gate_proj", vf::Quant{group, bits});
    weights.overrides.emplace("moe.up_proj", vf::Quant{group, bits});
    weights.tensors.emplace("moe.gate_proj.weight", gw[0]);
    weights.tensors.emplace("moe.gate_proj.scales", gw[1]);
    weights.tensors.emplace("moe.gate_proj.biases", gw[2]);
    weights.tensors.emplace("moe.up_proj.weight", uw[0]);
    weights.tensors.emplace("moe.up_proj.scales", uw[1]);
    weights.tensors.emplace("moe.up_proj.biases", uw[2]);
    const fp::Packed pg{gw[0], gw[1], gw[2]};
    const fp::Packed pu{uw[0], uw[1], uw[2]};
    const auto x = tokens_of(token_rows, g.hidden);
    mx::eval(x);

    {
        ScopedEnv off("VESPERFORGE_FLASH_PREFILL_GATE_UP", "0");
        const auto before = fp::usage.calls;
        check(!fp::activate(weights, "moe", x, ids, row_map).has_value() && fp::usage.calls == before,
              "activate env disable did not decline");
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        const auto before = fp::usage.calls;
        check(!fp::activate(weights, "moe", x, ids, row_map).has_value() && fp::usage.calls == before,
              "activate CPU fallback did not decline");
    }
    {
        const auto gw3 = pack_quant(experts, g.inner, g.hidden, 64, 3, 33253u);
        const auto uw3 = pack_quant(experts, g.inner, g.hidden, 64, 3, 1013904223u);
        vf::Weights bad3;
        bad3.overrides.emplace("moe.gate_proj", vf::Quant{64, 3});
        bad3.overrides.emplace("moe.up_proj", vf::Quant{64, 3});
        bad3.tensors.emplace("moe.gate_proj.weight", gw3[0]);
        bad3.tensors.emplace("moe.gate_proj.scales", gw3[1]);
        bad3.tensors.emplace("moe.gate_proj.biases", gw3[2]);
        bad3.tensors.emplace("moe.up_proj.weight", uw3[0]);
        bad3.tensors.emplace("moe.up_proj.scales", uw3[1]);
        bad3.tensors.emplace("moe.up_proj.biases", uw3[2]);
        const auto before = fp::usage.calls;
        const auto declined = fp::activate(bad3, "moe", x, ids, row_map);
        check(!declined.has_value() && fp::usage.calls == before,
              "activate unsupported bit width did not decline");
    }
    {
        weights.overrides["moe.up_proj"] = vf::Quant{32, bits};
        const auto before = fp::usage.calls;
        const auto declined = fp::activate(weights, "moe", x, ids, row_map);
        weights.overrides["moe.up_proj"] = vf::Quant{group, bits};
        check(!declined.has_value() && fp::usage.calls == before,
              "activate mismatched group size did not decline");
    }

    // Isolated per-row extremes including 0x7f7f, negative zero and subnormal 0x0001.
    {
        const auto ext_x = isolated_extreme_bf16(token_rows, g.hidden, 0x3e80u, 7);
        const auto before = fp::usage.calls;
        const auto got = fp::activate(weights, "moe", ext_x, ids, row_map);
        check(got.has_value() && fp::usage.calls == before + 1, "activate extreme dispatch failed");
        const auto expected = fp::reference(ext_x, pg, pu, ids, row_map, {}, group, bits);
        check(same_bits(*got, expected), "activate extreme parity mismatch");
    }

    // Column-strided non-contiguous lazy slice with an independent unevaluated reference view.
    {
        const auto pad_x = tokens_of(token_rows, g.hidden * 2);
        mx::eval(pad_x);
        const auto lazy_fused = mx::slice(pad_x, {0, 0}, {token_rows, g.hidden * 2}, {1, 2});
        const auto lazy_ref = mx::slice(pad_x, {0, 0}, {token_rows, g.hidden * 2}, {1, 2});
        check(!lazy_fused.is_available() && !lazy_ref.is_available(),
              "expected unevaluated lazy slice views for activate");
        const auto before = fp::usage.calls;
        const auto got = fp::activate(weights, "moe", lazy_fused, ids, row_map);
        check(got.has_value() && fp::usage.calls == before + 1, "activate lazy slice dispatch failed");
        const auto expected = fp::reference(lazy_ref, pg, pu, ids, row_map, {}, group, bits);
        check(same_bits(*got, expected), "activate lazy slice parity mismatch");
        check(!lazy_fused.flags().row_contiguous && !lazy_ref.flags().row_contiguous,
              "expected non-contiguous column-strided slice flags after eval");

        const auto strided_x = mx::slice(pad_x, {0, 0}, {token_rows, g.hidden * 2}, {1, 2});
        mx::eval(strided_x);
        check(!strided_x.flags().row_contiguous, "expected non-contiguous strided input before activate");
        const auto before_s = fp::usage.calls;
        const auto got_s = fp::activate(weights, "moe", strided_x, ids, row_map);
        check(got_s.has_value() && fp::usage.calls == before_s + 1, "activate strided dispatch failed");
        check(same_bits(*got_s, expected), "activate strided parity mismatch");
    }

    // Physical qNaN buffer pool poisoning reuse check with cache enabled.
    {
        const auto expected = fp::reference(x, pg, pu, ids, row_map, {}, group, bits);
        mx::eval(expected);
        const auto prev_limit = mx::set_cache_limit(256ull << 20);
        const auto poisoned = poison_bf16_pool({static_cast<int>(route_vec.size()), 1, g.inner});
        const auto got = fp::activate(weights, "moe", x, ids, row_map);
        check(got.has_value(), "activate qNaN pool reuse declined");
        mx::eval(*got);
        mx::synchronize();
        const bool reused = poisoned.contains(got->data<void>());
        const bool exact = same_bits(*got, expected);
        mx::set_cache_limit(prev_limit);
        check(reused && exact, "activate qNaN pool reuse verification failed");
    }

    std::cout << "{\"split_gate_up_bits_exact\":true,\"quant_cases\":" << checked
              << ",\"routed_rows\":" << route_vec.size() << "}\n";
    return 0;
}

// A request never probes: a lookup of a pair without a verdict, or of a pair that differs from a
// probed one in any key field, finds nothing and leaves the probe count unchanged.
int reuse_only() {
    const auto& g = geometries[0];
    const auto base_plan = gp::cap_tile_rows(gp::seg128, gp::gpu_cores());
    const seg::Pair base{base_plan, {0, base_plan.bm, 128, gp::seg_gx, 0}, g.hidden, g.inner, 64, 64, 4, 4};
    const auto probes = seg::usage.probes;
    const bool verdict = seg::qualify(base);
    check(seg::usage.probes == probes + 1, "the first qualification did not probe");
    check(seg::qualify(base) == verdict && seg::usage.probes == probes + 1, "a second qualification probed");
    check(seg::verdicts().find(base.key()) == verdict, "the verdict was not kept");
    auto vary = [&](auto&& change) {
        auto other = base;
        change(other);
        return !seg::verdicts().find(other.key()).has_value();
    };
    check(vary([](seg::Pair& p) { p.gu_bits = 6; }) && vary([](seg::Pair& p) { p.group = 128; }) &&
              vary([](seg::Pair& p) { p.down_bits = 5; }) && vary([](seg::Pair& p) { p.down_group = 32; }) &&
              vary([](seg::Pair& p) { p.down.bm = p.down.bm == 96 ? 128 : 96; }),
          "a key field does not separate verdicts");
    // Rows whose plan pair was not probed decline without probing.
    const int routes = 1500 * g.top_k;
    const auto declined = seg::passed(routes, g.experts, base);
    check(!declined && seg::usage.probes == probes + 1, "a lookup probed or found an unprobed pair");
    // Where down takes a seg plan (64 or more routes per expert), it shares the gate/up route
    // table at every reachable row count.
    for (const auto& geometry : geometries) {
        int pairs = 0;
        seg::Plan gate{}, down{};
        for (int rows = 1024; rows <= 8192; ++rows) {
            const int r = rows * geometry.top_k;
            const auto next_gate = gp::plan_for(r, geometry.experts, geometry.hidden, geometry.inner * 2);
            const auto next_down = seg::down_plan_for(r, geometry.experts, geometry.inner, geometry.hidden);
            check(r < 64 * geometry.experts || next_gate.bm == next_down.bm,
                  std::string("gate and down tiles differ at rows ") +
                                                    std::to_string(rows) + " of " + geometry.name);
            pairs += !(next_gate == gate && next_down == down);
            gate = next_gate;
            down = next_down;
        }
        std::cout << "{\"geometry\":\"" << geometry.name << "\",\"reachable_pairs\":" << pairs << "}\n";
    }
    std::cout << "{\"reuse_only\":true,\"probes\":" << seg::usage.probes - probes << "}\n";
    return 0;
}

// The seg route on rows off the 64 grid, with its prewarmed pairs, equals the stock route.
int verify_rows(bool full) {
    constexpr Geometry small[] = {{"aligned", 64, 4, 1024, 512}, {"tail", 64, 4, 1280, 640}};
    const auto row_counts = full ? std::array{1025, 1970, 3072, 3438, 4096}
                                 : std::array{1025, 1153, 1301, 1537, 2049};
    const auto verify = [&](const Geometry& g) {
        const auto gate = pack(g.experts, g.inner, g.hidden, 33253u);
        const auto up = pack(g.experts, g.inner, g.hidden, 1013904223u);
        const auto down = pack(g.experts, g.hidden, g.inner, 2654435761u);
        const gp::Packed pg{gate[0], gate[1], gate[2]}, pu{up[0], up[1], up[2]}, pd{down[0], down[1], down[2]};
        seg::Pair pair{{}, {}, g.hidden, g.inner, 64, 64, 4, 4};
        seg::prewarm(g.experts, g.top_k, pair);
        const auto probes = seg::usage.probes;
        for (const int rows : row_counts) {
            const auto x = tokens_of(rows, g.hidden);
            const auto [ids, row_map] = route(g, rows, true);
            const int routes = ids.shape(0);
            const auto found = seg::passed(routes, g.experts, pair);
            check(found.has_value(), std::string("no passed plan pair for rows ") + std::to_string(rows));
            const auto tiles = gp::scan_tiles(ids, g.experts, found->gate);
            auto activated = seg::gate_up(x, pg, pu, row_map, tiles, routes);
            auto expected = seg::reference_gate_up(x, pg, pu, ids, row_map);
            auto projected = gp::seg_down(expected, pd, seg::down_tiles_for(ids, g.experts, tiles, found->down), 64, 4);
            auto stock = mx::gather_qmm(expected, pd.weight, pd.scales, pd.biases, std::nullopt, ids, true, 64, 4,
                                        "affine", std::nullopt, true);
            check(same_bits(activated, expected) && same_bits(projected, stock),
                  std::string(g.name) + " seg route differs at rows " + std::to_string(rows));
            std::cout << "{\"geometry\":\"" << g.name << "\",\"experts\":" << g.experts << ",\"rows\":" << rows
                      << ",\"gate_bm\":" << found->gate.bm
                      << ",\"down_bm\":" << found->down.bm << ",\"ulp\":0}\n";
        }
        check(seg::usage.probes == probes, "a row count probed after the prewarm");
    };
    for (const auto& g : full ? geometries : small) {
        verify(g);
        mx::synchronize();
        mx::clear_cache();
    }
    return 0;
}

double median_ms(const std::function<Array()>& run) {
    mx::eval(run());
    std::vector<double> samples;
    for (int i = 0; i < 15; ++i) {
        const auto start = std::chrono::steady_clock::now();
        mx::eval(run());
        samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Down projection time on 128-row and on 96-row tiles at the row counts whose tile height
// moved from 96 to 128 rows, under uniform and Zipf routing.
int bench_skew() {
    for (const auto& g : geometries) {
        const auto down = pack(g.experts, g.hidden, g.inner, 2654435761u);
        const gp::Packed pd{down[0], down[1], down[2]};
        const int first = (96 * g.experts + g.top_k - 1) / g.top_k;
        const int last = (112 * g.experts - 1) / g.top_k;
        for (const int rows : {first, (first + last) / 2, last}) {
            for (const bool zipf : {false, true}) {
                const auto [ids, row_map] = route(g, rows, zipf);
                const int routes = ids.shape(0);
                const auto activated = mx::reshape(tokens_of(routes, g.inner), {routes, 1, g.inner});
                mx::eval(activated);
                double ms[2];
                int i = 0;
                for (const int bm : {128, 96}) {
                    const seg::Plan plan{0, bm, g.inner % 128 == 0 ? 128 : 64, gp::seg_gx, 0};
                    const auto tiles = gp::scan_tiles(ids, g.experts, plan);
                    ms[i++] = median_ms([&] { return gp::seg_down(activated, pd, tiles, 64, 4); });
                }
                std::cout << "{\"geometry\":\"" << g.name << "\",\"rows\":" << rows << ",\"routing\":\""
                          << (zipf ? "zipf" : "uniform") << "\",\"bm128_ms\":" << ms[0] << ",\"bm96_ms\":" << ms[1]
                          << ",\"bm128_gain\":" << (ms[1] - ms[0]) / ms[1] << "}\n";
            }
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string_view mode, coverage;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto& slot = arg == "--compact" || arg == "--full" ? coverage : mode;
        if (!slot.empty()) {
            return 2;
        }
        slot = arg;
    }
    uint64_t memory = 0;
    size_t size = sizeof(memory);
    const bool large_host = sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0 &&
                            memory >= (uint64_t{48} << 30);
    const bool full = coverage == "--full" || (coverage != "--compact" && large_host);
    try {
        if (mode == "--check-headers") {
            mx::set_default_device(mx::Device::cpu);
            const auto source = vf::flash_prefill_moe::metal_header();
            const bool ready = source.find("struct BaseNAXFrag") != std::string::npos &&
                               source.find("void gather_db") != std::string::npos &&
                               source.find("#include \"mlx/") == std::string::npos;
            std::cout << "{\"header_ready\":" << (ready ? "true" : "false") << "}\n";
            return ready ? 0 : 1;
        }
        mx::set_default_device(mx::Device::gpu);
        if (mode != "--bench-skew") {
            mx::set_cache_limit(0);
        }
        if (mode == "--reuse-only") {
            return reuse_only();
        }
        const bool nax = mx::metal::is_nax_available();
        if (mode == "--verify") {
            if (!nax) {
                std::cerr << "this mode needs a GPU with NAX\n";
                return 1;
            }
            return verify_quant_guards();
        }
        if (mode == "--verify-rows" || mode == "--bench-skew") {
            if (!nax) {
                std::cerr << "this mode needs a GPU with NAX\n";
                return 1;
            }
            return mode == "--verify-rows" ? verify_rows(full) : bench_skew();
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 2;
}
