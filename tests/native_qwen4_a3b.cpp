// Qwen4-35B-A3B (`qwen4_moe`, oQ4e-mtp layout) on the Flash-Next native
// path, on synthetic tensors at the real widths (GPU).
//
// Component checks (in process, each fused route against its stock MLX control, bit for bit):
//   K1  router: BF16 GEMV [256, 2048], fused softmax + top-8 and top-8 of probabilities (ties)
//   K2  decode MoE (E 256, K 8, H 2048, I 512): routed Q4_g64, shared Q8_g128 / g64 / g32,
//       widths 1, 2, 4, with and without the fused shared expert (VESPERFORGE_FLASH_DECODE_MOE_VERIFY)
//   K3  prefill MoE gate/up and sorted epilogue at (H 2048, I 512, top-8); HC bulk norm at 2048
//   K4  GDN with 16 key / 32 value heads: prefill prework, TB12 recurrence, fused decode
//   K5  QSA with 16 query heads: Q/K preparation (1, 2, 4 rows), indexed decode (GQA 8) against
//       the gathered SDPA control, NAX prefill against the 24-head kernel on the same rows
//   K6  PLE with 128-wide Q4_g32 rows: resident packed rows (1 and 2 tokens) against the gather
//   K7  HC-v2 at (H 2048, rank 256): every lane of a 2- or 4-row call equals its one-row call
//
// End to end (`e2e`): a 4-layer [GDN, GDN, GDN, QSA] trunk at full widths with the PLE layer,
// the native MTP head, a Q6_g64 head and Q8 projections. Each mode runs in its own process
// (route switches are read once per process) and writes every readout; the parent compares
// stock and fused runs bit for bit. Inside each run:
//   - a 2,300-token prompt (EOS inside) in 1,024-row chunks, sparse QSA decode past 2,051 keys
//   - MTP verification with forced accept and reject, then plain decodes that must equal a
//     session without MTP (rollback leaves exactly one plain decode's state)
//   - a ragged four-lane cohort prefill and width-4 / width-2 batch decode that must equal the
//     single-session prefill and decode of each lane
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   native/deepseek41.cpp tests/native_qwen4_a3b.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_qwen4_a3b
// target/native_qwen4_a3b [components|e2e|all] [--geometry a3b|80b]

#include "text.cpp"
#include "flash_fixture.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unordered_set>
#include <vector>

// text.cpp reads image rows through the vision library; this test feeds text only.
const mlx::core::array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("no vision embeddings in this test");
}

namespace {
using namespace vf::flash_test;
using vf::flash_test::normal;

float max_abs_diff(const Array& a, const Array& b) {
    auto d = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(d);
    return d.item<float>();
}

constexpr int trunk_layers = 4;

void build_model(vf::Model& model, const Geo& g) {
    build_flash_model(model, g, trunk_layers);
}

// ----------------------------------------------------------------------------------------
// Component checks.

void k1_router(const Geo& g) {
    std::printf("== K1 router (E %d, top-%d)\n", g.experts, g.top_k);
    for (int rows : {1, 2, 4}) {
        auto x = normal({rows, g.hidden}, 100 + rows, 1.0f);
        auto weight = normal({g.experts, g.hidden}, 200 + rows, 0.03f);
        Weights w;
        w.tensors.emplace("gate.weight", weight);
        const auto stock = w.linear(x, "gate", rows > 1);
        const auto fused = vf::flash_decode_moe::router_logits(x, weight);
        CHECK(mismatches(fused, stock) == 0, "router GEMV rows %d differs from stock", rows);

        // Coarse logits put many equal BF16 probabilities across the top-k boundary.
        auto logits = mx::astype(mx::round(mx::multiply(normal({rows, g.experts}, 300 + rows, 1.0f),
                                                        Array(4.0f))) / Array(4.0f), mx::bfloat16);
        const auto probabilities = mx::softmax(logits, -1, true);
        auto candidates = mx::argpartition(probabilities, g.experts - g.top_k, -1);
        auto ids = mx::slice(candidates, {0, g.experts - g.top_k}, {rows, g.experts});
        auto scores = mx::take_along_axis(probabilities, ids, -1);
        const auto [fid, fscore] = vf::flash_decode_moe::select_top_k(logits, g.top_k, true);
        const auto [pid, pscore] = vf::flash_decode_moe::select_top_k(probabilities, g.top_k);
        CHECK(mismatches(mx::astype(fid, mx::uint32), mx::astype(ids, mx::uint32)) == 0 &&
              mismatches(fscore, scores) == 0, "fused softmax top-k rows %d differs", rows);
        CHECK(mismatches(mx::astype(pid, mx::uint32), mx::astype(ids, mx::uint32)) == 0 &&
              mismatches(pscore, scores) == 0, "top-k of probabilities rows %d differs", rows);
    }
}

void k2_decode_moe(const Geo& g) {
    std::printf("== K2 decode MoE (H %d, I %d, E %d, K %d)\n", g.hidden, g.inner, g.experts, g.top_k);
    setenv("VESPERFORGE_FLASH_DECODE_MOE_VERIFY", "1", 1);
    for (int shared_group : {128, 64, 32}) {
        vf::Model model(false, false);
        model.top_k = g.top_k;
        model.normalize_top_k = true;
        moe_layer(model.weights, "layer", g, shared_group, 4000 + shared_group);
        auto plan = vf::flash_decode_moe::make_plan(model.weights, "layer.mlp", true);
        CHECK(plan.has_value(), "no fused plan for shared Q8_g%d", shared_group);
        if (plan) {
            CHECK(plan->hidden == g.hidden && plan->experts == g.experts &&
                  plan->shared_group == shared_group, "plan geometry");
        }
        for (int rows : {1, 2, 4}) {
            for (bool exact : {false, true}) {
                if (rows > 1 && !exact) {
                    continue;
                }
                vf::flash_decode_moe::State state;
                const auto before = vf::flash_decode_moe::counts.verified_layers;
                auto x = normal({rows, g.hidden}, 5000 + rows, 1.0f);
                try {
                    auto out = vf::moe(model, "layer.mlp", x, &state, exact);
                    mx::eval(out);
                } catch (const std::exception& e) {
                    CHECK(false, "shared g%d rows %d: %s", shared_group, rows, e.what());
                }
                CHECK(vf::flash_decode_moe::counts.verified_layers == before + 1,
                      "shared g%d rows %d: fused MoE not verified against stock", shared_group, rows);
            }
        }
    }
    unsetenv("VESPERFORGE_FLASH_DECODE_MOE_VERIFY");
}

void prefill_moe_rows(const Geo& g) {
    namespace seg = vf::flash_prefill_seg;
    std::printf("== Prefill MoE row boundary (E %d, K %d)\n", g.experts, g.top_k);
    vf::Model model(false, false);
    model.top_k = g.top_k;
    model.normalize_top_k = true;
    moe_layer(model.weights, "layer", g, 64, 6500);

    constexpr const char* mlp = "layer.mlp";
    const std::string bank = std::string(mlp) + ".switch_mlp";
    if (!g.a3b) {
        const auto down = bank + ".down_proj";
        affine(model.weights, down, {g.experts, g.hidden, g.inner}, 64, 8, 6508);
        const std::vector<uint32_t> signs(g.inner / 32, 0x91538db7u);
        model.weights.oqh = std::make_unique<vf::oqh::Topology>();
        model.weights.oqh->add(down, 128, g.inner, signs.data(), signs.size());
    }
    const bool available = vf::flash_prefill_moe::available(g.hidden, g.inner);
    seg::prewarm(model.weights, bank, g.hidden, g.top_k);
    const auto probes = seg::usage.probes;

    const int first_seg_row = g.a3b ? 128 : 205;
    for (int rows : {16, 64, 127, 128, 204, 205, 256, 512, 768, 1024}) {
        const auto x = normal({rows, g.hidden}, 6600 + rows, 1.0f);
        model.prefill_gate_up = false;
        const auto stock = vf::moe(model, mlp, x, nullptr);
        mx::eval(stock);

        const auto before = seg::usage.calls;
        model.prefill_gate_up = available;
        const auto out = vf::moe(model, mlp, x, nullptr);
        CHECK(mismatches(out, stock) == 0, "E %d rows %d differs from stock", g.experts, rows);
        CHECK(seg::usage.calls - before == (available && seg::requested() && rows >= first_seg_row ? 1u : 0u),
              "E %d rows %d unexpected seg dispatch", g.experts, rows);
    }

    const auto x = normal({256, g.hidden}, 6900, 1.0f);
    model.prefill_gate_up = false;
    const auto stock = vf::moe(model, mlp, x, nullptr);
    mx::eval(stock);
    model.prefill_gate_up = available;
    const auto before = seg::usage.calls;
    const auto* setting = std::getenv("VESPERFORGE_FLASH_PREFILL_SEG");
    const auto previous = setting ? std::optional<std::string>(setting) : std::nullopt;
    setenv("VESPERFORGE_FLASH_PREFILL_SEG", "0", 1);
    const auto disabled = vf::moe(model, mlp, x, nullptr);
    CHECK(mismatches(disabled, stock) == 0 && seg::usage.calls == before,
          "E %d VESPERFORGE_FLASH_PREFILL_SEG=0 must use stock MoE", g.experts);
    if (previous) {
        setenv("VESPERFORGE_FLASH_PREFILL_SEG", previous->c_str(), 1);
    } else {
        unsetenv("VESPERFORGE_FLASH_PREFILL_SEG");
    }

    mx::set_default_device(mx::Device::cpu);
    const auto cpu = vf::moe(model, mlp, x, nullptr);
    mx::eval(cpu);
    model.prefill_gate_up = false;
    const auto cpu_stock = vf::moe(model, mlp, x, nullptr);
    CHECK(mismatches(cpu, cpu_stock) == 0 && seg::usage.calls == before,
          "E %d CPU must use stock MoE", g.experts);
    mx::set_default_device(mx::Device::gpu);
    CHECK(seg::usage.probes == probes, "E %d request probed after prewarm", g.experts);
}

// Vary expert assignment by token and keep route density fixed across quantizations.
std::pair<Array, Array> seg_fixture_routes(const Geo& g, int rows, int unused_tail = 0) {
    std::vector<std::pair<uint32_t, uint32_t>> ordered;
    for (int row = 0; row < rows; ++row) {
        for (int lane = 0; lane < g.top_k; ++lane) {
            ordered.emplace_back((row * 53 + lane * 37) % g.experts,
                                 row < rows - unused_tail ? row : 0);
        }
    }
    std::sort(ordered.begin(), ordered.end());
    std::vector<uint32_t> experts, token_rows;
    for (const auto& [expert, row] : ordered) {
        experts.push_back(expert);
        token_rows.push_back(row);
    }
    const mx::Shape shape{rows * g.top_k};
    return {Array(experts.data(), shape, mx::uint32), Array(token_rows.data(), shape, mx::uint32)};
}

void prefill_seg_quantizations(const Geo& g) {
    namespace seg = vf::flash_prefill_seg;
    namespace gp = vf::glm_prefill_moe;
    if (!seg::requested() || gp::gpu_cores() != 20) {
        return;
    }
    constexpr int group = 64;
    const std::vector<uint32_t> signs(g.inner / 32, 0x91538db7u);
    const vf::oqh::Mask rotation{Array(signs.data(), {g.inner / 32}, mx::uint32), 128, g.inner, signs};
    for (int bits : {2, 3, 4, 8}) {
        Weights w;
        affine(w, "bank.gate_proj", {g.experts, g.inner, g.hidden}, group, bits, 7401);
        affine(w, "bank.up_proj", {g.experts, g.inner, g.hidden}, group, bits, 7402);
        affine(w, "bank.down_proj", {g.experts, g.hidden, g.inner}, group, bits, 7403);
        const auto bank = seg::banks(w, "bank", g.hidden);
        CHECK(bank.has_value(), "seg E %d Q%d bank declined", g.experts, bits);
        if (!bank) {
            continue;
        }
        const auto calls = seg::usage.calls;
        seg::prewarm(w, "bank", g.hidden, g.top_k);
        const auto probes = seg::usage.probes;
        seg::prewarm(w, "bank", g.hidden, g.top_k);
        CHECK(seg::usage.calls == calls && seg::usage.probes == probes,
              "seg E %d Q%d prewarm changed production calls or repeated a probe", g.experts, bits);
        for (int rows : {192, 205, 384, 512, 768, 1536, 3072}) {
            const int routes = rows * g.top_k;
            const auto x = normal({rows, g.hidden}, 7400 + rows, 1.0f);
            const auto [ids, row_map] = seg_fixture_routes(g, rows);
            const auto plan = seg::passed(routes, g.experts, bank->pair, rows);
            if (rows == 512) {
                const auto expected = (g.a3b ? bits == 4 : bits == 2) ? gp::db32 : gp::sb64;
                CHECK(plan && plan->gate == expected && plan->down == expected,
                      "seg E %d Q%d measured plan unavailable", g.experts, bits);
            }
            const auto before = seg::usage.calls;
            const auto out = seg::routed(w, "bank", x, ids, row_map);
            if (routes < 4 * g.experts) {
                CHECK(!out && seg::usage.calls == before,
                      "seg E %d Q%d rows %d took sparse routes", g.experts, bits, rows);
                continue;
            }
            const auto a = seg::reference_gate_up(x, bank->gate, bank->up, ids, row_map, {}, group, bits);
            const auto& down = bank->down;
            const auto stock_down = [&](const Array& activation) {
                return mx::gather_qmm(activation, down.weight, down.scales, down.biases, std::nullopt,
                                      ids, true, group, bits, "affine", std::nullopt, true);
            };
            CHECK(out && mismatches(*out, stock_down(a)) == 0 && seg::usage.calls == before + 1,
                  "seg E %d Q%d rows %d routed projection differs from stock", g.experts, bits, rows);
            if (rows == 768) {
                const auto rotated = seg::routed(w, "bank", x, ids, row_map, &rotation);
                CHECK(rotated && mismatches(*rotated, stock_down(vf::oqh::fwht(a, rotation))) == 0 &&
                      seg::usage.calls == before + 2,
                      "seg E %d Q%d rows %d rotated down differs from stock", g.experts, bits, rows);
            }
            if (rows != 512) {
                continue;
            }
            const auto after = seg::usage.calls;
            const int sparse = 4 * g.experts - 1;
            CHECK(!seg::routed(w, "bank", x, mx::slice(ids, {0}, {sparse}),
                              mx::slice(row_map, {0}, {sparse})),
                  "seg E %d Q%d took sparse routes", g.experts, bits);
            const auto narrow = mx::slice(x, {0, 0}, {rows, g.hidden - 64});
            CHECK(!seg::routed(w, "bank", narrow, ids, row_map),
                  "seg E %d Q%d took unsupported geometry", g.experts, bits);
            if (bits < 4) {
                auto mixed = bank->pair;
                mixed.down_bits = 4;
                CHECK(!seg::passed(127 * g.top_k, g.experts, mixed, 127) &&
                      !seg::passed(8193 * g.top_k, g.experts, bank->pair, 8193),
                      "seg E %d Q%d took an unmeasured pair", g.experts, bits);
            }
            const auto* value = std::getenv("VESPERFORGE_FLASH_PREFILL_SEG");
            const auto previous = value ? std::optional<std::string>(value) : std::nullopt;
            setenv("VESPERFORGE_FLASH_PREFILL_SEG", "0", 1);
            CHECK(!seg::routed(w, "bank", x, ids, row_map), "seg E %d Q%d ignored ENV=0", g.experts, bits);
            if (previous) {
                setenv("VESPERFORGE_FLASH_PREFILL_SEG", previous->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_FLASH_PREFILL_SEG");
            }
            mx::set_default_device(mx::Device::cpu);
            CHECK(!seg::routed(w, "bank", x, ids, row_map), "seg E %d Q%d ran on CPU", g.experts, bits);
            mx::set_default_device(mx::Device::gpu);
            CHECK(seg::usage.calls == after, "seg E %d Q%d fallback changed call count", g.experts, bits);
        }
        CHECK(seg::usage.probes == probes, "seg E %d Q%d request probed after prewarm", g.experts, bits);
    }
    mx::clear_cache();
}

void prefill_seg_mixed_tiles(const Geo& g) {
    namespace seg = vf::flash_prefill_seg;
    namespace gp = vf::glm_prefill_moe;
    if (!seg::requested() || gp::gpu_cores() != 20) {
        return;
    }
    constexpr auto ss = seg::TilesForPair{gp::sb64, gp::sb64};
    constexpr auto dd = seg::TilesForPair{gp::db32, gp::db32};
    constexpr auto sd = seg::TilesForPair{gp::sb64, gp::db32};
    using Anchors = std::array<std::optional<seg::TilesForPair>, 7>;
    constexpr auto none = std::nullopt;
    constexpr std::array qwen{
        Anchors{ss, dd, dd, sd, ss, ss, ss},
        Anchors{ss, ss, ss, ss, ss, ss, ss},
    };
    constexpr std::array flash{
        Anchors{none, sd, sd, sd, ss, ss, ss},
        Anchors{none, ss, ss, ss, ss, dd, ss},
    };
    for (int bits : {2, 3}) {
        const seg::Pair pair{{}, {}, g.hidden, g.inner, 64, 64, bits, 4};
        const auto selected = [&](int rows) {
            return seg::measured_tiles(rows, rows * g.top_k, g.experts, pair);
        };
        for (int index = 0; index < 7; ++index) {
            const int rows = 128 << index;
            const auto want = (g.a3b ? qwen : flash)[bits - 2][index];
            const auto got = selected(rows);
            CHECK(bool(got) == bool(want) && (!want || (got->gate == want->gate && got->down == want->down)),
                  "seg E %d Q%d+4 moved the %d-row anchor", g.experts, bits, rows);
        }
        for (int rows : {g.a3b ? 192 : 205, 384, 768, 1536, 3072, 6144, 8191}) {
            const auto got = selected(rows);
            CHECK(got && got->gate == ss.gate && got->down == ss.down,
                  "seg E %d Q%d+4 lost the %d-row band", g.experts, bits, rows);
        }
        CHECK(!selected(g.a3b ? 127 : 204) && !selected(8193),
              "seg E %d Q%d+4 left the measured row range", g.experts, bits);
    }
}

void prefill_seg_extended(const Geo& g) {
    namespace seg = vf::flash_prefill_seg;
    namespace gp = vf::glm_prefill_moe;
    if (!seg::requested() || gp::gpu_cores() != 20) {
        return;
    }
    struct Quantization {
        int group, gate, down;
    };
    std::vector<Quantization> cases{{64, 2, 2}, {64, 3, 3}, {64, 4, 4}, {64, 5, 5},
                                    {64, 6, 6}, {64, 8, 8}, {64, 2, 4}, {64, 3, 4}};
    cases.insert(cases.end(), {{32, 4, 4}, {32, 5, 5}, {32, 6, 6}, {32, 8, 8}, {32, 4, 6}});
    constexpr auto prefix = "bank";
    for (const auto [group, gate_bits, down_bits] : cases) {
        Weights w;
        affine(w, "bank.gate_proj", {g.experts, g.inner, g.hidden}, group, gate_bits, 7501);
        affine(w, "bank.up_proj", {g.experts, g.inner, g.hidden}, group, gate_bits, 7502);
        affine(w, "bank.down_proj", {g.experts, g.hidden, g.inner}, group, down_bits, 7503);
        const auto bank = seg::banks(w, prefix, g.hidden);
        CHECK(bank && bank->pair.group == group && bank->pair.down_group == group &&
                  bank->pair.gu_bits == gate_bits && bank->pair.down_bits == down_bits,
              "seg E %d invalid g%d %d+%d bank", g.experts, group, gate_bits, down_bits);
        if (!bank) {
            continue;
        }
        const bool mixed_low = gate_bits < 4 && gate_bits != down_bits;
        const std::vector<uint32_t> signs(g.inner / 32, 0x91538db7u);
        const vf::oqh::Mask rotation{
            Array(signs.data(), {g.inner / 32}, mx::uint32), 128, g.inner, signs};
        const auto calls = seg::usage.calls;
        const auto before_prewarm = seg::usage.probes;
        seg::prewarm(w, prefix, g.hidden, g.top_k);
        const auto probes = seg::usage.probes;
        seg::prewarm(w, prefix, g.hidden, g.top_k);
        CHECK(seg::usage.probes == probes && seg::usage.calls == calls,
              "seg E %d g%d %d+%d repeated probe or counted prewarm", g.experts, group, gate_bits, down_bits);

        if (mixed_low) {
            const auto distinct = gate_bits == 2 ? (g.a3b ? 3u : 2u) : (g.a3b ? 1u : 2u);
            CHECK(probes - before_prewarm == distinct,
                  "seg E %d Q%d+4 changed the number of distinct prewarm probes", g.experts, gate_bits);
        }

        for (int rows : {128, 256, 512, 768, 1024, 1536, 2048, 4096, 6144, 8192}) {
            if (group == 32 && !g.a3b && rows != 768 && rows != 1536 && rows != 2048) {
                continue;
            }
            if (rows == 6144 && !mixed_low) {
                continue;
            }
            if (group == 64 && !mixed_low && gate_bits != 5 && gate_bits != 6 && rows != 8192) {
                continue;
            }
            const int routes = rows * g.top_k;
            if (!seg::supports_rows(rows, routes, g.experts)) {
                continue;
            }
            const auto selected = seg::passed(routes, g.experts, bank->pair, rows);
            const bool hero = group == 32 && gate_bits == 4 && down_bits == 6;
            const bool low_long = group == 64 && rows == 8192 && gate_bits == down_bits && gate_bits < 4;
            const bool expanded = (rows == 768 && (mixed_low || group == 32 || gate_bits == 5 ||
                                                    gate_bits == 6)) ||
                                  (rows == 1536 && (mixed_low || !g.a3b)) ||
                                  (rows == 6144 && mixed_low) ||
                                  (rows == 2048 && !g.a3b && group == 64 && gate_bits == 5);
            if (low_long || expanded || (hero && rows == 512)) {
                CHECK(selected && selected->gate == gp::sb64 && selected->down == gp::sb64,
                      "seg E %d g%d %d+%d rows %d lost the measured plan",
                      g.experts, group, gate_bits, down_bits, rows);
            }

            if (g.a3b && mixed_low && gate_bits == 2 && rows == 1024) {
                CHECK(selected && selected->gate == gp::sb64 && selected->down == gp::db32,
                      "mixed precision lost its independently measured gate/up and down plans");
            }

            const bool check_offset = hero && rows == 512;
            const auto [ids, row_map] = seg_fixture_routes(g, rows, check_offset ? 3 : 0);
            auto x = normal({rows, g.hidden}, 7600 + rows, 1.0f);
            if (check_offset) {
                const std::array<uint16_t, 3> poison{0x7fc0u, 0x7f80u, 0xff80u};
                const Array words(poison.data(), {3, 1}, mx::uint16);
                auto flat = mx::concatenate({
                    mx::zeros({2}, mx::bfloat16),
                    mx::reshape(mx::slice(x, {0, 0}, {rows - 3, g.hidden}), {-1}),
                    mx::reshape(mx::broadcast_to(mx::view(words, mx::bfloat16), {3, g.hidden}), {-1})});
                x = mx::reshape(mx::slice(flat, {2}, {2 + rows * g.hidden}), {rows, g.hidden});
                mx::eval(x);
                CHECK(x.flags().row_contiguous && reinterpret_cast<uintptr_t>(x.data<void>()) % 8u == 4u,
                      "seg input must be a row-contiguous 1D slice at byte offset 4");
            }

            const auto before = seg::usage.calls;
            const auto result = seg::routed(w, prefix, x, ids, row_map, mixed_low ? &rotation : nullptr);
            if (!selected) {
                CHECK(!result && seg::usage.calls == before, "seg used an unqualified pair");
                continue;
            }
            auto active = seg::reference_gate_up(x, bank->gate, bank->up, ids, row_map, {}, group, gate_bits);
            if (mixed_low) {
                active = vf::oqh::fwht(active, rotation);
            }
            const auto& d = bank->down;
            const auto stock = mx::gather_qmm(active, d.weight, d.scales, d.biases, std::nullopt,
                                              ids, true, group, down_bits, "affine", std::nullopt, true);
            CHECK(result && mismatches(*result, stock) == 0 && seg::usage.calls == before + 1,
                  "seg E %d g%d %d+%d rows %d differs from stock",
                  g.experts, group, gate_bits, down_bits, rows);
            if (check_offset && result) {
                CHECK(mx::all(mx::isfinite(*result)).item<bool>(), "seg read an unrouted nonfinite token");
                const auto active_calls = seg::usage.calls;
                const auto* setting = std::getenv("VESPERFORGE_FLASH_PREFILL_SEG");
                const auto previous = setting ? std::optional<std::string>(setting) : std::nullopt;
                setenv("VESPERFORGE_FLASH_PREFILL_SEG", "0", 1);
                CHECK(!seg::routed(w, prefix, x, ids, row_map), "seg g32 ignored ENV=0");
                if (previous) {
                    setenv("VESPERFORGE_FLASH_PREFILL_SEG", previous->c_str(), 1);
                } else {
                    unsetenv("VESPERFORGE_FLASH_PREFILL_SEG");
                }
                mx::set_default_device(mx::Device::cpu);
                CHECK(!seg::routed(w, prefix, x, ids, row_map), "seg g32 ran on CPU");
                mx::set_default_device(mx::Device::gpu);
                CHECK(seg::usage.calls == active_calls, "seg g32 fallback changed call count");
            }
        }
        CHECK(seg::usage.probes == probes, "seg request probed after prewarm");
        mx::synchronize();
        mx::clear_cache();
    }
}

void prefill_seg_remaining(const Geo& g) {
    namespace seg = vf::flash_prefill_seg;
    namespace gp = vf::glm_prefill_moe;
    if (!seg::requested() || gp::gpu_cores() != 20) {
        return;
    }
    struct BankRange {
        int group, gate, down, first, last;
    };
    const int first = g.a3b ? 128 : 205;
    const std::array previous{
        BankRange{32, 2, 2, g.a3b ? first : 768, 8192},
        BankRange{32, 2, 4, first, 8192},
        BankRange{32, 3, 3, first, g.a3b ? 3072 : 8192},
        BankRange{32, 3, 4, first, 8192},
        BankRange{32, 3, 6, first, 8192},
        BankRange{64, 2, 2, 4097, 8192},
        BankRange{64, 3, 3, 4097, 8192},
        BankRange{64, 3, 6, first, 8192},
        BankRange{64, 4, 6, first, g.a3b ? 1408 : 2048},
    };
    std::vector<BankRange> added{
        BankRange{64, 2, 3, first, 8192},
        BankRange{128, 2, 2, first, 8192},
        BankRange{128, 3, 3, first, 8192},
        BankRange{128, 4, 4, g.a3b ? 512 : 256, g.a3b ? 1536 : 1792},
        BankRange{128, 5, 5, g.a3b ? 512 : 256, g.a3b ? 1536 : 1792},
    };
    if (!g.a3b) {
        added.push_back(BankRange{32, 6, 6, 1537, 2048});
        added.push_back(BankRange{32, 8, 8, 1537, 2048});
    }
    const std::array mixed_group_bands{
        BankRange{32, 2, 3, first, 8192},
        BankRange{128, 2, 3, first, 8192},
        BankRange{128, 2, 4, first, 8192},
        BankRange{128, 3, 4, first, 8192},
        BankRange{128, 3, 6, first, 8192},
        BankRange{128, 6, 6, first, g.a3b ? 1536 : 2048},
        BankRange{128, 8, 8, first, g.a3b ? 1536 : 2048},
    };

    const auto new_bands = g.a3b ? std::vector<BankRange>{
        BankRange{32, 5, 6, 128, 511},
        BankRange{32, 5, 6, 512, 1024},
        BankRange{64, 5, 6, 128, 511},
        BankRange{64, 5, 6, 512, 1024},
        BankRange{128, 5, 6, 128, 511},
        BankRange{128, 5, 6, 512, 1024},
        BankRange{128, 4, 6, 128, 511},
        BankRange{128, 4, 6, 512, 1024},
        BankRange{128, 4, 4, 128, 511},
        BankRange{128, 5, 5, 128, 511},
        BankRange{32, 3, 3, 3073, 4096},
        BankRange{32, 3, 3, 4097, 8192},
        BankRange{64, 5, 5, 129, 255},
    } : std::vector<BankRange>{
        BankRange{32, 5, 6, 205, 511},
        BankRange{32, 5, 6, 512, 1024},
        BankRange{64, 5, 6, 205, 511},
        BankRange{64, 5, 6, 512, 1024},
        BankRange{128, 5, 6, 205, 511},
        BankRange{128, 5, 6, 512, 1024},
        BankRange{128, 4, 6, 205, 511},
        BankRange{128, 4, 6, 1025, 2048},
        BankRange{128, 4, 4, 205, 255},
        BankRange{128, 5, 5, 205, 255},
        BankRange{32, 4, 6, 1537, 2048},
        BankRange{32, 2, 2, 205, 511},
        BankRange{32, 2, 2, 512, 767},
    };
    const auto wider_bands = g.a3b ? std::vector<BankRange>{
        BankRange{64, 6, 6, 129, 255},
        BankRange{64, 6, 6, 257, 383},
    } : std::vector<BankRange>{
        BankRange{64, 5, 5, 1537, 2047},
        BankRange{32, 5, 6, 1025, 1536},
        BankRange{64, 5, 6, 1025, 1536},
        BankRange{128, 5, 6, 1025, 1536},
    };
    const auto in_band = [](const auto& bands, int group, int gate, int down, int rows) {
        return std::ranges::any_of(bands, [&](const BankRange& range) {
            return group == range.group && gate == range.gate && down == range.down &&
                   rows >= range.first && rows <= range.last;
        });
    };

    // Compare all previously measured routes, including every tile parameter.
    std::printf("== Segmented prefill dispatch (E %d)\n", g.experts);
    constexpr std::array widths{2, 3, 4, 5, 6, 8};
    uint64_t fingerprint = 14695981039346656037ULL;
    int anchors = 0;
    const auto append = [&](int value) {
        fingerprint = (fingerprint ^ static_cast<uint64_t>(value)) * 1099511628211ULL;
    };
    for (const int group : {32, 64, 128}) {
        for (const int gate : widths) {
            for (const int down : widths) {
                const seg::Pair pair{{}, {}, g.hidden, g.inner, group, group, gate, down};
                for (int rows = first; rows <= 8192; ++rows) {
                    if (in_band(wider_bands, group, gate, down, rows)) {
                        continue;
                    }
                    const auto plan = seg::measured_tiles(rows, rows * g.top_k, g.experts, pair);
                    if (!plan) {
                        continue;
                    }
                    ++anchors;
                    for (int value : {group, gate, down, rows}) {
                        append(value);
                    }
                    for (const auto& tile : {plan->gate, plan->down}) {
                        for (int value : {tile.sched, tile.bm, tile.bk, tile.gx, tile.pad}) {
                            append(value);
                        }
                    }
                }
            }
        }
    }
    CHECK(anchors == (g.a3b ? 161837 : 169141) &&
          fingerprint == (g.a3b ? 0x397b577e612d4f00ULL : 0x5432ae10165aae5cULL),
          "seg E %d changed prior measured dispatch", g.experts);
    std::printf("seg E %d prior anchors %d fingerprint %016" PRIx64 "\n", g.experts, anchors, fingerprint);

    struct RejectedRow {
        int group, gate, down, rows;
    };
    const auto rejected = g.a3b ? std::vector<RejectedRow>{
        RejectedRow{32, 5, 6, 1536},
        RejectedRow{32, 5, 6, 3072},
        RejectedRow{32, 5, 6, 6144},
        RejectedRow{64, 5, 6, 1536},
        RejectedRow{64, 5, 6, 3072},
        RejectedRow{64, 5, 6, 6144},
        RejectedRow{128, 5, 6, 1536},
        RejectedRow{128, 5, 6, 3072},
        RejectedRow{128, 5, 6, 6144},
        RejectedRow{128, 4, 6, 1536},
        RejectedRow{128, 4, 6, 3072},
        RejectedRow{128, 4, 6, 6144},
        RejectedRow{128, 4, 4, 1792},
        RejectedRow{128, 5, 5, 1792},
        RejectedRow{32, 4, 6, 1536},
        RejectedRow{32, 4, 6, 3072},
        RejectedRow{32, 4, 6, 6144},
    } : std::vector<RejectedRow>{
        RejectedRow{32, 5, 6, 1536},
        RejectedRow{32, 5, 6, 3072},
        RejectedRow{32, 5, 6, 6144},
        RejectedRow{64, 5, 6, 1536},
        RejectedRow{64, 5, 6, 3072},
        RejectedRow{64, 5, 6, 6144},
        RejectedRow{128, 5, 6, 1536},
        RejectedRow{128, 5, 6, 3072},
        RejectedRow{128, 5, 6, 6144},
        RejectedRow{128, 4, 6, 768},
        RejectedRow{128, 4, 6, 3072},
        RejectedRow{128, 4, 6, 6144},
        RejectedRow{128, 4, 4, 1920},
        RejectedRow{128, 5, 5, 1920},
        RejectedRow{32, 4, 6, 3072},
        RejectedRow{32, 4, 6, 6144},
    };
    for (const auto [group, gate, down, rows] : rejected) {
        if (in_band(wider_bands, group, gate, down, rows)) {
            continue;
        }
        const seg::Pair pair{{}, {}, g.hidden, g.inner, group, group, gate, down};
        CHECK(!seg::measured_tiles(rows, rows * g.top_k, g.experts, pair),
              "seg E %d g%d %d+%d selected rejected row %d", g.experts, group, gate, down, rows);
    }

    const auto wider_rejected = g.a3b ? std::vector<RejectedRow>{
        RejectedRow{64, 6, 6, 1536},
        RejectedRow{64, 6, 6, 2048},
        RejectedRow{64, 6, 6, 3072},
        RejectedRow{64, 6, 6, 3584},
        RejectedRow{64, 6, 6, 4097},
        RejectedRow{64, 6, 6, 8192},
        RejectedRow{64, 5, 5, 320},
        RejectedRow{64, 5, 5, 1280},
        RejectedRow{64, 5, 5, 1792},
        RejectedRow{64, 5, 5, 2560},
        RejectedRow{64, 5, 5, 4096},
        RejectedRow{64, 5, 5, 6144},
        RejectedRow{64, 5, 5, 8192},
        RejectedRow{64, 4, 6, 1536},
        RejectedRow{64, 4, 6, 1792},
        RejectedRow{64, 4, 6, 3072},
        RejectedRow{64, 4, 6, 4096},
        RejectedRow{64, 4, 6, 6144},
        RejectedRow{64, 4, 6, 6145},
        RejectedRow{32, 5, 6, 1280},
        RejectedRow{32, 5, 6, 2048},
        RejectedRow{32, 5, 6, 2049},
        RejectedRow{32, 5, 6, 4096},
        RejectedRow{32, 5, 6, 4097},
        RejectedRow{32, 5, 6, 6145},
        RejectedRow{64, 5, 6, 1536},
        RejectedRow{64, 5, 6, 2048},
        RejectedRow{64, 5, 6, 2049},
        RejectedRow{64, 5, 6, 4096},
        RejectedRow{64, 5, 6, 5120},
        RejectedRow{64, 5, 6, 8192},
        RejectedRow{128, 5, 6, 1280},
        RejectedRow{128, 5, 6, 1792},
        RejectedRow{128, 5, 6, 2049},
        RejectedRow{128, 5, 6, 3584},
        RejectedRow{128, 5, 6, 4097},
        RejectedRow{128, 5, 6, 7168},
        RejectedRow{128, 4, 6, 1025},
        RejectedRow{128, 4, 6, 1537},
        RejectedRow{128, 4, 6, 3072},
        RejectedRow{128, 4, 6, 3584},
        RejectedRow{128, 4, 6, 4097},
        RejectedRow{128, 4, 6, 7168},
        RejectedRow{32, 4, 4, 1536},
        RejectedRow{32, 4, 4, 1537},
        RejectedRow{32, 4, 4, 2049},
        RejectedRow{32, 4, 4, 3584},
        RejectedRow{32, 4, 4, 5120},
        RejectedRow{32, 4, 4, 6145},
    } : std::vector<RejectedRow>{
        RejectedRow{64, 6, 6, 2048},
        RejectedRow{64, 6, 6, 2560},
        RejectedRow{64, 6, 6, 3073},
        RejectedRow{64, 6, 6, 6144},
        RejectedRow{64, 6, 6, 7168},
        RejectedRow{64, 5, 5, 2560},
        RejectedRow{64, 5, 5, 3073},
        RejectedRow{64, 5, 5, 4097},
        RejectedRow{64, 5, 5, 8192},
        RejectedRow{64, 4, 6, 3072},
        RejectedRow{64, 4, 6, 3073},
        RejectedRow{64, 4, 6, 5120},
        RejectedRow{64, 4, 6, 6145},
        RejectedRow{32, 5, 6, 2048},
        RejectedRow{32, 5, 6, 3072},
        RejectedRow{32, 5, 6, 3073},
        RejectedRow{32, 5, 6, 5120},
        RejectedRow{32, 5, 6, 8192},
        RejectedRow{64, 5, 6, 2048},
        RejectedRow{64, 5, 6, 3072},
        RejectedRow{64, 5, 6, 3073},
        RejectedRow{64, 5, 6, 4097},
        RejectedRow{64, 5, 6, 7168},
        RejectedRow{128, 5, 6, 2048},
        RejectedRow{128, 5, 6, 2560},
        RejectedRow{128, 5, 6, 3073},
        RejectedRow{128, 5, 6, 6144},
        RejectedRow{128, 5, 6, 8192},
        RejectedRow{128, 4, 6, 512},
        RejectedRow{128, 4, 6, 2560},
        RejectedRow{128, 4, 6, 3073},
        RejectedRow{128, 4, 6, 6144},
        RejectedRow{128, 4, 6, 8192},
        RejectedRow{32, 4, 4, 2048},
        RejectedRow{32, 4, 4, 2049},
        RejectedRow{32, 4, 4, 3073},
    };

    for (const auto [group, gate, down, rows] : wider_rejected) {
        const seg::Pair pair{{}, {}, g.hidden, g.inner, group, group, gate, down};
        CHECK(!seg::measured_tiles(rows, rows * g.top_k, g.experts, pair),
              "seg E %d g%d %d+%d selected rejected row %d", g.experts, group, gate, down, rows);
    }

    std::vector<BankRange> cases(previous.begin(), previous.end());
    cases.insert(cases.end(), added.begin(), added.end());
    cases.insert(cases.end(), mixed_group_bands.begin(), mixed_group_bands.end());
    cases.insert(cases.end(), new_bands.begin(), new_bands.end());
    cases.insert(cases.end(), wider_bands.begin(), wider_bands.end());
    const std::vector<uint32_t> signs(g.inner / 32, 0x91538db7u);
    const vf::oqh::Mask rotation{
        Array(signs.data(), {g.inner / 32}, mx::uint32), 128, g.inner, signs};
    for (const auto [group, gate, down, lo, hi] : cases) {
        const seg::Pair pair{{}, {}, g.hidden, g.inner, group, group, gate, down};
        const auto select = [&](int rows) {
            return seg::measured_tiles(rows, rows * g.top_k, g.experts, pair);
        };
        const auto shared = [](const auto& plan) {
            return plan && plan->gate == gp::sb64 && plan->down == gp::sb64;
        };
        bool continuous = true;
        for (int rows = lo; rows <= hi; ++rows) {
            continuous &= shared(select(rows));
        }
        CHECK(continuous, "seg E %d g%d %d+%d changed row range", g.experts, group, gate, down);
        const auto in_extension = [&](int rows) {
            return in_band(new_bands, group, gate, down, rows) ||
                   in_band(wider_bands, group, gate, down, rows);
        };
        const bool newly_measured = in_extension(lo);
        if (!newly_measured && !in_extension(hi + 1)) {
            CHECK(!select(hi + 1), "seg E %d g%d %d+%d took rows above its range", g.experts, group, gate, down);
        }
        const bool long_low = group == 64 && gate == down && gate < 4 && lo == 4097;
        if (long_low) {
            const auto old = select(4096);
            const auto tile = (g.a3b == (gate == 2)) ? gp::sb64 : gp::db32;
            CHECK(old && old->gate == tile && old->down == tile,
                  "seg E %d Q%d changed the 4096-row anchor", g.experts, gate);
        } else if (!newly_measured && !in_extension(lo - 1) && (group != 32 || gate < 4)) {
            CHECK(!select(lo - 1), "seg E %d g%d %d+%d took rows below its range", g.experts, group, gate, down);
        }

        Weights w;
        affine(w, "bank.gate_proj", {g.experts, g.inner, g.hidden}, group, gate, 7501);
        affine(w, "bank.up_proj", {g.experts, g.inner, g.hidden}, group, gate, 7502);
        affine(w, "bank.down_proj", {g.experts, g.hidden, g.inner}, group, down, 7503);
        const auto bank = seg::banks(w, "bank", g.hidden);
        CHECK(bank, "seg E %d g%d %d+%d rejected its bank", g.experts, group, gate, down);
        if (!bank) {
            continue;
        }
        const auto calls = seg::usage.calls;
        const auto before = seg::usage.probes;
        seg::prewarm(w, "bank", g.hidden, g.top_k);
        const auto probes = seg::usage.probes;
        if (gate < 4 && !newly_measured) {
            CHECK(probes - before == (long_low ? 0u : 1u),
                  "seg E %d g%d %d+%d changed the number of distinct probes",
                  g.experts, group, gate, down);
        }
        seg::prewarm(w, "bank", g.hidden, g.top_k);
        CHECK(seg::usage.calls == calls && seg::usage.probes == probes,
              "seg E %d g%d %d+%d repeated prewarm work", g.experts, group, gate, down);

        const auto* mask = group == 64 && gate == 2 && down == 3 ? &rotation : nullptr;
        const std::array rows_to_check{lo, (lo + hi) / 2, long_low ? hi - 1 : hi};
        for (int rows : rows_to_check) {
            const auto x = normal({rows, g.hidden}, 7600 + rows, 1.0f);
            const auto [ids, row_map] = seg_fixture_routes(g, rows);
            auto active = seg::reference_gate_up(x, bank->gate, bank->up, ids, row_map, {}, group, gate);
            if (mask) {
                active = vf::oqh::fwht(active, *mask);
            }
            const auto& d = bank->down;
            const auto stock = mx::gather_qmm(active, d.weight, d.scales, d.biases, std::nullopt,
                                              ids, true, group, down, "affine", std::nullopt, true);
            const auto selected = seg::passed(rows * g.top_k, g.experts, bank->pair, rows);
            CHECK(selected && selected->gate == gp::sb64 && selected->down == gp::sb64,
                  "seg E %d g%d %d+%d rows %d did not qualify the measured tile",
                  g.experts, group, gate, down, rows);
            const auto prior_calls = seg::usage.calls;
            const auto result = seg::routed(w, "bank", x, ids, row_map, mask);
            CHECK(result && seg::usage.calls == prior_calls + 1 && mismatches(*result, stock) == 0,
                  "seg E %d g%d %d+%d rows %d differs from stock", g.experts, group, gate, down, rows);
        }
        CHECK(seg::usage.probes == probes, "seg probed on the request path");
        mx::synchronize();
        mx::clear_cache();
    }
}

void k3_prefill(const Geo& g) {
    std::printf("== K3 prefill MoE, epilogue, HC bulk (H %d)\n", g.hidden);
    CHECK(vf::flash_prefill_moe::requested() ? vf::flash_prefill_moe::qualified(g.hidden, g.inner) : true,
          "prefill gate/up probe failed at (%d, %d)", g.hidden, g.inner);
    const auto probe_usage_before = vf::flash_moe_epilogue::usage;
    const auto probe_shared_before =
        vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed);
    CHECK(vf::flash_moe_epilogue::qualified(g.hidden, g.top_k), "epilogue probe failed at (%d, %d)",
          g.hidden, g.top_k);
    CHECK(vf::flash_moe_epilogue::usage.route_map_calls == probe_usage_before.route_map_calls &&
              vf::flash_moe_epilogue::usage.combine_calls == probe_usage_before.combine_calls &&
              vf::flash_moe_epilogue::usage.routed_rows == probe_usage_before.routed_rows &&
              vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed) ==
                  probe_shared_before,
          "epilogue probe mutated production usage counters");
    CHECK(vf::flash_hc_bulk::qualified(g.hidden), "HC bulk probe failed at %d", g.hidden);

    vf::Model model(false, false);
    model.top_k = g.top_k;
    model.normalize_top_k = true;
    moe_layer(model.weights, "layer", g, 128, 6100);
    auto x = normal({1024, g.hidden}, 6200, 1.0f);
    model.prefill_gate_up = false;
    setenv("VESPERFORGE_FLASH_PREFILL_SEG", "0", 1);
    setenv("VESPERFORGE_FLASH_MOE_EPILOGUE", "0", 1);
    auto stock = vf::moe(model, "layer.mlp", x, nullptr);
    mx::eval(stock);
    unsetenv("VESPERFORGE_FLASH_MOE_EPILOGUE");
    unsetenv("VESPERFORGE_FLASH_PREFILL_SEG");
    model.prefill_gate_up = vf::flash_prefill_moe::available(g.hidden, g.inner);
    if (model.prefill_gate_up) {
        vf::flash_prefill_seg::prewarm(model.weights, "layer.mlp.switch_mlp", g.hidden, model.top_k);
    }
    const auto calls = vf::flash_prefill_moe::usage.calls;
    const auto seg_calls = vf::flash_prefill_seg::usage.calls;
    const auto combines = vf::flash_moe_epilogue::usage.combine_calls;
    const auto shared_combines = vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed);
    auto fused = vf::moe(model, "layer.mlp", x, nullptr);
    mx::eval(fused);
    std::printf("   prefill gate/up %s, seg calls %" PRIu64 ", epilogue calls %" PRIu64
                ", shared epilogue calls %" PRIu64 "\n",
                model.prefill_gate_up ? "on" : "unavailable (no NAX)",
                vf::flash_prefill_seg::usage.calls - seg_calls,
                vf::flash_moe_epilogue::usage.combine_calls - combines,
                vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed) - shared_combines);
    CHECK(!model.prefill_gate_up || vf::flash_prefill_moe::usage.calls == calls + 1 ||
          vf::flash_prefill_seg::usage.calls == seg_calls + 1, "gate/up or seg_nax not used");
    CHECK(vf::flash_moe_epilogue::usage.combine_calls == combines + 1, "epilogue not used");
    CHECK(vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed) == shared_combines + 1,
          "shared epilogue fusion not used");
    CHECK(mismatches(fused, stock) == 0, "prefill MoE differs from stock (max %g)", max_abs_diff(fused, stock));

    // Bitwise parity and guard checks for shared MoE epilogue fusion.
    {
        struct ScopedEnv {
            std::string key;
            std::optional<std::string> prev;
            ScopedEnv(const char* k, const char* v) : key(k) {
                if (const char* cur = std::getenv(k)) prev = cur;
                if (v) setenv(k, v, 1);
                else unsetenv(k);
            }
            ~ScopedEnv() {
                if (prev) setenv(key.c_str(), prev->c_str(), 1);
                else unsetenv(key.c_str());
            }
        };
        auto memcmp_zero = [](const Array& a_in, const Array& b_in) {
            auto a = mx::contiguous(a_in);
            auto b = mx::contiguous(b_in);
            mx::eval(a, b);
            mx::synchronize();
            return a.shape() == b.shape() && a.dtype() == b.dtype() &&
                   std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
        };

        // (a) Raw uint16_t BF16 extremes (including selector) + 2B-offset row-contiguous Slice parity.
        constexpr int rows = 13;
        const int routes = rows * g.top_k;
        auto seq = mx::arange(routes, mx::uint32);
        auto pick_ids = mx::remainder(mx::add(mx::multiply(seq, Array(17u)), Array(5u)), Array(64u));
        auto order = mx::argsort(pick_ids);
        auto inv = mx::argsort(order);
        auto scores = mx::astype(
            mx::reshape(mx::random::uniform(Array(0.05f), Array(0.3f), {rows, g.top_k}, mx::float32,
                                            mx::random::key(6401)), {rows, g.top_k}),
            mx::bfloat16);
        auto flat_down = normal({1 + routes * g.hidden}, 6402, 1.0f);
        auto flat_sh = normal({1 + rows * g.hidden}, 6403, 1.0f);
        auto sel_init = normal({rows, 1}, 6404, 2.0f);
        mx::eval(inv, scores, flat_down, flat_sh, sel_init);
        mx::synchronize();

        auto u16_sh = mx::contiguous(mx::view(flat_sh, mx::uint16));
        auto u16_sel = mx::contiguous(mx::view(sel_init, mx::uint16));
        mx::eval(u16_sh, u16_sel);
        mx::synchronize();
        std::vector<uint16_t> sh_bits(u16_sh.data<uint16_t>(), u16_sh.data<uint16_t>() + u16_sh.size());
        static constexpr uint16_t kExtremes[] = {
            0x7f7fu, 0xff7fu, 0x8000u, 0x0001u, 0x8001u, 0x7fc0u
        };
        for (size_t i = 0; i < 6; ++i) {
            sh_bits[1 + i] = kExtremes[i];
        }
        Array flat_sh_ext = mx::view(Array(sh_bits.data(), {1 + rows * g.hidden}, mx::uint16), mx::bfloat16);
        mx::eval(flat_sh_ext);

        std::vector<uint16_t> sel_bits(u16_sel.data<uint16_t>(), u16_sel.data<uint16_t>() + u16_sel.size());
        sel_bits[0] = 0x8000u;
        sel_bits[1] = 0x7fc0u;
        sel_bits[2] = 0x7fe0u;
        sel_bits[3] = 0x7f7fu;
        sel_bits[4] = 0xff7fu;
        Array sel_raw = mx::view(Array(sel_bits.data(), {rows, 1}, mx::uint16), mx::bfloat16);
        mx::eval(sel_raw);

        auto down_off1 = mx::reshape(mx::slice(flat_down, {1}, {1 + routes * g.hidden}), {routes, g.hidden});
        auto sh_off1 = mx::reshape(mx::slice(flat_sh_ext, {1}, {1 + rows * g.hidden}), {rows, g.hidden});
        mx::eval(down_off1, sh_off1);
        mx::synchronize();
        CHECK(down_off1.flags().row_contiguous &&
              (reinterpret_cast<uintptr_t>(down_off1.data<void>()) % 8u) == 2u,
              "down_off1 must be row_contiguous with 2B offset");
        CHECK(sh_off1.flags().row_contiguous &&
              (reinterpret_cast<uintptr_t>(sh_off1.data<void>()) % 8u) == 2u,
              "sh_off1 must be row_contiguous with 2B offset");

        auto stock_unsorted = mx::reshape(mx::take(down_off1, inv, 0), {rows, g.top_k, g.hidden});
        auto stock_mixed = mx::sum(mx::multiply(stock_unsorted, mx::expand_dims(scores, -1)), -2);
        auto stock_out = mx::add(stock_mixed, mx::multiply(mx::sigmoid(sel_raw), sh_off1));
        mx::eval(stock_mixed, stock_out);
        mx::synchronize();

        auto fused_mixed = vf::flash_moe_epilogue::combine_sorted(down_off1, inv, scores);
        CHECK(memcmp_zero(fused_mixed, stock_mixed),
              "combine_sorted 2B-offset output differs from stock");

        // (b) 8-block qNaN buffer pool poisoning reuse assertion + memcmp == 0.
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<const void*> poisoned;
        {
            Array qnan_scalar(uint16_t{0x7fc0u}, mx::uint16);
            std::vector<Array> pool;
            for (int i = 0; i < 8; ++i) {
                pool.push_back(mx::view(mx::full({rows, g.hidden}, qnan_scalar, mx::uint16), mx::bfloat16));
            }
            mx::eval(pool);
            mx::synchronize();
            for (const auto& arr : pool) poisoned.insert(arr.data<void>());
        }
        const auto sh_before = vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed);
        auto fused_out = vf::flash_moe_epilogue::combine_sorted_add_shared(
            down_off1, inv, scores, sh_off1, sel_raw);
        mx::eval(fused_out);
        mx::synchronize();
        CHECK(vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed) == sh_before + 1,
              "combine_sorted_add_shared hit counter did not increment");
        CHECK(poisoned.contains(fused_out.data<void>()),
              "combine_sorted_add_shared output did not reuse 8-block poisoned qNaN pool buffer");
        CHECK(memcmp_zero(fused_out, stock_out),
              "combine_sorted_add_shared extreme + 2B-offset + qNaN output differs from stock");

        // (d) ScopedEnv =0, CPU device, and invalid shape/dtype single-factor negative guards.
        {
            auto x_small = normal({64, g.hidden}, 6410, 1.0f);
            Array ref_small(0.0f);
            {
                ScopedEnv off_epi("VESPERFORGE_FLASH_MOE_EPILOGUE", "0");
                ScopedEnv off_seg("VESPERFORGE_FLASH_PREFILL_SEG", "0");
                const bool prev_gate_up = model.prefill_gate_up;
                model.prefill_gate_up = false;
                ref_small = vf::moe(model, "layer.mlp", x_small, nullptr);
                mx::eval(ref_small);
                model.prefill_gate_up = prev_gate_up;
            }
            ScopedEnv off_sh("VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE", "0");
            const auto before_off = vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed);
            auto out_off = vf::moe(model, "layer.mlp", x_small, nullptr);
            mx::eval(out_off);
            CHECK(vf::flash_moe_epilogue::combine_shared_calls.load(std::memory_order_relaxed) == before_off,
                  "VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE=0 did not bypass shared epilogue fusion");
            CHECK(memcmp_zero(out_off, ref_small),
                  "VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE=0 output differs from stock at 0-ULP");
        }
        {
            ScopedEnv on_sh("VESPERFORGE_FLASH_MOE_SHARED_EPILOGUE", "1");
            mx::set_default_device(mx::Device::cpu);
            CHECK(!vf::flash_moe_epilogue::shared_requested(), "CPU device must disable shared_requested");
            CHECK(!vf::flash_moe_epilogue::shared_eligible(down_off1, inv, scores, sh_off1, sel_raw),
                  "CPU device must reject shared_eligible");
            mx::set_default_device(mx::Device::gpu);
        }
        {
            auto bad_sel = normal({rows, 2}, 6411, 1.0f);
            auto bad_inv = mx::astype(inv, mx::float32);
            CHECK(!vf::flash_moe_epilogue::shared_eligible(down_off1, inv, scores, sh_off1, bad_sel),
                  "invalid selector shape must reject shared_eligible");
            CHECK(!vf::flash_moe_epilogue::shared_eligible(down_off1, bad_inv, scores, sh_off1, sel_raw),
                  "non-integer inverse dtype must reject shared_eligible");
        }
    }

    auto xs = normal({256, 4 * g.hidden}, 6300, 1.0f);
    auto weight = normal({4 * g.hidden}, 6301, 0.1f);
    CHECK(mismatches(vf::flash_hc_bulk::normalize(xs, weight), vf::flash_hc_bulk::reference_norm(xs, weight)) == 0,
          "HC bulk norm differs");
}

void k4_gdn(const Geo& g) {
    std::printf("== K4 GDN (16 key / %d value heads)\n", g.value_heads);
    using namespace vf::attention_detail;
    Weights w;
    gdn_layer(w, "layer", g, 7000);
    const auto name = std::string("layer.linear_attn");
    // Prefill: prework and TB12 (rows 64..4096) against the stock graph.
    for (int rows : {64, 300, 2048}) {
        auto x = normal({rows, g.hidden}, 7100 + rows, 1.0f);
        const auto inputs = delta_inputs(w, name, x);
        const int channels = inputs.qkv.shape(1);
        auto history = normal({3, channels}, 7200 + rows, 1.0f);
        const auto& conv = w.get(name + ".conv1d.weight");
        CHECK(vf::gdn::prefill_prework_eligible(inputs.qkv, history, conv), "prework not eligible rows %d", rows);
        auto fast = vf::gdn::prefill_prework<false>(inputs.qkv, history, conv, eps);
        auto stock = delta_prework_stock(inputs.qkv, history, conv, DeltaVariant::FlashNext, true);
        CHECK(mismatches(fast.q, stock.q) == 0 && mismatches(fast.k, stock.k) == 0 &&
              mismatches(fast.v, stock.v) == 0 && mismatches(fast.tail, stock.tail) == 0,
              "prework rows %d differs from stock", rows);
        auto step = inputs.a + w.get(name + ".dt_bias");
        auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
        auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
        auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
        auto state = normal({1, g.value_heads, 128, 128}, 7300 + rows, 0.1f, mx::float32);
        auto reference = delta_scan(stock.q, stock.k, stock.v, decay, beta, state, false);
        CHECK(vf::gdn::tb12_eligible(stock.q, stock.k, stock.v, decay, beta, state), "TB12 not eligible");
        auto tb12 = vf::gdn::tb12(stock.q, stock.k, stock.v, decay, beta, state);
        CHECK(mismatches(tb12[0], reference[0]) == 0 && mismatches(tb12[1], reference[1]) == 0,
              "TB12 rows %d differs from the reference scan", rows);
    }

    // Opt-in chunked WY prefill kernel: parity, non-64 tails, extreme decays, 16K chain, guards.
    if (mx::metal::is_nax_available()) {
        struct ErrorStats {
            float max_abs = 0.0f;
            float p99_abs = 0.0f;
            float rel_rms = 0.0f;
            double cos_sim = 0.0;
            bool finite = true;
        };
        auto eval_stats = [](const Array& ref_in, const Array& act_in) -> ErrorStats {
            auto ref = mx::contiguous(mx::astype(ref_in, mx::float32));
            auto act = mx::contiguous(mx::astype(act_in, mx::float32));
            mx::eval(ref, act);
            mx::synchronize();
            const size_t n = ref.size();
            const float* r = ref.data<float>();
            const float* a = act.data<float>();
            ErrorStats s;
            std::vector<float> diffs(n);
            double sum_d2 = 0.0, sum_r2 = 0.0, sum_a2 = 0.0, dot = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const float rv = r[i];
                const float av = a[i];
                if (!std::isfinite(av)) {
                    s.finite = false;
                }
                const float d = std::fabs(av - rv);
                diffs[i] = d;
                if (d > s.max_abs) s.max_abs = d;
                sum_d2 += double(d) * double(d);
                sum_r2 += double(rv) * double(rv);
                sum_a2 += double(av) * double(av);
                dot += double(rv) * double(av);
            }
            if (!diffs.empty()) {
                const size_t idx99 = std::min(diffs.size() - 1, (diffs.size() * 99) / 100);
                std::nth_element(diffs.begin(), diffs.begin() + static_cast<ptrdiff_t>(idx99), diffs.end());
                s.p99_abs = diffs[idx99];
            }
            s.rel_rms = (sum_r2 > 0.0) ? static_cast<float>(std::sqrt(sum_d2 / sum_r2)) : static_cast<float>(std::sqrt(sum_d2));
            s.cos_sim = (sum_r2 > 0.0 && sum_a2 > 0.0) ? (dot / (std::sqrt(sum_r2) * std::sqrt(sum_a2))) : 1.0;
            return s;
        };
        // Default off: delta_scan with env unset must not dispatch chunk_wy.
        {
            const auto* prev = std::getenv("VESPERFORGE_GDN_PREFILL_WY");
            const auto saved = prev ? std::optional<std::string>(prev) : std::nullopt;
            unsetenv("VESPERFORGE_GDN_PREFILL_WY");
            CHECK(!vf::gdn::chunk_wy_enabled(), "chunk_wy must default to off");
            auto x = normal({64, g.hidden}, 7700, 1.0f);
            const auto inputs = delta_inputs(w, name, x);
            auto history = normal({3, inputs.qkv.shape(1)}, 7701, 1.0f);
            auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                           DeltaVariant::FlashNext, true);
            auto step = inputs.a + w.get(name + ".dt_bias");
            auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
            auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
            auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
            auto state = normal({1, g.value_heads, 128, 128}, 7702, 0.1f, mx::float32);
            const auto before = vf::gdn::chunk_wy_calls;
            auto def_out = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, true);
            mx::eval(def_out[0], def_out[1]);
            CHECK(vf::gdn::chunk_wy_calls == before, "chunk_wy dispatched when env unset");

            setenv("VESPERFORGE_GDN_PREFILL_WY", "1", 1);
            CHECK(vf::gdn::chunk_wy_enabled(), "chunk_wy_enabled must be true for =1");
            auto opt_out = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, true);
            mx::eval(opt_out[0], opt_out[1]);
            CHECK(vf::gdn::chunk_wy_calls == before + 1, "chunk_wy did not dispatch for =1");

            mx::set_default_device(mx::Device::cpu);
            CHECK(!vf::gdn::chunk_wy_eligible(pre.q, pre.k, pre.v, decay, beta, state),
                  "chunk_wy_eligible must reject CPU");
            mx::set_default_device(mx::Device::gpu);

            if (saved) setenv("VESPERFORGE_GDN_PREFILL_WY", saved->c_str(), 1);
            else unsetenv("VESPERFORGE_GDN_PREFILL_WY");
        }
        // Parity across exact-64 and non-64 tail lengths.
        for (int rows : {64, 65, 127, 300, 1024}) {
            auto x = normal({rows, g.hidden}, 7800 + rows, 1.0f);
            const auto inputs = delta_inputs(w, name, x);
            auto history = normal({3, inputs.qkv.shape(1)}, 7810 + rows, 1.0f);
            auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                           DeltaVariant::FlashNext, true);
            auto step = inputs.a + w.get(name + ".dt_bias");
            auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
            auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
            auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
            auto state = normal({1, g.value_heads, 128, 128}, 7820 + rows, 0.1f, mx::float32);
            auto ref = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, false);
            auto wy = vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, state);
            const auto os = eval_stats(ref[0], wy[0]);
            const auto ss = eval_stats(ref[1], wy[1]);
            CHECK(os.finite && ss.finite && os.cos_sim >= 0.9999 && ss.cos_sim >= 0.9999 &&
                  os.rel_rms <= 5e-3f && ss.rel_rms <= 5e-3f,
                  "chunk_wy rows %d parity failed (out cos %.6f rms %g, state cos %.6f rms %g)",
                  rows, os.cos_sim, os.rel_rms, ss.cos_sim, ss.rel_rms);
        }
        // Extreme decays: g = 0.0f, 1e-20f, 1.0f (zero NaN/Inf, exact recurrence).
        for (float gval : {0.0f, 1e-20f, 1.0f}) {
            constexpr int rows = 130;
            auto x = normal({rows, g.hidden}, 7850, 1.0f);
            const auto inputs = delta_inputs(w, name, x);
            auto history = normal({3, inputs.qkv.shape(1)}, 7851, 1.0f);
            auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                           DeltaVariant::FlashNext, true);
            auto decay = mx::full({1, rows, g.value_heads}, gval, mx::float32);
            auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
            auto state = normal({1, g.value_heads, 128, 128}, 7852, 0.1f, mx::float32);
            auto ref = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, false);
            auto wy = vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, state);
            const auto os = eval_stats(ref[0], wy[0]);
            const auto ss = eval_stats(ref[1], wy[1]);
            CHECK(os.finite && ss.finite && os.cos_sim >= 0.9999 && ss.cos_sim >= 0.9999 &&
                  os.rel_rms <= 5e-3f && ss.rel_rms <= 5e-3f,
                  "chunk_wy decay %g failed (out fin=%d cos %.6f rms %g, state fin=%d cos %.6f rms %g)",
                  gval, int(os.finite), os.cos_sim, os.rel_rms, int(ss.finite), ss.cos_sim, ss.rel_rms);
        }
        // Regression: tiny positive state (1e-36f) mixed with 0.0f must not produce +Inf scale / NaN.
        {
            const int rows = 128;
            auto x = normal({rows, g.hidden}, 7860, 1.0f);
            const auto inputs = delta_inputs(w, name, x);
            auto history = normal({3, inputs.qkv.shape(1)}, 7861, 1.0f);
            auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                           DeltaVariant::FlashNext, true);
            auto decay = mx::full({1, rows, g.value_heads}, 1e-10f, mx::float32);
            auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
            const size_t n_state = size_t(g.value_heads) * 128u * 128u;
            std::vector<float> tiny_buf(n_state, 0.0f);
            for (size_t i = 0; i < n_state; i += 2) {
                tiny_buf[i] = 1e-36f;
            }
            auto state = Array(tiny_buf.data(), {1, g.value_heads, 128, 128}, mx::float32);
            auto ref = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, false);
            auto wy = vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, state);
            const auto os = eval_stats(ref[0], wy[0]);
            const auto ss = eval_stats(ref[1], wy[1]);
            CHECK(os.finite && ss.finite && os.cos_sim >= 0.9999 && ss.cos_sim >= 0.9999 &&
                  os.rel_rms <= 5e-3f && ss.rel_rms <= 5e-3f,
                  "chunk_wy tiny state 1e-36f+0 failed (out fin=%d cos %.6f rms %g, state fin=%d cos %.6f rms %g)",
                  int(os.finite), os.cos_sim, os.rel_rms, int(ss.finite), ss.cos_sim, ss.rel_rms);
        }
        // 16K chained drift test (16 x 1024 carrying state).
        {
            auto s_ref = normal({1, g.value_heads, 128, 128}, 7900, 0.1f, mx::float32);
            auto s_wy = s_ref;
            double min_out_cos = 1.0;
            float max_out_rms = 0.0f;
            bool all_fin = true;
            for (int seg = 0; seg < 16; ++seg) {
                auto x = normal({1024, g.hidden}, 7910 + seg, 1.0f);
                const auto inputs = delta_inputs(w, name, x);
                auto history = normal({3, inputs.qkv.shape(1)}, 7930 + seg, 1.0f);
                auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                               DeltaVariant::FlashNext, true);
                auto step = inputs.a + w.get(name + ".dt_bias");
                auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
                auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
                auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
                auto ref = delta_scan(pre.q, pre.k, pre.v, decay, beta, s_ref, false);
                auto wy = vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, s_wy);
                const auto os = eval_stats(ref[0], wy[0]);
                all_fin = all_fin && os.finite;
                min_out_cos = std::min(min_out_cos, os.cos_sim);
                max_out_rms = std::max(max_out_rms, os.rel_rms);
                s_ref = ref[1];
                s_wy = wy[1];
                mx::eval(s_ref, s_wy);
                mx::synchronize();
            }
            const auto ss = eval_stats(s_ref, s_wy);
            CHECK(all_fin && ss.finite && min_out_cos >= 0.9999 && ss.cos_sim >= 0.9999 &&
                  max_out_rms <= 5e-3f && ss.rel_rms <= 5e-3f,
                  "chunk_wy 16K chain failed (min_out_cos %.6f max_out_rms %g, state_cos %.6f state_rms %g)",
                  min_out_cos, max_out_rms, ss.cos_sim, ss.rel_rms);
        }
    }
    // Decode: fused single-row update against the stock route on the same state.
    for (int step = 0; step < 3; ++step) {
        auto x = normal({1, g.hidden}, 7400 + step, 1.0f);
        const auto inputs = delta_inputs(w, name, x);
        vf::AttentionCache base;
        base.conv_tail = normal({3, inputs.qkv.shape(1)}, 7500 + step, 1.0f);
        base.recurrent = normal({1, g.value_heads, 128, 128}, 7600 + step, 0.1f, mx::float32);
        auto stock_cache = base;
        auto fused_cache = base;
        const auto before = vf::gdn::decode_calls;
        auto stock = delta_state(w, name, inputs, stock_cache, DeltaVariant::FlashNext, false);
        auto fused = delta_state(w, name, inputs, fused_cache, DeltaVariant::FlashNext, true);
        CHECK(vf::gdn::decode_calls == before + 1, "fused GDN decode not taken");
        CHECK(mismatches(fused, stock) == 0 && mismatches(*fused_cache.recurrent, *stock_cache.recurrent) == 0 &&
              mismatches(*fused_cache.conv_tail, *stock_cache.conv_tail) == 0,
              "fused GDN decode step %d differs (out %g)", step, max_abs_diff(fused, stock));
    }
}

void k5_qsa(const Geo& g) {
    std::printf("== K5 QSA (%d query heads)\n", g.q_heads);
    using namespace vf::attention_detail;
    const RotaryEmbedding rotary(false);
    auto qw = normal({256}, 8000, 0.1f), kw = normal({256}, 8001, 0.1f), iw = normal({128}, 8002, 0.1f);
    for (int width : {1, 2, 4}) {
        auto q_proj = normal({width, g.q_heads, 512}, 8100 + width, 1.0f);
        auto k_proj = normal({width, 2, 256}, 8200 + width, 1.0f);
        auto index_proj = normal({width, 5, 128}, 8300 + width, 1.0f);
        std::vector<int32_t> pos;
        for (int r = 0; r < width; ++r) {
            pos.insert(pos.end(), 3, 4000 + 7 * r);
        }
        Array positions(pos.data(), {width, 3}, mx::int32);
        std::optional<vf::flash_qk_prep::Scales> scales;
        auto prep = width == 1
            ? vf::flash_qk_prep::run(q_proj, k_proj, index_proj, positions, rotary.axes, rotary.inv_freq,
                                     false, 1.0f, qw, kw, iw, scales)
            : vf::flash_batch_qk_prep::run(q_proj, k_proj, index_proj, positions, rotary.axes,
                                           rotary.inv_freq, false, 1.0f, qw, kw, iw, scales);
        CHECK(prep.has_value(), "Q/K preparation declined width %d", width);
        if (!prep) {
            continue;
        }
        auto q = rope(centered_norm(mx::slice(q_proj, {0, 0, 0}, {width, g.q_heads, 256}), qw), positions, rotary);
        auto k = rope(centered_norm(k_proj, kw), positions, rotary);
        auto iq = rope(centered_norm(mx::slice(index_proj, {0, 0, 0}, {width, 4, 128}), iw), positions, rotary);
        auto kp = width == 1 ? mx::transpose((*prep)[1], {1, 0, 2}) : (*prep)[1];
        CHECK(mismatches((*prep)[0], q) == 0 && mismatches(kp, k) == 0 && mismatches((*prep)[2], iq) == 0,
              "Q/K preparation width %d differs from stock", width);
    }

    // Indexed decode against the gathered SDPA control (2,048 selected rows + tail).
    if (vf::qsa_indexed_decode::matches_stock_plan()) {
        for (int tail : {0, 3}) {
            const int context = 9000 + tail;
            auto q = normal({1, g.q_heads, 256}, 8400 + tail, 1.0f);
            auto k = mx::slice(normal({2, context + 17, 256}, 8401, 1.0f), {0, 0, 0}, {2, context, 256});
            auto v = mx::slice(normal({2, context + 17, 256}, 8402, 1.0f), {0, 0, 0}, {2, context, 256});
            std::vector<int32_t> ids;
            for (int block = 0; block < 512; ++block) {
                const int row = 4 * (block * ((context - tail) / 4) / 512);
                for (int c = 0; c < 4; ++c) ids.push_back(row + c);
            }
            for (int r = context - tail; r < context; ++r) ids.push_back(r);
            Array selected(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32);
            auto fused = vf::qsa_indexed_decode::attention(q, k, v, selected);
            CHECK(fused.has_value(), "indexed decode declined %d heads", g.q_heads);
            auto gather = [&](const Array& x) { return mx::transpose(mx::take(x, selected, 1), {1, 0, 2, 3}); };
            auto stock = mx::squeeze(mx::fast::scaled_dot_product_attention(
                mx::expand_dims(q, 2), gather(k), gather(v), 1.0f / 16.0f), 2);
            if (fused) {
                CHECK(mismatches(*fused, stock) == 0, "indexed decode tail %d differs from SDPA (max %g)",
                      tail, max_abs_diff(*fused, stock));
            }
        }
    } else {
        std::printf("   indexed decode: device does not use 128 SDPA partitions; skipped\n");
    }

    // NAX prefill: 16 heads (GQA 8) equal the 24-head kernel when each K/V head's rows hold
    // the same queries (fragment rows are independent).
    if (mx::metal::is_nax_available() && g.q_heads == 16) {
        const int rows = 64, past = 6000, keys = past + rows;
        auto q16 = normal({1, 16, rows, 256}, 8500, 1.0f);
        auto pad = normal({1, 4, rows, 256}, 8501, 1.0f);
        std::vector<Array> parts;
        for (int h = 0; h < 2; ++h) {
            parts.push_back(mx::slice(q16, {0, 8 * h, 0, 0}, {1, 8 * h + 8, rows, 256}));
            parts.push_back(mx::slice(pad, {0, 2 * h, 0, 0}, {1, 2 * h + 2, rows, 256}));
            parts.push_back(mx::slice(pad, {0, 2 * h, 0, 0}, {1, 2 * h + 2, rows, 256}));
        }
        auto q24 = mx::concatenate(parts, 1);
        auto kv = normal({1, 2, keys, 256}, 8502, 1.0f);
        auto vv = normal({1, 2, keys, 256}, 8503, 1.0f);
        std::vector<int32_t> sel;
        std::mt19937 rng(17);
        for (int r = 0; r < rows; ++r) {
            const int complete = (past + r + 1) / 4;
            std::vector<int32_t> picks(complete);
            std::iota(picks.begin(), picks.end(), 0);
            std::shuffle(picks.begin(), picks.end(), rng);
            picks.resize(512);
            std::sort(picks.begin(), picks.end());
            sel.insert(sel.end(), picks.begin(), picks.end());
        }
        Array indices(sel.data(), {rows, 512}, mx::int32);
        auto out16 = vf::qsa_native::nax_attention(q16, kv, vv, indices, past);
        auto out24 = vf::qsa_native::nax_attention(q24, kv, vv, indices, past);
        std::vector<Array> pick;
        for (int h = 0; h < 2; ++h) {
            pick.push_back(mx::slice(out24, {0, 0, 12 * h, 0}, {1, rows, 12 * h + 8, 256}));
        }
        CHECK(mismatches(out16, mx::concatenate(pick, 2)) == 0, "NAX 16 heads differ from the 24-head kernel");
        // The NAX route also needs oMLX's indexer metallibs beside libmlx; 16 heads qualify
        // exactly when 24 heads do.
        const bool nax24 = vf::qsa_native::native_available(mx::Device::gpu, vf::qsa_native::Route::nax,
                                                            mx::bfloat16, mx::bfloat16, 24);
        const bool nax16 = vf::qsa_native::native_available(mx::Device::gpu, vf::qsa_native::Route::nax,
                                                            mx::bfloat16, mx::bfloat16, 16);
        std::printf("   NAX QSA route: 24 heads %s, 16 heads %s (indexer metallibs %s)\n",
                    nax24 ? "on" : "off", nax16 ? "on" : "off",
                    vf::omlx_qsa::kernel_root().empty() ? "not installed" : "installed");
        CHECK(nax16 == nax24, "NAX probe differs between 16 and 24 heads");
    }
}

void k6_ple(const Geo& g) {
    std::printf("== K6 PLE (%d-wide rows)\n", g.ple_width);
    Weights w;
    ple_layer(w, "layer", g, 9100);
    const auto prefix = std::string("layer.ple.ple_embedding");
    const auto tables = vf::ple_detail::read_hash_tables(w, prefix);
    const auto shards = prefix + ".ngram_embedding.shards.";
    for (const auto& tokens : std::vector<std::vector<uint32_t>>{{17}, {eos_token}, {5, 123456}, {eos_token, 9}}) {
        std::array<uint32_t, 2> h_fast{77, eos_token}, h_stock{77, eos_token};
        std::optional<vf::ple_detail::HostShardCache> slot;
        const auto before = vf::ple_detail::host_packed_decode_calls;
        auto fast = vf::ple_detail::embeddings(w, shards, tokens, eos_token, tables, h_fast, true, &slot);
        auto stock = vf::ple_detail::embeddings(w, shards, tokens, eos_token, tables, h_stock, false);
        CHECK(vf::ple_detail::host_packed_decode_calls == before + 1, "packed PLE rows not used");
        CHECK(slot && slot->valid && slot->head_width == g.ple_width, "host shards width");
        CHECK((fast.shape() == mx::Shape{static_cast<int>(tokens.size()), g.hidden}), "PLE embedding width");
        CHECK(mismatches(fast, stock) == 0 && h_fast == h_stock, "packed PLE rows differ (%zu tokens)", tokens.size());
    }
}

void k7_hc_v2(const Geo& g) {
    std::printf("== K7 HC-v2 (H %d, rank %d)\n", g.hidden, g.rank);
    Weights w;
    hyper_connection(w, "hc", g, true, 9500);
    for (int rows : {2, 4}) {
        auto x = normal({rows, 4 * g.hidden}, 9600 + rows, 1.0f);
        auto branch = normal({rows, g.hidden}, 9700 + rows, 1.0f);
        auto gate = normal({rows, 4}, 9800 + rows, 1.0f);
        const vf::flash_hc_v2::ResidualWrite write{branch, gate};
        auto batch = vf::flash_hc_v2::project(w, "hc", x, true, &write);
        CHECK(batch.has_value(), "HC-v2 declined rows %d", rows);
        if (!batch) {
            continue;
        }
        for (int i = 0; i < rows; ++i) {
            auto row = [&](const Array& a) { return mx::slice(a, {i, 0}, {i + 1, a.shape(1)}); };
            auto b1 = row(branch);
            auto g1 = row(gate);
            const vf::flash_hc_v2::ResidualWrite one_write{b1, g1};
            auto one = vf::flash_hc_v2::project(w, "hc", row(x), true, &one_write);
            CHECK(one && mismatches(row(batch->mixed), one->mixed) == 0 &&
                  mismatches(row(batch->residual), one->residual) == 0 &&
                  mismatches(row(batch->injection), one->injection) == 0, "HC-v2 lane %d of %d", i, rows);
        }
        // The fused projection follows oMLX's rounding; report its distance from the stock graph.
        auto residual = vf::hc_write(x, branch, gate);
        auto normed = vf::hc_norm(residual, w.get("hc.hc_norm.weight"));
        auto mixed = vf::hc_mix(w, "hc", normed);
        std::printf("   rows %d: HC-v2 residual %s stock, mixed max |diff| %g\n", rows,
                    mismatches(batch->residual, residual) == 0 ? "==" : "!=", max_abs_diff(batch->mixed, mixed));
    }
}

// ----------------------------------------------------------------------------------------
// End to end.

struct Recorder {
    std::vector<std::string> names;
    std::vector<std::vector<float>> rows;

    void logits(const std::string& name, const std::vector<float>& values) {
        names.push_back(name);
        rows.push_back(values);
    }
    void tokens(const std::string& name, const std::vector<uint32_t>& ids) {
        std::vector<float> values;
        for (auto id : ids) {
            float f;
            std::memcpy(&f, &id, 4);
            values.push_back(f);
        }
        logits(name, values);
    }
    void floats(const std::string& name, const std::vector<float>& values) { logits(name, values); }

    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        const uint64_t count = names.size();
        out.write(reinterpret_cast<const char*>(&count), 8);
        for (size_t i = 0; i < names.size(); ++i) {
            const uint64_t n = names[i].size(), m = rows[i].size();
            out.write(reinterpret_cast<const char*>(&n), 8);
            out.write(names[i].data(), n);
            out.write(reinterpret_cast<const char*>(&m), 8);
            out.write(reinterpret_cast<const char*>(rows[i].data()), 4 * m);
        }
    }
    static Recorder load(const std::string& path) {
        Recorder r;
        std::ifstream in(path, std::ios::binary);
        uint64_t count = 0;
        in.read(reinterpret_cast<char*>(&count), 8);
        for (uint64_t i = 0; i < count && in; ++i) {
            uint64_t n = 0, m = 0;
            in.read(reinterpret_cast<char*>(&n), 8);
            std::string name(n, '\0');
            in.read(name.data(), n);
            in.read(reinterpret_cast<char*>(&m), 8);
            std::vector<float> values(m);
            in.read(reinterpret_cast<char*>(values.data()), 4 * m);
            r.names.push_back(name);
            r.rows.push_back(std::move(values));
        }
        return r;
    }
};

int run_e2e(const Geo& g, bool fused, const std::string& out_path) {
    mx::set_default_device(mx::Device::gpu);
    std::vector<uint8_t> plan;
    for (int i = 0; i < trunk_layers; ++i) {
        plan.push_back(static_cast<uint8_t>((i % 4 != 3 ? 1 : 0) | (i == 1 ? 2 : 0)));
    }
    void* handle = nullptr;
    ok(vf_text_model_new(plan.data(), plan.size(), eos_token, g.top_k, true, 64, 8, 0, false, false, &handle,
                         error_buffer, sizeof(error_buffer)), "model");
    auto& model = *static_cast<vf::Model*>(handle);
    if (fused) {
        vf_text_flash_batch_defaults(handle);
    } else {
        vf::precision::Routing routing{};
        routing.row_exact_qmv = vf::precision::Override::disabled;
        routing.gdn_decode_fused = vf::precision::Override::disabled;
        routing.gdn_prefill_prework = vf::precision::Override::disabled;
        routing.gdn_tb12 = vf::precision::Override::disabled;
        vf_text_model_set_routing(handle, &routing);
    }
    build_model(model, g);
    ok(vf_text_mtp_request(handle, error_buffer, sizeof(error_buffer)), "mtp request");
    ok(vf_text_model_check(handle, error_buffer, sizeof(error_buffer)), "model check");
    std::printf("   geometry: hidden %d, q heads %d, GDN value heads %d, experts %d, PLE width %d (%s)\n",
                model.flash_geom.hidden_size, model.flash_geom.q_heads, model.flash_geom.linear_v_heads,
                model.flash_geom.experts, model.flash_geom.ple_head_width,
                model.flash_geom.is_a3b() ? "Qwen4-35B-A3B" : "Flash-Next 80B");
    CHECK(model.flash_geom.is_a3b() == g.a3b, "geometry detection");

    Recorder rec;
    const int vocab = vf::vocabulary;
    std::vector<float> logits(vocab);
    const auto ids = prompt(2300, 1);
    const int P = static_cast<int>(ids.size());

    // B: plain greedy reference.
    void* b = nullptr;
    ok(vf_text_session_new_bounded(handle, 4096, &b, error_buffer, sizeof(error_buffer)), "session");
    std::vector<uint32_t> greedy{prefill(b, ids, logits)};
    rec.logits("B.seed", logits);
    std::vector<std::vector<float>> plain;
    for (int i = 0; i < 14; ++i) {
        greedy.push_back(decode(b, greedy.back(), P + i, logits));
        plain.push_back(logits);
        rec.logits("B.step" + std::to_string(i), logits);
    }
    rec.tokens("B.tokens", greedy);

    // A: the same prompt with the MTP head; verify with forced accept / reject.
    void* a = nullptr;
    ok(vf_text_session_new_bounded(handle, 4096, &a, error_buffer, sizeof(error_buffer)), "session");
    ok(vf_text_mtp_enable(a, error_buffer, sizeof(error_buffer)), "mtp enable");
    const uint32_t seed = prefill(a, ids, logits);
    CHECK(seed == greedy[0], "MTP session seed differs from the plain session");
    uint32_t draft = 0;
    ok(vf_text_mtp_draft(a, seed, &draft, error_buffer, sizeof(error_buffer)), "draft");
    std::vector<uint32_t> verify_log{draft};
    int index = 0;  // greedy[index] is the next trunk input, at position P + index.
    const bool pattern[] = {true, false, true, true, false, false, true};
    for (bool accept : pattern) {
        const uint32_t tok0 = greedy[index];
        const uint32_t draft1 = accept ? greedy[index + 1] : (greedy[index + 1] + 1) % vocab;
        vf::MtpStep step{};
        ok(vf_text_verify_mtp2(a, tok0, draft1, P + index, 2, &step, nullptr, vocab, 0, nullptr, error_buffer,
                               sizeof(error_buffer)), "verify");
        CHECK(step.count == (accept ? 2u : 1u), "verify count %u (accept %d)", step.count, accept);
        CHECK(step.tokens[0] == greedy[index + 1], "verify token 0");
        if (accept) {
            CHECK(step.tokens[1] == greedy[index + 2], "verify token 1");
        }
        verify_log.insert(verify_log.end(), {step.tokens[0], step.tokens[1], step.count, step.draft});
        index += static_cast<int>(step.count);
    }
    rec.tokens("A.verify", verify_log);
    // Plain decodes after the verifications equal the plain session at the same positions.
    for (int i = 0; i < 2; ++i) {
        const uint32_t next = decode(a, greedy[index], P + index, logits);
        CHECK(next == greedy[index + 1], "post-verify token %d", i);
        CHECK(logits == plain[index], "post-verify logits %d differ from plain decode", i);
        rec.logits("A.post" + std::to_string(i), logits);
        ++index;
    }
    uint64_t mtp_stats[8];
    vf_text_mtp_stats(a, mtp_stats);
    std::printf("   MTP: verify steps %" PRIu64 ", accepted %" PRIu64 ", committed %" PRIu64 "\n",
                mtp_stats[1], mtp_stats[2], mtp_stats[3]);

    // Four ragged lanes: cohort prefill + batch decode vs singles.
    const int lengths[] = {2300, 2140, 2236, 2124};
    std::vector<std::vector<uint32_t>> lane_ids;
    // Batch lanes start from single prefills (bit-identical caches); the cohort prefill
    // shares projections across lanes (other matmul tiling) and is checked by its seeds.
    std::vector<void*> singles, batch, cohort;
    std::vector<uint32_t> single_seeds;
    std::vector<std::vector<float>> single_logits;
    for (int lane = 0; lane < 4; ++lane) {
        lane_ids.push_back(prompt(lengths[lane], 10 + lane));
        void* s = nullptr;
        ok(vf_text_session_new_bounded(handle, 4096, &s, error_buffer, sizeof(error_buffer)), "session");
        single_seeds.push_back(prefill(s, lane_ids[lane], logits));
        singles.push_back(s);
        void* d = nullptr;
        ok(vf_text_session_new_bounded(handle, 4096, &d, error_buffer, sizeof(error_buffer)), "session");
        CHECK(prefill(d, lane_ids[lane], logits) == single_seeds.back(), "repeated prefill seed");
        batch.push_back(d);
        void* c = nullptr;
        ok(vf_text_session_new_bounded(handle, 4096, &c, error_buffer, sizeof(error_buffer)), "session");
        cohort.push_back(c);
    }
    rec.tokens("single.seeds", single_seeds);
    std::vector<uint32_t> cohort_seeds(4);
    {
        std::vector<std::vector<int32_t>> pos(4);
        for (int lane = 0; lane < 4; ++lane) {
            pos[lane] = positions(0, lengths[lane]);
        }
        for (int start = 0; start < 2300; start += 1024) {
            std::vector<VfCohortSegment> segments;
            std::vector<int> order;
            for (int lane = 0; lane < 4; ++lane) {
                if (start >= lengths[lane]) {
                    continue;
                }
                const int count = std::min(1024, lengths[lane] - start);
                const bool last = start + count == lengths[lane];
                segments.push_back({cohort[lane], lane_ids[lane].data() + start, pos[lane].data() + 3 * start,
                                    static_cast<uint32_t>(count), last ? vf_cohort_emit_seed : 0u});
                order.push_back(lane);
            }
            std::vector<uint32_t> seeds(segments.size());
            ok(vf_text_cohort_prefill_p(segments.data(), segments.size(), seeds.data(), vf::precision::exact,
                                        error_buffer, sizeof(error_buffer)), "cohort prefill");
            for (size_t i = 0; i < segments.size(); ++i) {
                if (segments[i].flags & vf_cohort_emit_seed) {
                    cohort_seeds[order[i]] = seeds[i];
                }
            }
        }
    }
    rec.tokens("cohort.seeds", cohort_seeds);
    CHECK(cohort_seeds == single_seeds, "cohort prefill seeds differ from single prefills");

    std::vector<uint32_t> tokens = single_seeds;
    std::vector<int> at(lengths, lengths + 4);
    for (int step = 0; step < 5; ++step) {
        const std::vector<int> active = step < 3 ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{0, 2};
        std::vector<vf::DecodeLane> lanes;
        for (int lane : active) {
            lanes.push_back({static_cast<vf::Session*>(batch[lane]), tokens[lane], at[lane]});
        }
        std::vector<uint32_t> next(lanes.size());
        std::vector<float> margins(lanes.size());
        ok(vf_flash_decode_batch_p(lanes.data(), lanes.size(), next.data(), margins.data(),
                                   vf::precision::exact, nullptr, error_buffer, sizeof(error_buffer)),
           "batch decode");
        for (size_t i = 0; i < active.size(); ++i) {
            const int lane = active[i];
            const uint32_t expect = decode(singles[lane], tokens[lane], at[lane], logits);
            const float margin = vf::top_two_margin(logits);
            CHECK(next[i] == expect, "batch width %zu lane %d step %d token", active.size(), lane, step);
            CHECK(std::memcmp(&margin, &margins[i], 4) == 0,
                  "batch width %zu lane %d step %d margin %.9g vs single %.9g", active.size(), lane, step,
                  margins[i], margin);
            tokens[lane] = expect;
            ++at[lane];
        }
        rec.tokens("batch.next" + std::to_string(step), next);
        rec.floats("batch.margins" + std::to_string(step), margins);
    }

    uint64_t moe[3], qsa[4], singleton[5], hc[2];
    vf_flash_decode_moe_counts(moe);
    vf_flash_qsa_counts(qsa);
    vf_flash_singleton_counts(singleton);
    vf_flash_hc_v2_counts(hc);
    std::printf("   routes: fused MoE layers %" PRIu64 ", GDN decode %" PRIu64 ", prework %" PRIu64
                ", TB12 %" PRIu64 ", Q/K prep %" PRIu64 ", indexed QSA %" PRIu64 ", singleton rows %" PRIu64
                ", NAX rows %" PRIu64 ", portable rows %" PRIu64 ", HC-v2 %" PRIu64 ", PLE packed %" PRIu64
                ", gate/up %" PRIu64 ", epilogue %" PRIu64 ", HC bulk %" PRIu64 "\n",
                moe[0], vf_flash_gdn_decode_count(), vf_flash_gdn_prefill_prework_count(),
                vf::gdn::tb12_counts.calls, vf_flash_qk_prep_count(), vf_flash_qsa_indexed_decode_count(),
                singleton[0], qsa[2], qsa[1], hc[0], vf_flash_ple_packed_count(),
                vf::flash_prefill_moe::usage.calls, vf::flash_moe_epilogue::usage.combine_calls,
                vf::flash_hc_bulk::norm_calls);
    if (fused) {
        CHECK(moe[0] > 0 && vf_flash_gdn_decode_count() > 0 && vf_flash_gdn_prefill_prework_count() > 0 &&
              vf::gdn::tb12_counts.calls > 0 && vf_flash_qk_prep_count() > 0 && singleton[0] > 0 &&
              vf_flash_ple_packed_count() > 0 && vf::flash_moe_epilogue::usage.combine_calls > 0,
              "a fused route was not taken");
    } else {
        // The MTP head binds its fused expert kernels in every mode: one layer for the first
        // draft, one per verification for the predicted draft and one more when a rejected step
        // drafts again. Trunk MoE layers stay on the stock gathered QMM here.
        CHECK(moe[0] <= 2 * mtp_stats[1] - mtp_stats[2] + 1 && vf_flash_gdn_decode_count() == 0 && vf_flash_gdn_prefill_prework_count() == 0 &&
              vf::gdn::tb12_counts.calls == 0 && vf_flash_qk_prep_count() == 0 && singleton[0] == 0 &&
              vf_flash_qsa_indexed_decode_count() == 0 && hc[0] == 0 && qsa[2] == 0 &&
              vf::flash_prefill_moe::usage.calls == 0 && vf::flash_prefill_seg::usage.calls == 0 &&
              vf::flash_moe_epilogue::usage.combine_calls == 0,
              "the stock control took a fused route");
    }

    for (auto* s : singles) vf_text_session_free(s);
    for (auto* s : cohort) vf_text_session_free(s);
    for (auto* s : batch) vf_text_session_free(s);
    vf_text_session_free(a);
    vf_text_session_free(b);
    vf_text_model_free(handle);
    rec.save(out_path);
    std::printf("   e2e %s: %d failure(s)\n", fused ? "fused" : "stock", failures);
    return failures == 0 ? 0 : 1;
}

// Route switches per mode. Fused modes start from the scoped Flash JSONL defaults.
const std::map<std::string, std::vector<std::pair<const char*, const char*>>>& modes() {
    static const std::map<std::string, std::vector<std::pair<const char*, const char*>>> table{
        {"stock", {{"VESPERFORGE_FLASH_DECODE_MOE", "0"}, {"VESPERFORGE_FLASH_PREFILL_GATE_UP", "0"},
                   {"VESPERFORGE_FLASH_PREFILL_SEG", "0"}, {"VESPERFORGE_FLASH_BATCH_QSA", "0"},
                   {"VESPERFORGE_FLASH_MOE_EPILOGUE", "0"}, {"VESPERFORGE_FLASH_QSA_INDEXED_DECODE", "0"},
                   {"VESPERFORGE_FLASH_BATCH_INDEXED_QSA", "0"}, {"VESPERFORGE_FLASH_PREP_QK", "0"},
                   {"VESPERFORGE_FLASH_BATCH_QK_PREP", "0"}, {"VESPERFORGE_FLASH_QSA_INDEX_BANK", "0"},
                   {"VESPERFORGE_FLASH_QSA_F32_BANK", "0"}, {"VESPERFORGE_PLE_PACKED_ROW", "0"},
                   {"VESPERFORGE_FLASH_QSA_SINGLETON", "0"}, {"VESPERFORGE_FLASH_QSA_TOPK", "0"},
                   {"VESPERFORGE_FLASH_QSA_PAIR", "0"}, {"VESPERFORGE_QSA_NATIVE", "0"},
                   {"VESPERFORGE_FLASH_HC_V2", "0"}, {"VESPERFORGE_FLASH_HC_CROSS_WRITE", "0"},
                   {"VESPERFORGE_FLASH_PREFILL_HC_BULK", "0"}, {"VESPERFORGE_FLASH_ROUTER_GEMV", "0"},
                   {"VESPERFORGE_FLASH_FUSED_ROUTER_SOFTMAX", "0"},
                   {"VESPERFORGE_FLASH_EXACT_ROUTER_SELECT", "0"}, {"VESPERFORGE_FLASH_BATCH_HOIST", "0"},
                   {"VESPERFORGE_FLASH_COMPILE_ISLAND", "0"}, {"VESPERFORGE_PLE_PREFILL_FUSE", "0"},
                   {"VESPERFORGE_QSA_INDEX_KEYS_FUSE", "0"}}},
        // Every exact-preserving fused route, the NAX QSA prefill kept on the portable control.
        {"fused", {{"VESPERFORGE_FLASH_HC_V2", "0"}, {"VESPERFORGE_FLASH_HC_CROSS_WRITE", "0"},
                   {"VESPERFORGE_QSA_NATIVE", "0"}, {"VESPERFORGE_FLASH_ROUTER_GEMV", "1"},
                   {"VESPERFORGE_FLASH_FUSED_ROUTER_SOFTMAX", "1"}}},
        // Production Flash JSONL routes, including HC-v2 / cross-write and NAX QSA prefill.
        {"fused-all", {{"VESPERFORGE_FLASH_ROUTER_GEMV", "1"}, {"VESPERFORGE_FLASH_FUSED_ROUTER_SOFTMAX", "1"}}},
    };
    return table;
}

int spawn(const std::string& self, const std::string& mode, const std::string& geo, const std::string& out) {
    std::string command;
    for (const auto& [key, value] : modes().at(mode)) {
        command += std::string(key) + "=" + value + " ";
    }
    command += "'" + self + "' e2e-run " + mode + " " + geo + " '" + out + "'";
    std::printf("-- %s\n", command.c_str());
    std::fflush(stdout);
    const int status = std::system(command.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

bool compare(const std::string& lhs_path, const std::string& rhs_path, const char* label) {
    const auto lhs = Recorder::load(lhs_path);
    const auto rhs = Recorder::load(rhs_path);
    bool same = lhs.names == rhs.names && !lhs.names.empty();
    size_t first = 0;
    float worst = 0;
    int different = 0;
    for (size_t i = 0; i < std::min(lhs.rows.size(), rhs.rows.size()); ++i) {
        const auto& a = lhs.rows[i];
        const auto& b = rhs.rows[i];
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), 4 * a.size()) != 0) {
            if (different++ == 0) {
                first = i;
            }
            same = false;
            if (a.size() == b.size() && lhs.names[i].find("tokens") == std::string::npos &&
                lhs.names[i].find("verify") == std::string::npos && lhs.names[i].find("next") == std::string::npos) {
                for (size_t j = 0; j < a.size(); ++j) {
                    worst = std::max(worst, std::abs(a[j] - b[j]));
                }
            }
        }
    }
    std::printf("== %s: %zu readouts, %s", label, lhs.rows.size(), same ? "bit-identical (0 ULP)" : "DIFFER");
    if (!same && different > 0) {
        std::printf(" (%d differ, first %s, max |diff| %g)", different, lhs.names[first].c_str(), worst);
    }
    std::printf("\n");
    return same;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "all";
    if (command == "wy-bench") {
        mx::set_default_device(mx::Device::gpu);
        const std::string csv_path = argc > 2 ? argv[2] : "wy_bench.csv";
        std::ofstream csv(csv_path);
        csv << "case,hv,t,arm,median_ms,mean_ms,min_ms,tb12_median_ms,speedup,out_max_abs,out_p99_abs,out_rel_rms,out_cos_sim,state_max_abs,state_p99_abs,state_rel_rms,state_cos_sim,finite\n";
        struct Stats {
            float max_abs = 0.0f, p99_abs = 0.0f, rel_rms = 0.0f;
            double cos_sim = 1.0;
            bool finite = true;
        };
        auto eval_stats = [](const Array& ref_in, const Array& act_in) -> Stats {
            auto ref = mx::contiguous(mx::astype(ref_in, mx::float32));
            auto act = mx::contiguous(mx::astype(act_in, mx::float32));
            mx::eval(ref, act);
            mx::synchronize();
            const size_t n = ref.size();
            const float* r = ref.data<float>();
            const float* a = act.data<float>();
            Stats s;
            std::vector<float> diffs(n);
            double sum_d2 = 0.0, sum_r2 = 0.0, sum_a2 = 0.0, dot = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(a[i])) s.finite = false;
                const float d = std::fabs(a[i] - r[i]);
                diffs[i] = d;
                if (d > s.max_abs) s.max_abs = d;
                sum_d2 += double(d) * double(d);
                sum_r2 += double(r[i]) * double(r[i]);
                sum_a2 += double(a[i]) * double(a[i]);
                dot += double(r[i]) * double(a[i]);
            }
            if (!diffs.empty()) {
                const size_t idx99 = std::min(diffs.size() - 1, (diffs.size() * 99) / 100);
                std::nth_element(diffs.begin(), diffs.begin() + static_cast<ptrdiff_t>(idx99), diffs.end());
                s.p99_abs = diffs[idx99];
            }
            s.rel_rms = (sum_r2 > 0.0) ? static_cast<float>(std::sqrt(sum_d2 / sum_r2)) : static_cast<float>(std::sqrt(sum_d2));
            s.cos_sim = (sum_r2 > 0.0 && sum_a2 > 0.0) ? (dot / (std::sqrt(sum_r2) * std::sqrt(sum_a2))) : 1.0;
            return s;
        };
        auto summarize = [](std::vector<double> v) -> std::array<double, 3> {
            std::sort(v.begin(), v.end());
            double sum = 0.0;
            for (double x : v) sum += x;
            const double med = (v.size() % 2 == 1) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
            return {med, sum / double(v.size()), v.front()};
        };
        struct Case { const char* name; int hv; int t; };
        const std::vector<Case> cases = {
            {"G1", 48, 64}, {"G2", 48, 256}, {"G3", 48, 1024}, {"G4", 48, 4096},
            {"G5", 32, 1024}, {"G6", 32, 4096},
        };
        using namespace vf::attention_detail;
        using vf::flash_test::normal;
        for (const auto& tc : cases) {
            const auto g = geometry(tc.hv == 32 ? "a3b" : "80b");
            Weights w;
            gdn_layer(w, "layer", g, 8100 + tc.hv);
            const std::string name = "layer.linear_attn";
            auto x = normal({tc.t, g.hidden}, 8200 + tc.t, 1.0f);
            const auto inputs = delta_inputs(w, name, x);
            auto history = normal({3, inputs.qkv.shape(1)}, 8300 + tc.t, 1.0f);
            auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                           DeltaVariant::FlashNext, true);
            auto step = inputs.a + w.get(name + ".dt_bias");
            auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
            auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
            auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
            auto state = normal({1, tc.hv, 128, 128}, 8400 + tc.t, 0.1f, mx::float32);
            mx::eval(pre.q, pre.k, pre.v, decay, beta, state);
            mx::synchronize();

            auto ref = delta_scan(pre.q, pre.k, pre.v, decay, beta, state, false);
            mx::eval(ref[0], ref[1]);
            mx::synchronize();

            auto run_timed = [&](auto fn) -> double {
                const auto t0 = std::chrono::steady_clock::now();
                auto out = fn();
                mx::eval(out[0], out[1]);
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };

            auto fn_tb12 = [&]() { return vf::gdn::tb12(pre.q, pre.k, pre.v, decay, beta, state); };
            auto fn_wy   = [&]() { return vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, state); };

            // Warmup both paths.
            for (int i = 0; i < 3; ++i) {
                run_timed(fn_tb12);
                run_timed(fn_wy);
            }

            // Accuracy check vs reference.
            const auto out_wy = fn_wy();
            const auto os_wy = eval_stats(ref[0], out_wy[0]);
            const auto ss_wy = eval_stats(ref[1], out_wy[1]);

            // 8x ABBA for tb12 vs chunk_wy (F16-SCALED).
            std::vector<double> t_tb12, t_wy;
            for (int r = 0; r < 8; ++r) {
                t_tb12.push_back(run_timed(fn_tb12));
                t_wy.push_back(run_timed(fn_wy));
                t_wy.push_back(run_timed(fn_wy));
                t_tb12.push_back(run_timed(fn_tb12));
            }
            const auto s_tb12 = summarize(t_tb12);
            const auto s_wy   = summarize(t_wy);

            const double sp = s_tb12[0] / s_wy[0];
            std::printf("%s (Hv=%d, T=%d) %-10s: med=%.3f ms (mean=%.3f min=%.3f) vs tb12=%.3f ms -> %.2fx | out(cos=%.6f rms=%.2e max=%.2e) state(cos=%.6f rms=%.2e max=%.2e) fin=%d\n",
                        tc.name, tc.hv, tc.t, "F16-SCALED", s_wy[0], s_wy[1], s_wy[2], s_tb12[0], sp,
                        os_wy.cos_sim, os_wy.rel_rms, os_wy.max_abs, ss_wy.cos_sim, ss_wy.rel_rms, ss_wy.max_abs, int(os_wy.finite && ss_wy.finite));
            csv << tc.name << "," << tc.hv << "," << tc.t << ",F16-SCALED,"
                << s_wy[0] << "," << s_wy[1] << "," << s_wy[2] << "," << s_tb12[0] << "," << sp << ","
                << os_wy.max_abs << "," << os_wy.p99_abs << "," << os_wy.rel_rms << "," << os_wy.cos_sim << ","
                << ss_wy.max_abs << "," << ss_wy.p99_abs << "," << ss_wy.rel_rms << "," << ss_wy.cos_sim << ","
                << int(os_wy.finite && ss_wy.finite) << "\n";
            mx::synchronize();
            mx::clear_cache();
        }
        // G7: 16 x 1024 chained drift for Hv=48 and Hv=32.
        for (int hv : {48, 32}) {
            const auto g = geometry(hv == 32 ? "a3b" : "80b");
            Weights w;
            gdn_layer(w, "layer", g, 8600 + hv);
            const std::string name = "layer.linear_attn";
            auto s_ref = normal({1, hv, 128, 128}, 8700 + hv, 0.1f, mx::float32);
            auto s_wy = s_ref;
            Stats worst_out;
            worst_out.cos_sim = 1.0;
            for (int seg = 0; seg < 16; ++seg) {
                auto x = normal({1024, g.hidden}, 8800 + seg, 1.0f);
                const auto inputs = delta_inputs(w, name, x);
                auto history = normal({3, inputs.qkv.shape(1)}, 8900 + seg, 1.0f);
                auto pre = delta_prework_stock(inputs.qkv, history, w.get(name + ".conv1d.weight"),
                                               DeltaVariant::FlashNext, true);
                auto step = inputs.a + w.get(name + ".dt_bias");
                auto rate = mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32));
                auto decay = mx::expand_dims(mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype()))), 0);
                auto beta = mx::expand_dims(mx::sigmoid(inputs.b), 0);
                auto r = delta_scan(pre.q, pre.k, pre.v, decay, beta, s_ref, false);
                auto a = vf::gdn::chunk_wy(pre.q, pre.k, pre.v, decay, beta, s_wy);
                auto o = eval_stats(r[0], a[0]);
                worst_out.max_abs = std::max(worst_out.max_abs, o.max_abs);
                worst_out.p99_abs = std::max(worst_out.p99_abs, o.p99_abs);
                worst_out.rel_rms = std::max(worst_out.rel_rms, o.rel_rms);
                worst_out.cos_sim = std::min(worst_out.cos_sim, o.cos_sim);
                worst_out.finite = worst_out.finite && o.finite;
                s_ref = r[1]; s_wy = a[1];
                mx::eval(s_ref, s_wy);
                mx::synchronize();
            }
            const auto ss = eval_stats(s_ref, s_wy);
            std::printf("G7_16K (Hv=%d) F16-SCALED: out(cos=%.6f rms=%.2e max=%.2e) state(cos=%.6f rms=%.2e max=%.2e) fin=%d\n",
                        hv, worst_out.cos_sim, worst_out.rel_rms, worst_out.max_abs,
                        ss.cos_sim, ss.rel_rms, ss.max_abs, int(worst_out.finite && ss.finite));
            csv << "G7_16K," << hv << ",16384,F16-SCALED,0,0,0,0,0,"
                << worst_out.max_abs << "," << worst_out.p99_abs << "," << worst_out.rel_rms << "," << worst_out.cos_sim << ","
                << ss.max_abs << "," << ss.p99_abs << "," << ss.rel_rms << "," << ss.cos_sim << "," << int(worst_out.finite && ss.finite) << "\n";
        }
        csv.flush();
        return 0;
    }
    if (command == "e2e-run") {
        const std::string mode = argv[2];
        const auto g = geometry(argv[3]);
        try {
            return run_e2e(g, mode != "stock", argv[4]);
        } catch (const std::exception& e) {
            std::printf("FAIL e2e %s: %s\n", mode.c_str(), e.what());
            return 1;
        }
    }
    std::string geo = "a3b";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--geometry") {
            geo = argv[i + 1];
        }
    }
    const auto g = geometry(geo);
    mx::set_default_device(mx::Device::gpu);
    const auto& info = mx::device_info();
    if (auto it = info.find("architecture"); it != info.end()) {
        if (const auto* arch = std::get_if<std::string>(&it->second)) {
            std::printf("device %s, geometry %s\n", arch->c_str(), geo.c_str());
        }
    }
    if (command == "components" || command == "all") {
        try {
            k1_router(g);
            k2_decode_moe(g);
            k3_prefill(g);
            prefill_moe_rows(geometry("a3b"));
            prefill_moe_rows(geometry("80b"));
            prefill_seg_quantizations(geometry("a3b"));
            prefill_seg_quantizations(geometry("80b"));
            prefill_seg_mixed_tiles(geometry("a3b"));
            prefill_seg_mixed_tiles(geometry("80b"));
            prefill_seg_extended(geometry("a3b"));
            prefill_seg_extended(geometry("80b"));
            prefill_seg_remaining(geometry("a3b"));
            prefill_seg_remaining(geometry("80b"));
            k4_gdn(g);
            k5_qsa(g);
            k6_ple(g);
            k7_hc_v2(g);
        } catch (const std::exception& e) {
            CHECK(false, "component exception: %s", e.what());
        }
        std::printf("components: %d failure(s)\n", failures);
    }
    if (command == "e2e" || command == "all") {
        const std::string self = argv[0];
        const std::string dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";
        std::map<std::string, std::string> outputs;
        std::map<std::string, int> status;
        for (const auto* mode : {"stock", "fused", "fused-all"}) {
            outputs[mode] = dir + "/e2e_" + geo + "_" + mode + ".bin";
            status[mode] = spawn(self, mode, geo, outputs[mode]);
            CHECK(status[mode] == 0, "e2e %s run failed", mode);
        }
        if (status["stock"] == 0 && status["fused"] == 0) {
            CHECK(compare(outputs["stock"], outputs["fused"], "stock vs fused (exact routes)"),
                  "fused routes differ from the stock control");
        }
        if (status["stock"] == 0 && status["fused-all"] == 0) {
            // HC-v2 and NAX QSA prefill follow oMLX rounding: reported, not asserted.
            compare(outputs["stock"], outputs["fused-all"], "stock vs fused-all (HC-v2, NAX prefill)");
        }
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
