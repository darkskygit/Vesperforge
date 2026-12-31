// Uses -Werror. Run with python3 tools/run_native_tests.py --suite native_trellis_moe.
// Link native/deepseek41.cpp for the model prefill test.
// See trellis_moe.hpp and THIRD_PARTY.md for the FITQ and oMLX source hashes.

#include "../native/deepseek41_block.hpp"
#include "../native/trellis_moe.hpp"
#include "deepseek41_fixture.hpp"
#include "../native/trellis_reference.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>

namespace {
namespace gpu = vf::trellis_moe;
namespace ref = vf::trellis_reference;
namespace mx = mlx::core;
using vf::Array;
using vf::TrellisExpertBank;
using vf::TrellisCode;
using vf::TrellisLinearEntry;
using Bf = mx::bfloat16_t;
constexpr float limit = 0.125f;
constexpr int topk = 2;
constexpr int experts = 2;

void require(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error(message);
}

void add_projection(vf::Weights& weights, const std::string& key, TrellisCode code, int n, int k, int rot,
                    int bank_size, bool shared_signs, std::mt19937& rng) {
    const int copies = std::max(1, bank_size);
    const int stride = k / 16 * static_cast<int>(code) / 16;
    std::vector<uint32_t> words(size_t(copies) * n * stride);
    std::vector<uint32_t> isign((shared_signs ? 1 : copies) * k / 32);
    std::vector<uint32_t> osign(copies * n / 32);
    for (auto* entries : {&words, &isign, &osign}) {
        for (auto& word : *entries) word = rng();
    }
    std::vector<float> scale(size_t(copies) * n);
    for (auto& value : scale) value = float(128 + rng() % 129) / 262144.0f;
    const auto is = shared_signs ? mx::Shape{k / rot, rot / 32} : mx::Shape{bank_size, k / rot, rot / 32};
    weights.tensors.emplace(key + ".tq_words",
        Array(words.data(), bank_size ? mx::Shape{bank_size, n, stride} : mx::Shape{n, stride}, mx::uint32));
    weights.tensors.emplace(key + ".tq_rscale",
        Array(scale.data(), bank_size ? mx::Shape{bank_size, n} : mx::Shape{n}, mx::float32));
    weights.tensors.emplace(key + ".tq_isign", Array(isign.data(), is, mx::uint32));
    weights.tensors.emplace(key + ".tq_osign",
        Array(osign.data(), bank_size ? mx::Shape{bank_size, n / 128, 4} : mx::Shape{n / 128, 4}, mx::uint32));
    const char* names[] = {key.c_str()};
    const uint32_t widths[] = {static_cast<uint32_t>(code)};
    weights.register_trellis_codes(names, widths);
}

void add_bank(vf::Weights& weights, const std::string& key, TrellisCode gu, TrellisCode dn,
              int hidden, int inter, int rot_gu, int rot_dn, bool shared, std::mt19937& rng) {
    add_projection(weights, key + ".gate_up_proj", gu, 2 * inter, hidden, rot_gu, experts, shared, rng);
    add_projection(weights, key + ".down_proj", dn, hidden, inter, rot_dn, experts, false, rng);
}

vf::Weights make_bank(TrellisCode gu, TrellisCode dn, int hidden, int inter, int rot_gu, int rot_dn,
                      bool shared, std::mt19937& rng) {
    vf::Weights weights;
    add_bank(weights, "bank", gu, dn, hidden, inter, rot_gu, rot_dn, shared, rng);
    weights.finalize_trellis();
    return weights;
}

void check_grouped_weight_load(TrellisCode code) {
    constexpr int hidden = 640, inter = 768;
    std::mt19937 rng(129);
    vf::Weights weights;
    add_bank(weights, "layout", code, code, hidden, inter, 128, 256, true, rng);
    const auto original_gu = weights.get("layout.gate_up_proj.tq_words");
    const auto& original_dn = weights.get("layout.down_proj.tq_words");
    const auto dn_id = original_dn.id();
    const auto* dn_data = original_dn.data<uint32_t>();
    const std::vector<uint32_t> dn_words(dn_data, dn_data + original_dn.size());
    const auto* gu_data = original_gu.data<uint32_t>();
    const std::vector<uint32_t> gu_words(gu_data, gu_data + original_gu.size());

    weights.finalize_trellis();
    const auto& bank = *weights.trellis_experts("layout");
    require(bank.dn.words.id() == dn_id, "owned routed words must keep their allocation");
    require(bank.gu.words.id() != original_gu.id(), "shared routed words must copy before writing");
    require(std::equal(gu_words.begin(), gu_words.end(), gu_data), "shared checkpoint words changed");
    for (const auto& [entry, raw] : {std::pair{&bank.gu, &gu_words}, std::pair{&bank.dn, &dn_words}}) {
        require(entry->grouped_words, "loaded routed words must use four-column groups");
        const size_t count = raw->size() / experts;
        for (int e = 0; e < experts; ++e) {
            const auto expected = ref::unpack(entry->code, entry->n, entry->k,
                                               std::span(*raw).subspan(size_t(e) * count, count));
            require(ref::unpack(*entry, e) == expected, "grouped routed words differ from checkpoint");
        }
    }
    std::cout << "PASS routed load preserves " << static_cast<int>(code)
              << "-word tiles through full blocks and tails\n";
}

std::vector<float> project_reference(const TrellisLinearEntry& tr, int expert, bool shared,
                                     std::span<const float> input) {
    #pragma clang fp reassociate(off) contract(off)
    const int k = tr.k, n = tr.n, rot = tr.rot_in;
    const int group = std::min(rot, 512), splits = k / group;
    const auto bytes = ref::unpack(tr, expert);
    const auto* scale = tr.rscale.data<float>() + size_t(expert) * n;
    const float scale_factor = static_cast<float>(1.0 / std::sqrt(double(rot) * 128.0));
    const float centre = ref::code_spec(tr.code).centre;
    std::vector<float> x(input.begin(), input.end()), sums(splits), y(n);
    ref::apply_signs(x, {tr.isign.data<uint32_t>() + (shared ? 0 : expert * k / 32), size_t(k / 32)});
    for (int s = 0; s < splits; ++s) sums[s] = x[s * group];
    ref::fwht(sums, rot / group);
    for (auto& sum : sums) sum *= float(group);
    ref::fwht(x, rot);
    for (auto& v : x) v = float(mx::float16_t(v / 64.0f));
    const std::span<const float> x_span(x);
    for (int j = 0; j < n; ++j) {
        const auto w_row = std::span<const uint8_t>(bytes).subspan(size_t(j) * k, size_t(k));
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float dot = ref::h1_dot(x_span.subspan(size_t(s) * group, size_t(group)),
                                          w_row.subspan(size_t(s) * group, size_t(group)));
            const float scaled_dot = dot * 64.0f;
            const float offset = centre * sums[s];
            sum = sum + (scaled_dot - offset);
        }
        y[j] = sum * (scale[j] * scale_factor);
    }
    ref::fwht(y, 128);
    ref::apply_signs(y, {tr.osign.data<uint32_t>() + size_t(expert) * (n / 32), size_t(n / 32)});
    return y;
}

std::vector<Bf> reference_down(const TrellisExpertBank& bank, int expert, std::span<const float> gu,
                               float weight, std::span<const float> exps = {}) {
    std::vector<float> act(bank.inter);
    for (int i = 0; i < bank.inter; ++i) {
        const float g = std::min(gu[i], limit);
        const float u = std::clamp(gu[bank.inter + i], -limit, limit);
        const float exp = exps.empty() ? std::exp(std::abs(g)) : exps[i];
        const float y = 1.0f / (1.0f + exp);
        act[i] = (g * (g < 0.0f ? y : 1.0f - y)) * u;
    }
    const auto down = project_reference(bank.dn, expert, false, act);
    std::vector<Bf> out;
    out.reserve(down.size());
    for (float value : down) out.push_back(Bf(value * weight));
    return out;
}

void equal_bits(const Bf* actual, const Bf* expected, size_t count, const std::string& label) {
    for (size_t i = 0; i < count; ++i) {
        const auto a = std::bit_cast<uint16_t>(actual[i]), b = std::bit_cast<uint16_t>(expected[i]);
        if (a != b) {
            throw std::runtime_error(label + " BF16 bits at " + std::to_string(i) + ": " +
                                     std::to_string(a) + " != " + std::to_string(b));
        }
    }
}

int bf16_order(Bf value) {
    const auto bits = std::bit_cast<uint16_t>(value);
    return bits & 0x8000u ? -int(bits & 0x7fffu) : int(bits);
}

int check_reference(const TrellisExpertBank& bank, const Array& x, const Array& ix, const Array& weights,
                    const std::vector<Bf>& xs, const std::vector<uint32_t>& ids,
                    const std::vector<float>& ws, const Array& output, int row) {
    const Array input = mx::slice(x, {row, 0}, {row + 1, bank.hidden});
    const auto flat_ids = mx::reshape(mx::slice(ix, {row, 0}, {row + 1, topk}), {-1});
    const auto flat_weights = mx::reshape(mx::slice(weights, {row, 0}, {row + 1, topk}), {-1});
    const gpu::Routes routes{flat_ids, flat_ids, flat_weights, topk};
    const auto gate_up = gpu::decode(bank.gu, input, routes, false, bank.shared_gu_isign ? 0 : bank.hidden / 32,
                                     limit);
    // Share only the Metal exponent values. Keep the CPU SwiGLU and down-projection arithmetic independent.
    static const auto kernel = vf::metal_kernel("trellis_moe_reference_exp", {"gu", "limit"}, {"exps"}, R"metal(
        const uint i = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        exps[row * K + i] = metal::precise::exp(fabs(metal::min(gu[row * 2 * K + i], limit)));
    )metal");
    const int inter = bank.inter;
    const auto exps = kernel({gate_up, Array(limit)}, {{topk, inter}}, {mx::float32},
        {inter, topk, 1}, {128, 1, 1}, {{"K", inter}}, std::nullopt, false, mx::Device::gpu)[0];
    mx::eval({gate_up, exps, output});
    const auto first = xs.data() + size_t(row) * bank.hidden;
    const std::vector<float> cpu_input(first, first + bank.hidden);
    int max_ulp = 0;
    for (int slot = 0; slot < topk; ++slot) {
        const int route = row * topk + slot;
        const auto cpu_gu = project_reference(bank.gu, ids[route], bank.shared_gu_isign, cpu_input);
        const auto* actual_gu = gate_up.data<float>() + size_t(slot) * 2 * inter;
        for (size_t i = 0; i < cpu_gu.size(); ++i) {
            require(std::bit_cast<uint32_t>(actual_gu[i]) == std::bit_cast<uint32_t>(cpu_gu[i]),
                    "gate/up CPU 0-ULP mismatch at row " + std::to_string(row) + " slot " + std::to_string(slot) +
                    " element " + std::to_string(i));
        }
        const auto* actual = output.data<Bf>() + size_t(slot) * bank.hidden;
        const auto exact = reference_down(bank, ids[route], cpu_gu, ws[route],
            {exps.data<float>() + size_t(slot) * inter, size_t(inter)});
        equal_bits(actual, exact.data(), exact.size(), "down CPU ordered splits with Metal exp");
        const auto cpu = reference_down(bank, ids[route], cpu_gu, ws[route]);
        for (size_t i = 0; i < cpu.size(); ++i) {
            require(std::isfinite(float(actual[i])) && std::isfinite(float(cpu[i])), "non-finite CPU parity output");
            const int ulp = std::abs(bf16_order(actual[i]) - bf16_order(cpu[i]));
            max_ulp = std::max(max_ulp, ulp);
            require(ulp <= 1, "pure CPU output at row " + std::to_string(row) + " slot " +
                    std::to_string(slot) + " element " + std::to_string(i) + " differs by " +
                    std::to_string(ulp) + " BF16 ULP");
        }
    }
    return max_ulp;
}

void check_bank(TrellisCode gu, TrellisCode dn, int hidden, int inter, int rot_gu, int rot_dn,
                bool shared, bool full_widths) {
    std::mt19937 rng(1412);
    auto weights = make_bank(gu, dn, hidden, inter, rot_gu, rot_dn, shared, rng);
    const auto& bank = *weights.trellis_experts("bank");
    require(bank.shared_gu_isign == shared && bank.rot_dn == rot_dn, "loaded expert rotation layout");
    const int rows = full_widths ? 128 : 65;
    const int row_size = topk * hidden;
    std::vector<Bf> xs(size_t(rows) * hidden);
    for (auto& x : xs) x = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
    std::vector<uint32_t> ids(rows * topk);
    std::vector<float> ws(rows * topk);
    for (int r = 0; r < rows; ++r) {
        ids[r * topk] = (r / 3) % experts;
        ids[r * topk + 1] = 1 - ids[r * topk];
        for (int slot = 0; slot < topk; ++slot) {
            ws[r * topk + slot] = float(313 + rng() % 509) / 997.0f;
        }
    }
    const Array x(xs.data(), {rows, hidden}, mx::bfloat16);
    const Array ix(ids.data(), {rows, topk}, mx::uint32);
    const Array rw(ws.data(), {rows, topk}, mx::float32);
    auto run = [&](int start, int end) {
        return gpu::forward_routed(bank,
            mx::slice(x, {start, 0}, {end, hidden}), mx::slice(ix, {start, 0}, {end, topk}),
            mx::slice(rw, {start, 0}, {end, topk}), limit);
    };
    std::vector<Array> singles;
    for (int i = 0; i < rows; ++i) singles.push_back(run(i, i + 1));
    mx::eval(singles);
    int cpu_max_ulp = 0;
    for (int r = 0; r < (full_widths ? 5 : 1); ++r) {
        cpu_max_ulp = std::max(cpu_max_ulp, check_reference(bank, x, ix, rw, xs, ids, ws, singles[r], r));
    }
    std::vector<int> widths{1, 2, 5, 13, 33, 65};
    if (full_widths) {
        widths.resize(32);
        std::iota(widths.begin(), widths.end(), 1);
        widths.insert(widths.end(), {33, 63, 64, 65, 99, 128});
    }
    const auto before = gpu::nax_launches;
    const auto before_exact = gpu::exact_prefill_calls;
    for (const int width : widths) {
        auto output = run(0, width);
        mx::eval(output);
        for (int r = 0; r < width; ++r) {
            equal_bits(output.data<Bf>() + size_t(r) * row_size, singles[r].data<Bf>(),
                       row_size, "exact width " + std::to_string(width));
        }
    }
    if (mx::metal::is_nax_available()) {
        require(gpu::nax_launches > before, "NAX GPU prefill rows must launch trellis_moe_prefill_nax");
    } else {
        require(gpu::exact_prefill_calls > before_exact, "non-NAX prefill rows must launch trellis_moe_prefill_exact");
    }
    const auto whole = run(0, 5);
    const auto split = mx::concatenate({run(0, 4), run(4, 5)}, 0);
    mx::eval({whole, split});
    equal_bits(whole.data<Bf>(), split.data<Bf>(), whole.size(), "exact chunks 5 vs 4+1");

    const int m = full_widths ? 33 : 13;
    const auto input = mx::slice(x, {0, 0}, {m, hidden});
    const auto indices = mx::slice(ix, {0, 0}, {m, topk});
    const auto scores = mx::slice(rw, {0, 0}, {m, topk});
    const auto prefill_exact = mx::reshape(gpu::trellis_moe_prefill_exact(bank, input, indices, scores, limit),
                                           {m, topk, hidden});
    const auto decode_ref = mx::reshape(gpu::trellis_moe_decode(bank, input, indices, scores, limit),
                                        {m, topk, hidden});
    const auto one = run(0, 1);
    const auto routed = run(0, m);
    mx::eval({prefill_exact, decode_ref, one, routed});
    equal_bits(one.data<Bf>(), singles[0].data<Bf>(), row_size, "single row always decodes");
    equal_bits(routed.data<Bf>(), decode_ref.data<Bf>(), decode_ref.size(), "forward_routed vs decode");
    equal_bits(prefill_exact.data<Bf>(), decode_ref.data<Bf>(), decode_ref.size(), "prefill_exact vs decode");
    if (m <= gpu::decode_rows) {
        const auto union_out = mx::reshape(gpu::trellis_moe_decode_union(bank, input, indices, scores, limit),
                                           {m, topk, hidden});
        mx::eval(union_out);
        equal_bits(union_out.data<Bf>(), decode_ref.data<Bf>(), decode_ref.size(), "decode_union vs decode");
    }
    if (mx::metal::is_nax_available()) {
        const auto nax_out = mx::reshape(gpu::trellis_moe_prefill_nax(bank, input, indices, scores, limit),
                                         {m, topk, hidden});
        mx::eval(nax_out);
        equal_bits(nax_out.data<Bf>(), decode_ref.data<Bf>(), decode_ref.size(), "prefill_nax vs decode");
        equal_bits(nax_out.data<Bf>(), prefill_exact.data<Bf>(), prefill_exact.size(), "prefill_nax vs prefill_exact");
    }
    std::cout << "PASS code=" << static_cast<int>(gu) << '/' << static_cast<int>(dn)
              << " K=" << hidden << " inter=" << inter << " shared_gu_isign=" << shared
              << " exact=" << (full_widths ? "1..32,33,63,64,65,99,128" : "1,2,5,13,33,65")
              << " gate/up, down with Metal exp and width 100.0% 0-ULP, pure CPU max BF16 ULP=" << cpu_max_ulp
              << ", NAX launches=" << gpu::nax_launches - before
              << ", exact_prefill_calls=" << gpu::exact_prefill_calls - before_exact << '\n';
}

void check_prefill_nax_poisoned_pool() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_nax_poisoned_pool (NAX unavailable)\n";
        return;
    }
    constexpr int hidden = 256, inter = 256, k_topk = 4, k_experts = 64;
    std::mt19937 rng(486);
    for (const bool shared : {true, false}) {
        vf::Weights weights;
        add_projection(weights, "pnax.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden, 256, k_experts, shared, rng);
        add_projection(weights, "pnax.down_proj", TrellisCode::T3, hidden, inter, 256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("pnax");

        for (const int m : {33, 65}) {
            const int total_routes = m * k_topk;
            std::vector<Bf> xs(size_t(m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<uint32_t> ids(total_routes);
            // Exercise len==1, len==5, and multi-tile tails on both BM=32 (total_routes<=256) and BM=64.
            for (int i = 0; i < total_routes; ++i) {
                if (i < 40) ids[i] = uint32_t(i + 1);
                else if (i < 45) ids[i] = 50u;
                else ids[i] = 0u;
            }
            std::vector<float> ws(total_routes);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

            const Array x(xs.data(), {m, hidden}, mx::bfloat16);
            const Array ix(ids.data(), {m, k_topk}, mx::uint32);
            const Array rw(ws.data(), {m, k_topk}, mx::float32);
            const Array expected = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit), {m, k_topk, hidden});
            mx::eval(expected);
            mx::synchronize();
            mx::clear_cache();

            {
                const Array nan_val(std::numeric_limits<float>::quiet_NaN());
                const auto p1 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::float16));
                const auto p2 = mx::contiguous(mx::full({m, hidden}, nan_val, mx::float16));
                const auto p3 = mx::contiguous(mx::full({total_routes, 2 * inter}, nan_val, mx::float32));
                const auto p4 = mx::contiguous(mx::full({total_routes, inter}, nan_val, mx::float16));
                const auto p5 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::bfloat16));
                mx::eval({p1, p2, p3, p4, p5});
                mx::synchronize();
            }

            const Array actual = mx::reshape(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit),
                                             {m, k_topk, hidden});
            mx::eval(actual);
            for (size_t i = 0; i < actual.size(); ++i) {
                require(std::isfinite(float(actual.data<Bf>()[i])), "poisoned prefill_nax output must be finite");
            }
            equal_bits(actual.data<Bf>(), expected.data<Bf>(), actual.size(),
                       "poisoned pool prefill_nax m=" + std::to_string(m) +
                       " shared=" + std::to_string(shared));
        }
    }
    std::cout << "PASS prefill_nax NaN-poisoned pool reuse 100.0% 0-ULP (M={33,65}, shared_gu_isign={0,1})\n";
}

void check_prefill_nax_buckets() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_nax_buckets (NAX unavailable)\n";
        return;
    }
    constexpr int hidden = 256, inter = 256, k_topk = 5, k_experts = 12;
    // Per-expert route counts at every bucket edge. Two experts stay empty.
    constexpr int counts[] = {1, 16, 31, 32, 33, 64, 65, 128, 129, 256};
    std::mt19937 rng(2711);
    std::vector<uint32_t> ids;
    for (int e = 0; e < 10; ++e) ids.insert(ids.end(), counts[e], uint32_t(2 * e % k_experts + e / 6));
    std::shuffle(ids.begin(), ids.end(), rng);
    const int m = static_cast<int>(ids.size()) / k_topk;
    require(m * k_topk == static_cast<int>(ids.size()), "bucket edge routes must fill whole rows");
    for (const bool shared : {true, false}) {
        vf::Weights weights;
        add_projection(weights, "bbank.gate_up_proj", TrellisCode::T3, 2 * inter, hidden, 128, k_experts, shared, rng);
        add_projection(weights, "bbank.down_proj", TrellisCode::T2p5, hidden, inter, 128, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("bbank");
        std::vector<Bf> xs(size_t(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<float> ws(ids.size());
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);
        const auto ref_out = gpu::trellis_moe_decode(bank, x, ix, rw, limit);
        const auto exact_out = gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit);
        mx::eval({ref_out, exact_out});
        equal_bits(exact_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), "prefill_exact bucket edges vs decode");
        const auto got = gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit);
        mx::eval(got);
        equal_bits(got.data<Bf>(), ref_out.data<Bf>(), ref_out.size(),
                   "prefill_nax buckets shared=" + std::to_string(shared) + " vs decode");
        const auto routed = mx::reshape(gpu::forward_routed(bank, x, ix, rw, limit), {m * k_topk, hidden});
        mx::eval(routed);
        equal_bits(routed.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), "forward_routed bucket edges vs decode");
    }
    std::cout << "PASS prefill_nax buckets {64,32} 100.0% 0-ULP, expert routes "
                 "{1,16,31,32,33,64,65,128,129,256}, shared_gu_isign={0,1}\n";
}

void check_prefill_model() {
    namespace ds = vf::dsv41;
    auto cfg = ds::Config::mini_4();
    cfg.hidden_size = cfg.moe_inter_dim = cfg.q_lora_rank = cfg.head_dim = 128;
    cfg.moe_experts = experts;
    cfg.moe_topk = topk;
    auto model = vf::test::build_mini_model(cfg);
    std::mt19937 rng(231);
    for (const int layer : {0, cfg.candidate_source_layer}) {
        const auto name = model.layer_key(layer) + ".ffn.experts";
        for (const auto* suffix : {".w1.weight", ".w2.weight", ".w3.weight"}) {
            model.weights.tensors.erase(name + suffix);
        }
        add_bank(model.weights, name, TrellisCode::T2, TrellisCode::T2p5,
                 cfg.hidden_size, cfg.moe_inter_dim, 128, 128, true, rng);
    }
    const auto add_dense = [&](const std::string& name, int out, int in) {
        model.weights.tensors.erase(name + ".weight");
        add_projection(model.weights, name, TrellisCode::T2, out, in, 128, 0, true, rng);
    };
    add_dense(model.key("head"), cfg.vocab_size, cfg.hidden_size);
    add_dense(model.layer_key(0) + ".attn.wq_a", cfg.q_lora_rank, cfg.hidden_size);
    add_dense(model.layer_key(cfg.candidate_source_layer) + ".attn.compressor.wkv", cfg.head_dim, cfg.hidden_size);
    const auto shared_trellis = model.layer_key(0) + ".ffn.shared_experts";
    add_dense(shared_trellis + ".w1", cfg.moe_inter_dim, cfg.hidden_size);
    add_dense(shared_trellis + ".w3", cfg.moe_inter_dim, cfg.hidden_size);
    add_dense(shared_trellis + ".w2", cfg.hidden_size, cfg.moe_inter_dim);
    model.weights.finalize_trellis();

    const auto launches = gpu::nax_launches;
    const auto exact_calls_pre = gpu::exact_prefill_calls;
    require(ds::prewarm_decode(model).dispatches > 0, "mixed Trellis model must prewarm projections");
    require(gpu::nax_launches == launches, "prewarm must preserve the MoE NAX counter");
    require(gpu::exact_prefill_calls == exact_calls_pre, "prewarm must preserve the MoE exact prefill counter");
    auto prefill = [&](ds::Session& session, const ds::PrefillSegment& segment, bool cone,
                       vf::precision::Plan plan = vf::precision::exact) {
        std::vector<ds::Session*> lanes{&session};
        std::vector<Array> logits;
        ds::forward_prefill_cohort(model, lanes, {segment}, nullptr, plan, cone, logits);
        return logits.at(0);
    };
    const auto finite = [](const Array& output) {
        return mx::all(mx::isfinite(output)).item<bool>() && mx::any(mx::not_equal(output, Array(0.0f))).item<bool>();
    };
    const auto compare = [&](const Array& a, const Array& b, const char* label) {
        require(a.shape() == b.shape() && finite(a) && finite(b), std::string(label) + " shape and finite nonzero values");
        auto aa = mx::contiguous(a);
        auto bb = mx::contiguous(b);
        mx::eval({aa, bb});
        require(std::memcmp(aa.data<float>(), bb.data<float>(), aa.nbytes()) == 0, label);
    };

    ds::Session stock(cfg, 22), cone(cfg, 22);
    std::vector<int32_t> tokens(17);
    std::iota(tokens.begin(), tokens.end(), 1);
    const ds::PrefillSegment prefix{.tokens = tokens, .is_image = {}, .flush_cone = false, .emit_logits = false};
    prefill(stock, prefix, false);
    prefill(cone, prefix, true);
    require(ds::cone_cohort_id(cone) != 0 && ds::cone_cohort_id(stock) == 0, "17-row prefill must enter DS_CONE");
    const ds::PrefillSegment tail{.tokens = {18, 19, 20, 21, 22}, .is_image = {}};
    const auto stock_tail = prefill(stock, tail, false);
    const auto cone_tail = prefill(cone, tail, true);
    require(finite(stock_tail) && finite(cone_tail), "stock and replayed DS_CONE logits must be finite and nonzero");
    for (const int layer : cfg.kv_sources) {
        const int owner = cfg.kv_source_index(layer);
        const int length = 22 / cfg.compress_ratio(layer);
        require(stock.global_pools[owner].length() == length && cone.global_pools[owner].length() == length,
                "DS_CONE replay must append each compressed KV row once");
    }

    const ds::PrefillSegment five{.tokens = {1, 2, 3, 4, 5}, .is_image = {}, .full_logits = true};
    const auto before_five_nax = gpu::nax_launches;
    ds::Session exact(cfg), automatic(cfg);
    const auto exact_logits = prefill(exact, five, false);
    const auto auto_logits = prefill(automatic, five, false, vf::precision::c_ds41_prefill);
    compare(exact_logits, auto_logits, "five-row auto and exact logits must be bit-exact");
    if (mx::metal::is_nax_available()) {
        require(gpu::nax_launches > before_five_nax, "NAX GPU five-row small-bank prefill must launch Trellis MoE NAX");
    }
    // The long-block test above uses the random model. For bit parity, keep
    // attention and the ordinary experts in the graph with neutral outputs.
    // Fixed mHC mixes and distinct router biases isolate the Trellis output
    // from stock matmul and router choices that depend on the chunk width.
    const auto zero = [&](const std::string& key) {
        const auto& weight = model.weights.get(key);
        auto value = mx::zeros(weight.shape(), weight.dtype());
        model.weights.tensors.insert_or_assign(key, std::move(value));
    };
    constexpr float biases[] = {0.25f, -0.25f};
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const auto key = model.layer_key(layer);
        for (const auto* suffix : {".hc_attn_fn", ".hc_attn_base", ".hc_ffn_fn", ".hc_ffn_base",
                                   ".attn.wo_b.weight", ".ffn.gate.weight"}) {
            zero(key + suffix);
        }
        model.weights.tensors.insert_or_assign(key + ".ffn.gate.bias", Array(biases, {experts}, mx::float32));
        if (!model.weights.has_trellis_experts(key + ".ffn.experts")) {
            zero(key + ".ffn.experts.w2.weight");
        }
        if (!model.weights.has_trellis_projection(key + ".ffn.shared_experts.w2")) {
            zero(key + ".ffn.shared_experts.w2.weight");
        }
    }
    ds::Session whole(cfg), split(cfg), layers(cfg);
    const auto whole_logits = prefill(whole, five, false);
    const auto first = prefill(split, {.tokens = {1, 2, 3, 4}, .is_image = {}, .full_logits = true}, false);
    const auto last = prefill(split, {.tokens = {5}, .is_image = {}, .full_logits = true}, false);
    compare(whole_logits, mx::concatenate({first, last}, 0), "exact model prefill 5 vs 4+1 must be bit-exact");

    auto h = mx::broadcast_to(mx::expand_dims(ds::embed_tokens(model, five.tokens), 1), {5, cfg.hc_mult, cfg.hidden_size});
    auto pre_mix = ds::make_identity_pre_mix(5, cfg.hc_mult);
    ds::LaneSharedAttn shared;
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        auto [next_h, next_mix] = ds::forward_prefill_layer(model, layer, h, pre_mix, layers, shared, nullptr,
                                                            vf::precision::exact, nullptr);
        h = std::move(next_h);
        pre_mix = std::move(next_mix);
    }
    compare(whole_logits, ds::forward_readout(model, h, pre_mix), "exact layer prefill and cohort readout");

    std::vector<int32_t> tokens65(65);
    for (int i = 0; i < 65; ++i) tokens65[i] = 1 + (i % 20);
    std::vector<int32_t> tokens32(tokens65.begin(), tokens65.begin() + 32);
    std::vector<int32_t> tokens33(tokens65.begin() + 32, tokens65.end());
    const auto nax_65 = gpu::nax_launches;
    const auto exact_calls_65 = gpu::exact_prefill_calls;
    ds::Session whole65(cfg, 65), split65(cfg, 65);
    const auto logits65 = prefill(whole65, {.tokens = tokens65, .is_image = {}, .full_logits = true}, false);
    const auto first32 = prefill(split65, {.tokens = tokens32, .is_image = {}, .full_logits = true}, false);
    const auto last33 = prefill(split65, {.tokens = tokens33, .is_image = {}, .full_logits = true}, false);
    compare(logits65, mx::concatenate({first32, last33}, 0), "exact model prefill 65 vs 32+33 must be bit-exact");
    if (mx::metal::is_nax_available()) {
        require(gpu::nax_launches > nax_65, "exact 65-row prefill on NAX GPU must launch trellis_moe_prefill_nax");
    } else {
        require(gpu::exact_prefill_calls > exact_calls_65, "exact 65-row prefill on non-NAX GPU must launch trellis_moe_prefill_exact");
    }
    std::cout << "PASS mixed Trellis model prewarm, exact 17-row prefill, DS_CONE KV capacities and 5 vs 4+1, 65 vs 32+33 100.0% 0-ULP bit parity\n";
    std::cout << "PASS five-row auto, trellis prefill and exact 100.0% 0-ULP bit parity\n";
}

void check_decode_union() {
    // Two rotation segments on both projections so every code runs the K split up to 16 rows.
    constexpr int hidden = 512, inter = 512, k_topk = 6, k_experts = 128;
    constexpr int widths[] = {1, 2, 4, 5, 6, 8, 12, 16, 17, 20};
    constexpr TrellisCode all_codes[] = {
        TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3,
        TrellisCode::T3p5, TrellisCode::T4, TrellisCode::T5, TrellisCode::T6,
    };
    std::mt19937 rng(9001);
    for (int ci = 0; ci < 7; ++ci) {
        const TrellisCode gu_code = all_codes[ci];
        const TrellisCode dn_code = all_codes[(ci + 3) % 7];
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "ubank.gate_up_proj", gu_code, 2 * inter, hidden, 256, k_experts, shared, rng);
            add_projection(weights, "ubank.down_proj", dn_code, hidden, inter, 256, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("ubank");

            const int max_m = 20;
            std::vector<Bf> xs(size_t(max_m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<float> ws(size_t(max_m) * k_topk);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
            const Array x_all(xs.data(), {max_m, hidden}, mx::bfloat16);
            const Array w_all(ws.data(), {max_m, k_topk}, mx::float32);

            const auto test_pattern = [&](int m, const char* name, const std::vector<uint32_t>& ids_vec) {
                const Array x = mx::slice(x_all, {0, 0}, {m, hidden});
                const Array rw = mx::slice(w_all, {0, 0}, {m, k_topk});
                const Array ix(ids_vec.data(), {m, k_topk}, mx::uint32);
                const auto before_nax = gpu::nax_launches;
                const auto ref_out = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit),
                                                 {m, k_topk, hidden});
                const auto uni_out = mx::reshape(gpu::trellis_moe_decode_union(bank, x, ix, rw, limit),
                                                 {m, k_topk, hidden});
                const auto ver_out = gpu::forward_routed(bank, x, ix, rw, limit);
                mx::eval({ref_out, uni_out, ver_out});
                require(gpu::nax_launches == before_nax,
                        std::string("union/verify_nax must not launch NAX prefill: ") + name);
                const std::string tag = "union code=" + std::to_string(static_cast<int>(gu_code)) + "/" +
                                        std::to_string(static_cast<int>(dn_code)) +
                                        " shared=" + std::to_string(shared) +
                                        " m=" + std::to_string(m) + " " + name;
                equal_bits(uni_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag);
                equal_bits(ver_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag + " verify_nax");
            };

            for (const int m : widths) {
                // Zero overlap: every route hits a distinct expert.
                std::vector<uint32_t> zero_ov(size_t(m) * k_topk);
                for (int i = 0; i < m * k_topk; ++i) zero_ov[i] = uint32_t(i % k_experts);
                test_pattern(m, "zero-overlap", zero_ov);

                // High overlap: realistic clustered routing across 10 hot experts.
                std::vector<uint32_t> high_ov(size_t(m) * k_topk);
                for (int r = 0; r < m; ++r) {
                    for (int s = 0; s < k_topk; ++s) {
                        high_ov[r * k_topk + s] = uint32_t((r + s * 3) % 10);
                    }
                }
                test_pattern(m, "high-overlap", high_ov);

                // Full overlap: every route (including duplicate slots in one row) hits one expert.
                if (m == 1 || m == 4 || m == 6 || m == 16) {
                    std::vector<uint32_t> full_ov(size_t(m) * k_topk, 7u);
                    test_pattern(m, "full-overlap", full_ov);
                }
            }
        }
    }
    const char* route_tag = mx::metal::is_nax_available() ? "NAX" : "scalar fallback";
    std::cout << "PASS decode_union (" << route_tag
              << ") 0-ULP across all 7 codes, M={1,2,4,5,6,8,12,16,17,20}, shared_gu_isign={0,1}, zero/high/full overlap, verify_nax\n";
}

void check_decode_union_fp32_rot_and_hits() {
    constexpr int hidden = 1024, inter = 512, k_topk = 4, k_experts = 16;
    std::mt19937 rng(9102);
    for (const int rot_gu : {128, 256, 512, 1024}) {
        const int rot_dn = rot_gu <= 512 ? rot_gu : 512;
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "rbank.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                           rot_gu, k_experts, shared, rng);
            add_projection(weights, "rbank.down_proj", TrellisCode::T2p5, hidden, inter,
                           rot_dn, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("rbank");

            constexpr int max_m = 32;
            std::vector<Bf> xs(size_t(max_m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<float> ws(size_t(max_m) * k_topk);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
            const Array x_all(xs.data(), {max_m, hidden}, mx::bfloat16);
            const Array w_all(ws.data(), {max_m, k_topk}, mx::float32);

            // Cover rows in {1, 4, 5, 6, 12, 16, 32} and exact same-expert n_hits in {1, 7, 16, 17, 33}.
            for (const auto& [m, target_hits] : {
                     std::pair{1, 1}, std::pair{4, 7}, std::pair{5, 16},
                     std::pair{6, 17}, std::pair{12, 33}, std::pair{16, 17}, std::pair{32, 33}}) {
                const int total_routes = m * k_topk;
                std::vector<uint32_t> ids(total_routes);
                for (int i = 0; i < total_routes; ++i) {
                    ids[i] = i < target_hits ? 0u : uint32_t(1 + (i % (k_experts - 1)));
                }
                const Array x = mx::contiguous(mx::slice(x_all, {0, 0}, {m, hidden}));
                const Array rw = mx::contiguous(mx::slice(w_all, {0, 0}, {m, k_topk}));
                const Array ix(ids.data(), {m, k_topk}, mx::uint32);
                const auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
                const auto flat_w = mx::contiguous(mx::reshape(rw, {-1}));
                const gpu::Routes routes{flat_ids, flat_ids, flat_w, k_topk};

                const auto ref_out = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit),
                                                 {m, k_topk, hidden});
                const auto got_out = mx::reshape(gpu::trellis_moe_decode_union(bank, x, ix, rw, limit),
                                                 {m, k_topk, hidden});
                if (mx::metal::is_nax_available()) {
                    const bool single_row = (m == 1);
                    const bool compact = !single_row &&
                        (m > 8 || total_routes > vf::dsv41::moe_fused::kSmallMaxRoutes);
                    Array table(0.0f);
                    Array route_hits(0.0f);
                    if (single_row) {
                        table = flat_ids;
                        route_hits = flat_ids;
                    } else if (compact) {
                        auto ct = vf::dsv41::moe_fused::expert_union_compact(flat_ids, bank.num_experts);
                        table = std::move(ct.meta);
                        route_hits = std::move(ct.hits);
                    } else {
                        table = vf::dsv41::moe_fused::expert_union(flat_ids);
                        route_hits = table;
                    }
                    const int u_cap = single_row ? total_routes : std::min(total_routes, bank.num_experts);
                    const int sign_stride = shared ? 0 : hidden / 32;
                    const auto xh_gu = shared
                        ? gpu::rotate_shared_prefill(bank.gu, x)
                        : gpu::rotate(bank.gu, x, routes, false, false, sign_stride, limit);
                    const auto ref_gu = gpu::decode(bank.gu, x, routes, false, sign_stride, limit);
                    const auto got_gu = gpu::decode_union(bank.gu, xh_gu, routes, shared, false,
                                                          u_cap, table, route_hits, compact, single_row);
                    mx::eval({ref_gu, got_gu, ref_out, got_out});
                    const auto* rg = ref_gu.data<float>();
                    const auto* gg = got_gu.data<float>();
                    for (size_t i = 0; i < ref_gu.size(); ++i) {
                        require(std::bit_cast<uint32_t>(gg[i]) == std::bit_cast<uint32_t>(rg[i]),
                                "decode_union gu FP32 0-ULP mismatch rot_gu=" + std::to_string(rot_gu) +
                                " shared=" + std::to_string(shared) + " m=" + std::to_string(m) +
                                " hits=" + std::to_string(target_hits) + " idx=" + std::to_string(i));
                    }
                } else {
                    mx::eval({ref_out, got_out});
                }
                equal_bits(got_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(),
                           "decode_union rot_gu=" + std::to_string(rot_gu) +
                           " shared=" + std::to_string(shared) + " m=" + std::to_string(m) +
                           " hits=" + std::to_string(target_hits));
            }
        }
    }
    if (mx::metal::is_nax_available()) {
        auto& dev = mx::metal::device(mx::Device::gpu);
        for (const bool dn : {false, true}) {
            const std::string lib_name = std::string("vf_test_decode_union_sram_") + (dn ? "dn" : "gu");
            auto* lib = dev.get_library(lib_name, [&] {
                const auto spec = vf::trellis::parameters(TrellisCode::T3);
                const int k = dn ? 2304 : 5120;
                const int n = dn ? 5120 : 4608;
                const int xg = dn ? 256 : 512;
                const float rs_scale = vf::trellis::rscale_normalizer(dn ? 256 : 1024);
                std::string src =
                    "#include <metal_stdlib>\n"
                    "using namespace metal;\n" +
                    gpu::decode_union_header() +
                    "using Y = " + std::string(dn ? "bfloat" : "float") + ";\n"
                    "constexpr constant int K = " + std::to_string(k) + ";\n"
                    "constexpr constant int N = " + std::to_string(n) + ";\n"
                    "constexpr constant int XG = " + std::to_string(xg) + ";\n"
                    "constexpr constant int W = " + std::to_string(static_cast<int>(TrellisCode::T3)) + ";\n"
                    "constexpr constant int STEP = " + std::to_string(spec.step) + ";\n"
                    "constexpr constant int FINE = " + std::to_string(spec.fine) + ";\n"
                    "constexpr constant int TOPK = 6;\n"
                    "constexpr constant bool SHARED_X = " + std::string(dn ? "false" : "true") + ";\n"
                    "constexpr constant bool DN = " + std::string(dn ? "true" : "false") + ";\n"
                    "constexpr constant bool COMPACT = false;\n"
                    "constexpr constant bool SINGLE_ROW = false;\n"
                    "constexpr constant int PARTS = 1;\n"
                    "constexpr constant bool GROUPED = true;\n"
                    "constexpr constant int TABLE_STRIDE = " +
                    std::to_string(vf::dsv41::moe_fused::kMaxTableStride) + ";\n"
                    "constexpr constant int CENTRE_BITS = " +
                    std::to_string(std::bit_cast<int>(spec.centre)) + ";\n"
                    "constexpr constant int RS_SCALE_BITS = " +
                    std::to_string(std::bit_cast<int>(rs_scale)) + ";\n"
                    "kernel void check_sram(\n"
                    "    const device uint* w [[buffer(0)]],\n"
                    "    const device half* xh [[buffer(1)]],\n"
                    "    const device float* xsum [[buffer(2)]],\n"
                    "    const device float* rs [[buffer(3)]],\n"
                    "    const device uint* osign [[buffer(4)]],\n"
                    "    const device float* route_w [[buffer(5)]],\n"
                    "    const device uint* table [[buffer(6)]],\n"
                    "    const device uint* route_hits [[buffer(7)]],\n"
                    "    device Y* y [[buffer(8)]],\n"
                    "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
                    "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
                    "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
                    "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {\n" +
                    std::string(gpu::decode_union_source) + "\n}\n";
                return src;
            });
            auto* pso = dev.get_kernel("check_sram", lib);
            const size_t tg_bytes = pso->staticThreadgroupMemoryLength();
            require(tg_bytes <= 10368u,
                    "decode_union staticThreadgroupMemoryLength exceeds 10368 bytes: " +
                    std::to_string(tg_bytes));
            std::cout << "PASS decode_union " << (dn ? "dn" : "gu")
                      << " staticThreadgroupMemoryLength=" << tg_bytes << " B (<= 10368 B)\n";
        }
        std::cout << "PASS decode_union NAX FP32 gu 0-ULP, ROT={128,256,512,1024}, rows={1,4,5,6,12,16,32}, n_hits={1,7,16,17,33}\n";
    } else {
        std::cout << "SKIP decode_union NAX FP32 gu and SRAM checks (NAX unavailable)\n";
        std::cout << "PASS decode_union scalar fallback 0-ULP, ROT={128,256,512,1024}, rows={1,4,5,6,12,16,32}, n_hits={1,7,16,17,33}\n";
    }
}

void check_constant_address_space_small_bank() {
    constexpr int hidden = 128, inter = 128, k_topk = 1, rot = 128, m = 1;
    std::mt19937 rng(9104);
    for (const int k_experts : {1, 2}) {
        vf::Weights weights;
        add_projection(weights, "csbank.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                       rot, k_experts, true, rng);
        add_projection(weights, "csbank.down_proj", TrellisCode::T3, hidden, inter,
                       rot, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("csbank");

        std::vector<Bf> xs(size_t(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<uint32_t> ids(size_t(m) * k_topk, 0u);
        std::vector<float> ws(size_t(m) * k_topk, 0.375f);
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        const auto ref = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit), {m, k_topk, hidden});
        const auto got_du = mx::reshape(gpu::trellis_moe_decode_union(bank, x, ix, rw, limit),
                                        {m, k_topk, hidden});
        mx::eval({ref, got_du});
        equal_bits(got_du.data<Bf>(), ref.data<Bf>(), ref.size(),
                   "small-bank decode_union experts=" + std::to_string(k_experts));
    }
    const char* route_tag = mx::metal::is_nax_available() ? "NAX" : "scalar fallback";
    std::cout << "PASS small-bank constant/device address space 0-ULP (experts={1,2}, "
              << route_tag << " decode_union)\n";
}

void check_decode_union_poisoned_pool() {
    constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 32;
    std::mt19937 rng(9103);
    for (const bool shared : {true, false}) {
        vf::Weights weights;
        add_projection(weights, "dpbank.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                       512, k_experts, shared, rng);
        add_projection(weights, "dpbank.down_proj", TrellisCode::T2p5, hidden, inter,
                       256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("dpbank");

        for (const int m : {1, 5}) {
            const int total_routes = m * k_topk;
            std::vector<Bf> xs(size_t(m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<float> ws(total_routes);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
            std::vector<uint32_t> ids(total_routes);
            if (m == 1) {
                for (int s = 0; s < k_topk; ++s) ids[s] = uint32_t(s);
            } else {
                // Sparse M=5: mix 1, 2, 3, and 5 hits across experts.
                const uint32_t pat[20] = {
                    0, 1, 2, 3,
                    0, 1, 2, 4,
                    0, 1, 5, 6,
                    0, 7, 8, 9,
                    0, 10, 11, 12,
                };
                for (int i = 0; i < 20; ++i) ids[i] = pat[i];
            }

            const Array x(xs.data(), {m, hidden}, mx::bfloat16);
            const Array ix(ids.data(), {m, k_topk}, mx::uint32);
            const Array rw(ws.data(), {m, k_topk}, mx::float32);
            const Array expected = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit),
                                               {m, k_topk, hidden});
            mx::eval(expected);
            mx::synchronize();
            mx::clear_cache();

            {
                const Array nan_val(std::numeric_limits<float>::quiet_NaN());
                const auto p1 = mx::contiguous(mx::full({total_routes, 2 * inter}, nan_val, mx::float32));
                const auto p2 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::bfloat16));
                const auto p3 = mx::contiguous(mx::full({m, hidden}, nan_val, mx::float16));
                const auto p4 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::float16));
                const auto p5 = mx::contiguous(mx::full({total_routes, inter}, nan_val, mx::float16));
                mx::eval({p1, p2, p3, p4, p5});
                mx::synchronize();
            }

            const Array actual = gpu::forward_routed(bank, x, ix, rw, limit);
            mx::eval(actual);
            for (size_t i = 0; i < actual.size(); ++i) {
                require(std::isfinite(float(actual.data<Bf>()[i])),
                        "poisoned decode_union output must be finite");
            }
            equal_bits(actual.data<Bf>(), expected.data<Bf>(), actual.size(),
                       "poisoned decode_union m=" + std::to_string(m) +
                       " shared=" + std::to_string(shared));
        }
    }
    const char* route_tag = mx::metal::is_nax_available() ? "NAX" : "scalar fallback";
    std::cout << "PASS decode_union (" << route_tag
              << ") NaN-poisoned pool reuse 0-ULP (M={1,5}, shared_gu_isign={0,1})\n";
}

void check_prefill_nax() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_nax (NAX unavailable)\n";
        return;
    }
    constexpr int hidden = 256, inter = 256, k_topk = 6, k_experts = 16;
    constexpr int matrix_widths[] = {1, 5, 16, 32, 33, 64, 65, 128, 256};
    constexpr TrellisCode all_codes[] = {
        TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3,
        TrellisCode::T3p5, TrellisCode::T4, TrellisCode::T5, TrellisCode::T6,
    };
    std::mt19937 rng(2402);
    for (int ci = 0; ci < 7; ++ci) {
        const TrellisCode gu_code = all_codes[ci];
        const TrellisCode dn_code = all_codes[(ci + 2) % 7];
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "pbank.gate_up_proj", gu_code, 2 * inter, hidden, 128, k_experts, shared, rng);
            add_projection(weights, "pbank.down_proj", dn_code, hidden, inter, 128, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("pbank");

            constexpr int max_m = 256;
            std::vector<Bf> xs(size_t(max_m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<float> ws(size_t(max_m) * k_topk);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
            const Array x_all(xs.data(), {max_m, hidden}, mx::bfloat16);
            const Array w_all(ws.data(), {max_m, k_topk}, mx::float32);

            const auto test_case = [&](int m, const char* kind, const std::vector<uint32_t>& ids_vec) {
                const Array x = mx::slice(x_all, {0, 0}, {m, hidden});
                const Array rw = mx::slice(w_all, {0, 0}, {m, k_topk});
                const Array ix(ids_vec.data(), {m, k_topk}, mx::uint32);
                const auto ref_out = gpu::trellis_moe_decode(bank, x, ix, rw, limit);
                const auto routed_out = mx::reshape(gpu::forward_routed(bank, x, ix, rw, limit),
                                                    {m * k_topk, hidden});
                const std::string tag = "prefill_nax code=" +
                    std::to_string(static_cast<int>(gu_code)) + "/" +
                    std::to_string(static_cast<int>(dn_code)) +
                    " shared=" + std::to_string(shared) +
                    " m=" + std::to_string(m) + " " + kind;
                if (m * k_topk > 8) {
                    const auto before = gpu::nax_launches;
                    const auto got = gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit);
                    const auto exact_out = gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit);
                    mx::eval({got, exact_out, ref_out, routed_out});
                    require(gpu::nax_launches - before == 2u, "prefill_nax must launch twice");
                    equal_bits(got.data<Bf>(), exact_out.data<Bf>(), got.size(), tag + " vs prefill_exact");
                    equal_bits(got.data<Bf>(), ref_out.data<Bf>(), got.size(), tag + " vs decode");
                } else {
                    mx::eval({ref_out, routed_out});
                }
                equal_bits(routed_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag + " forward_routed vs decode");
                if (m <= gpu::decode_rows) {
                    const auto union_out = gpu::trellis_moe_decode_union(bank, x, ix, rw, limit);
                    mx::eval(union_out);
                    equal_bits(union_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag + " decode_union vs decode");
                }
            };

            const auto run_patterns = [&](int m) {
                const int total_routes = m * k_topk;
                // Uniform routing across all experts.
                std::vector<uint32_t> uniform_ids(total_routes);
                for (int r = 0; r < m; ++r) {
                    for (int s = 0; s < k_topk; ++s) {
                        uniform_ids[size_t(r) * k_topk + s] = uint32_t((r * 5 + s * 3) % k_experts);
                    }
                }
                test_case(m, "uniform", uniform_ids);

                // Skewed routing: hot experts exceed BM=64 while trailing experts remain empty.
                std::vector<uint32_t> skewed_ids(total_routes);
                for (int i = 0; i < total_routes; ++i) {
                    skewed_ids[i] = (i % 5 != 0) ? uint32_t(i % 3) : uint32_t(3 + (i % 5));
                }
                test_case(m, "skewed", skewed_ids);

                // Sparse-len1 routing: trailing experts hit exactly once.
                std::vector<uint32_t> sparse_ids(total_routes);
                for (int i = 0; i < total_routes; ++i) {
                    sparse_ids[i] = i < k_experts - 1 ? uint32_t(i + 1) : 0u;
                }
                test_case(m, "sparse-len1", sparse_ids);

                // Duplicate expert IDs within each row.
                std::vector<uint32_t> dup_ids(total_routes);
                for (int r = 0; r < m; ++r) {
                    const uint32_t e = uint32_t(r % 7);
                    for (int s = 0; s < k_topk; ++s) dup_ids[size_t(r) * k_topk + s] = e;
                }
                test_case(m, "duplicate-in-row", dup_ids);
            };

            if (ci == 0 && shared) {
                for (int m = 1; m <= 32; ++m) run_patterns(m);
                for (const int m : {33, 64, 65, 128, 256}) run_patterns(m);
            } else {
                for (const int m : matrix_widths) run_patterns(m);
            }
        }
    }

    // M=2048 0-ULP parity on prefill_nax vs prefill_exact and decode.
    {
        constexpr int m2048 = 2048;
        vf::Weights weights;
        add_projection(weights, "p2048.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden, 128, k_experts, true, rng);
        add_projection(weights, "p2048.down_proj", TrellisCode::T3, hidden, inter, 128, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("p2048");
        std::vector<Bf> xs(size_t(m2048) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<uint32_t> ids(size_t(m2048) * k_topk);
        std::vector<float> ws(size_t(m2048) * k_topk);
        for (int r = 0; r < m2048; ++r) {
            for (int s = 0; s < k_topk; ++s) {
                ids[size_t(r) * k_topk + s] = uint32_t((r * 7 + s * 5) % k_experts);
                ws[size_t(r) * k_topk + s] = float(313 + (r + s) % 509) / 997.0f;
            }
        }
        const Array x(xs.data(), {m2048, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m2048, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m2048, k_topk}, mx::float32);
        const auto got = gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit);
        const auto exact_out = gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit);
        const auto ref_out = gpu::trellis_moe_decode(bank, x, ix, rw, limit);
        mx::eval({got, exact_out, ref_out});
        equal_bits(got.data<Bf>(), exact_out.data<Bf>(), got.size(), "prefill_nax M=2048 vs prefill_exact");
        equal_bits(got.data<Bf>(), ref_out.data<Bf>(), got.size(), "prefill_nax M=2048 vs decode");
    }

    std::cout << "PASS prefill_nax 100.0% 0-ULP across all 7 codes, shared_gu_isign={0,1}, "
              << "M=1..32,33,64,65,128,256,2048, uniform/skewed/sparse-len1/duplicate-in-row\n";
}

void check_prefill_exact_routing_patterns() {
    constexpr int hidden = 256, inter = 256, k_topk = 4, k_experts = 160;
    constexpr int widths[] = {33, 65, 128};
    constexpr TrellisCode all_codes[] = {
        TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3,
        TrellisCode::T3p5, TrellisCode::T4, TrellisCode::T5, TrellisCode::T6,
    };
    std::mt19937 rng(2501);
    for (int ci = 0; ci < 7; ++ci) {
        const TrellisCode gu_code = all_codes[ci];
        const TrellisCode dn_code = all_codes[(ci + 3) % 7];
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "ebank.gate_up_proj", gu_code, 2 * inter, hidden, 128, k_experts, shared, rng);
            add_projection(weights, "ebank.down_proj", dn_code, hidden, inter, 128, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("ebank");

            constexpr int max_m = 128;
            std::vector<Bf> xs(size_t(max_m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
            std::vector<float> ws(size_t(max_m) * k_topk);
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
            const Array x_all(xs.data(), {max_m, hidden}, mx::bfloat16);
            const Array w_all(ws.data(), {max_m, k_topk}, mx::float32);

            const auto test_pattern = [&](int m, const char* name, const std::vector<uint32_t>& ids_vec) {
                const Array x = mx::slice(x_all, {0, 0}, {m, hidden});
                const Array rw = mx::slice(w_all, {0, 0}, {m, k_topk});
                const Array ix(ids_vec.data(), {m, k_topk}, mx::uint32);
                const auto before_nax = gpu::nax_launches;
                const auto before_exact = gpu::exact_prefill_calls;
                const auto ref_out = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit),
                                                 {m, k_topk, hidden});
                const auto exact_out = mx::reshape(gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit),
                                                   {m, k_topk, hidden});
                mx::eval({ref_out, exact_out});
                require(gpu::nax_launches == before_nax,
                        std::string("prefill_exact must not launch NAX: ") + name);
                require(gpu::exact_prefill_calls - before_exact == 2u,
                        std::string("prefill_exact must launch twice: ") + name);
                const std::string tag = "prefill_exact code=" + std::to_string(static_cast<int>(gu_code)) + "/" +
                                        std::to_string(static_cast<int>(dn_code)) +
                                        " shared=" + std::to_string(shared) +
                                        " m=" + std::to_string(m) + " " + name;
                equal_bits(exact_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag);
            };

            for (const int m : widths) {
                const int total_routes = m * k_topk;
                // Uniform routing across all experts.
                std::vector<uint32_t> uniform_ids(total_routes);
                for (int r = 0; r < m; ++r) {
                    for (int s = 0; s < k_topk; ++s) {
                        uniform_ids[size_t(r) * k_topk + s] = uint32_t((r * 5 + s * 3) % k_experts);
                    }
                }
                test_pattern(m, "uniform", uniform_ids);

                // Hot-expert skewed: >70 routes on expert 0 spanning >=3 BM=32 tiles, most experts empty.
                std::vector<uint32_t> skewed_ids(total_routes);
                for (int i = 0; i < total_routes; ++i) {
                    const int mod = i % 20;
                    skewed_ids[i] = mod < 16 ? 0u : (mod < 19 ? 1u : 2u);
                }
                test_pattern(m, "skewed-hot", skewed_ids);

                // Zero-overlap / len==1 sparse tiles.
                std::vector<uint32_t> sparse_ids(total_routes);
                if (total_routes <= k_experts) {
                    for (int i = 0; i < total_routes; ++i) sparse_ids[i] = uint32_t(i);
                } else {
                    for (int i = 0; i < total_routes; ++i) {
                        sparse_ids[i] = i < 120 ? uint32_t(i + 1) : 0u;
                    }
                }
                test_pattern(m, "sparse-len1", sparse_ids);

                // Duplicate expert IDs within each row.
                std::vector<uint32_t> dup_ids(total_routes);
                for (int r = 0; r < m; ++r) {
                    const uint32_t e = uint32_t(r % 7);
                    for (int s = 0; s < k_topk; ++s) dup_ids[size_t(r) * k_topk + s] = e;
                }
                test_pattern(m, "duplicate-in-row", dup_ids);
            }
        }
    }
    std::cout << "PASS prefill_exact_routing_patterns 0-ULP across all 7 codes, S=2, shared_gu_isign={0,1}, M={33,65,128}, uniform/skewed/sparse-len1/duplicate-in-row\n";
}

void check_prefill_exact_poisoned_pool() {
    constexpr int hidden = 256, inter = 256, k_topk = 4, k_experts = 64, m = 33;
    constexpr int total_routes = m * k_topk;
    std::mt19937 rng(2502);
    for (const bool shared : {true, false}) {
        vf::Weights weights;
        add_projection(weights, "pexact.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden, 256, k_experts, shared, rng);
        add_projection(weights, "pexact.down_proj", TrellisCode::T3, hidden, inter, 256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("pexact");

        std::vector<Bf> xs(size_t(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<uint32_t> ids(total_routes);
        // Mix len==1, len==5, and multi-tile lengths so partial BM=32 tails are exercised.
        for (int i = 0; i < total_routes; ++i) {
            if (i < 40) ids[i] = uint32_t(i + 1);
            else if (i < 45) ids[i] = 50u;
            else ids[i] = 0u;
        }
        std::vector<float> ws(total_routes);
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);
        const Array expected = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit), {m, k_topk, hidden});
        mx::eval(expected);
        mx::synchronize();
        mx::clear_cache();

        {
            const Array nan_val(std::numeric_limits<float>::quiet_NaN());
            const auto p1 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::float16));
            const auto p2 = mx::contiguous(mx::full({m, hidden}, nan_val, mx::float16));
            const auto p3 = mx::contiguous(mx::full({total_routes, 2 * inter}, nan_val, mx::float32));
            const auto p4 = mx::contiguous(mx::full({total_routes, inter}, nan_val, mx::float16));
            const auto p5 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::bfloat16));
            mx::eval({p1, p2, p3, p4, p5});
            mx::synchronize();
        }

        const Array actual = mx::reshape(gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit),
                                         {m, k_topk, hidden});
        mx::eval(actual);
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(float(actual.data<Bf>()[i])), "poisoned prefill_exact output must be finite");
        }
        equal_bits(actual.data<Bf>(), expected.data<Bf>(), actual.size(),
                   "poisoned pool prefill_exact shared=" + std::to_string(shared));
    }
    std::cout << "PASS prefill_exact NaN-poisoned pool reuse 0-ULP (shared_gu_isign={0,1})\n";
}

void bench_prefill_exact_m2048() {
    constexpr int hidden = 5120, inter = 2304, k_topk = 6, k_experts = 64, m = 2048;
    std::mt19937 rng(2503);
    vf::Weights weights;
    add_projection(weights, "bench.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden, 1024, k_experts, true, rng);
    add_projection(weights, "bench.down_proj", TrellisCode::T2p5, hidden, inter, 256, k_experts, false, rng);
    weights.finalize_trellis();
    const auto& bank = *weights.trellis_experts("bench");

    std::vector<Bf> xs(size_t(m) * hidden);
    for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
    std::vector<uint32_t> ids(size_t(m) * k_topk);
    std::vector<float> ws(size_t(m) * k_topk);
    for (int r = 0; r < m; ++r) {
        for (int s = 0; s < k_topk; ++s) {
            ids[size_t(r) * k_topk + s] = uint32_t((r * 7 + s * 11) % k_experts);
            ws[size_t(r) * k_topk + s] = float(313 + (r + s) % 509) / 997.0f;
        }
    }
    const Array x(xs.data(), {m, hidden}, mx::bfloat16);
    const Array ix(ids.data(), {m, k_topk}, mx::uint32);
    const Array rw(ws.data(), {m, k_topk}, mx::float32);

    auto run_legacy_chunked = [&]() {
        std::vector<Array> chunks;
        chunks.reserve((m + gpu::decode_rows - 1) / gpu::decode_rows);
        for (int start = 0; start < m; start += gpu::decode_rows) {
            const int end = std::min(start + gpu::decode_rows, m);
            auto xc = mx::slice(x, {start, 0}, {end, hidden});
            auto ic = mx::slice(ix, {start, 0}, {end, k_topk});
            auto wc = mx::slice(rw, {start, 0}, {end, k_topk});
            chunks.push_back(gpu::trellis_moe_decode_union(bank, xc, ic, wc, limit));
        }
        return mx::reshape(mx::concatenate(chunks, 0), {m, k_topk, hidden});
    };

    // Warmup both paths.
    {
        auto w0 = gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit);
        auto w1 = run_legacy_chunked();
        mx::eval({w0, w1});
        mx::synchronize();
    }

    constexpr int iters = 3;
    double exact_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        auto out = gpu::trellis_moe_prefill_exact(bank, x, ix, rw, limit);
        mx::eval(out);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        exact_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    exact_ms /= double(iters);

    double legacy_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        auto out = run_legacy_chunked();
        mx::eval(out);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        legacy_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    legacy_ms /= double(iters);

    std::cout << "BENCH M=" << m << " E=" << k_experts << " topk=" << k_topk
              << " hidden=" << hidden << " inter=" << inter << " T2p5/T2p5: "
              << "prefill_exact=" << exact_ms << " ms, legacy_chunked_decode_union="
              << legacy_ms << " ms, speedup=" << (legacy_ms / exact_ms) << "x\n";
}

void bench_decode_union() {
    constexpr int hidden = 5120, inter = 2304, k_topk = 6, k_experts = 64;
    std::mt19937 rng(2601);
    vf::Weights weights;
    add_projection(weights, "dbench.gate_up_proj", TrellisCode::T3, 2 * inter, hidden, 1024, k_experts, true, rng);
    add_projection(weights, "dbench.down_proj", TrellisCode::T3, hidden, inter, 256, k_experts, false, rng);
    weights.finalize_trellis();
    const auto& bank = *weights.trellis_experts("dbench");

    constexpr int max_m = 16;
    std::vector<Bf> xs(size_t(max_m) * hidden);
    for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
    std::vector<float> ws(size_t(max_m) * k_topk);
    for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
    const Array x_all(xs.data(), {max_m, hidden}, mx::bfloat16);
    const Array w_all(ws.data(), {max_m, k_topk}, mx::float32);

    const double expert_bytes =
        double(size_t(2 * inter) * hidden * 3 / 8 + size_t(hidden) * inter * 3 / 8);

    auto run_case = [&](int m, int unique_mod, const char* label) {
        std::vector<uint32_t> ids(size_t(m) * k_topk);
        for (int i = 0; i < m * k_topk; ++i) ids[i] = uint32_t(i % unique_mod);
        const int unique_experts = std::min(m * k_topk, unique_mod);
        const Array x = mx::slice(x_all, {0, 0}, {m, hidden});
        const Array rw = mx::slice(w_all, {0, 0}, {m, k_topk});
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);

        auto ref_out = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit), {m, k_topk, hidden});
        auto got_out = gpu::forward_routed(bank, x, ix, rw, limit);
        mx::eval({ref_out, got_out});
        mx::synchronize();
        equal_bits(got_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(),
                   std::string("bench_decode ") + label);

        for (int i = 0; i < 6; ++i) {
            auto w = gpu::forward_routed(bank, x, ix, rw, limit);
            mx::eval(w);
            mx::synchronize();
        }
        constexpr int iters = 10;
        // Pipelined 10-layer timing (matches 40L decode without per-layer sync).
        {
            std::vector<Array> warm;
            warm.reserve(iters);
            for (int i = 0; i < iters; ++i) {
                warm.push_back(gpu::forward_routed(bank, x, ix, rw, limit));
            }
            mx::eval(warm);
            mx::synchronize();
        }
        const auto p0 = std::chrono::steady_clock::now();
        std::vector<Array> pipe;
        pipe.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            pipe.push_back(gpu::forward_routed(bank, x, ix, rw, limit));
        }
        mx::eval(pipe);
        mx::synchronize();
        const auto p1 = std::chrono::steady_clock::now();
        const double pipe_ms = std::chrono::duration<double, std::milli>(p1 - p0).count() / double(iters);
        const double pipe_gbps = (double(unique_experts) * expert_bytes) / (pipe_ms * 1e6);

        double total_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto out = gpu::forward_routed(bank, x, ix, rw, limit);
            mx::eval(out);
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        const double avg_ms = total_ms / double(iters);
        const double eff_gbps = (double(unique_experts) * expert_bytes) / (avg_ms * 1e6);

        std::cout << "BENCH_DECODE " << label << " M=" << m << " unique=" << unique_experts
                  << " T3/T3: sync=" << avg_ms << " ms (" << eff_gbps << " GB/s)"
                  << ", pipe=" << pipe_ms << " ms (" << pipe_gbps << " GB/s)\n";
    };

    run_case(1, 6, "W1");
    run_case(4, 20, "W4");
    run_case(16, 48, "W16");
}

} // namespace

void check_decode_union_parts() {
    const auto entry = [](int n, int k) {
        return TrellisLinearEntry{TrellisCode::T3, n, k, 512, Array(0u), Array(0u), Array(0u), Array(0u),
                                  Array(0u), true};
    };
    const auto gu = entry(3072, 5120), dn = entry(5120, 1536);
    constexpr int k_topk = 6;
    struct Case { int rows, experts; bool compact; int gu_parts, dn_parts; };
    for (const auto& c : {Case{1, 384, false, 5, 3}, Case{8, 384, false, 5, 3}, Case{9, 384, true, 5, 3},
                          Case{16, 384, true, 5, 3}, Case{16, 4097, false, 5, 3}, Case{17, 384, true, 1, 1},
                          Case{32, 384, true, 1, 1}}) {
        const bool compact = gpu::decode_union_compact(c.rows, c.rows * k_topk, c.experts);
        const std::string tag = "rows=" + std::to_string(c.rows) + " experts=" + std::to_string(c.experts);
        require(compact == c.compact, "decode_union compact choice " + tag);
        require(gpu::decode_union_parts(gu, c.rows) == c.gu_parts, "decode_union gu parts " + tag);
        require(gpu::decode_union_parts(dn, c.rows) == c.dn_parts, "decode_union dn parts " + tag);
    }
    std::cout << "PASS decode_union K split up to 16 rows with or without the compact table\n";
}

void check_folded_t6_shared() {
    struct FoldEnvScope {
        std::optional<std::string> saved;
        FoldEnvScope() {
            if (const char* prev = std::getenv("VESPERFORGE_DSV41_FOLD_MOE")) {
                saved = prev;
            }
        }
        ~FoldEnvScope() {
            if (saved) {
                setenv("VESPERFORGE_DSV41_FOLD_MOE", saved->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
            }
        }
    } env_guard;

    namespace ds = vf::dsv41;
    const bool has_nax = mx::metal::is_nax_available();
    constexpr int fold_max = gpu::folded_max_rows;
    static_assert(fold_max == 32);
    std::mt19937 rng(4801);

    auto run_geometry = [&](int hidden, int inter_routed, int inter_shared,
                            int rot_gu, int rot_dn, int rot_sh13, int rot_sh2,
                            int k_experts, int k_topk,
                            bool shared_gu, bool same_sh13,
                            std::initializer_list<int> row_cases,
                            bool check_poison,
                            int expected_gu_parts = 0,
                            int expected_dn_parts = 0,
                            bool check_alt_core_tier = false,
                            TrellisCode gu_code = TrellisCode::T3,
                            TrellisCode dn_code = TrellisCode::T3) {
        {
            vf::Weights weights;
            add_projection(weights, "ffn.experts.gate_up_proj", gu_code,
                           2 * inter_routed, hidden, rot_gu, k_experts, shared_gu, rng);
            add_projection(weights, "ffn.experts.down_proj", dn_code,
                           hidden, inter_routed, rot_dn, k_experts, false, rng);
            add_projection(weights, "ffn.shared_experts.w1", TrellisCode::T6,
                           inter_shared, hidden, rot_sh13, 0, true, rng);
            add_projection(weights, "ffn.shared_experts.w3", TrellisCode::T6,
                           inter_shared, hidden, rot_sh13, 0, true, rng);
            if (same_sh13) {
                weights.tensors.insert_or_assign("ffn.shared_experts.w3.tq_isign",
                                                 weights.get("ffn.shared_experts.w1.tq_isign"));
            }
            add_projection(weights, "ffn.shared_experts.w2", TrellisCode::T6,
                           hidden, inter_shared, rot_sh2, 0, true, rng);
            weights.finalize_trellis();

            ds::Config cfg = ds::Config::mini_4();
            cfg.hidden_size = hidden;
            cfg.moe_inter_dim = inter_routed;
            cfg.moe_experts = k_experts;
            cfg.moe_topk = k_topk;
            cfg.shared_experts = 1;
            cfg.swiglu_limit = limit;

            const auto& bank = *weights.trellis_experts("ffn.experts");
            const auto& sh1 = *weights.trellis_linear("ffn.shared_experts.w1");
            const auto& sh3 = *weights.trellis_linear("ffn.shared_experts.w3");
            const auto& sh2 = *weights.trellis_linear("ffn.shared_experts.w2");

            if (expected_gu_parts > 0) {
                require(gpu::decode_union_parts(bank.gu, 1) == expected_gu_parts &&
                            gpu::decode_union_parts(bank.dn, 1) == expected_dn_parts,
                        "unexpected decode_union_parts for h=" + std::to_string(hidden) +
                            " ir=" + std::to_string(inter_routed));
            }

            for (const int m : row_cases) {
                if (expected_gu_parts > 0 && m <= fold_max) {
                    for (const int cores : {20, 64, 80}) {
                        const int cutoff = (cores > 32) ? 16 : 8;
                        const auto expected_plan = (m <= cutoff)
                            ? gpu::FoldedSplitPlan{expected_gu_parts, expected_dn_parts, false}
                            : gpu::FoldedSplitPlan{1, 1, true};
                        require(gpu::folded_split_plan(bank, m, cores) == expected_plan,
                                "folded split plan mismatch at cores=" + std::to_string(cores) +
                                    " m=" + std::to_string(m));
                    }
                    require(gpu::folded_split_plan(bank, m) ==
                                gpu::folded_split_plan(bank, m, vf::device_gpu_cores()),
                            "device folded split plan mismatch at m=" + std::to_string(m));
                }

                const int total_routes = m * k_topk;
                std::vector<Bf> xs(size_t(m) * hidden);
                for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
                std::vector<uint32_t> ids(total_routes);
                std::vector<float> ws(total_routes);
                for (int r = 0; r < m; ++r) {
                    for (int s = 0; s < k_topk; ++s) {
                        const int slot = r * k_topk + s;
                        // Concentrate more than 16 hits onto expert 0 on wider batches to cover multi-tile loops,
                        // while spreading remaining slots across the full expert bank.
                        ids[slot] = (m >= 9 && s < 2) ? 0u : uint32_t((r * 67 + s * 73 + 1) % k_experts);
                        ws[slot] = float(211 + rng() % 601) / 1024.0f;
                    }
                }
                std::vector<Bf> res_vals(size_t(m) * 4 * hidden);
                for (auto& v : res_vals) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
                std::vector<float> post_vals(size_t(m) * 4);
                for (auto& v : post_vals) v = float(int(rng() % 1023) - 511) / 1024.0f;
                std::vector<float> comb_vals(size_t(m) * 16);
                for (auto& v : comb_vals) v = float(int(rng() % 1023) - 511) / 1024.0f;

                const Array x(xs.data(), {m, hidden}, mx::bfloat16);
                const Array ix(ids.data(), {m, k_topk}, mx::uint32);
                const Array rw(ws.data(), {m, k_topk}, mx::float32);
                const Array residual(res_vals.data(), {m, 4, hidden}, mx::bfloat16);
                const Array post(post_vals.data(), {m, 4}, mx::float32);
                const Array comb(comb_vals.data(), {m, 4, 4}, mx::float32);
                const ds::GateSelection sel{ix, rw};
                const ds::HcPostInput hc_in{residual, post, comb};

                // Explicit scalar-decode reference independent of folded and union NAX paths.
                const auto ref_down = mx::reshape(gpu::trellis_moe_decode(bank, x, ix, rw, limit),
                                                  {m, k_topk, hidden});
                const auto ref_g = vf::trellis::dense_decode(sh1, x);
                const auto ref_u = vf::trellis::dense_decode(sh3, x);
                const auto ref_sh_act = ds::swiglu_clamped_bf16(ref_g, ref_u, limit, mx::bfloat16);
                const auto ref_sh_out = vf::trellis::dense_decode(sh2, ref_sh_act);
                const auto ref_plain = mx::contiguous(ds::moe_sum_routed_shared(ref_down, ref_sh_out));
                const auto ref_hc = mx::contiguous(ds::hc_post(ref_plain, residual, post, comb));
                mx::eval({ref_plain, ref_hc});

                auto poison_scratch_pool = [&]() {
                    const int s_gu = hidden / vf::trellis::rotation_group(rot_gu);
                    const int s_dn = inter_routed / vf::trellis::rotation_group(rot_dn);
                    const int s_sh13 = hidden / vf::trellis::rotation_group(rot_sh13);
                    const int s_sh2 = inter_shared / vf::trellis::rotation_group(rot_sh2);
                    mx::synchronize();
                    mx::clear_cache();
                    const Array nan_val(std::numeric_limits<float>::quiet_NaN());
                    const auto p1 = mx::contiguous(mx::full({total_routes * s_gu, 2 * inter_routed}, nan_val, mx::float32));
                    const auto p2 = mx::contiguous(mx::full({2 * s_sh13, m, inter_shared}, nan_val, mx::float32));
                    const auto p3 = mx::contiguous(mx::full({total_routes * s_dn, hidden}, nan_val, mx::float32));
                    const auto p4 = mx::contiguous(mx::full({s_sh2, m, hidden}, nan_val, mx::float32));
                    const auto p5 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::bfloat16));
                    const auto p6 = mx::contiguous(mx::full({total_routes, hidden}, nan_val, mx::float16));
                    mx::eval({p1, p2, p3, p4, p5, p6});
                    mx::synchronize();
                };

                for (const bool with_hc : {false, true}) {
                    const ds::HcPostInput* hc_ptr = with_hc ? &hc_in : nullptr;
                    const Array& expected = with_hc ? ref_hc : ref_plain;
                    const std::string tag =
                        "h=" + std::to_string(hidden) +
                        " ir=" + std::to_string(inter_routed) +
                        " is=" + std::to_string(inter_shared) +
                        " gu=" + std::to_string(int(gu_code)) +
                        " dn=" + std::to_string(int(dn_code)) +
                        " m=" + std::to_string(m) +
                        " sgu=" + std::to_string(shared_gu) +
                        " ssh=" + std::to_string(same_sh13) +
                        " hc=" + std::to_string(with_hc);

                    setenv("VESPERFORGE_DSV41_FOLD_MOE", "0", 1);
                    const uint64_t before_off = gpu::folded_calls;
                    const auto got_off = mx::contiguous(
                        ds::moe_forward_routed(x, sel, weights, "ffn", cfg, true, m, nullptr, hc_ptr));
                    mx::eval(got_off);
                    require(gpu::folded_calls == before_off, "disabled fold mode incremented folded_calls: " + tag);
                    equal_bits(got_off.data<Bf>(), expected.data<Bf>(), expected.size(), "fold=0 " + tag);

                    unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
                    if (check_poison && m <= fold_max) {
                        poison_scratch_pool();
                    }
                    const uint64_t before_def = gpu::folded_calls;
                    const auto got_def = mx::contiguous(
                        ds::moe_forward_routed(x, sel, weights, "ffn", cfg, true, m, nullptr, hc_ptr));
                    mx::eval(got_def);
                    const uint64_t want_inc = (has_nax && m <= fold_max) ? 1u : 0u;
                    require(gpu::folded_calls - before_def == want_inc,
                            "default fold mode dispatch count mismatch: " + tag);
                    equal_bits(got_def.data<Bf>(), expected.data<Bf>(), expected.size(), "fold=1 " + tag);

                    if (check_alt_core_tier && has_nax) {
                        require(gpu::can_fold_shared_t6(bank, sh1, sh3, sh2, m, k_topk) == (m <= fold_max),
                                "can_fold_shared_t6 mismatch: " + tag);
                        const int alt_cores = (vf::device_gpu_cores() > 32) ? 20 : 64;
                        const bool want_alt = (m <= fold_max);
                        if (want_alt && check_poison) {
                            poison_scratch_pool();
                        }
                        const gpu::FoldedHcInput folded_hc{
                            with_hc ? &residual : nullptr,
                            with_hc ? &post : nullptr,
                            with_hc ? &comb : nullptr,
                        };
                        const uint64_t before_alt = gpu::folded_calls;
                        const auto got_alt = gpu::try_forward_folded_t6(
                            bank, sh1, sh3, sh2, x, ix, rw, limit,
                            with_hc ? &folded_hc : nullptr, alt_cores);
                        require(got_alt.has_value() == want_alt,
                                "alternate core tier folded eligibility mismatch: " + tag);
                        require(gpu::folded_calls - before_alt == (want_alt ? 1u : 0u),
                                "alternate core tier folded_calls mismatch: " + tag);
                        if (want_alt) {
                            const auto got_alt_c = mx::contiguous(*got_alt);
                            mx::eval(got_alt_c);
                            equal_bits(got_alt_c.data<Bf>(), expected.data<Bf>(), expected.size(), "fold_alt " + tag);
                        }
                    }
                }
            }
        }
        mx::synchronize();
        mx::clear_cache();
    };

    for (const bool shared_gu : {true, false}) {
        for (const bool same_sh13 : {true, false}) {
            run_geometry(512, 256, 256, 256, 128, 512, 128, 16, 4, shared_gu, same_sh13,
                         {1, 2, 5, 8, 9, 12, 13, 16, 17, 18, 24, 32, 33}, shared_gu && same_sh13);
        }
    }

    // Cover topk above 6 for the general multi-expert reduction loop and 32-row folding.
    run_geometry(512, 256, 256, 256, 128, 512, 128, 16, 8, true, true,
                 {1, 4, 12, 18, 24, 32, 33}, false);

    // Cover ROT_SH2=512 and distinct w1 and w3 input signs across single-segment and split-segment sh2 reductions.
    run_geometry(1024, 512, 512, 1024, 256, 1024, 512, 32, 6, false, false,
                 {1, 8, 9, 12, 16}, true);
    run_geometry(1024, 512, 1024, 256, 512, 256, 512, 16, 4, true, false,
                 {1, 9}, false);

    // Cover mixed routed TrellisCode pairs sharing modular core, T6, and per-projection routed libraries across route modes.
    for (const auto [gu_code, dn_code] : std::initializer_list<std::pair<TrellisCode, TrellisCode>>{
             {TrellisCode::T2, TrellisCode::T2},
             {TrellisCode::T2, TrellisCode::T2p5},
             {TrellisCode::T2p5, TrellisCode::T3},
             {TrellisCode::T3, TrellisCode::T2},
         }) {
        run_geometry(1024, 512, 512, 1024, 256, 1024, 256, 384, 6, true, true,
                     {1, 6, 12}, false, 0, 0, false, gu_code, dn_code);
    }

    // Asymmetric 5-by-3 split stress geometry with an odd 3-segment down projection.
    run_geometry(5120, 1536, 2304, 512, 512, 1024, 256, 32, 6, true, true,
                 {1, 4, 8, 9, 12, 16, 17}, true, 5, 3, false);

    // DeepSeek-V4.1 40-layer geometry with 4-by-3 concurrent splits, 9-segment ROT_DN=256 reduction,
    // 384-expert compact route table, the 32-row cap on both core tiers, and NaN-poisoned scratch reuse.
    run_geometry(5120, 2304, 2304, 1024, 256, 1024, 256, 384, 6, true, true,
                 {1, 6, 8, 9, 12, 13, 14, 15, 16, 17, 18, 20, 24, 31, 32, 33}, true, 4, 3, true);

    // Non-T6 shared experts must stay on the separate path without incrementing folded_calls.
    {
        unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
        vf::Weights weights;
        add_projection(weights, "ffn.experts.gate_up_proj", TrellisCode::T3, 512, 256, 128, 8, true, rng);
        add_projection(weights, "ffn.experts.down_proj", TrellisCode::T3, 256, 256, 128, 8, false, rng);
        add_projection(weights, "ffn.shared_experts.w1", TrellisCode::T3, 256, 256, 128, 0, true, rng);
        add_projection(weights, "ffn.shared_experts.w3", TrellisCode::T3, 256, 256, 128, 0, true, rng);
        add_projection(weights, "ffn.shared_experts.w2", TrellisCode::T3, 256, 256, 128, 0, true, rng);
        weights.finalize_trellis();
        ds::Config cfg = ds::Config::mini_4();
        cfg.hidden_size = 256;
        cfg.moe_inter_dim = 256;
        cfg.moe_experts = 8;
        cfg.moe_topk = 2;
        cfg.shared_experts = 1;
        cfg.swiglu_limit = limit;
        std::vector<Bf> xs(2 * 256, Bf(0.25f));
        const uint32_t ids[4] = {0, 1, 2, 3};
        const float ws[4] = {0.6f, 0.4f, 0.5f, 0.5f};
        const Array x(xs.data(), {2, 256}, mx::bfloat16);
        const ds::GateSelection sel{Array(ids, {2, 2}, mx::uint32), Array(ws, {2, 2}, mx::float32)};
        const uint64_t before = gpu::folded_calls;
        const auto got = ds::moe_forward_routed(x, sel, weights, "ffn", cfg, true, 2);
        mx::eval(got);
        require(gpu::folded_calls == before, "non-T6 shared experts must not use folded_calls");
    }

    std::cout << "PASS folded T3 routed and T6 shared MoE 0-ULP (R=1..33, fold=0|1, topk=4|6|8, hc_post, 5120x2304 4x3/1x1, ROT_SH2=512, NaN pool)\n";
}

void check_folded_t6_wide_guards() {
    namespace ds = vf::dsv41;
    const bool has_nax = mx::metal::is_nax_available();
    std::mt19937 rng(4809);
    constexpr int hidden = 512;
    constexpr int inter_routed = 256;
    constexpr int inter_shared = 256;
    constexpr int k_experts = 16;
    constexpr int k_topk = 4;

    vf::Weights weights;
    add_projection(weights, "ffn.experts.gate_up_proj", TrellisCode::T3,
                   2 * inter_routed, hidden, 256, k_experts, true, rng);
    add_projection(weights, "ffn.experts.down_proj", TrellisCode::T3,
                   hidden, inter_routed, 128, k_experts, false, rng);
    add_projection(weights, "ffn.shared_experts.w1", TrellisCode::T6,
                   inter_shared, hidden, 512, 0, true, rng);
    add_projection(weights, "ffn.shared_experts.w3", TrellisCode::T6,
                   inter_shared, hidden, 512, 0, true, rng);
    weights.tensors.insert_or_assign("ffn.shared_experts.w3.tq_isign",
                                     weights.get("ffn.shared_experts.w1.tq_isign"));
    add_projection(weights, "ffn.shared_experts.w2", TrellisCode::T6,
                   hidden, inter_shared, 128, 0, true, rng);
    weights.finalize_trellis();

    ds::Config cfg = ds::Config::mini_4();
    cfg.hidden_size = hidden;
    cfg.moe_inter_dim = inter_routed;
    cfg.moe_experts = k_experts;
    cfg.moe_topk = k_topk;
    cfg.shared_experts = 1;
    cfg.swiglu_limit = limit;

    const auto& bank = *weights.trellis_experts("ffn.experts");
    const auto& sh1 = *weights.trellis_linear("ffn.shared_experts.w1");
    const auto& sh3 = *weights.trellis_linear("ffn.shared_experts.w3");
    const auto& sh2 = *weights.trellis_linear("ffn.shared_experts.w2");

    // 1. Empty rows=0 guard.
    {
        const uint64_t before = gpu::folded_calls;
        require(!gpu::can_fold_shared_t6(bank, sh1, sh3, sh2, 0, k_topk),
                "can_fold_shared_t6 must reject rows=0");
        const auto res = gpu::try_forward_folded_t6(
            bank, sh1, sh3, sh2,
            mx::zeros({0, hidden}, mx::bfloat16),
            mx::zeros({0, k_topk}, mx::uint32),
            mx::zeros({0, k_topk}, mx::float32), limit);
        require(!res.has_value() && gpu::folded_calls == before,
                "try_forward_folded_t6 must reject rows=0 without incrementing folded_calls");
    }

    // 2. experts > 4096 guard for wide batches (>16 rows) where compact route table is unavailable.
    {
        TrellisExpertBank wide_experts = bank;
        wide_experts.num_experts = vf::dsv41::moe_fused::kCompactMaxExperts + 1;
        require(gpu::can_fold_shared_t6(wide_experts, sh1, sh3, sh2, 16, k_topk) == has_nax,
                "can_fold_shared_t6(experts>4096, rows=16) mismatch");
        require(!gpu::can_fold_shared_t6(wide_experts, sh1, sh3, sh2, 17, k_topk),
                "can_fold_shared_t6 must reject experts>4096 at rows=17");
        require(!gpu::can_fold_shared_t6(wide_experts, sh1, sh3, sh2, 24, k_topk),
                "can_fold_shared_t6 must reject experts>4096 at rows=24");
    }

    // 3. Non-default dtype (float32), strided BF16 input, and CPU device fallback at m=24.
    {
        constexpr int m = 24;
        std::vector<Bf> xs(size_t(2 * m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<uint32_t> ids(size_t(m) * k_topk);
        std::vector<float> ws(size_t(m) * k_topk);
        for (int r = 0; r < m; ++r) {
            for (int s = 0; s < k_topk; ++s) {
                const int slot = r * k_topk + s;
                ids[slot] = uint32_t((r * 7 + s * 3) % k_experts);
                ws[slot] = 0.25f;
            }
        }
        const Array x_full(xs.data(), {2 * m, hidden}, mx::bfloat16);
        const Array x_strided = mx::slice(x_full, {1, 0}, {2 * m, hidden}, {2, 1});
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);
        const ds::GateSelection sel{ix, rw};

        // float32 x rejected by try_forward_folded_t6
        {
            const uint64_t before = gpu::folded_calls;
            const auto res = gpu::try_forward_folded_t6(
                bank, sh1, sh3, sh2, mx::astype(x_strided, mx::float32), ix, rw, limit);
            require(!res.has_value() && gpu::folded_calls == before,
                    "try_forward_folded_t6 must reject float32 input");
        }

        // strided BF16 input through production moe_forward_routed matches fold=0 at 0-ULP
        {
            setenv("VESPERFORGE_DSV41_FOLD_MOE", "0", 1);
            const auto ref_out = mx::contiguous(ds::moe_forward_routed(x_strided, sel, weights, "ffn", cfg, true, m));
            mx::eval(ref_out);
            unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
            const uint64_t before = gpu::folded_calls;
            const auto got_out = mx::contiguous(ds::moe_forward_routed(x_strided, sel, weights, "ffn", cfg, true, m));
            mx::eval(got_out);
            require(gpu::folded_calls - before == (has_nax ? 1u : 0u),
                    "strided m=24 moe_forward_routed folded_calls mismatch");
            equal_bits(got_out.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), "folded strided m=24");
        }

        // CPU device fallback
        {
            const mx::Device prev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            const uint64_t before = gpu::folded_calls;
            const bool can_cpu = gpu::can_fold_shared_t6(bank, sh1, sh3, sh2, m, k_topk);
            const auto cpu_res = gpu::try_forward_folded_t6(bank, sh1, sh3, sh2, x_strided, ix, rw, limit);
            mx::set_default_device(prev);
            require(!can_cpu && !cpu_res.has_value() && gpu::folded_calls == before,
                    "CPU default device must not use folded T6 path");
        }
    }

    // 4. Row-isolated special values (qNaN, +-Inf, subnormal, +-0.0f) across both 16-row tiles (m=24).
    {
        constexpr int m = 24;
        std::vector<Bf> xs(size_t(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 511) - 255) / 1024.0f);
        auto fill_row = [&](int r, Bf val) {
            for (int c = 0; c < hidden; ++c) xs[size_t(r) * hidden + c] = val;
        };
        const Bf qnan = Bf(std::numeric_limits<float>::quiet_NaN());
        const Bf pinf = Bf(std::numeric_limits<float>::infinity());
        const Bf ninf = Bf(-std::numeric_limits<float>::infinity());
        const Bf subn = std::bit_cast<Bf>(uint16_t(0x0001u));
        const Bf pzero = Bf(0.0f);
        const Bf nzero = Bf(-0.0f);
        // Tile 0 (rows 0..15) and Tile 1 (rows 16..23) isolated special rows.
        fill_row(2, qnan);
        fill_row(18, qnan);
        fill_row(4, pinf);
        fill_row(20, ninf);
        fill_row(5, subn);
        fill_row(21, subn);
        fill_row(6, pzero);
        fill_row(22, nzero);

        std::vector<uint32_t> ids(size_t(m) * k_topk);
        std::vector<float> ws(size_t(m) * k_topk);
        for (int r = 0; r < m; ++r) {
            for (int s = 0; s < k_topk; ++s) {
                const int slot = r * k_topk + s;
                ids[slot] = uint32_t((r * 5 + s * 3) % k_experts);
                ws[slot] = 0.25f;
            }
        }
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);
        const ds::GateSelection sel{ix, rw};

        setenv("VESPERFORGE_DSV41_FOLD_MOE", "0", 1);
        const auto ref_out = mx::contiguous(ds::moe_forward_routed(x, sel, weights, "ffn", cfg, true, m));
        mx::eval(ref_out);
        unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
        const uint64_t before = gpu::folded_calls;
        const auto got_out = mx::contiguous(ds::moe_forward_routed(x, sel, weights, "ffn", cfg, true, m));
        mx::eval(got_out);
        require(gpu::folded_calls - before == (has_nax ? 1u : 0u),
                "special-value m=24 moe_forward_routed folded_calls mismatch");

        const Bf* rp = ref_out.data<Bf>();
        const Bf* gp = got_out.data<Bf>();
        for (int r = 0; r < m; ++r) {
            const bool is_special_nonfinite = (r == 2 || r == 18 || r == 4 || r == 20);
            for (int c = 0; c < hidden; ++c) {
                const size_t idx = size_t(r) * hidden + c;
                const float rf = float(rp[idx]);
                const float gf = float(gp[idx]);
                if (is_special_nonfinite) {
                    require(std::isnan(rf) == std::isnan(gf) && std::isinf(rf) == std::isinf(gf),
                            "special non-finite row parity mismatch at r=" + std::to_string(r));
                } else {
                    require(std::isfinite(gf),
                            "finite row poisoned by non-finite neighbor at r=" + std::to_string(r));
                    require(std::bit_cast<uint16_t>(rp[idx]) == std::bit_cast<uint16_t>(gp[idx]),
                            "finite row 0-ULP mismatch at r=" + std::to_string(r) + " c=" + std::to_string(c));
                }
            }
        }
    }

    std::cout << "PASS folded T6 wide guards (R=0,17..33, NaN/Inf/subnormal/+-0 row-isolated, experts>4096, fp32/strided/CPU)\n";
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnvVar(std::string key, const char* value) : name(std::move(key)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev = cur;
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

void check_folded_split_plan_env_guards() {
    std::mt19937 rng(4817);
    vf::Weights weights;
    add_projection(weights, "env.experts.gate_up_proj", TrellisCode::T3,
                   4608, 5120, 256, 8, true, rng);
    add_projection(weights, "env.experts.down_proj", TrellisCode::T2,
                   5120, 2304, 128, 8, false, rng);
    weights.finalize_trellis();
    const auto& bank = *weights.trellis_experts("env.experts");

    const gpu::FoldedSplitPlan split_plan{4, 3, false};
    const gpu::FoldedSplitPlan unsplit_two_wave{1, 1, false};
    const gpu::FoldedSplitPlan unified_plan{1, 1, true};

    {
        ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", nullptr);
        for (const int cores : {20, 32, 33, 64, 80}) {
            const int cutoff = (cores > 32) ? 16 : 8;
            require(gpu::fold_split_max_rows(cores) == cutoff,
                    "default fold split cutoff mismatch at cores=" + std::to_string(cores));
            for (int m = 1; m <= gpu::folded_max_rows; ++m) {
                const auto expected_plan = (m <= cutoff) ? split_plan : unified_plan;
                require(gpu::folded_split_plan(bank, m, cores) == expected_plan,
                        "default folded split plan mismatch at cores=" + std::to_string(cores) +
                            " m=" + std::to_string(m));
            }
        }
    }

    {
        ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", "16");
        require(gpu::fold_split_max_rows() == 16, "env fold_split_max_rows=16 mismatch");
        for (const int cores : {20, 64, 80}) {
            for (const int m : {9, 12, 16}) {
                require(gpu::folded_split_plan(bank, m, cores) == split_plan,
                        "override=16 folded_split_plan mismatch for m<=16");
            }
            for (const int m : {17, 20, 24, 32}) {
                require(gpu::folded_split_plan(bank, m, cores) == unified_plan,
                        "override=16 folded_split_plan mismatch for m>16");
            }
        }
    }

    {
        ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", "32");
        require(gpu::fold_split_max_rows() == 32, "env fold_split_max_rows=32 mismatch");
        require(gpu::folded_split_plan(bank, 16, 80) == split_plan,
                "override=32 folded_split_plan mismatch at m=16");
        require(gpu::folded_split_plan(bank, 20, 80) == unsplit_two_wave,
                "override=32 folded_split_plan mismatch at m=20");
        require(gpu::folded_split_plan(bank, 24, 80) == unsplit_two_wave,
                "override=32 folded_split_plan mismatch at m=24");
    }

    {
        ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", "0");
        require(gpu::fold_split_max_rows() == 0, "env fold_split_max_rows=0 mismatch");
        require(gpu::folded_split_plan(bank, 1, 80) == unified_plan,
                "override=0 folded_split_plan mismatch at m=1");
    }

    for (const char* bad : {"-1", "99", "abc", "12x"}) {
        ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", bad);
        require(gpu::fold_split_max_rows(20) == 8 && gpu::fold_split_max_rows(80) == 16,
                std::string("invalid fold split cutoff must use the GPU default: ") + bad);
        require(gpu::folded_split_plan(bank, 9, 20) == unified_plan &&
                    gpu::folded_split_plan(bank, 16, 80) == split_plan &&
                    gpu::folded_split_plan(bank, 17, 80) == unified_plan,
                std::string("invalid fold split cutoff plan mismatch: ") + bad);
    }

    std::cout << "PASS folded_split_plan env guards (20C/32C/33C/64C/80C, cutoff=0|8|16|32, invalid fallback)\n";
}

void bench_dsv41_folded_split() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP bench_dsv41_folded_split (NAX unavailable)\n";
        return;
    }
    constexpr int hidden = 5120;
    constexpr int inter_routed = 2304;
    constexpr int inter_shared = 2304;
    constexpr int k_experts = 384;
    constexpr int k_topk = 6;
    constexpr int rot_gu = 256;
    constexpr int rot_dn = 128;
    constexpr int rot_sh13 = 512;
    constexpr int rot_sh2 = 128;
    constexpr int rounds = 8;
    constexpr int iters_per_block = 8;

    std::mt19937 rng(70201);
    vf::Weights weights;
    add_projection(weights, "ffn.experts.gate_up_proj", TrellisCode::T3,
                   2 * inter_routed, hidden, rot_gu, k_experts, true, rng);
    add_projection(weights, "ffn.experts.down_proj", TrellisCode::T2,
                   hidden, inter_routed, rot_dn, k_experts, false, rng);
    add_projection(weights, "ffn.shared_experts.w1", TrellisCode::T6,
                   inter_shared, hidden, rot_sh13, 0, true, rng);
    add_projection(weights, "ffn.shared_experts.w3", TrellisCode::T6,
                   inter_shared, hidden, rot_sh13, 0, true, rng);
    weights.tensors.insert_or_assign("ffn.shared_experts.w3.tq_isign",
                                     weights.get("ffn.shared_experts.w1.tq_isign"));
    add_projection(weights, "ffn.shared_experts.w2", TrellisCode::T6,
                   hidden, inter_shared, rot_sh2, 0, true, rng);
    weights.finalize_trellis();

    const auto& bank = *weights.trellis_experts("ffn.experts");
    const auto& sh1 = *weights.trellis_linear("ffn.shared_experts.w1");
    const auto& sh3 = *weights.trellis_linear("ffn.shared_experts.w3");
    const auto& sh2 = *weights.trellis_linear("ffn.shared_experts.w2");

    auto format_plan = [](const gpu::FoldedSplitPlan& p) {
        return std::to_string(p.parts_gu) + ":" + std::to_string(p.parts_dn) + ":" +
               (p.unified_wave24 ? "true" : "false");
    };
    auto median_val = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    struct Cell {
        const char* name;
        int rows;
    };
    const Cell cells[] = {
        {"G1", 1},
        {"G2", 6},
        {"G3", 8},
        {"G4", 9},
        {"G5", 12},
        {"G6", 16},
        {"G7", 20},
        {"G8", 24},
    };

    std::cout << "cell,rows,routes,a_plan,b_plan,a_median_ms,b_median_ms,speedup_pct,"
                 "peak_a_mb,peak_b_mb,delta_peak_mb,peak_a_mib,peak_b_mib,delta_peak_mib,zero_ulp\n";

    for (const auto& cell : cells) {
        const int rows = cell.rows;
        const int total_routes = rows * k_topk;
        std::vector<Bf> xs(size_t(rows) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (int r = 0; r < rows; ++r) {
            int chosen = 0;
            float sum = 0.0f;
            while (chosen < k_topk) {
                const uint32_t e = uint32_t(rng() % k_experts);
                bool dup = false;
                for (int j = 0; j < chosen; ++j) {
                    if (ids[size_t(r) * k_topk + j] == e) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    ids[size_t(r) * k_topk + chosen] = e;
                    const float w = float(100 + rng() % 900);
                    ws[size_t(r) * k_topk + chosen] = w;
                    sum += w;
                    ++chosen;
                }
            }
            for (int j = 0; j < k_topk; ++j) ws[size_t(r) * k_topk + j] /= sum;
        }
        std::vector<Bf> res_vals(size_t(rows) * 4 * hidden);
        for (auto& v : res_vals) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<float> post_vals(size_t(rows) * 4);
        for (auto& v : post_vals) v = float(int(rng() % 1023) - 511) / 1024.0f;
        std::vector<float> comb_vals(size_t(rows) * 16);
        for (auto& v : comb_vals) v = float(int(rng() % 1023) - 511) / 1024.0f;

        const Array x(xs.data(), {rows, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {rows, k_topk}, mx::uint32);
        const Array rw(ws.data(), {rows, k_topk}, mx::float32);
        const Array residual(res_vals.data(), {rows, 4, hidden}, mx::bfloat16);
        const Array post(post_vals.data(), {rows, 4}, mx::float32);
        const Array comb(comb_vals.data(), {rows, 4, 4}, mx::float32);
        const gpu::FoldedHcInput hc{&residual, &post, &comb};
        mx::eval({x, ix, rw, residual, post, comb});
        mx::synchronize();

        gpu::FoldedSplitPlan plan_a{};
        gpu::FoldedSplitPlan plan_b{};
        bool zero_ulp = true;
        {
            std::vector<uint16_t> bits_a;
            std::vector<uint16_t> bits_b;
            {
                ScopedEnvVar env_a("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", "32");
                plan_a = gpu::folded_split_plan(bank, rows, 80);
                auto out_a = mx::contiguous(*gpu::try_forward_folded_t6(
                    bank, sh1, sh3, sh2, x, ix, rw, limit, &hc, 80));
                mx::eval(out_a);
                mx::synchronize();
                bits_a.resize(out_a.size());
                std::memcpy(bits_a.data(), out_a.data<Bf>(), out_a.size() * sizeof(uint16_t));
            }
            {
                ScopedEnvVar env_b("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", nullptr);
                plan_b = gpu::folded_split_plan(bank, rows, 80);
                auto out_b = mx::contiguous(*gpu::try_forward_folded_t6(
                    bank, sh1, sh3, sh2, x, ix, rw, limit, &hc, 80));
                mx::eval(out_b);
                mx::synchronize();
                bits_b.resize(out_b.size());
                std::memcpy(bits_b.data(), out_b.data<Bf>(), out_b.size() * sizeof(uint16_t));
            }
            zero_ulp = (bits_a == bits_b);
        }

        // Measure peak VRAM in isolated scopes so arm A and arm B never stack allocations.
        size_t peak_a_bytes = 0;
        {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                ScopedEnvVar env_a("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", "32");
                auto out_a = *gpu::try_forward_folded_t6(
                    bank, sh1, sh3, sh2, x, ix, rw, limit, &hc, 80);
                mx::eval(out_a);
                mx::synchronize();
            }
            peak_a_bytes = mx::get_peak_memory();
            mx::clear_cache();
        }
        size_t peak_b_bytes = 0;
        {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            {
                ScopedEnvVar env_b("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", nullptr);
                auto out_b = *gpu::try_forward_folded_t6(
                    bank, sh1, sh3, sh2, x, ix, rw, limit, &hc, 80);
                mx::eval(out_b);
                mx::synchronize();
            }
            peak_b_bytes = mx::get_peak_memory();
            mx::clear_cache();
        }

        auto time_arm = [&](const char* env_val) {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_FOLD_SPLIT_MAX_ROWS", env_val);
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters_per_block; ++it) {
                auto out = *gpu::try_forward_folded_t6(
                    bank, sh1, sh3, sh2, x, ix, rw, limit, &hc, 80);
                mx::eval(out);
            }
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return ms / double(iters_per_block);
        };

        // Steady-state GPU clock warmup before ABBA timing.
        const auto warm_start = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - warm_start)
                   .count() < 300.0) {
            (void)time_arm("32");
            (void)time_arm(nullptr);
        }

        std::vector<double> a_samples;
        std::vector<double> b_samples;
        a_samples.reserve(rounds * 2);
        b_samples.reserve(rounds * 2);
        for (int r = 0; r < rounds; ++r) {
            a_samples.push_back(time_arm("32"));
            b_samples.push_back(time_arm(nullptr));
            b_samples.push_back(time_arm(nullptr));
            a_samples.push_back(time_arm("32"));
        }

        const double a_med = median_val(std::move(a_samples));
        const double b_med = median_val(std::move(b_samples));
        const double speedup_pct = (a_med / b_med - 1.0) * 100.0;
        const double peak_a_mb = double(peak_a_bytes) / 1e6;
        const double peak_b_mb = double(peak_b_bytes) / 1e6;
        const double delta_peak_mb = peak_b_mb - peak_a_mb;
        const double peak_a_mib = double(peak_a_bytes) / (1024.0 * 1024.0);
        const double peak_b_mib = double(peak_b_bytes) / (1024.0 * 1024.0);
        const double delta_peak_mib = peak_b_mib - peak_a_mib;

        std::printf("%s,%d,%d,%s,%s,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%s\n",
                    cell.name, rows, total_routes,
                    format_plan(plan_a).c_str(), format_plan(plan_b).c_str(),
                    a_med, b_med, speedup_pct,
                    peak_a_mb, peak_b_mb, delta_peak_mb,
                    peak_a_mib, peak_b_mib, delta_peak_mib,
                    zero_ulp ? "true" : "false");
        std::fflush(stdout);
        mx::synchronize();
        mx::clear_cache();
    }
}

void check_moe_rotate_2048_guards() {
    constexpr int rot = 2048;
    constexpr int k = 4096;
    constexpr int n = 256;
    constexpr int num_experts = 4;
    constexpr int num_tokens = 3;
    constexpr int route_topk = 2;
    constexpr int num_routes = num_tokens * route_topk;
    std::mt19937 rng(20483);

    vf::Weights weights;
    add_projection(weights, "rot2048.shared", TrellisCode::T3, n, k, rot, 0, true, rng);
    weights.finalize_trellis();
    const auto& tr_shared = *weights.trellis_linear("rot2048.shared");
    std::vector<uint32_t> routed_isign_vals(size_t(num_experts) * size_t(k / 32));
    for (auto& w : routed_isign_vals) w = rng();
    TrellisLinearEntry tr_routed = tr_shared;
    tr_routed.isign = Array(routed_isign_vals.data(), {num_experts, k / rot, rot / 32}, mx::uint32);
    mx::eval({tr_routed.isign, tr_shared.isign});

    const uint32_t exp_vals[num_routes] = {2, 0, 3, 1, 2, 1};
    const uint32_t ord_vals[num_routes] = {4, 1, 5, 0, 2, 3};
    const float w_vals[num_routes] = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};
    const gpu::Routes routes{
        Array(exp_vals, {num_routes}, mx::uint32),
        Array(ord_vals, {num_routes}, mx::uint32),
        Array(w_vals, {num_routes}, mx::float32),
        route_topk,
    };
    const int sign_stride = k / 32;

    std::vector<Bf> x_gu_vals(size_t(num_tokens) * k);
    for (auto& v : x_gu_vals) v = Bf(float(int(rng() % 2047) - 1023) / 16384.0f);
    const Array x_gu(x_gu_vals.data(), {num_tokens, k}, mx::bfloat16);

    std::vector<float> x_dn_vals(size_t(num_routes) * 2 * k);
    for (auto& v : x_dn_vals) v = float(int(rng() % 2047) - 1023) / 16384.0f;
    // Trigger both positive and negative limit=7.0f clamping on group-head indices 0 and 512.
    x_dn_vals[0] = 8.0f;
    x_dn_vals[k] = 9.0f;
    x_dn_vals[512] = 8.0f;
    x_dn_vals[k + 512] = -9.0f;
    const Array x_dn(x_dn_vals.data(), {num_routes, 2 * k}, mx::float32);
    mx::eval({x_gu, x_dn});

    auto cmp = [](const std::vector<Array>& a, const std::vector<Array>& b, const std::string& tag) {
        const auto a0 = mx::contiguous(a[0]);
        const auto a1 = mx::contiguous(a[1]);
        const auto b0 = mx::contiguous(b[0]);
        const auto b1 = mx::contiguous(b[1]);
        mx::eval({a0, a1, b0, b1});
        require(a0.nbytes() == b0.nbytes() &&
                    std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) == 0,
                tag + " xh 0-ULP mismatch");
        require(a1.nbytes() == b1.nbytes() &&
                    std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) == 0,
                tag + " xsum 0-ULP mismatch");
    };

    for (const bool dn : {false, true}) {
        const Array& x_in = dn ? x_dn : x_gu;
        for (const bool ordered_x : {false, true}) {
            std::vector<Array> got_lim0;
            std::vector<Array> got_lim7;
            for (const float lim : {0.0f, 7.0f}) {
                std::vector<Array> got;
                std::vector<Array> ref;
                {
                    ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
                    const uint64_t before = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
                    got = gpu::rotate(tr_routed, x_in, routes, dn, ordered_x, sign_stride, lim);
                    mx::eval(got);
                    const uint64_t after = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
                    require(after == before + 1u, "moe rotate ROT=2048 env=1 must increment hit counter");
                }
                {
                    ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
                    const uint64_t before = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
                    ref = gpu::rotate(tr_routed, x_in, routes, dn, ordered_x, sign_stride, lim);
                    mx::eval(ref);
                    const uint64_t after = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
                    require(after == before, "moe rotate ROT=2048 env=0 must record zero hits");
                }
                cmp(got, ref, "moe_rotate_2048 dn=" + std::to_string(dn) +
                                  " ord=" + std::to_string(ordered_x) +
                                  " lim=" + std::to_string(int(lim)));
                if (lim == 0.0f) {
                    got_lim0 = std::move(got);
                } else {
                    got_lim7 = std::move(got);
                }
            }
            if (dn) {
                const auto a0 = mx::contiguous(got_lim0[0]);
                const auto b0 = mx::contiguous(got_lim7[0]);
                const auto a1 = mx::contiguous(got_lim0[1]);
                const auto b1 = mx::contiguous(got_lim7[1]);
                mx::eval({a0, b0, a1, b1});
                require(std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) != 0,
                        "moe rotate ROT=2048 DN=true lim=0 vs lim=7 must differ in xh");
                require(std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) != 0,
                        "moe rotate ROT=2048 DN=true lim=0 vs lim=7 must differ in xsum");
            }
        }
    }

    // Shared prefill rotate at ROT=2048: env=1 vs env=0 and CPU negative guard.
    {
        std::vector<Array> got_sh;
        std::vector<Array> ref_sh;
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            const uint64_t before = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            got_sh = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(got_sh);
            const uint64_t after = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before + 1u, "moe rotate_shared_prefill ROT=2048 env=1 must increment hit counter");
        }
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT2048_VEC", "0");
            const uint64_t before = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            ref_sh = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(ref_sh);
            const uint64_t after = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "moe rotate_shared_prefill ROT=2048 env=0 must record zero hits");
        }
        cmp(got_sh, ref_sh, "moe_rotate_shared_prefill_2048");

        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT2048_VEC", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const uint64_t before = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            const auto out_r = gpu::rotate(tr_routed, x_gu, routes, false, false, sign_stride, 0.0f);
            const auto out_s = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(out_r);
            mx::eval(out_s);
            const uint64_t after = vf::trellis::rotate_2048_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "moe rotate ROT=2048 CPU default device must record zero hits");
        }

        // Empty rows early return must not launch or fail.
        const gpu::Routes empty_routes{
            mx::zeros({0}, mx::uint32),
            mx::zeros({0}, mx::uint32),
            mx::zeros({0}, mx::float32),
            route_topk,
        };
        const auto er = gpu::rotate(tr_routed, mx::zeros({0, k}, mx::bfloat16), empty_routes,
                                    false, false, sign_stride, 0.0f);
        const auto es = gpu::rotate_shared_prefill(tr_shared, mx::zeros({0, k}, mx::bfloat16));
        mx::eval(er);
        mx::eval(es);
        require(er[0].shape(0) == 0 && es[0].shape(0) == 0, "moe rotate empty rows must return empty");
    }

    std::cout << "PASS MoE ROT=2048 vectorized 0-ULP guards (DN=0|1, lim=0|7, ordered=0|1, env=0|1, shared)\n";
}

void check_moe_rotate_8192_guards() {
    constexpr int k = 8192;
    constexpr int rot = 8192;
    constexpr int experts = 4;
    constexpr int tokens = 3;
    constexpr int route_topk = 2;
    constexpr int routes_n = tokens * route_topk;
    constexpr int sign_stride = k / 32;
    std::mt19937 rng(819277);

    std::vector<uint32_t> isigns(static_cast<size_t>(experts) * static_cast<size_t>(sign_stride));
    for (auto& s : isigns) s = rng();
    Array isign_routed(isigns.data(), {experts, sign_stride}, mx::uint32);
    Array isign_shared(isigns.data(), {sign_stride}, mx::uint32);
    Array dummy_u32 = mx::zeros({1}, mx::uint32);
    Array dummy_f32 = mx::zeros({1}, mx::float32);
    mx::eval({isign_routed, isign_shared, dummy_u32, dummy_f32});

    TrellisLinearEntry tr_routed{TrellisCode::T2p5, 128, k, rot, dummy_u32, dummy_f32,
                                 isign_routed, dummy_u32, dummy_u32, false};
    TrellisLinearEntry tr_shared{TrellisCode::T2p5, 128, k, rot, dummy_u32, dummy_f32,
                                 isign_shared, dummy_u32, dummy_u32, false};

    const uint32_t exp_ids[routes_n] = {0u, 2u, 1u, 3u, 2u, 0u};
    const uint32_t ord_ids[routes_n] = {0u, 3u, 1u, 4u, 2u, 5u};
    const float w_vals[routes_n] = {0.6f, 0.4f, 0.5f, 0.5f, 0.7f, 0.3f};
    const gpu::Routes routes{
        Array(exp_ids, {routes_n}, mx::uint32),
        Array(ord_ids, {routes_n}, mx::uint32),
        Array(w_vals, {routes_n}, mx::float32),
        route_topk,
    };

    std::vector<float> gu_host(static_cast<size_t>(tokens) * static_cast<size_t>(k));
    for (auto& v : gu_host) v = static_cast<float>(int(rng() % 4095) - 2047) / 128.0f;
    Array x_gu = mx::astype(Array(gu_host.data(), {tokens, k}, mx::float32), mx::bfloat16);

    // Include large values > 7.0f at both normal lanes and XG-aligned indices (0, 512, ...)
    // so lim=0 vs lim=7 differs in both xh and xsum.
    std::vector<float> dn_host(static_cast<size_t>(routes_n) * static_cast<size_t>(2 * k));
    for (int r = 0; r < routes_n; ++r) {
        for (int c = 0; c < 2 * k; ++c) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(2 * k) + static_cast<size_t>(c);
            dn_host[idx] = static_cast<float>(int(rng() % 4095) - 2047) / 128.0f;
        }
        dn_host[static_cast<size_t>(r) * static_cast<size_t>(2 * k) + 0] = 12.0f;
        dn_host[static_cast<size_t>(r) * static_cast<size_t>(2 * k) + k] = 10.0f;
        dn_host[static_cast<size_t>(r) * static_cast<size_t>(2 * k) + 512] = 11.0f;
        dn_host[static_cast<size_t>(r) * static_cast<size_t>(2 * k) + k + 512] = -9.5f;
    }
    Array x_dn(dn_host.data(), {routes_n, 2 * k}, mx::float32);
    mx::eval({x_gu, x_dn});

    auto cmp = [](const std::vector<Array>& a, const std::vector<Array>& b, const std::string& tag) {
        const auto a0 = mx::contiguous(a[0]);
        const auto b0 = mx::contiguous(b[0]);
        const auto a1 = mx::contiguous(a[1]);
        const auto b1 = mx::contiguous(b[1]);
        mx::eval({a0, b0, a1, b1});
        require(a0.nbytes() == b0.nbytes() &&
                    std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) == 0,
                tag + " xh 0-ULP mismatch");
        require(a1.nbytes() == b1.nbytes() &&
                    std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) == 0,
                tag + " xsum 0-ULP mismatch");
    };

    for (const bool dn : {false, true}) {
        const Array& x_in = dn ? x_dn : x_gu;
        for (const bool ordered_x : {false, true}) {
            std::vector<Array> got_lim0;
            std::vector<Array> got_lim7;
            for (const float lim : {0.0f, 7.0f}) {
                std::vector<Array> got;
                std::vector<Array> ref;
                {
                    ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
                    const uint64_t before = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                    got = gpu::rotate(tr_routed, x_in, routes, dn, ordered_x, sign_stride, lim);
                    mx::eval(got);
                    const uint64_t after = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                    require(after == before + 1u, "moe rotate ROT=8192 env=1 must increment hit counter");
                }
                {
                    ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "0");
                    const uint64_t before = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                    ref = gpu::rotate(tr_routed, x_in, routes, dn, ordered_x, sign_stride, lim);
                    mx::eval(ref);
                    const uint64_t after = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                    require(after == before, "moe rotate ROT=8192 env=0 must record zero hits");
                }
                cmp(got, ref, "moe_rotate_8192 dn=" + std::to_string(dn) +
                                  " ord=" + std::to_string(ordered_x) +
                                  " lim=" + std::to_string(int(lim)));
                if (lim == 0.0f) got_lim0 = std::move(got);
                else got_lim7 = std::move(got);
            }
            if (dn) {
                const auto a0 = mx::contiguous(got_lim0[0]);
                const auto b0 = mx::contiguous(got_lim7[0]);
                const auto a1 = mx::contiguous(got_lim0[1]);
                const auto b1 = mx::contiguous(got_lim7[1]);
                mx::eval({a0, b0, a1, b1});
                require(std::memcmp(a0.data<void>(), b0.data<void>(), a0.nbytes()) != 0,
                        "moe rotate ROT=8192 DN=true lim=0 vs lim=7 must differ in xh");
                require(std::memcmp(a1.data<void>(), b1.data<void>(), a1.nbytes()) != 0,
                        "moe rotate ROT=8192 DN=true lim=0 vs lim=7 must differ in xsum");
            }
        }
    }

    // Shared prefill rotate at ROT=8192: env=1 vs env=0, CPU negative guard, empty rows.
    {
        std::vector<Array> got_sh;
        std::vector<Array> ref_sh;
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
            const uint64_t before = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            got_sh = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(got_sh);
            const uint64_t after = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            require(after == before + 1u, "moe rotate_shared_prefill ROT=8192 env=1 must increment hit counter");
        }
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "0");
            const uint64_t before = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            ref_sh = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(ref_sh);
            const uint64_t after = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "moe rotate_shared_prefill ROT=8192 env=0 must record zero hits");
        }
        cmp(got_sh, ref_sh, "moe_rotate_shared_prefill_8192");

        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
            ScopedDevice cpu_dev(mx::Device::cpu);
            const uint64_t before = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            const auto out_r = gpu::rotate(tr_routed, x_gu, routes, false, false, sign_stride, 0.0f);
            const auto out_s = gpu::rotate_shared_prefill(tr_shared, x_gu);
            mx::eval(out_r);
            mx::eval(out_s);
            const uint64_t after = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
            require(after == before, "moe rotate ROT=8192 CPU default device must record zero hits");
        }

        // Isolated qNaN at XG-aligned index (testing xsum as well), all -0.0 row,
        // offset-by-1 unaligned reshape, and true lazy strided slice.
        {
            std::vector<float> edge_host(static_cast<size_t>(tokens) * static_cast<size_t>(k), 0.0f);
            for (int c = 0; c < k; ++c) {
                edge_host[static_cast<size_t>(0) * static_cast<size_t>(k) + static_cast<size_t>(c)] =
                    static_cast<float>(int(rng() % 2047) - 1023) / 128.0f;
                edge_host[static_cast<size_t>(1) * static_cast<size_t>(k) + static_cast<size_t>(c)] = -0.0f;
                edge_host[static_cast<size_t>(2) * static_cast<size_t>(k) + static_cast<size_t>(c)] =
                    static_cast<float>(int(rng() % 2047) - 1023) / 128.0f;
            }
            edge_host[static_cast<size_t>(2) * static_cast<size_t>(k) + 512] =
                std::numeric_limits<float>::quiet_NaN();
            Array x_edge = mx::astype(Array(edge_host.data(), {tokens, k}, mx::float32), mx::bfloat16);
            mx::eval(x_edge);

            std::vector<Array> ref_er, got_er, ref_es, got_es;
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "0");
                ref_er = gpu::rotate(tr_routed, x_edge, routes, false, false, sign_stride, 0.0f);
                ref_es = gpu::rotate_shared_prefill(tr_shared, x_edge);
                mx::eval(ref_er);
                mx::eval(ref_es);
            }
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
                const uint64_t b0 = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                got_er = gpu::rotate(tr_routed, x_edge, routes, false, false, sign_stride, 0.0f);
                got_es = gpu::rotate_shared_prefill(tr_shared, x_edge);
                mx::eval(got_er);
                mx::eval(got_es);
                require(vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed) == b0 + 2u,
                        "moe rotate ROT=8192 edge cases must hit both routed and shared counters");
                cmp(got_er, ref_er, "moe_rotate_8192_edge_routed");
                cmp(got_es, ref_es, "moe_rotate_8192_edge_shared");

                // 1D offset-by-1 unaligned reshape.
                const int nelem = tokens * k;
                Array cat = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::reshape(x_edge, {nelem})}, 0);
                mx::eval(cat);
                Array x_un = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), {tokens, k});
                mx::eval(x_un);
                require(x_un.flags().row_contiguous &&
                            (reinterpret_cast<uintptr_t>(x_un.data<void>()) % 8u) != 0u,
                        "moe rotate ROT=8192 offset-by-1 must be row_contiguous and unaligned");
                const uint64_t bu = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                auto un_r = gpu::rotate(tr_routed, x_un, routes, false, false, sign_stride, 0.0f);
                auto un_s = gpu::rotate_shared_prefill(tr_shared, x_un);
                mx::eval(un_r);
                mx::eval(un_s);
                require(vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed) == bu + 2u,
                        "moe rotate ROT=8192 unaligned must hit both routed and shared counters");
                cmp(un_r, ref_er, "moe_rotate_8192_unaligned_routed");
                cmp(un_s, ref_es, "moe_rotate_8192_unaligned_shared");

                // True lazy strided slice.
                Array x_wide = mx::concatenate({x_edge, x_edge}, 1);
                mx::eval(x_wide);
                Array x_lazy_r = mx::slice(x_wide, {0, 0}, {tokens, k});
                Array x_lazy_s = mx::slice(x_wide, {0, 0}, {tokens, k});
                require(!x_lazy_r.is_available() && !x_lazy_s.is_available(),
                        "moe rotate ROT=8192 lazy slices must be unevaluated");
                const uint64_t bl = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
                auto lz_r = gpu::rotate(tr_routed, x_lazy_r, routes, false, false, sign_stride, 0.0f);
                auto lz_s = gpu::rotate_shared_prefill(tr_shared, x_lazy_s);
                mx::eval(lz_r);
                mx::eval(lz_s);
                require(vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed) == bl + 2u,
                        "moe rotate ROT=8192 lazy strided must hit both routed and shared counters");
                cmp(lz_r, ref_er, "moe_rotate_8192_lazy_routed");
                cmp(lz_s, ref_es, "moe_rotate_8192_lazy_shared");
            }
        }

        const gpu::Routes empty_routes{
            mx::zeros({0}, mx::uint32),
            mx::zeros({0}, mx::uint32),
            mx::zeros({0}, mx::float32),
            route_topk,
        };
        const uint64_t be = vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed);
        const auto er = gpu::rotate(tr_routed, mx::zeros({0, k}, mx::bfloat16), empty_routes,
                                    false, false, sign_stride, 0.0f);
        const auto es = gpu::rotate_shared_prefill(tr_shared, mx::zeros({0, k}, mx::bfloat16));
        mx::eval(er);
        mx::eval(es);
        require(er[0].shape(0) == 0 && er[1].shape(0) == 0 &&
                    es[0].shape(0) == 0 && es[1].shape(0) == 0 &&
                    vf::trellis::rotate_8192_vec_hits.load(std::memory_order_relaxed) == be,
                "moe rotate ROT=8192 empty rows must return empty xh/xsum with 0 hits");
    }

    std::cout << "PASS MoE ROT=8192 vectorized 0-ULP guards (DN=0|1, lim=0|7, ordered=0|1, env=0|1, shared)\n";
}

struct AccuracyStats {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    size_t nonfinite = 0;
};

AccuracyStats compute_bf16_accuracy(const Bf* got, const Bf* ref, size_t n) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const float gv = float(got[i]);
        const float rv = float(ref[i]);
        if (!std::isfinite(gv)) {
            ++bad;
            continue;
        }
        dot += double(gv) * double(rv);
        ng += double(gv) * double(gv);
        nr += double(rv) * double(rv);
        const double d = double(gv) - double(rv);
        diff2 += d * d;
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    return {
        denom > 0.0 ? (dot / denom) : (diff2 == 0.0 ? 1.0 : 0.0),
        nr > 0.0 ? std::sqrt(diff2 / nr) : std::sqrt(diff2),
        bad,
    };
}

void check_prefill_int8_nax_guards() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_int8_nax_guards (NAX unavailable)\n";
        return;
    }

    // 1. NaN-poisoned pool across M={16,33,65,129}, shared_gu_isign={0,1}, ROT={128,256,512,1024}.
    {
        std::mt19937 rng(25101);
        constexpr int k_topk = 4;
        constexpr int k_experts = 64;
        for (const int rot : {128, 256, 512, 1024}) {
            const int hidden = std::max(rot, 512);
            const int inter = std::max(rot <= 512 ? rot : 512, 256);
            const int rot_dn = std::min(rot, inter);
            for (const bool shared : {true, false}) {
                vf::Weights weights;
                add_projection(weights, "pi8.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                               rot, k_experts, shared, rng);
                add_projection(weights, "pi8.down_proj", TrellisCode::T3, hidden, inter,
                               rot_dn, k_experts, false, rng);
                weights.finalize_trellis();
                const auto& bank = *weights.trellis_experts("pi8");

                const std::vector<int> ms = (rot == 512) ? std::vector<int>{16, 33, 65, 129}
                                                         : std::vector<int>{33, 65};
                for (const int m : ms) {
                    const int total_routes = m * k_topk;
                    std::vector<Bf> xs(size_t(m) * size_t(hidden));
                    for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
                    std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
                    for (int i = 0; i < total_routes; ++i) {
                        if (i < 40) ids[i] = uint32_t(i % k_experts);
                        else if (i < 45) ids[i] = 50u;
                        else ids[i] = 0u;
                    }
                    std::vector<float> ws(static_cast<size_t>(total_routes));
                    for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

                    const Array x(xs.data(), {m, hidden}, mx::bfloat16);
                    const Array ix(ids.data(), {m, k_topk}, mx::uint32);
                    const Array rw(ws.data(), {m, k_topk}, mx::float32);
                    const Array ref = mx::contiguous(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit));
                    mx::eval(ref);
                    mx::synchronize();
                    mx::clear_cache();

                    // Poison allocator pool with NaN buffers matching int8/float32/bfloat16 intermediates.
                    {
                        const Array nan_f(std::numeric_limits<float>::quiet_NaN());
                        const Array ones_i8(int8_t{-1});
                        const auto p1 = mx::contiguous(mx::full({total_routes, hidden}, ones_i8, mx::int8));
                        const auto p2 = mx::contiguous(mx::full({m, hidden}, ones_i8, mx::int8));
                        const auto p3 = mx::contiguous(mx::full({total_routes, hidden / 128}, nan_f, mx::float32));
                        const auto p4 = mx::contiguous(mx::full({total_routes, 2 * inter}, nan_f, mx::float32));
                        const auto p5 = mx::contiguous(mx::full({total_routes, inter}, ones_i8, mx::int8));
                        const auto p6 = mx::contiguous(mx::full({total_routes, hidden}, nan_f, mx::bfloat16));
                        mx::eval({p1, p2, p3, p4, p5, p6});
                        mx::synchronize();
                    }

                    const uint64_t c_before = gpu::prefill_int8_calls;
                    const Array got = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, limit));
                    mx::eval(got);
                    require(gpu::prefill_int8_calls == c_before + 1u,
                            "trellis_moe_prefill_int8_nax must increment prefill_int8_calls by 1");
                    const auto st = compute_bf16_accuracy(got.data<Bf>(), ref.data<Bf>(), ref.size());
                    require(st.nonfinite == 0,
                            "poisoned prefill_int8 output has nonfinite values rot=" + std::to_string(rot) +
                            " m=" + std::to_string(m));
                    require(st.cos_sim >= 0.9995 && st.rel_l2 <= 0.03,
                            "prefill_int8 accuracy below bound rot=" + std::to_string(rot) +
                            " shared=" + std::to_string(shared) + " m=" + std::to_string(m) +
                            " cos=" + std::to_string(st.cos_sim) + " rel_l2=" + std::to_string(st.rel_l2));
                }
            }
        }
    }

    // 2. Row isolation (qNaN, +Inf, -Inf, 0x0001 subnormal, -0.0) across BM=64 and BM=32 tiles.
    {
        std::mt19937 rng(25102);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 16, m = 65;
        const int total_routes = m * k_topk;
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "iso.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                           512, k_experts, shared, rng);
            add_projection(weights, "iso.down_proj", TrellisCode::T3, hidden, inter,
                           512, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("iso");

            std::vector<Bf> xs(size_t(m) * size_t(hidden));
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
            for (int i = 0; i < total_routes; ++i) {
                ids[i] = uint32_t((i / k_topk) < 40 ? 0u : ((i % 3) + 1u));
            }
            std::vector<float> ws(static_cast<size_t>(total_routes));
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

            const Array ix(ids.data(), {m, k_topk}, mx::uint32);
            const Array rw(ws.data(), {m, k_topk}, mx::float32);
            const Array x_clean(xs.data(), {m, hidden}, mx::bfloat16);
            // Use unclamped SwiGLU (limit=0.0f, matching DS-V4.1) so qNaN/+-Inf propagate
            // end-to-end instead of being clamped away by metal::min/clamp.
            constexpr float iso_limit = 0.0f;
            const Array out_clean = mx::contiguous(
                mx::reshape(gpu::trellis_moe_prefill_int8_nax(bank, x_clean, ix, rw, iso_limit),
                            {m, k_topk, hidden}));
            mx::eval(out_clean);

            constexpr int r_nan = 3;
            constexpr int r_pinf = 17;
            constexpr int r_ninf = 31;
            constexpr int r_sub = 33;
            constexpr int r_nzero = 64;
            std::vector<Bf> xs_edge = xs;
            xs_edge[size_t(r_nan) * hidden + 7] = Bf(std::numeric_limits<float>::quiet_NaN());
            xs_edge[size_t(r_pinf) * hidden + 131] = Bf(std::numeric_limits<float>::infinity());
            xs_edge[size_t(r_ninf) * hidden + 259] = Bf(-std::numeric_limits<float>::infinity());
            const Bf sub_bf16 = std::bit_cast<Bf>(uint16_t{0x0001u});
            const Bf nzero_bf16 = std::bit_cast<Bf>(uint16_t{0x8000u});
            for (int c = 0; c < hidden; ++c) {
                xs_edge[size_t(r_sub) * hidden + c] = sub_bf16;
                xs_edge[size_t(r_nzero) * hidden + c] = nzero_bf16;
            }
            const Array x_edge(xs_edge.data(), {m, hidden}, mx::bfloat16);
            const Array out_edge = mx::contiguous(
                mx::reshape(gpu::trellis_moe_prefill_int8_nax(bank, x_edge, ix, rw, iso_limit),
                            {m, k_topk, hidden}));
            mx::eval(out_edge);

            const Bf* clean_ptr = out_clean.data<Bf>();
            const Bf* edge_ptr = out_edge.data<Bf>();
            const size_t row_elems = size_t(k_topk) * size_t(hidden);
            for (int r = 0; r < m; ++r) {
                const Bf* cr = clean_ptr + size_t(r) * row_elems;
                const Bf* er = edge_ptr + size_t(r) * row_elems;
                if (r == r_nan || r == r_pinf || r == r_ninf) {
                    bool saw_nonfinite = false;
                    for (size_t i = 0; i < row_elems; ++i) {
                        if (!std::isfinite(float(er[i]))) {
                            saw_nonfinite = true;
                            break;
                        }
                    }
                    require(saw_nonfinite,
                            "poisoned row must propagate nonfinite output r=" + std::to_string(r));
                } else if (r == r_sub || r == r_nzero) {
                    for (size_t i = 0; i < row_elems; ++i) {
                        require(std::isfinite(float(er[i])),
                                "subnormal/neg-zero row must stay finite r=" + std::to_string(r));
                    }
                } else {
                    equal_bits(er, cr, row_elems,
                               "row isolation mismatch shared=" + std::to_string(shared) +
                               " clean row=" + std::to_string(r));
                }
            }
        }
    }

    // 3. 1D flat slice offset()==4u, uintptr_t%16u==4u + dispatch counter +1 + ENV=0 fallback.
    {
        std::mt19937 rng(25103);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 32, m = 65;
        const int total_routes = m * k_topk;
        const int total_elems = m * hidden;
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "off4.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                           512, k_experts, shared, rng);
            add_projection(weights, "off4.down_proj", TrellisCode::T3, hidden, inter,
                           512, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("off4");

            std::vector<Bf> xs(static_cast<size_t>(total_elems));
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
            for (int i = 0; i < total_routes; ++i) ids[i] = uint32_t(i % k_experts);
            std::vector<float> ws(static_cast<size_t>(total_routes));
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

            const Array x_aligned(xs.data(), {m, hidden}, mx::bfloat16);
            const Array ix(ids.data(), {m, k_topk}, mx::uint32);
            const Array rw(ws.data(), {m, k_topk}, mx::float32);

            std::vector<Bf> flat_host(size_t(total_elems + 4), Bf(0.0f));
            std::copy(xs.begin(), xs.end(), flat_host.begin() + 2);
            Array flat(flat_host.data(), {total_elems + 4}, mx::bfloat16);
            mx::eval(flat);
            Array x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + total_elems}), {m, hidden});
            mx::eval(x_off4);
            require(x_off4.flags().row_contiguous &&
                        x_off4.offset() == 4u &&
                        (reinterpret_cast<uintptr_t>(x_off4.data<uint8_t>()) % 16u) == 4u,
                    "1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");

            Array aligned_out(0.0f);
            Array off4_out(0.0f);
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                gpu::PrefillInt8Scope scope(true);
                const uint64_t b0 = gpu::prefill_int8_calls;
                aligned_out = mx::contiguous(gpu::forward_routed(bank, x_aligned, ix, rw, limit));
                mx::eval(aligned_out);
                require(gpu::prefill_int8_calls == b0 + 1u, "aligned forward_routed must increment prefill_int8_calls by 1");

                const uint64_t b1 = gpu::prefill_int8_calls;
                off4_out = mx::contiguous(gpu::forward_routed(bank, x_off4, ix, rw, limit));
                mx::eval(off4_out);
                require(gpu::prefill_int8_calls == b1 + 1u, "offset-4 forward_routed must increment prefill_int8_calls by 1");
            }
            equal_bits(off4_out.data<Bf>(), aligned_out.data<Bf>(), aligned_out.size(),
                       "offset-4 vs aligned prefill_int8 shared=" + std::to_string(shared));

            // ENV=0 fallback must record 0 int8 hits and match FP16xU8 NAX bit-for-bit.
            Array fp16_ref(0.0f);
            Array env0_out(0.0f);
            {
                fp16_ref = mx::contiguous(
                    mx::reshape(gpu::trellis_moe_prefill_nax(bank, x_aligned, ix, rw, limit),
                                {m, k_topk, hidden}));
                mx::eval(fp16_ref);

                ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "0");
                gpu::PrefillInt8Scope scope(true);
                const uint64_t c0 = gpu::prefill_int8_calls;
                const uint64_t n0 = gpu::nax_launches;
                env0_out = mx::contiguous(gpu::forward_routed(bank, x_off4, ix, rw, limit));
                mx::eval(env0_out);
                require(gpu::prefill_int8_calls == c0, "ENV=0 fallback must record 0 prefill_int8_calls");
                require(gpu::nax_launches == n0 + 2u, "ENV=0 fallback must dispatch FP16xU8 NAX prefill");
            }
            equal_bits(env0_out.data<Bf>(), fp16_ref.data<Bf>(), fp16_ref.size(),
                       "ENV=0 fallback vs FP16xU8 NAX shared=" + std::to_string(shared));

            // Empty M==0 negative guard.
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                gpu::PrefillInt8Scope scope(true);
                const uint64_t c0 = gpu::prefill_int8_calls;
                const Array empty_x = mx::zeros({0, hidden}, mx::bfloat16);
                const Array empty_ix = mx::zeros({0, k_topk}, mx::uint32);
                const Array empty_rw = mx::zeros({0, k_topk}, mx::float32);
                const auto e1 = gpu::forward_routed(bank, empty_x, empty_ix, empty_rw, limit);
                const auto e2 = gpu::trellis_moe_prefill_int8_nax(bank, empty_x, empty_ix, empty_rw, limit);
                mx::eval({e1, e2});
                require(e1.shape() == mx::Shape({0, k_topk, hidden}) &&
                            e2.shape() == mx::Shape({0, hidden}) &&
                            gpu::prefill_int8_calls == c0,
                        "empty M==0 input must return empty output with 0 prefill_int8_calls");
            }

            // CPU default device negative guard.
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                gpu::PrefillInt8Scope scope(true);
                ScopedDevice cpu_dev(mx::Device::cpu);
                const uint64_t c0 = gpu::prefill_int8_calls;
                const auto cpu_out = gpu::forward_routed(bank, x_aligned, ix, rw, limit);
                const auto cpu_direct = gpu::trellis_moe_prefill_int8_nax(bank, x_aligned, ix, rw, limit);
                mx::eval({cpu_out, cpu_direct});
                require(gpu::prefill_int8_calls == c0,
                        "CPU default device must record 0 prefill_int8_calls");
            }
        }
    }

    // 4. Model prefill plan wiring: Plan::EXACT and Plan::C_DS41_PREFILL record 0 hits;
    //    Plan::K_DS41_PREFILL_INT8 hits on stock and DS_CONE replay; ENV=0 and prewarm preserve counters.
    {
        namespace ds = vf::dsv41;
        auto cfg = ds::Config::mini_4();
        cfg.hidden_size = cfg.moe_inter_dim = cfg.q_lora_rank = cfg.head_dim = 128;
        cfg.moe_experts = experts;
        cfg.moe_topk = topk;
        auto model = vf::test::build_mini_model(cfg);
        std::mt19937 rng(25104);
        for (const int layer : {0, cfg.candidate_source_layer}) {
            const auto name = model.layer_key(layer) + ".ffn.experts";
            for (const auto* suffix : {".w1.weight", ".w2.weight", ".w3.weight"}) {
                model.weights.tensors.erase(name + suffix);
            }
            add_bank(model.weights, name, TrellisCode::T2p5, TrellisCode::T3,
                     cfg.hidden_size, cfg.moe_inter_dim, 128, 128, true, rng);
        }
        model.weights.finalize_trellis();

        const uint64_t pre_before = gpu::prefill_int8_calls;
        require(ds::prewarm_decode(model).dispatches > 0, "prewarm must succeed on int8 test model");
        require(gpu::prefill_int8_calls == pre_before, "prewarm must preserve prefill_int8_calls");

        auto run_prefill = [&](ds::Session& session, const ds::PrefillSegment& seg, bool cone,
                               vf::precision::Plan plan) {
            std::vector<ds::Session*> lanes{&session};
            std::vector<Array> logits;
            ds::forward_prefill_cohort(model, lanes, {seg}, nullptr, plan, cone, logits);
            return logits.at(0);
        };

        std::vector<int32_t> tokens(17);
        std::iota(tokens.begin(), tokens.end(), 1);
        const ds::PrefillSegment seg{.tokens = tokens, .is_image = {}, .full_logits = true};

        // Plan::EXACT and Plan::C_DS41_PREFILL must have 0 int8 hits.
        ds::Session s_exact(cfg, 32), s_c(cfg, 32);
        const uint64_t c_exact0 = gpu::prefill_int8_calls;
        const Array logits_exact = mx::contiguous(run_prefill(s_exact, seg, false, vf::precision::exact));
        mx::eval(logits_exact);
        require(gpu::prefill_int8_calls == c_exact0, "Plan::EXACT must record 0 prefill_int8_calls");

        const uint64_t c_c0 = gpu::prefill_int8_calls;
        const Array logits_c = mx::contiguous(run_prefill(s_c, seg, false, vf::precision::c_ds41_prefill));
        mx::eval(logits_c);
        require(gpu::prefill_int8_calls == c_c0, "Plan::C_DS41_PREFILL must record 0 prefill_int8_calls");

        // Plan::K_DS41_PREFILL_INT8 must hit both stock and DS_CONE replay.
        ds::Session s_i8(cfg, 32), s_cone(cfg, 32);
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            const uint64_t c_i8_0 = gpu::prefill_int8_calls;
            const Array logits_i8 = mx::contiguous(
                run_prefill(s_i8, seg, false, vf::precision::k_ds41_prefill_int8));
            mx::eval(logits_i8);
            require(gpu::prefill_int8_calls >= c_i8_0 + 2u,
                    "Plan::K_DS41_PREFILL_INT8 must dispatch INT8 prefill on Trellis MoE layers");
            require(mx::all(mx::isfinite(logits_i8)).item<bool>(),
                    "Plan::K_DS41_PREFILL_INT8 logits must be finite");

            const ds::PrefillSegment cone_prefix{.tokens = tokens, .is_image = {}, .flush_cone = false, .emit_logits = false};
            const ds::PrefillSegment cone_tail{.tokens = {18, 19, 20, 21, 22}, .is_image = {}};
            const uint64_t c_cone0 = gpu::prefill_int8_calls;
            run_prefill(s_cone, cone_prefix, true, vf::precision::k_ds41_prefill_int8);
            const uint64_t c_cone_mid = gpu::prefill_int8_calls;
            require(c_cone_mid > c_cone0, "DS_CONE encoder must dispatch prefill_int8");
            const Array cone_logits = mx::contiguous(
                run_prefill(s_cone, cone_tail, true, vf::precision::k_ds41_prefill_int8));
            mx::eval(cone_logits);
            require(gpu::prefill_int8_calls > c_cone_mid, "DS_CONE decoder replay must dispatch prefill_int8");
            require(mx::all(mx::isfinite(cone_logits)).item<bool>(), "DS_CONE int8 logits must be finite");
        }

        // Plan::K_DS41_PREFILL_INT8 with ENV=0 must record 0 int8 hits and match Plan::EXACT bit-for-bit.
        {
            ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "0");
            ds::Session s_env0(cfg, 32);
            const uint64_t c0 = gpu::prefill_int8_calls;
            const Array logits_env0 = mx::contiguous(
                run_prefill(s_env0, seg, false, vf::precision::k_ds41_prefill_int8));
            mx::eval(logits_env0);
            require(gpu::prefill_int8_calls == c0,
                    "Plan::K_DS41_PREFILL_INT8 with ENV=0 must record 0 prefill_int8_calls");
            require(logits_env0.nbytes() == logits_exact.nbytes() &&
                        std::memcmp(logits_env0.data<void>(), logits_exact.data<void>(),
                                    logits_exact.nbytes()) == 0,
                    "Plan::K_DS41_PREFILL_INT8 with ENV=0 must match Plan::EXACT bit-for-bit");
        }
    }

    auto compute_f32_accuracy = [](const float* gp, const float* rp, size_t n) {
        AccuracyStats st{};
        double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(gp[i])) {
                ++st.nonfinite;
                continue;
            }
            const double g = double(gp[i]);
            const double r = double(rp[i]);
            dot += g * r;
            ng += g * g;
            nr += r * r;
            const double d = g - r;
            diff2 += d * d;
        }
        st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
        st.rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : 0.0;
        return st;
    };

    // 5. Low-centre codebooks (T3p5 centre=21.0, T4 centre=28.5) accuracy parity:
    //    quantized activation group sum cancels -(128 - centre) * sum(e_k) exactly.
    double min_low_centre_cos = 1.0;
    double max_low_centre_l2 = 0.0;
    {
        std::mt19937 rng(25105);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 16, m = 65;
        const int total_routes = m * k_topk;
        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        for (int i = 0; i < total_routes; ++i) ids[i] = uint32_t(i % k_experts);
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
        auto flat_w = mx::contiguous(mx::reshape(rw, {-1}));
        auto [sorted_experts, order] = gpu::sort_routes(flat_ids, k_experts);
        const gpu::Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_w), k_topk};
        const auto tiles = gpu::scan_bucket_tiles(routes.experts, k_experts, true);

        for (const auto code : {TrellisCode::T3p5, TrellisCode::T4}) {
            for (const bool shared : {true, false}) {
                vf::Weights weights;
                add_projection(weights, "lc.gate_up_proj", code, 2 * inter, hidden,
                               512, k_experts, shared, rng);
                add_projection(weights, "lc.down_proj", code, hidden, inter,
                               512, k_experts, false, rng);
                weights.finalize_trellis();
                const auto& bank = *weights.trellis_experts("lc");

                // Per-projection GU gate (cos >= 0.9999, rel_l2 <= 0.01).
                const auto gu_ref = mx::contiguous(gpu::prefill_tiles_nax(
                    bank.gu,
                    shared ? gpu::rotate_shared_prefill(bank.gu, x)
                           : gpu::rotate(bank.gu, x, routes, false, true, hidden / 32, 0.0f),
                    routes, tiles, shared, false));
                const auto gu_i8 = mx::contiguous(gpu::prefill_tiles_int8_nax(
                    bank.gu,
                    gpu::rotate_quant_g128(bank.gu, x, routes, shared, false, hidden / 32, 0.0f),
                    routes, tiles, shared, false));
                // Per-projection DN gate using exact GU output as shared input.
                const auto dn_ref = mx::contiguous(gpu::prefill_tiles_nax(
                    bank.dn,
                    gpu::rotate(bank.dn, gu_ref, routes, true, true, inter / 32, 0.0f),
                    routes, tiles, false, true));
                const auto dn_i8 = mx::contiguous(gpu::prefill_tiles_int8_nax(
                    bank.dn,
                    gpu::rotate_quant_g128(bank.dn, gu_ref, routes, false, true, inter / 32, 0.0f),
                    routes, tiles, false, true));
                mx::eval({gu_ref, gu_i8, dn_ref, dn_i8});

                const auto gu_acc = compute_f32_accuracy(gu_i8.data<float>(), gu_ref.data<float>(), gu_ref.size());
                const auto dn_acc = compute_bf16_accuracy(dn_i8.data<Bf>(), dn_ref.data<Bf>(), dn_ref.size());
                min_low_centre_cos = std::min({min_low_centre_cos, gu_acc.cos_sim, dn_acc.cos_sim});
                max_low_centre_l2 = std::max({max_low_centre_l2, gu_acc.rel_l2, dn_acc.rel_l2});
                require(gu_acc.nonfinite == 0 && gu_acc.cos_sim >= 0.9999 && gu_acc.rel_l2 <= 0.01,
                        "low-centre GU accuracy gate failed code=" + std::to_string(int(code)) +
                        " shared=" + std::to_string(shared) + " cos=" + std::to_string(gu_acc.cos_sim) +
                        " rel_l2=" + std::to_string(gu_acc.rel_l2));
                require(dn_acc.nonfinite == 0 && dn_acc.cos_sim >= 0.9999 && dn_acc.rel_l2 <= 0.01,
                        "low-centre DN accuracy gate failed code=" + std::to_string(int(code)) +
                        " shared=" + std::to_string(shared) + " cos=" + std::to_string(dn_acc.cos_sim) +
                        " rel_l2=" + std::to_string(dn_acc.rel_l2));

                // Full two-stage E2E (GU -> SwiGLU -> DN) dispatch + compounded error bound.
                const Array ref = mx::contiguous(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, 0.0f));
                Array got(0.0f);
                {
                    ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                    const uint64_t c0 = gpu::prefill_int8_calls;
                    got = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
                    mx::eval({ref, got});
                    require(gpu::prefill_int8_calls == c0 + 1u,
                            "low-centre codebook must dispatch prefill_int8_nax");
                }
                const auto acc = compute_bf16_accuracy(got.data<Bf>(), ref.data<Bf>(), ref.size());
                require(acc.nonfinite == 0 && acc.cos_sim >= 0.9999 && acc.rel_l2 <= 0.015,
                        "low-centre E2E accuracy gate failed code=" +
                        std::to_string(int(code)) + " shared=" + std::to_string(shared) +
                        " cos=" + std::to_string(acc.cos_sim) +
                        " rel_l2=" + std::to_string(acc.rel_l2));
            }
        }
    }

    // 6. ROT=2048 generic threadgroup FWHT branch in rotate_quant_g128_source.
    double min_rot2048_cos = 1.0;
    double max_rot2048_l2 = 0.0;
    {
        std::mt19937 rng(25106);
        constexpr int hidden = 2048, inter = 2048, rot = 2048, k_topk = 4, k_experts = 8, m = 33;
        const int total_routes = m * k_topk;
        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        for (int i = 0; i < total_routes; ++i) ids[i] = uint32_t(i % k_experts);
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
        auto flat_w = mx::contiguous(mx::reshape(rw, {-1}));
        auto [sorted_experts, order] = gpu::sort_routes(flat_ids, k_experts);
        const gpu::Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_w), k_topk};
        const auto tiles = gpu::scan_bucket_tiles(routes.experts, k_experts, true);

        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "r2k.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                           rot, k_experts, shared, rng);
            add_projection(weights, "r2k.down_proj", TrellisCode::T3, hidden, inter,
                           rot, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("r2k");

            const auto gu_ref = mx::contiguous(gpu::prefill_tiles_nax(
                bank.gu,
                shared ? gpu::rotate_shared_prefill(bank.gu, x)
                       : gpu::rotate(bank.gu, x, routes, false, true, hidden / 32, 0.0f),
                routes, tiles, shared, false));
            const auto gu_i8 = mx::contiguous(gpu::prefill_tiles_int8_nax(
                bank.gu,
                gpu::rotate_quant_g128(bank.gu, x, routes, shared, false, hidden / 32, 0.0f),
                routes, tiles, shared, false));
            const auto dn_ref = mx::contiguous(gpu::prefill_tiles_nax(
                bank.dn,
                gpu::rotate(bank.dn, gu_ref, routes, true, true, inter / 32, 0.0f),
                routes, tiles, false, true));
            const auto dn_i8 = mx::contiguous(gpu::prefill_tiles_int8_nax(
                bank.dn,
                gpu::rotate_quant_g128(bank.dn, gu_ref, routes, false, true, inter / 32, 0.0f),
                routes, tiles, false, true));
            mx::eval({gu_ref, gu_i8, dn_ref, dn_i8});

            const auto gu_acc = compute_f32_accuracy(gu_i8.data<float>(), gu_ref.data<float>(), gu_ref.size());
            const auto dn_acc = compute_bf16_accuracy(dn_i8.data<Bf>(), dn_ref.data<Bf>(), dn_ref.size());
            min_rot2048_cos = std::min({min_rot2048_cos, gu_acc.cos_sim, dn_acc.cos_sim});
            max_rot2048_l2 = std::max({max_rot2048_l2, gu_acc.rel_l2, dn_acc.rel_l2});
            require(gu_acc.nonfinite == 0 && gu_acc.cos_sim >= 0.9999 && gu_acc.rel_l2 <= 0.01,
                    "ROT=2048 GU accuracy gate failed shared=" + std::to_string(shared) +
                    " cos=" + std::to_string(gu_acc.cos_sim) +
                    " rel_l2=" + std::to_string(gu_acc.rel_l2));
            require(dn_acc.nonfinite == 0 && dn_acc.cos_sim >= 0.9999 && dn_acc.rel_l2 <= 0.01,
                    "ROT=2048 DN accuracy gate failed shared=" + std::to_string(shared) +
                    " cos=" + std::to_string(dn_acc.cos_sim) +
                    " rel_l2=" + std::to_string(dn_acc.rel_l2));

            const Array ref = mx::contiguous(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, 0.0f));
            Array got(0.0f);
            {
                ScopedEnvVar env("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                const uint64_t c0 = gpu::prefill_int8_calls;
                got = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
                mx::eval({ref, got});
                require(gpu::prefill_int8_calls == c0 + 1u,
                        "ROT=2048 must dispatch prefill_int8_nax");
            }
            const auto acc = compute_bf16_accuracy(got.data<Bf>(), ref.data<Bf>(), ref.size());
            require(acc.nonfinite == 0 && acc.cos_sim >= 0.9999 && acc.rel_l2 <= 0.015,
                    "ROT=2048 E2E accuracy gate failed shared=" + std::to_string(shared) +
                    " cos=" + std::to_string(acc.cos_sim) +
                    " rel_l2=" + std::to_string(acc.rel_l2));
        }
    }

    std::cout << "PASS prefill_int8_nax guards (NaN-poisoned pool M={16,33,65,129}, row isolation "
                 "qNaN/+-Inf/0x0001/-0.0, offset()==4u uintptr_t%16u==4u +1/ENV=0, M==0/CPU/Plan::EXACT 0-hit, "
                 "T3p5/T4 proj min_cos=" << min_low_centre_cos << " max_rel_l2=" << max_low_centre_l2
              << ", ROT=2048 proj min_cos=" << min_rot2048_cos << " max_rel_l2=" << max_rot2048_l2 << ")\n";
}

void check_prefill_int8_nax_paired_gu() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_int8_nax_paired_gu (NAX unavailable)\n";
        return;
    }

    // 1. Bucket 0 (>32 rows) & bucket 1 (<=32 rows), limit in {0.0f, 7.0f}, shared_gu_isign in {true, false},
    //    +4B offset input view, ENV=0 fallback, and strict 0-ULP parity.
    {
        std::mt19937 rng(59011u);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 12;
        // Expert route counts hitting every bucket 0 (>32) and bucket 1 (<=32) boundary.
        constexpr int counts[] = {1, 16, 31, 32, 33, 47, 64, 65, 96, 129};
        std::vector<uint32_t> ids;
        for (int e = 0; e < 10; ++e) ids.insert(ids.end(), counts[e], uint32_t(e));
        // Pad to multiple of k_topk with expert 10 (len=2, bucket 1).
        while (ids.size() % k_topk != 0) ids.push_back(10u);
        std::shuffle(ids.begin(), ids.end(), rng);
        const int total_routes = static_cast<int>(ids.size());
        const int m = total_routes / k_topk;
        const int total_elems = m * hidden;

        std::vector<Bf> xs(static_cast<size_t>(total_elems));
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 512.0f);
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

        const Array x_aligned(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        std::vector<Bf> flat_host(static_cast<size_t>(total_elems + 4), Bf(0.0f));
        std::copy(xs.begin(), xs.end(), flat_host.begin() + 2);
        Array flat(flat_host.data(), {total_elems + 4}, mx::bfloat16);
        mx::eval(flat);
        Array x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + total_elems}), {m, hidden});
        mx::eval(x_off4);
        require(x_off4.flags().row_contiguous &&
                    x_off4.offset() == 4u &&
                    (reinterpret_cast<uintptr_t>(x_off4.data<uint8_t>()) % 16u) == 4u,
                "paired_gu 1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");

        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "pgu.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                           512, k_experts, shared, rng);
            add_projection(weights, "pgu.down_proj", TrellisCode::T2p5, hidden, inter,
                           256, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("pgu");

            for (const float lim : {0.0f, 7.0f}) {
                Array ref_out(0.0f);
                Array paired_aligned(0.0f);
                Array paired_off4(0.0f);
                {
                    ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                    ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "0");
                    const uint64_t p0 = gpu::prefill_int8_paired_gu_calls;
                    ref_out = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x_aligned, ix, rw, lim));
                    mx::eval(ref_out);
                    require(gpu::prefill_int8_paired_gu_calls == p0,
                            "VESPERFORGE_TRELLIS_MOE_PAIRED_GU=0 must bypass paired GU kernel");
                }
                {
                    ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                    ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                    const uint64_t p0 = gpu::prefill_int8_paired_gu_calls;
                    paired_aligned = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x_aligned, ix, rw, lim));
                    paired_off4 = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x_off4, ix, rw, lim));
                    mx::eval({paired_aligned, paired_off4});
                    require(gpu::prefill_int8_paired_gu_calls == p0 + 2u,
                            "paired GU path must increment prefill_int8_paired_gu_calls");
                }
                const std::string tag = "paired_gu shared=" + std::to_string(shared) +
                                        " limit=" + std::to_string(lim);
                equal_bits(paired_aligned.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag + " aligned");
                equal_bits(paired_off4.data<Bf>(), ref_out.data<Bf>(), ref_out.size(), tag + " off4");
            }
        }
    }

    // 2. Row isolation (qNaN / +-Inf / subnormal / -0.0) across bucket 0 and bucket 1 at limit in {0.0f, 7.0f},
    //    both clean-row preservation and 0-ULP parity against unpaired baseline.
    {
        std::mt19937 rng(59012u);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 8, m = 65;
        const int total_routes = m * k_topk;
        for (const bool shared : {true, false}) {
            vf::Weights weights;
            add_projection(weights, "piso.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                           512, k_experts, shared, rng);
            add_projection(weights, "piso.down_proj", TrellisCode::T3, hidden, inter,
                           256, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("piso");

            std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
            for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
            for (int i = 0; i < total_routes; ++i) {
                ids[i] = uint32_t((i / k_topk) < 40 ? 0u : ((i % 3) + 1u));
            }
            std::vector<float> ws(static_cast<size_t>(total_routes));
            for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

            const Array ix(ids.data(), {m, k_topk}, mx::uint32);
            const Array rw(ws.data(), {m, k_topk}, mx::float32);
            const Array x_clean(xs.data(), {m, hidden}, mx::bfloat16);

            constexpr int r_nan = 3;
            constexpr int r_pinf = 17;
            constexpr int r_ninf = 31;
            constexpr int r_sub = 33;
            constexpr int r_nzero = 64;
            std::vector<Bf> xs_edge = xs;
            xs_edge[size_t(r_nan) * hidden + 7] = Bf(std::numeric_limits<float>::quiet_NaN());
            xs_edge[size_t(r_pinf) * hidden + 131] = Bf(std::numeric_limits<float>::infinity());
            xs_edge[size_t(r_ninf) * hidden + 259] = Bf(-std::numeric_limits<float>::infinity());
            const Bf sub_bf16 = std::bit_cast<Bf>(uint16_t{0x0001u});
            const Bf nzero_bf16 = std::bit_cast<Bf>(uint16_t{0x8000u});
            for (int c = 0; c < hidden; ++c) {
                xs_edge[size_t(r_sub) * hidden + c] = sub_bf16;
                xs_edge[size_t(r_nzero) * hidden + c] = nzero_bf16;
            }
            const Array x_edge(xs_edge.data(), {m, hidden}, mx::bfloat16);

            for (const float lim : {0.0f, 7.0f}) {
                Array clean_paired(0.0f);
                Array edge_paired(0.0f);
                Array edge_unpaired(0.0f);
                {
                    ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                    ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                    clean_paired = mx::contiguous(mx::reshape(
                        gpu::trellis_moe_prefill_int8_nax(bank, x_clean, ix, rw, lim), {m, k_topk, hidden}));
                    edge_paired = mx::contiguous(mx::reshape(
                        gpu::trellis_moe_prefill_int8_nax(bank, x_edge, ix, rw, lim), {m, k_topk, hidden}));
                }
                {
                    ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                    ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "0");
                    edge_unpaired = mx::contiguous(mx::reshape(
                        gpu::trellis_moe_prefill_int8_nax(bank, x_edge, ix, rw, lim), {m, k_topk, hidden}));
                }
                mx::eval({clean_paired, edge_paired, edge_unpaired});

                const Bf* cp = clean_paired.data<Bf>();
                const Bf* ep = edge_paired.data<Bf>();
                const Bf* up = edge_unpaired.data<Bf>();
                const size_t row_elems = size_t(k_topk) * size_t(hidden);
                for (int r = 0; r < m; ++r) {
                    const Bf* cr = cp + size_t(r) * row_elems;
                    const Bf* er = ep + size_t(r) * row_elems;
                    const Bf* ur = up + size_t(r) * row_elems;
                    if (r == r_nan || r == r_pinf || r == r_ninf) {
                        if (lim == 0.0f) {
                            bool saw_nonfinite = false;
                            for (size_t i = 0; i < row_elems; ++i) {
                                if (!std::isfinite(float(er[i]))) { saw_nonfinite = true; break; }
                            }
                            require(saw_nonfinite,
                                    "paired_gu poisoned row must propagate nonfinite output at limit=0 r=" +
                                        std::to_string(r));
                        }
                    } else if (r == r_sub || r == r_nzero) {
                        for (size_t i = 0; i < row_elems; ++i) {
                            require(std::isfinite(float(er[i])),
                                    "paired_gu subnormal/neg-zero row must stay finite r=" + std::to_string(r));
                        }
                        equal_bits(er, ur, row_elems,
                                   "paired_gu subnormal/neg-zero vs unpaired r=" + std::to_string(r));
                    } else {
                        equal_bits(er, cr, row_elems,
                                   "paired_gu row isolation clean row=" + std::to_string(r));
                        equal_bits(er, ur, row_elems,
                                   "paired_gu clean row vs unpaired row=" + std::to_string(r));
                    }
                }
            }
        }
    }

    // 3. inter % 128 != 0 fallback: gu.n=384 (inter=192, not multiple of 128, gu.n % 256 != 0)
    //    must fall back cleanly to unpaired output shape and match paired_gu=false at 0-ULP.
    {
        std::mt19937 rng(59013u);
        constexpr int hidden = 256, gu_n = 384, k_topk = 2, k_experts = 4, m = 33;
        const int total_routes = m * k_topk;
        const int stride = hidden / 16 * static_cast<int>(TrellisCode::T3) / 16;
        std::vector<uint32_t> words(static_cast<size_t>(k_experts) * gu_n * stride);
        std::vector<uint32_t> isign(static_cast<size_t>(hidden / 32));
        std::vector<uint32_t> osign(static_cast<size_t>(k_experts) * gu_n / 32);
        for (auto* entries : {&words, &isign, &osign}) {
            for (auto& word : *entries) word = rng();
        }
        std::vector<float> scale(static_cast<size_t>(k_experts) * gu_n);
        for (auto& v : scale) v = float(128 + rng() % 129) / 262144.0f;

        TrellisLinearEntry gu_384{
            .code = TrellisCode::T3,
            .n = gu_n,
            .k = hidden,
            .rot_in = 128,
            .words = Array(words.data(), {k_experts, gu_n, stride}, mx::uint32),
            .rscale = Array(scale.data(), {k_experts, gu_n}, mx::float32),
            .isign = Array(isign.data(), {hidden / 128, 128 / 32}, mx::uint32),
            .osign = Array(osign.data(), {k_experts, gu_n / 128, 4}, mx::uint32),
            .signs_concat = Array(0.0f),
            .grouped_words = false,
        };

        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        for (int i = 0; i < total_routes; ++i) ids[i] = uint32_t(i % k_experts);
        std::vector<float> ws(static_cast<size_t>(total_routes), 0.5f);
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
        auto flat_w = mx::contiguous(mx::reshape(rw, {-1}));
        auto routed = gpu::sort_and_bucket_tiles(flat_ids, k_experts, false, true);
        const gpu::Routes routes{std::move(routed.sorted_experts), std::move(routed.order), std::move(flat_w), k_topk};
        const auto xq_gu = gpu::rotate_quant_g128(gu_384, x, routes, true, false, hidden / 32, 0.0f);

        const auto gu_req_paired = mx::contiguous(gpu::prefill_tiles_int8_nax(
            gu_384, xq_gu, routes, routed.tiles, true, false, /*paired_gu=*/true, 7.0f));
        const auto gu_unpaired = mx::contiguous(gpu::prefill_tiles_int8_nax(
            gu_384, xq_gu, routes, routed.tiles, true, false, /*paired_gu=*/false, 0.0f));
        mx::eval({gu_req_paired, gu_unpaired});
        require(gu_req_paired.shape() == mx::Shape({total_routes, gu_n}),
                "inter%128!=0 paired_gu request must fall back to full 2*inter output shape");
        require(std::memcmp(gu_req_paired.data<void>(), gu_unpaired.data<void>(), gu_unpaired.nbytes()) == 0,
                "inter%128!=0 paired_gu fallback must match unpaired 0-ULP");
    }

    std::cout << "PASS prefill_int8_nax_paired_gu (limit={0,7}, bucket0/1 edges, +4B offset, "
                 "row isolation qNaN/+-Inf/subnormal/-0.0, ENV=0 & inter%128!=0 fallback, 0-ULP)\n";
}

void check_prefill_int8_gu_only() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP prefill_int8_gu_only (NAX unavailable)\n";
        return;
    }

    auto hybrid_reference = [](const TrellisExpertBank& bank, const Array& x, const Array& ix,
                               const Array& rw, float limit, bool paired) -> Array {
        auto x_in = mx::contiguous(x);
        auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
        auto flat_weights = mx::contiguous(mx::astype(mx::reshape(rw, {-1}), mx::float32));
        const int topk = ix.shape(1);
        const int total_routes = flat_ids.shape(0);
        auto routed = gpu::sort_and_bucket_tiles(
            flat_ids, bank.num_experts, total_routes > 256, /*trusted_bounds=*/true);
        const gpu::Routes routes{std::move(routed.sorted_experts), std::move(routed.order),
                                 std::move(flat_weights), topk};
        const auto& tiles = routed.tiles;
        const auto xq_gu = gpu::rotate_quant_g128(
            bank.gu, x_in, routes, bank.shared_gu_isign, false, bank.hidden / 32, limit);
        std::vector<Array> activated;
        if (paired) {
            const auto act = gpu::prefill_tiles_int8_nax(
                bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false, /*paired_gu=*/true, limit);
            activated = gpu::rotate(
                bank.dn, act, routes, /*dn=*/false, /*ordered_x=*/true, bank.inter / 32, 0.0f, /*direct_x=*/true);
        } else {
            const auto gu = gpu::prefill_tiles_int8_nax(
                bank.gu, xq_gu, routes, tiles, bank.shared_gu_isign, false);
            activated = gpu::rotate(
                bank.dn, gu, routes, /*dn=*/true, /*ordered_x=*/true, bank.inter / 32, limit, /*direct_x=*/false);
        }
        return mx::contiguous(gpu::prefill_tiles_nax(bank.dn, activated, routes, tiles, false, true));
    };

    // 1. Explicit hybrid reference 0-ULP parity across limit={0,7}, shared_gu_isign={false,true},
    //    bucket 0/1 boundaries, +4B offset view, and all ROT branches (including 2048 scalar & 8192 direct_x).
    {
        std::mt19937 rng(64101u);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 11;
        constexpr int counts[] = {1, 31, 32, 33, 64, 65};
        std::vector<uint32_t> ids;
        for (int e = 0; e < 6; ++e) ids.insert(ids.end(), counts[e], uint32_t(e));
        while (ids.size() % k_topk != 0) ids.push_back(6u);
        std::shuffle(ids.begin(), ids.end(), rng);
        const int total_routes = static_cast<int>(ids.size());
        const int m = total_routes / k_topk;
        const int total_elems = m * hidden;

        std::vector<Bf> xs(static_cast<size_t>(total_elems));
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 512.0f);
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

        const Array x_aligned(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        std::vector<Bf> flat_host(static_cast<size_t>(total_elems + 4), Bf(0.0f));
        std::copy(xs.begin(), xs.end(), flat_host.begin() + 2);
        Array flat(flat_host.data(), {total_elems + 4}, mx::bfloat16);
        mx::eval(flat);
        Array x_off4 = mx::reshape(mx::slice(flat, {2}, {2 + total_elems}), {m, hidden});
        mx::eval(x_off4);
        require(x_off4.flags().row_contiguous &&
                    x_off4.offset() == 4u &&
                    (reinterpret_cast<uintptr_t>(x_off4.data<uint8_t>()) % 16u) == 4u,
                "gu_only 1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");

        for (const bool shared : {false, true}) {
            vf::Weights weights;
            add_projection(weights, "guo.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                           512, k_experts, shared, rng);
            add_projection(weights, "guo.down_proj", TrellisCode::T2p5, hidden, inter,
                           256, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("guo");

            for (const float lim : {0.0f, 7.0f}) {
                Array paired_aligned(0.0f);
                Array unpaired_aligned(0.0f);
                for (const bool paired : {false, true}) {
                    Array ref = hybrid_reference(bank, x_aligned, ix, rw, lim, paired);
                    Array got_aligned(0.0f);
                    Array got_off4(0.0f);
                    {
                        ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                        ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
                        ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", paired ? "1" : "0");
                        got_aligned = mx::contiguous(
                            gpu::trellis_moe_prefill_int8_nax(bank, x_aligned, ix, rw, lim));
                        got_off4 = mx::contiguous(
                            gpu::trellis_moe_prefill_int8_nax(bank, x_off4, ix, rw, lim));
                    }
                    mx::eval({ref, got_aligned, got_off4});
                    const std::string tag = "gu_only shared=" + std::to_string(shared) +
                                            " lim=" + std::to_string(lim) +
                                            " paired=" + std::to_string(paired);
                    equal_bits(got_aligned.data<Bf>(), ref.data<Bf>(), ref.size(), tag + " aligned");
                    equal_bits(got_off4.data<Bf>(), ref.data<Bf>(), ref.size(), tag + " off4");
                    if (paired) {
                        paired_aligned = got_aligned;
                    } else {
                        unpaired_aligned = got_aligned;
                    }
                }
                const std::string cross_tag = "gu_only cross paired vs unpaired shared=" +
                                              std::to_string(shared) + " lim=" + std::to_string(lim);
                equal_bits(paired_aligned.data<Bf>(), unpaired_aligned.data<Bf>(),
                           unpaired_aligned.size(), cross_tag);
            }
        }
    }

    // Cover every dn.rot_in branch in rotate_source: 128, 256, 512, 1024, 2048 vec, 2048 scalar, 4096, and 8192.
    {
        std::mt19937 rng(64102u);
        constexpr int hidden = 256, k_topk = 2, k_experts = 2, m = 4;
        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 512.0f);
        std::vector<uint32_t> ids = {0u, 1u, 1u, 0u, 0u, 1u, 1u, 0u};
        std::vector<float> ws = {0.6f, 0.4f, 0.3f, 0.7f, 0.55f, 0.45f, 0.25f, 0.75f};
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        struct RotCase {
            int rot;
            bool force_scalar_2048;
        };
        for (const auto& rc : std::vector<RotCase>{
                 {128, false}, {256, false}, {512, false}, {1024, false},
                 {2048, false}, {2048, true}, {4096, false}}) {
            const int inter = std::max(256, rc.rot);
            vf::Weights weights;
            add_projection(weights, "guorot.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                           256, k_experts, true, rng);
            add_projection(weights, "guorot.down_proj", TrellisCode::T2p5, hidden, inter,
                           rc.rot, k_experts, false, rng);
            weights.finalize_trellis();
            const auto& bank = *weights.trellis_experts("guorot");

            ScopedEnvVar env_rot("VESPERFORGE_TRELLIS_ROT2048_VEC", rc.force_scalar_2048 ? "0" : "1");
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");

            Array ref_paired = hybrid_reference(bank, x, ix, rw, 7.0f, true);
            Array got_paired(0.0f);
            Array got_unpaired(0.0f);
            {
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                got_paired = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 7.0f));
            }
            {
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "0");
                got_unpaired = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 7.0f));
            }
            mx::eval({ref_paired, got_paired, got_unpaired});
            const std::string tag = "gu_only rot=" + std::to_string(rc.rot) +
                                    (rc.force_scalar_2048 ? "_scalar" : "");
            equal_bits(got_paired.data<Bf>(), ref_paired.data<Bf>(), ref_paired.size(), tag + " ref");
            equal_bits(got_paired.data<Bf>(), got_unpaired.data<Bf>(), got_unpaired.size(), tag + " paired");
        }

        // Direct check on ROT == 8192 DIRECT_X branch: direct_x=true with ordered_x=true, topk=2
        // must match topk=1, ordered_x=false, direct_x=false at 0-ULP.
        {
            ScopedEnvVar env_rot8192("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
            constexpr int k = 8192, rot = 8192, sign_stride = k / 32;
            std::vector<uint32_t> isigns(static_cast<size_t>(k_experts) * sign_stride);
            for (auto& s : isigns) s = rng();
            Array isign_arr(isigns.data(), {k_experts, sign_stride}, mx::uint32);
            Array dummy_u32 = mx::zeros({1}, mx::uint32);
            Array dummy_f32 = mx::zeros({1}, mx::float32);
            TrellisLinearEntry tr{TrellisCode::T2p5, 128, k, rot, dummy_u32, dummy_f32,
                                  isign_arr, dummy_u32, dummy_u32, false};
            const uint32_t exp_ids[4] = {0u, 1u, 1u, 0u};
            const uint32_t ord_ids[4] = {3u, 1u, 2u, 0u};
            const float w_vals[4] = {0.6f, 0.4f, 0.5f, 0.5f};
            const gpu::Routes routes_direct{Array(exp_ids, {4}, mx::uint32),
                                            Array(ord_ids, {4}, mx::uint32),
                                            Array(w_vals, {4}, mx::float32), 2};
            const gpu::Routes routes_ref{Array(exp_ids, {4}, mx::uint32),
                                         Array(ord_ids, {4}, mx::uint32),
                                         Array(w_vals, {4}, mx::float32), 1};
            std::vector<float> act_host(static_cast<size_t>(4) * k);
            for (auto& v : act_host) v = static_cast<float>(int(rng() % 2047) - 1023) / 128.0f;
            Array act(act_host.data(), {4, k}, mx::float32);
            auto out_direct = gpu::rotate(tr, act, routes_direct, false, true, sign_stride, 0.0f, true);
            auto out_ref = gpu::rotate(tr, act, routes_ref, false, false, sign_stride, 0.0f, false);
            mx::eval({out_direct[0], out_direct[1], out_ref[0], out_ref[1]});
            require(std::memcmp(out_direct[0].data<void>(), out_ref[0].data<void>(), out_ref[0].nbytes()) == 0 &&
                        std::memcmp(out_direct[1].data<void>(), out_ref[1].data<void>(), out_ref[1].nbytes()) == 0,
                    "ROT=8192 direct_x=true must match topk=1 reference 0-ULP");
        }
    }

    // 2. Switches, counters, capability gating (including inter=192 where dn.k % 128 == 64), and rows == 0.
    {
        std::mt19937 rng(64103u);
        constexpr int hidden = 256, inter = 256, k_topk = 2, k_experts = 4, m = 16;
        vf::Weights weights;
        add_projection(weights, "gugate.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                       256, k_experts, true, rng);
        add_projection(weights, "gugate.down_proj", TrellisCode::T2p5, hidden, inter,
                       256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("gugate");

        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 512.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(m) * k_topk);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t(i % k_experts);
        std::vector<float> ws(static_cast<size_t>(m) * k_topk, 0.5f);
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        // Unset INT8_DN vs INT8_DN=1: 0-bit identical, prefill_int8_gu_only_calls == +0.
        Array out_unset(0.0f);
        Array out_one(0.0f);
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", nullptr);
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            out_unset = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
            mx::eval(out_unset);
            require(gpu::prefill_int8_gu_only_calls == g0,
                    "unset INT8_DN must not increment prefill_int8_gu_only_calls");
        }
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "1");
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            out_one = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
            mx::eval(out_one);
            require(gpu::prefill_int8_gu_only_calls == g0,
                    "INT8_DN=1 must not increment prefill_int8_gu_only_calls");
        }
        equal_bits(out_unset.data<Bf>(), out_one.data<Bf>(), out_one.size(), "unset INT8_DN vs INT8_DN=1");

        // INT8_DN=0 + PREFILL_INT8=1: pin PAIRED_GU={1,0} and verify int8, gu_only, paired_gu, and nax counters.
        for (const bool paired : {true, false}) {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", paired ? "1" : "0");
            const uint64_t c0 = gpu::prefill_int8_calls;
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            const uint64_t p0 = gpu::prefill_int8_paired_gu_calls;
            const uint64_t n0 = gpu::nax_launches;
            Array out = gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f);
            mx::eval(out);
            require(gpu::prefill_int8_calls == c0 + 1u &&
                        gpu::prefill_int8_gu_only_calls == g0 + 1u &&
                        gpu::prefill_int8_paired_gu_calls == p0 + (paired ? 1u : 0u) &&
                        gpu::nax_launches == n0 + 1u,
                    "INT8_DN=0 + PREFILL_INT8=1 must record exact int8, gu_only, paired_gu, and nax counters");
        }

        // Production entry forward_routed with PrefillInt8Scope(true) + INT8_DN=0.
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
            Array direct = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 7.0f));
            const uint64_t c0 = gpu::prefill_int8_calls;
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            Array via_routed(0.0f);
            {
                gpu::PrefillInt8Scope scope(true);
                via_routed = mx::contiguous(mx::reshape(
                    gpu::forward_routed(bank, x, ix, rw, 7.0f), {m * k_topk, hidden}));
            }
            mx::eval({direct, via_routed});
            require(gpu::prefill_int8_calls == c0 + 1u &&
                        gpu::prefill_int8_gu_only_calls == g0 + 1u,
                    "forward_routed with PrefillInt8Scope(true) + INT8_DN=0 must dispatch gu_only");
            equal_bits(via_routed.data<Bf>(), direct.data<Bf>(), direct.size(),
                       "forward_routed gu_only vs direct");
        }

        // INT8_DN=0 + PREFILL_INT8=0: both counters +0 and 0-ULP match with trellis_moe_prefill_nax.
        {
            Array ref_nax = mx::contiguous(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, 0.0f));
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "0");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            const uint64_t c0 = gpu::prefill_int8_calls;
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            const uint64_t n0 = gpu::nax_launches;
            Array out = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
            mx::eval({ref_nax, out});
            require(gpu::prefill_int8_calls == c0 &&
                        gpu::prefill_int8_gu_only_calls == g0 &&
                        gpu::nax_launches == n0 + 2u,
                    "INT8_DN=0 + PREFILL_INT8=0 must record 0 int8/gu_only calls and 2 nax_launches");
            equal_bits(out.data<Bf>(), ref_nax.data<Bf>(), ref_nax.size(), "INT8_DN=0 + PREFILL_INT8=0 vs nax");
        }

        // Reject out-of-range dn.rot_in (64 and 16384) for both dn_int8=false and dn_int8=true.
        {
            TrellisExpertBank bank_rot64 = bank;
            bank_rot64.dn.rot_in = 64;
            bank_rot64.rot_dn = 64;
            require(!gpu::prefill_int8_supported(bank_rot64, false) &&
                        !gpu::prefill_int8_supported(bank_rot64, true),
                    "dn.rot_in=64 must be rejected for both dn_int8=false and dn_int8=true");

            TrellisExpertBank bank_rot16k = bank;
            bank_rot16k.dn.k = 16384;
            bank_rot16k.dn.rot_in = 16384;
            bank_rot16k.inter = 16384;
            bank_rot16k.rot_dn = 16384;
            require(!gpu::prefill_int8_supported(bank_rot16k, false) &&
                        !gpu::prefill_int8_supported(bank_rot16k, true),
                    "dn.rot_in=16384 must be rejected for both dn_int8=false and dn_int8=true");
        }

        // Valid dn.rot_in = 8192 (validate_trellis-valid, rejected by valid_rot_int8):
        // supported(true)==false, supported(false)==true, end-to-end 0-ULP for PAIRED_GU={1,0}.
        {
            ScopedEnvVar env_rot8192("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
            constexpr int inter8k = 8192, m8k = 2, exp8k = 2;
            vf::Weights w8k;
            add_projection(w8k, "gu8k.gate_up_proj", TrellisCode::T2p5, 2 * inter8k, hidden,
                           256, exp8k, true, rng);
            add_projection(w8k, "gu8k.down_proj", TrellisCode::T2p5, hidden, inter8k,
                           8192, exp8k, false, rng);
            w8k.finalize_trellis();
            const auto& bank8k = *w8k.trellis_experts("gu8k");
            require(!gpu::prefill_int8_supported(bank8k, true),
                    "dn.rot_in=8192 must reject prefill_int8_supported(bank, dn_int8=true)");
            require(gpu::prefill_int8_supported(bank8k, false),
                    "dn.rot_in=8192 must accept prefill_int8_supported(bank, dn_int8=false)");

            const Array x8k = mx::slice(x, {0, 0}, {m8k, hidden});
            const uint32_t ids8k_host[4] = {0u, 1u, 1u, 0u};
            const float ws8k_host[4] = {0.6f, 0.4f, 0.3f, 0.7f};
            const Array ix8k(ids8k_host, {m8k, k_topk}, mx::uint32);
            const Array rw8k(ws8k_host, {m8k, k_topk}, mx::float32);

            Array ref8k_p1 = hybrid_reference(bank8k, x8k, ix8k, rw8k, 7.0f, true);
            Array ref8k_p0 = hybrid_reference(bank8k, x8k, ix8k, rw8k, 7.0f, false);
            Array got8k_p1(0.0f);
            Array got8k_p0(0.0f);
            {
                ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                got8k_p1 = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank8k, x8k, ix8k, rw8k, 7.0f));
            }
            {
                ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "0");
                got8k_p0 = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank8k, x8k, ix8k, rw8k, 7.0f));
            }
            mx::eval({ref8k_p1, ref8k_p0, got8k_p1, got8k_p0});
            equal_bits(got8k_p1.data<Bf>(), ref8k_p1.data<Bf>(), ref8k_p1.size(), "dn.rot_in=8192 paired ref");
            equal_bits(got8k_p0.data<Bf>(), ref8k_p0.data<Bf>(), ref8k_p0.size(), "dn.rot_in=8192 unpaired ref");
            equal_bits(got8k_p1.data<Bf>(), got8k_p0.data<Bf>(), got8k_p0.size(), "dn.rot_in=8192 paired vs unpaired");
        }

        // inter = 192, dn.rot_in = 128 (dn.k % dn.rot_in != 0): host-side gate rejection only
        // (do not launch GPU kernels on layouts violating K % ROT == 0).
        {
            TrellisExpertBank bank192 = bank;
            bank192.inter = 192;
            bank192.rot_dn = 128;
            bank192.dn.k = 192;
            bank192.dn.rot_in = 128;
            require(!gpu::prefill_int8_supported(bank192, true) &&
                        !gpu::prefill_int8_supported(bank192, false),
                    "inter=192 with dn.rot_in=128 (dn.k%rot_in!=0) must reject prefill_int8_supported");
        }

        // Valid gu.rot_in = 8192 bank (validate_trellis-valid and K % ROT == 0, rejected by valid_rot_int8):
        // supported(true/false)==false, smooth GPU fallback to trellis_moe_prefill_nax with 0-ULP and +0 counters.
        {
            ScopedEnvVar env_rot8192("VESPERFORGE_TRELLIS_ROT8192_VEC", "1");
            constexpr int hidden_fb = 8192, inter_fb = 256, exp_fb = 2, m_fb = 2;
            vf::Weights w_fb;
            add_projection(w_fb, "gufb.gate_up_proj", TrellisCode::T2p5, 2 * inter_fb, hidden_fb,
                           8192, exp_fb, true, rng);
            add_projection(w_fb, "gufb.down_proj", TrellisCode::T2p5, hidden_fb, inter_fb,
                           256, exp_fb, false, rng);
            w_fb.finalize_trellis();
            const auto& bank_fb = *w_fb.trellis_experts("gufb");
            require(!gpu::prefill_int8_supported(bank_fb, true) &&
                        !gpu::prefill_int8_supported(bank_fb, false),
                    "gu.rot_in=8192 must reject prefill_int8_supported for both dn_int8=true and false");

            std::vector<Bf> xfb_host(static_cast<size_t>(m_fb) * hidden_fb);
            for (auto& v : xfb_host) v = Bf(float(int(rng() % 2047) - 1023) / 512.0f);
            const Array x_fb(xfb_host.data(), {m_fb, hidden_fb}, mx::bfloat16);
            const uint32_t ids_fb_host[4] = {0u, 1u, 1u, 0u};
            const float ws_fb_host[4] = {0.6f, 0.4f, 0.3f, 0.7f};
            const Array ix_fb(ids_fb_host, {m_fb, k_topk}, mx::uint32);
            const Array rw_fb(ws_fb_host, {m_fb, k_topk}, mx::float32);

            Array ref_nax = mx::contiguous(gpu::trellis_moe_prefill_nax(bank_fb, x_fb, ix_fb, rw_fb, 7.0f));
            Array got_fb(0.0f);
            {
                ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
                ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                const uint64_t c0 = gpu::prefill_int8_calls;
                const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
                got_fb = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank_fb, x_fb, ix_fb, rw_fb, 7.0f));
                mx::eval({ref_nax, got_fb});
                require(gpu::prefill_int8_calls == c0 &&
                            gpu::prefill_int8_gu_only_calls == g0,
                        "gu.rot_in=8192 fallback must record +0 int8 and gu_only calls");
            }
            equal_bits(got_fb.data<Bf>(), ref_nax.data<Bf>(), ref_nax.size(),
                       "gu.rot_in=8192 fallback vs trellis_moe_prefill_nax");
        }

        // rows == 0 returns {0, hidden} BF16 with 0 counter increments.
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            const uint64_t c0 = gpu::prefill_int8_calls;
            const uint64_t g0 = gpu::prefill_int8_gu_only_calls;
            const uint64_t p0 = gpu::prefill_int8_paired_gu_calls;
            const uint64_t n0 = gpu::nax_launches;
            Array empty_out = gpu::trellis_moe_prefill_int8_nax(
                bank, mx::zeros({0, hidden}, mx::bfloat16), mx::zeros({0, k_topk}, mx::uint32),
                mx::zeros({0, k_topk}, mx::float32), 0.0f);
            mx::eval(empty_out);
            require(empty_out.shape() == mx::Shape({0, hidden}) && empty_out.dtype() == mx::bfloat16 &&
                        gpu::prefill_int8_calls == c0 && gpu::prefill_int8_gu_only_calls == g0 &&
                        gpu::prefill_int8_paired_gu_calls == p0 && gpu::nax_launches == n0,
                    "rows==0 under INT8_DN=0 must return {0, hidden} BF16 with 0 counter increments");
        }
    }

    // 3. NaN / Inf / subnormal / -0.0f row isolation under INT8_DN=0 and 0-ULP parity between PAIRED_GU=1 and 0.
    {
        std::mt19937 rng(64104u);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 8, m = 65;
        const int total_routes = m * k_topk;
        vf::Weights weights;
        add_projection(weights, "guiso.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden,
                       512, k_experts, true, rng);
        add_projection(weights, "guiso.down_proj", TrellisCode::T3, hidden, inter,
                       256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("guiso");

        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        for (int i = 0; i < total_routes; ++i) {
            ids[i] = uint32_t((i / k_topk) < 40 ? 0u : ((i % 3) + 1u));
        }
        std::vector<float> ws(static_cast<size_t>(total_routes));
        for (auto& v : ws) v = float(313 + rng() % 509) / 997.0f;

        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);
        const Array x_clean(xs.data(), {m, hidden}, mx::bfloat16);

        constexpr int r_nan = 3, r_pinf = 17, r_ninf = 31, r_sub = 33, r_nzero = 64;
        std::vector<Bf> xs_edge = xs;
        xs_edge[size_t(r_nan) * hidden + 7] = Bf(std::numeric_limits<float>::quiet_NaN());
        xs_edge[size_t(r_pinf) * hidden + 131] = Bf(std::numeric_limits<float>::infinity());
        xs_edge[size_t(r_ninf) * hidden + 259] = Bf(-std::numeric_limits<float>::infinity());
        const Bf sub_bf16 = std::bit_cast<Bf>(uint16_t{0x0001u});
        const Bf nzero_bf16 = std::bit_cast<Bf>(uint16_t{0x8000u});
        for (int c = 0; c < hidden; ++c) {
            xs_edge[size_t(r_sub) * hidden + c] = sub_bf16;
            xs_edge[size_t(r_nzero) * hidden + c] = nzero_bf16;
        }
        const Array x_edge(xs_edge.data(), {m, hidden}, mx::bfloat16);

        for (const float lim : {0.0f, 7.0f}) {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            Array clean_p1(0.0f);
            Array edge_p1(0.0f);
            Array edge_p0(0.0f);
            {
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "1");
                clean_p1 = mx::contiguous(mx::reshape(
                    gpu::trellis_moe_prefill_int8_nax(bank, x_clean, ix, rw, lim), {m, k_topk, hidden}));
                edge_p1 = mx::contiguous(mx::reshape(
                    gpu::trellis_moe_prefill_int8_nax(bank, x_edge, ix, rw, lim), {m, k_topk, hidden}));
            }
            {
                ScopedEnvVar env_p("VESPERFORGE_TRELLIS_MOE_PAIRED_GU", "0");
                edge_p0 = mx::contiguous(mx::reshape(
                    gpu::trellis_moe_prefill_int8_nax(bank, x_edge, ix, rw, lim), {m, k_topk, hidden}));
            }
            mx::eval({clean_p1, edge_p1, edge_p0});

            const Bf* cp = clean_p1.data<Bf>();
            const Bf* ep = edge_p1.data<Bf>();
            const Bf* up = edge_p0.data<Bf>();
            const size_t row_elems = size_t(k_topk) * size_t(hidden);
            for (int r = 0; r < m; ++r) {
                const Bf* cr = cp + size_t(r) * row_elems;
                const Bf* er = ep + size_t(r) * row_elems;
                const Bf* ur = up + size_t(r) * row_elems;
                if (r == r_nan || r == r_pinf || r == r_ninf) {
                    if (lim == 0.0f) {
                        bool saw_nonfinite = false;
                        for (size_t i = 0; i < row_elems; ++i) {
                            if (!std::isfinite(float(er[i]))) { saw_nonfinite = true; break; }
                        }
                        require(saw_nonfinite,
                                "gu_only poisoned row must propagate nonfinite output at limit=0 r=" +
                                    std::to_string(r));
                    }
                    equal_bits(er, ur, row_elems, "gu_only poisoned row paired vs unpaired r=" + std::to_string(r));
                } else if (r == r_sub || r == r_nzero) {
                    for (size_t i = 0; i < row_elems; ++i) {
                        require(std::isfinite(float(er[i])),
                                "gu_only subnormal/neg-zero row must stay finite r=" + std::to_string(r));
                    }
                    equal_bits(er, ur, row_elems, "gu_only subnormal/neg-zero paired vs unpaired r=" + std::to_string(r));
                } else {
                    equal_bits(er, cr, row_elems, "gu_only row isolation clean row=" + std::to_string(r));
                    equal_bits(er, ur, row_elems, "gu_only clean row paired vs unpaired r=" + std::to_string(r));
                }
            }
        }
    }

    // 4. Heavy-tailed SwiGLU accuracy improvement: deterministic channel outliers yield strictly lower
    //    rel_L2 against full FP16xU8 NAX under INT8_DN=0 than under INT8_DN=1, with 0 non-finite values.
    {
        std::mt19937 rng(64105u);
        constexpr int hidden = 512, inter = 512, k_topk = 4, k_experts = 4, m = 32;
        const int total_routes = m * k_topk;
        vf::Weights weights;
        add_projection(weights, "gutail.gate_up_proj", TrellisCode::T3, 2 * inter, hidden,
                       512, k_experts, true, rng);
        add_projection(weights, "gutail.down_proj", TrellisCode::T3, hidden, inter,
                       256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("gutail");

        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < hidden; ++c) {
                float v = float(int(rng() % 2047) - 1023) / 1024.0f;
                if (c % 128 == 0) v = (r % 2 == 0) ? 24.0f : -24.0f;
                xs[size_t(r) * hidden + c] = Bf(v);
            }
        }
        std::vector<uint32_t> ids(static_cast<size_t>(total_routes));
        for (int i = 0; i < total_routes; ++i) ids[i] = uint32_t(i % k_experts);
        std::vector<float> ws(static_cast<size_t>(total_routes), 0.25f);
        const Array x(xs.data(), {m, hidden}, mx::bfloat16);
        const Array ix(ids.data(), {m, k_topk}, mx::uint32);
        const Array rw(ws.data(), {m, k_topk}, mx::float32);

        Array ref_fp16 = mx::contiguous(gpu::trellis_moe_prefill_nax(bank, x, ix, rw, 0.0f));
        Array out_gu_only(0.0f);
        Array out_full_int8(0.0f);
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "0");
            out_gu_only = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
        }
        {
            ScopedEnvVar env_i8("VESPERFORGE_TRELLIS_MOE_PREFILL_INT8", "1");
            ScopedEnvVar env_dn("VESPERFORGE_TRELLIS_MOE_INT8_DN", "1");
            out_full_int8 = mx::contiguous(gpu::trellis_moe_prefill_int8_nax(bank, x, ix, rw, 0.0f));
        }
        mx::eval({ref_fp16, out_gu_only, out_full_int8});

        auto rel_l2 = [](const Array& got, const Array& ref, const char* label) -> double {
            const Bf* g = got.data<Bf>();
            const Bf* r = ref.data<Bf>();
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float gv = float(g[i]);
                const float rv = float(r[i]);
                require(std::isfinite(gv) && std::isfinite(rv),
                        std::string(label) + " produced non-finite value at " + std::to_string(i));
                const double d = double(gv) - double(rv);
                num += d * d;
                den += double(rv) * double(rv);
            }
            require(den > 0.0, std::string(label) + " reference L2 norm must be positive");
            return std::sqrt(num / den);
        };

        const double err_gu_only = rel_l2(out_gu_only, ref_fp16, "gu_only");
        const double err_full_int8 = rel_l2(out_full_int8, ref_fp16, "full_int8");
        require(err_gu_only < err_full_int8,
                "heavy-tailed SwiGLU rel_L2 under INT8_DN=0 (" + std::to_string(err_gu_only) +
                    ") must be strictly less than INT8_DN=1 (" + std::to_string(err_full_int8) + ")");
    }

    std::cout << "PASS prefill_int8_gu_only (hybrid 0-ULP, all ROT branches, switches/counters/inter=192, "
                 "row isolation, heavy-tailed SwiGLU rel_L2 improvement)\n";
}

void bench_prefill_int8_abba() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "SKIP bench_prefill_int8_abba (NAX unavailable)\n";
        return;
    }
    constexpr int M = 4096;
    constexpr int E = 384;
    constexpr int TOPK = 8;
    constexpr int TOTAL_ROUTES = M * TOPK;
    constexpr int HIDDEN = 7168;
    constexpr int INTER = 1024; // GU: K=7168, N=2048; DN: K=1024, N=7168 (plus K=2048, N=7168 below)
    constexpr int ROT = 512;
    constexpr int ROUNDS = 8;

    auto make_routes = [&](bool skewed, uint32_t seed) {
        std::mt19937 rng(seed);
        std::vector<uint32_t> ids(static_cast<size_t>(TOTAL_ROUTES));
        for (int t = 0; t < M; ++t) {
            int chosen = 0;
            while (chosen < TOPK) {
                uint32_t e = 0;
                if (skewed && (rng() % 100) < 40) {
                    e = uint32_t(rng() % 32);
                } else {
                    e = uint32_t(rng() % E);
                }
                bool dup = false;
                for (int j = 0; j < chosen; ++j) {
                    if (ids[size_t(t) * TOPK + j] == e) { dup = true; break; }
                }
                if (!dup) ids[size_t(t) * TOPK + chosen++] = e;
            }
        }
        std::vector<float> ws(static_cast<size_t>(TOTAL_ROUTES));
        for (int t = 0; t < M; ++t) {
            float s = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                ws[size_t(t) * TOPK + j] = float(100 + rng() % 900);
                s += ws[size_t(t) * TOPK + j];
            }
            for (int j = 0; j < TOPK; ++j) ws[size_t(t) * TOPK + j] /= s;
        }
        Array ix(ids.data(), {M, TOPK}, mx::uint32);
        Array rw(ws.data(), {M, TOPK}, mx::float32);
        mx::eval({ix, rw});
        return std::pair<Array, Array>{std::move(ix), std::move(rw)};
    };

    auto median_ms = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    std::cout << "=== prefill_int8_nax ABBA Benchmark: DS-V4.1 4096x384 top-8 oQ2.5h/oQ3h (8 rounds ABBA) ===\n";
    struct Scenario {
        const char* label;
        TrellisCode code;
        int k;
        int n;
        bool dn;
    };
    const Scenario scenarios[] = {
        {"oQ2.5h_GU", TrellisCode::T2p5, 7168, 2048, false},
        {"oQ3h_GU",   TrellisCode::T3,   7168, 2048, false},
        {"oQ2.5h_DN", TrellisCode::T2p5, 2048, 7168, true},
        {"oQ3h_DN",   TrellisCode::T3,   2048, 7168, true},
    };
    (void)HIDDEN;
    (void)INTER;

    const auto [ix_unif, rw_unif] = make_routes(false, 4242);
    const auto [ix_skew, rw_skew] = make_routes(true, 4343);

    for (const auto& sc : scenarios) {
        std::mt19937 rng(sc.dn ? 7777 : 6666);
        vf::Weights weights;
        const bool shared_x = !sc.dn;
        if (sc.dn) {
            add_projection(weights, "b.gate_up_proj", TrellisCode::T2, 2 * sc.k, sc.n, ROT, E, true, rng);
            add_projection(weights, "b.down_proj", sc.code, sc.n, sc.k, ROT, E, false, rng);
        } else {
            add_projection(weights, "b.gate_up_proj", sc.code, sc.n, sc.k, ROT, E, true, rng);
            add_projection(weights, "b.down_proj", TrellisCode::T2, sc.k, sc.n / 2, ROT, E, false, rng);
        }
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("b");
        const auto& tr = sc.dn ? bank.dn : bank.gu;

        Array x(0.0f);
        if (sc.dn) {
            std::vector<float> xh(size_t(TOTAL_ROUTES) * size_t(2 * sc.k));
            for (auto& v : xh) v = float(int(rng() % 2047) - 1023) / 1024.0f;
            x = Array(xh.data(), {TOTAL_ROUTES, 2 * sc.k}, mx::float32);
        } else {
            std::vector<Bf> xh(size_t(M) * size_t(sc.k));
            for (auto& v : xh) v = Bf(float(int(rng() % 2047) - 1023) / 1024.0f);
            x = Array(xh.data(), {M, sc.k}, mx::bfloat16);
        }
        mx::eval(x);

        for (const bool skewed : {false, true}) {
            const Array& ix = skewed ? ix_skew : ix_unif;
            const Array& rw = skewed ? rw_skew : rw_unif;
            auto flat_ids = mx::contiguous(mx::reshape(ix, {-1}));
            auto flat_w = mx::contiguous(mx::reshape(rw, {-1}));
            auto [sorted_experts, order] = gpu::sort_routes(flat_ids, E);
            const gpu::Routes routes{std::move(sorted_experts), std::move(order), std::move(flat_w), TOPK};
            const auto tiles = gpu::scan_bucket_tiles(routes.experts, E, true);
            mx::eval({routes.experts, routes.order, routes.weights, tiles.tiles, tiles.meta});

            auto run_base = [&]() {
                const auto rot = shared_x
                    ? gpu::rotate_shared_prefill(tr, x)
                    : gpu::rotate(tr, x, routes, true, true, sc.k / 32, limit);
                return gpu::prefill_tiles_nax(tr, rot, routes, tiles, shared_x, sc.dn);
            };
            auto run_i8 = [&]() {
                const auto q = gpu::rotate_quant_g128(tr, x, routes, shared_x, sc.dn, sc.k / 32, limit);
                return gpu::prefill_tiles_int8_nax(tr, q, routes, tiles, shared_x, sc.dn);
            };

            // Warmup + accuracy check.
            const auto out_base = mx::contiguous(run_base());
            const auto out_i8 = mx::contiguous(run_i8());
            mx::eval({out_base, out_i8});
            mx::synchronize();

            AccuracyStats acc{};
            if (sc.dn) {
                acc = compute_bf16_accuracy(out_i8.data<Bf>(), out_base.data<Bf>(), out_base.size());
            } else {
                const float* gp = out_i8.data<float>();
                const float* rp = out_base.data<float>();
                double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
                for (size_t i = 0; i < out_base.size(); ++i) {
                    if (!std::isfinite(gp[i])) { ++acc.nonfinite; continue; }
                    dot += double(gp[i]) * double(rp[i]);
                    ng += double(gp[i]) * double(gp[i]);
                    nr += double(rp[i]) * double(rp[i]);
                    const double d = double(gp[i]) - double(rp[i]);
                    diff2 += d * d;
                }
                acc.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
                acc.rel_l2 = std::sqrt(diff2 / nr);
            }

            // 8-round ABBA timing.
            std::vector<double> t_base, t_i8;
            t_base.reserve(ROUNDS);
            t_i8.reserve(ROUNDS);
            auto time_one = [](auto&& fn) {
                mx::synchronize();
                const auto t0 = std::chrono::steady_clock::now();
                auto out = fn();
                mx::eval(out);
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            for (int r = 0; r < ROUNDS; ++r) {
                const bool b_first = ((r & 3) == 1 || (r & 3) == 2);
                if (b_first) {
                    t_i8.push_back(time_one(run_i8));
                    t_base.push_back(time_one(run_base));
                } else {
                    t_base.push_back(time_one(run_base));
                    t_i8.push_back(time_one(run_i8));
                }
            }
            const double mb = median_ms(t_base);
            const double mi = median_ms(t_i8);
            const double speedup = mb / mi;
            std::printf("  %-10s %-10s | K=%4d N=%4d | base=%.3fms i8=%.3fms | speedup=%.3fx | cos=%.6f rel_L2=%.6f nonfinite=%zu\n",
                        sc.label, skewed ? "skewed_hot" : "uniform", sc.k, sc.n,
                        mb, mi, speedup, acc.cos_sim, acc.rel_l2, acc.nonfinite);
            std::fflush(stdout);
            require(acc.nonfinite == 0, "prefill_int8_nax ABBA nonfinite > 0");
            require(acc.cos_sim >= 0.9999 && acc.rel_l2 <= 0.01,
                    "prefill_int8_nax ABBA accuracy gate failed");
            require(speedup >= 1.30,
                    "prefill_int8_nax ABBA speedup below 1.30x");
        }
        mx::clear_cache();
    }
    std::cout << "PASS prefill_int8_nax ABBA 8 scenarios (all >= 1.30x, cos >= 0.9999, rel_L2 <= 0.01, 0 nonfinite)\n";
}

void check_fused_sort_and_bucket_tiles() {
    auto u32_equal = [](const Array& a, const Array& b, const std::string& label) {
        require(a.size() == b.size(), label + " size mismatch");
        require(a.dtype() == b.dtype(), label + " dtype mismatch");
        const auto* pa = a.data<uint32_t>();
        const auto* pb = b.data<uint32_t>();
        for (size_t i = 0; i < a.size(); ++i) {
            if (pa[i] != pb[i]) {
                throw std::runtime_error(label + " mismatch at " + std::to_string(i) + ": " +
                                         std::to_string(pa[i]) + " != " + std::to_string(pb[i]));
            }
        }
    };
    auto tiles_equal = [&](const gpu::BucketTiles& a, const gpu::BucketTiles& b, const std::string& label) {
        require(a.max_tiles[0] == b.max_tiles[0] && a.max_tiles[1] == b.max_tiles[1],
                label + " max_tiles mismatch");
        u32_equal(a.meta, b.meta, label + " meta");
        const uint32_t* ma = a.meta.data<uint32_t>();
        const uint32_t* ta = a.tiles.data<uint32_t>();
        const uint32_t* tb = b.tiles.data<uint32_t>();
        const uint32_t n0 = ma[0], n1 = ma[1], off0 = ma[2], off1 = ma[3];
        for (uint32_t i = 0; i < n0 * 4u; ++i) {
            if (ta[off0 * 4u + i] != tb[off0 * 4u + i]) {
                throw std::runtime_error(label + " bucket0 tile mismatch at " + std::to_string(i));
            }
        }
        for (uint32_t i = 0; i < n1 * 4u; ++i) {
            if (ta[off1 * 4u + i] != tb[off1 * 4u + i]) {
                throw std::runtime_error(label + " bucket1 tile mismatch at " + std::to_string(i));
            }
        }
    };

    std::mt19937 rng(6101u);

    // 1. 1D flat 4B-offset slices (mx::eval + hard assert offset==4u and uintptr_t%16u==4u),
    //    dispatch counters, ENV=0 fallback, uint32 & int32 dtypes, and both two_level modes.
    for (const int n_exp : {16, 384, 512}) {
        for (const int n_routes : {128, 512}) {
            const bool two_level = n_routes > 256;
            std::vector<uint32_t> backing(static_cast<size_t>(n_routes + 4));
            std::uniform_int_distribution<uint32_t> dist(0u, static_cast<uint32_t>(n_exp - 1));
            for (auto& v : backing) v = dist(rng);
            backing[1] = 3u;
            backing[2] = 3u;
            backing[3] = 3u;
            backing[1 + static_cast<size_t>(n_routes - 1)] = 0u;

            Array ids_full(backing.data(), {n_routes + 4}, mx::uint32);
            mx::eval(ids_full);
            Array ids_view = mx::slice(ids_full, {1}, {1 + n_routes});
            mx::eval(ids_view);
            const uintptr_t ptr = reinterpret_cast<uintptr_t>(ids_view.data<void>());
            require(ids_view.flags().row_contiguous && ids_view.offset() == 4u && (ptr % 16u) == 4u,
                    "expected row-contiguous 1D uint32 view with offset==4u and uintptr_t%16u==4u");

            gpu::SortedBucketTiles fast{Array(0.0f), Array(0.0f), {Array(0.0f), Array(0.0f), {0, 0}}};
            gpu::SortedBucketTiles stock{Array(0.0f), Array(0.0f), {Array(0.0f), Array(0.0f), {0, 0}}};
            {
                ScopedEnvVar on("VESPERFORGE_TRELLIS_FUSED_SORT", "1");
                const uint64_t c0 = gpu::fused_sort_bucket_calls;
                fast = gpu::sort_and_bucket_tiles(ids_view, n_exp, two_level, false);
                require(gpu::fused_sort_bucket_calls == c0 + 1u,
                        "fused sort_and_bucket_tiles must increment counter on 4B-offset view");
            }
            {
                ScopedEnvVar off("VESPERFORGE_TRELLIS_FUSED_SORT", "0");
                const uint64_t c0 = gpu::fused_sort_bucket_calls;
                stock = gpu::sort_and_bucket_tiles(ids_view, n_exp, two_level, false);
                require(gpu::fused_sort_bucket_calls == c0,
                        "VESPERFORGE_TRELLIS_FUSED_SORT=0 must bypass fused sort kernel");
            }
            mx::eval({fast.sorted_experts, fast.order, fast.tiles.tiles, fast.tiles.meta,
                      stock.sorted_experts, stock.order, stock.tiles.tiles, stock.tiles.meta});
            u32_equal(fast.sorted_experts, stock.sorted_experts, "4B-offset sorted_experts");
            u32_equal(fast.order, stock.order, "4B-offset order");
            tiles_equal(fast.tiles, stock.tiles, "4B-offset tiles");

            // Also check int32 input view with offset==4u.
            std::vector<int32_t> ibacking(backing.begin(), backing.end());
            Array i_full(ibacking.data(), {n_routes + 4}, mx::int32);
            mx::eval(i_full);
            Array i_view = mx::slice(i_full, {1}, {1 + n_routes});
            mx::eval(i_view);
            require(i_view.flags().row_contiguous && i_view.offset() == 4u &&
                        (reinterpret_cast<uintptr_t>(i_view.data<void>()) % 16u) == 4u,
                    "expected row-contiguous 1D int32 view with offset==4u");
            const uint64_t ic0 = gpu::fused_sort_bucket_calls;
            auto ifast = gpu::sort_and_bucket_tiles(i_view, n_exp, two_level, false);
            require(gpu::fused_sort_bucket_calls == ic0 + 1u,
                    "fused sort_and_bucket_tiles must accept int32 4B-offset view");
            mx::eval({ifast.sorted_experts, ifast.order, ifast.tiles.tiles, ifast.tiles.meta});
            u32_equal(ifast.sorted_experts, stock.sorted_experts, "int32 4B-offset sorted_experts");
            u32_equal(ifast.order, stock.order, "int32 4B-offset order");
            tiles_equal(ifast.tiles, stock.tiles, "int32 4B-offset tiles");
        }
    }

    // 2. Out-of-bounds expert ID fallback (uint32 >= num_experts and negative int32),
    //    oversized num_experts=513, oversized total_routes=65536, empty, and CPU fallback.
    {
        constexpr int n_exp = 384;
        std::vector<uint32_t> oob_vec(512);
        for (size_t i = 0; i < oob_vec.size(); ++i) oob_vec[i] = static_cast<uint32_t>(i % n_exp);
        oob_vec[17] = n_exp;
        oob_vec[301] = n_exp + 42u;
        Array oob_ids(oob_vec.data(), {512}, mx::uint32);
        const uint64_t c0 = gpu::fused_sort_bucket_calls;
        auto got = gpu::sort_and_bucket_tiles(oob_ids, n_exp, true, /*trusted_bounds=*/false);
        require(gpu::fused_sort_bucket_calls == c0, "OOB uint32 eid must fall back cleanly");
        auto ref_ord = mx::astype(mx::argsort(oob_ids), mx::uint32);
        auto ref_exp = mx::astype(mx::take(oob_ids, ref_ord, 0), mx::uint32);
        auto ref_tiles = gpu::scan_bucket_tiles(ref_exp, n_exp, true);
        mx::eval({got.sorted_experts, got.order, got.tiles.tiles, got.tiles.meta,
                  ref_exp, ref_ord, ref_tiles.tiles, ref_tiles.meta});
        u32_equal(got.sorted_experts, ref_exp, "OOB uint32 sorted_experts");
        u32_equal(got.order, ref_ord, "OOB uint32 order");
        tiles_equal(got.tiles, ref_tiles, "OOB uint32 tiles");

        std::vector<int32_t> neg_vec(128, 7);
        neg_vec[63] = -1;
        Array neg_ids(neg_vec.data(), {128}, mx::int32);
        const uint64_t c1 = gpu::fused_sort_bucket_calls;
        auto neg_got = gpu::sort_and_bucket_tiles(neg_ids, n_exp, false, /*trusted_bounds=*/false);
        require(gpu::fused_sort_bucket_calls == c1, "negative int32 eid must fall back cleanly");
        mx::eval({neg_got.sorted_experts, neg_got.order, neg_got.tiles.meta});

        // Oversized num_experts = 513 and total_routes = 65536.
        std::vector<uint32_t> e513(513);
        std::iota(e513.begin(), e513.end(), 0u);
        Array e513_arr(e513.data(), {513}, mx::uint32);
        const uint64_t c2 = gpu::fused_sort_bucket_calls;
        auto r513 = gpu::sort_and_bucket_tiles(e513_arr, 513, true, false);
        require(gpu::fused_sort_bucket_calls == c2, "num_experts=513 must fall back");
        mx::eval({r513.sorted_experts, r513.order, r513.tiles.meta});

        Array big_arr = mx::zeros({65536}, mx::uint32);
        const uint64_t c3 = gpu::fused_sort_bucket_calls;
        auto rbig = gpu::sort_and_bucket_tiles(big_arr, 384, true, false);
        require(gpu::fused_sort_bucket_calls == c3, "total_routes=65536 must fall back");
        mx::eval({rbig.sorted_experts, rbig.order, rbig.tiles.meta});

        Array empty_arr = mx::zeros({0}, mx::uint32);
        const uint64_t c4 = gpu::fused_sort_bucket_calls;
        auto rempty = gpu::sort_and_bucket_tiles(empty_arr, 384, false, false);
        require(gpu::fused_sort_bucket_calls == c4, "empty routes must fall back");
        mx::eval({rempty.sorted_experts, rempty.order, rempty.tiles.meta});

        {
            ScopedDevice cpu_dev(mx::Device::cpu);
            Array cpu_ids(oob_vec.data(), {64}, mx::uint32);
            const uint64_t c5 = gpu::fused_sort_bucket_calls;
            auto rcpu = gpu::sort_and_bucket_tiles(cpu_ids, n_exp, false, false);
            require(gpu::fused_sort_bucket_calls == c5, "CPU device must fall back");
            mx::eval({rcpu.sorted_experts, rcpu.order});
        }
    }

    // 3. Extreme single-expert skew (all routes -> 1 expert, including exact ushort max 65535).
    for (const auto [n_routes, n_exp, target_e] : {std::tuple{32768, 384, 0u},
                                                    std::tuple{32768, 384, 383u},
                                                    std::tuple{65535, 512, 511u}}) {
        Array skew_ids = mx::full({n_routes}, target_e, mx::uint32);
        mx::eval(skew_ids);
        const uint64_t c0 = gpu::fused_sort_bucket_calls;
        auto fast = gpu::sort_and_bucket_tiles(skew_ids, n_exp, true, false);
        require(gpu::fused_sort_bucket_calls == c0 + 1u, "single-expert skew must use fused kernel");
        auto [ref_e, ref_o] = gpu::sort_routes(skew_ids, n_exp);
        auto ref_t = gpu::scan_bucket_tiles(ref_e, n_exp, true);
        mx::eval({fast.sorted_experts, fast.order, fast.tiles.tiles, fast.tiles.meta,
                  ref_e, ref_o, ref_t.tiles, ref_t.meta});
        u32_equal(fast.sorted_experts, ref_e, "single-expert skew sorted_experts");
        u32_equal(fast.order, ref_o, "single-expert skew order");
        tiles_equal(fast.tiles, ref_t, "single-expert skew tiles");
    }

    // 4. End-to-end trellis_moe_prefill_nax dispatch counter + 0-ULP parity under single-expert skew.
    if (mx::metal::is_nax_available()) {
        constexpr int hidden = 256, inter = 256, k_topk = 4, k_experts = 16, m = 65;
        vf::Weights weights;
        add_projection(weights, "fskew.gate_up_proj", TrellisCode::T2p5, 2 * inter, hidden, 256, k_experts, true, rng);
        add_projection(weights, "fskew.down_proj", TrellisCode::T3, hidden, inter, 256, k_experts, false, rng);
        weights.finalize_trellis();
        const auto& bank = *weights.trellis_experts("fskew");

        std::vector<Bf> xs(static_cast<size_t>(m) * hidden);
        for (auto& v : xs) v = Bf(float(int(rng() % 2047) - 1023) / 2048.0f);
        std::vector<float> ws(static_cast<size_t>(m) * k_topk, 0.25f);
        Array x(xs.data(), {m, hidden}, mx::bfloat16);
        Array ix = mx::full({m, k_topk}, 11u, mx::uint32);
        Array rw(ws.data(), {m, k_topk}, mx::float32);

        Array out_fused(0.0f);
        Array out_stock(0.0f);
        {
            ScopedEnvVar on("VESPERFORGE_TRELLIS_FUSED_SORT", "1");
            const uint64_t c0 = gpu::fused_sort_bucket_calls;
            out_fused = gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit);
            require(gpu::fused_sort_bucket_calls == c0 + 1u,
                    "trellis_moe_prefill_nax must dispatch fused sort_and_bucket_tiles");
        }
        {
            ScopedEnvVar off("VESPERFORGE_TRELLIS_FUSED_SORT", "0");
            const uint64_t c0 = gpu::fused_sort_bucket_calls;
            out_stock = gpu::trellis_moe_prefill_nax(bank, x, ix, rw, limit);
            require(gpu::fused_sort_bucket_calls == c0,
                    "VESPERFORGE_TRELLIS_FUSED_SORT=0 must bypass fused sort in prefill_nax");
        }
        mx::eval({out_fused, out_stock});
        equal_bits(out_fused.data<Bf>(), out_stock.data<Bf>(), out_stock.size(),
                   "fused sort prefill_nax single-expert skew vs stock");
    }
    std::cout << "PASS fused sort_and_bucket_tiles (4B-offset uint32/int32, OOB/oversized/CPU fallback, "
                 "single-expert skew up to 65535, prefill_nax 0-ULP)\n";
}

int main(int argc, char** argv) {
    try {
        bool run_bench = false;
        bool bench_decode_only = false;
        bool bench_int8_only = false;
        bool bench_dsv41_folded_split_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--bench") run_bench = true;
            if (std::string_view(argv[i]) == "--bench-decode") bench_decode_only = true;
            if (std::string_view(argv[i]) == "--bench-int8") bench_int8_only = true;
            if (std::string_view(argv[i]) == "--bench-dsv41-folded-split") {
                bench_dsv41_folded_split_only = true;
            }
        }
        mx::set_default_device(mx::Device::gpu);
        if (bench_decode_only) {
            bench_decode_union();
            mx::synchronize();
            return 0;
        }
        if (bench_int8_only) {
            bench_prefill_int8_abba();
            mx::synchronize();
            return 0;
        }
        if (bench_dsv41_folded_split_only) {
            bench_dsv41_folded_split();
            mx::synchronize();
            return 0;
        }
        for (const auto code : {TrellisCode::T2, TrellisCode::T2p5, TrellisCode::T3, TrellisCode::T3p5,
                                TrellisCode::T4, TrellisCode::T5, TrellisCode::T6}) {
            check_grouped_weight_load(code);
        }
        check_bank(TrellisCode::T2, TrellisCode::T2p5, 256, 256, 256, 256, true, true);
        check_bank(TrellisCode::T2p5, TrellisCode::T3, 256, 384, 256, 128, false, true);
        check_bank(TrellisCode::T3, TrellisCode::T2, 5120, 2304, 1024, 256, false, false);
        check_decode_union_parts();
        check_decode_union();
        check_decode_union_fp32_rot_and_hits();
        check_constant_address_space_small_bank();
        check_decode_union_poisoned_pool();
        check_prefill_exact_routing_patterns();
        check_prefill_exact_poisoned_pool();
        check_prefill_nax();
        check_prefill_nax_poisoned_pool();
        check_prefill_nax_buckets();
        check_fused_sort_and_bucket_tiles();
        check_prefill_int8_nax_guards();
        check_prefill_int8_nax_paired_gu();
        check_prefill_int8_gu_only();
        check_prefill_model();
        check_folded_t6_shared();
        check_folded_t6_wide_guards();
        check_folded_split_plan_env_guards();
        check_moe_rotate_2048_guards();
        check_moe_rotate_8192_guards();
        if (run_bench) {
            bench_decode_union();
            bench_prefill_exact_m2048();
        }
        mx::synchronize();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
