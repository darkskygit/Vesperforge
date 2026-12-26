// Build on Apple silicon with MLX_ROOT set.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_bailing_quant.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_bailing_quant

#include "bailing_load.hpp"
#include "ernie55_types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace vf::bailing;

void check(bool pass, const char* name) {
    if (!pass) throw std::runtime_error(name);
}

Array f32(const mx::Shape& shape, uint32_t seed, float amplitude) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    const auto size = mx::zeros(shape).size();
    std::vector<float> data(size);
    for (auto& v : data) v = dist(rng);
    return Array(data.data(), shape, mx::float32);
}

Array bf16(const mx::Shape& shape, uint32_t seed, float amplitude = 1.0f) {
    return mx::astype(f32(shape, seed, amplitude), mx::bfloat16);
}

Array fp8(const mx::Shape& shape, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 253);
    std::vector<uint8_t> data(mx::zeros(shape).size());
    for (auto& v : data) {
        const int code = dist(rng);
        v = static_cast<uint8_t>(code >= 127 ? code + 1 : code);
    }
    return Array(data.data(), shape, mx::uint8);
}

Array scales(const mx::Shape& shape, uint32_t seed, float scale = 0.004f) {
    return mx::abs(f32(shape, seed, scale)) + Array(scale / 13);
}

Array route_ids(int m, int top_k, int experts) {
    std::vector<uint32_t> ids(static_cast<size_t>(m) * top_k);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 59 + 7) % experts;
    return Array(ids.data(), {m, top_k}, mx::uint32);
}

Array rows(const Array& x, int begin, int end) {
    mx::Shape first(x.ndim(), 0);
    mx::Shape last = x.shape();
    first[0] = begin;
    last[0] = end;
    return mx::slice(x, first, last);
}

bool bits_equal(const Array& x, const Array& y) {
    if (x.shape() != y.shape() || x.dtype() != y.dtype()) return false;
    auto a = mx::contiguous(x);
    auto b = mx::contiguous(y);
    mx::eval(a, b);
    return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
}

template <typename Project>
void exact_rows(const Array& x, Project project, const char* name) {
    for (int m : {2, 3, 4, 5, 6, 7, 8}) {
        auto y = project(rows(x, 0, m), 0, m);
        mx::eval(y);
        for (int i = 0; i < m; ++i) {
            check(bits_equal(rows(y, i, i + 1), project(rows(x, i, i + 1), i, i + 1)), name);
        }
    }
    std::cout << "PASS " << name << " M=2..8 0 ULP\n";
}

template <size_t N>
void packed_projection_parity(int width, const char* name) {
    constexpr int k = 2560;
    std::array<LinearWeight, N> parts;
    std::array<const LinearWeight*, N> originals;
    std::array<LinearWeight*, N> sources;
    for (size_t i = 0; i < N; ++i) {
        parts[i] = LinearWeight::make_fp8_block(fp8({width, k}, 201 + i),
                                               scales({width / 128, k / 128}, 101 + i));
        mx::eval(parts[i].weight, parts[i].scales);
        originals[i] = &parts[i];
    }
    auto unpacked = parts;
    size_t original_bytes = 0;
    for (size_t i = 0; i < N; ++i) {
        sources[i] = &parts[i];
        original_bytes += parts[i].nbytes();
    }
    mx::synchronize();
    const size_t resident = mx::get_active_memory();
    mx::reset_peak_memory();
    LinearWeight packed;
    pack_fp8_parts(packed, sources);
    const size_t peak_bytes = mx::get_peak_memory() - resident;
    check(peak_bytes < 64 * 1024 * 1024, "one layer packs with under 64 MiB of extra active memory");
    check(packed.out_dim == static_cast<int>(N) * width, "packed output width");
    check(packed.nbytes() == original_bytes, "packing preserves total resident bytes");
    for (auto* part : sources) check(part->nbytes() == 0, "packing releases source weights");

    auto x = bf16({8, k}, 301);
    for (int m = 1; m <= 8; ++m) {
        auto input = rows(x, 0, m);
        auto results = project_fp8_parts(input, packed, originals, true);
        for (size_t i = 0; i < N; ++i) {
            check(results[i].flags().row_contiguous, "packed output slice has contiguous rows");
            check(bits_equal(results[i], linear_project(input, unpacked[i])), name);
        }
        if constexpr (N == 2) {
            check(bits_equal(clip_swiglu(results[0], results[1], 0.65f),
                             clip_swiglu(linear_project(input, unpacked[0]),
                                         linear_project(input, unpacked[1]), 0.65f)),
                  "packed shared projection preserves ClipSwiGLU");
        }
    }
    auto prefill = bf16({16, k}, 302);
    auto prefill_parts = project_fp8_parts(prefill, packed, originals, false);
    for (size_t i = 0; i < N; ++i) {
        check(bits_equal(prefill_parts[i], linear_project(prefill, unpacked[i], false)),
              "packed checkpoint preserves the original MLX prefill result");
    }
    std::cout << "PASS " << name << " M=1..8 0 ULP, packing peak "
              << peak_bytes / (1024.0 * 1024.0) << " MiB\n";
}

void split_projection_parity() {
    constexpr int k = 4096;
    constexpr int first_width = 1024;
    auto x = bf16({8, k}, 310);
    for (int second_width : {576, 512}) {
        std::array parts{
            LinearWeight::make_fp8_block(fp8({first_width, k}, 311), scales({8, 32}, 312)),
            LinearWeight::make_fp8_block(fp8({second_width, k}, 313),
                                         scales({(second_width + 127) / 128, 32}, 314)),
        };
        const auto unpacked = parts;
        LinearWeight packed;
        pack_fp8_parts(packed, std::array{&parts[0], &parts[1]}, false);
        check(packed.nbytes() == unpacked[0].nbytes() + unpacked[1].nbytes() &&
              parts[0].out_dim == 0 && parts[1].out_dim == 0,
              "split packing retains only the original FP8 bytes");
        for (int m : {1, 4, 7, 8}) {
            auto input = rows(x, 0, m);
            const auto split = fp8_block_split2_metal(input, packed.weight, packed.scales, first_width);
            for (size_t i = 0; i < split.size(); ++i) {
                const auto& w = unpacked[i];
                check(bits_equal(split[i], fp8_block_linear_metal(input, w.weight, w.scales)),
                      "unequal FP8 split is 0 ULP");
                check(split[i].flags().row_contiguous, "unequal FP8 split output has contiguous rows");
            }
        }
        if (second_width == 576) {
            auto reversed = unpacked;
            LinearWeight rejected;
            pack_fp8_parts(rejected, std::array{&reversed[1], &reversed[0]}, false);
            check(rejected.out_dim == 0 && reversed[1].out_dim == 576 && reversed[0].out_dim == first_width,
                  "packing rejects an unaligned leading FP8 scale block");

            bool rejected_width = false;
            try {
                fp8_block_split2_metal(x, packed.weight, packed.scales, second_width);
            } catch (const std::invalid_argument&) {
                rejected_width = true;
            }
            check(rejected_width, "split rejects an unaligned FP8 split point");

            auto input = bf16({16, k}, 315);
            const auto prefill = vf::ernie55::ernie55_project_qkv(
                input, packed, parts[0], parts[1], first_width, false);
            for (size_t i = 0; i < prefill.size(); ++i) {
                check(bits_equal(prefill[i], linear_project(input, unpacked[i], false)),
                      "unequal FP8 prefill preserves independent projections at 0 ULP");
            }
        }
    }
    std::cout << "PASS unequal FP8 split for HCA and MLA 0 ULP\n";
}

void decode() {
    for (const auto& [n, k] : {std::pair{32, 2560}, {576, 2560}, {129, 260}, {129, 259}}) {
        auto x = bf16({8, k}, 1);
        auto w = fp8({n, k}, 2);
        auto s = scales({(n + 127) / 128, (k + 127) / 128}, 3);
        exact_rows(x, [&](const Array& input, int, int) {
            return fp8_block_linear_metal(input, w, s, mx::float32);
        }, "FP8 linear");
        auto one = rows(x, 0, 1);
        auto expected = mx::matmul(mx::astype(one, mx::float32),
                                   mx::transpose(dequantize_fp8_block_128_metal(w, s)));
        auto actual = fp8_block_linear_metal(one, w, s, mx::float32);
        check(mx::max(mx::abs(actual - expected)).item<float>() < 0.001f,
              "FP8 single-row FP32 reference");
    }

    auto x = bf16({8, 2560}, 4);
    auto w = bf16({16384, 2560}, 5);
    exact_rows(x, [&](const Array& input, int, int) {
        return dense_linear_exact_metal(input, w, mx::float32);
    }, "BF16 vocabulary projection");
    auto single = rows(x, 0, 1);
    auto actual = dense_linear_exact_metal(single, w, mx::float32);
    auto ref = mx::matmul(mx::astype(single, mx::float32), mx::transpose(mx::astype(w, mx::float32)));
    auto diff = mx::max(mx::abs(actual - ref));
    check(diff.item<float>() < 0.0002f, "BF16 vector reduction versus FP32 reference");

    for (int k : {256, 259}) {
        auto x2 = bf16({8, k}, 6, 2.0f);
        auto x3 = bf16({8, 4, k}, 7);
        auto g = fp8({16, 130, k}, 8);
        auto u = fp8({16, 130, k}, 9);
        auto gs = scales({16, 2, (k + 127) / 128}, 10, 0.02f);
        auto us = scales({16, 2, (k + 127) / 128}, 11, 0.02f);
        auto ids = route_ids(8, 4, 16);
        for (const auto& input : {x2, x3}) {
            exact_rows(input, [&](const Array& a, int lo, int hi) {
                return fp8_expert_bank_project_metal(a, g, gs, rows(ids, lo, hi), mx::float32);
            }, "FP8 expert bank");
        }
        for (float limit : {0.0f, 4.0f, 10.0f}) {
            const auto fused = [&](const Array& a, int lo, int hi) {
                auto route = rows(ids, lo, hi);
                return fp8_expert_bank_gate_up_swiglu_metal(a, g, gs, u, us, route, limit,
                                                           pack_fp8_expert_tiles(route, g.shape(0)));
            };
            exact_rows(x2, fused, "FP8 fused expert gate and up");
            auto ref = clip_swiglu(fp8_expert_bank_project_metal(x2, g, gs, ids),
                                   fp8_expert_bank_project_metal(x2, u, us, ids), limit);
            check(bits_equal(fused(x2, 0, 8), ref), "fused versus separate BF16 projections");
        }
    }
}

void dequant() {
    std::vector<uint8_t> bytes(256);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<uint8_t>(i);
    auto weights = Array(bytes.data(), {1, 256}, mx::uint8);
    auto block_scales = mx::ones({1, 2});
    auto decoded = dequantize_fp8_block_128_metal(weights, block_scales);
    auto packed = mx::astype(dequantize_fp8_block_128_bf16_metal(weights, block_scales), mx::float32);
    mx::eval(decoded, packed);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const auto expected = decode_fp8_e4m3_host(bytes[i]);
        const auto value = packed.data<float>()[i];
        if (std::isnan(expected)) {
            check(std::isnan(value) && std::isnan(decoded.data<float>()[i]), "FP8 NaN");
        } else {
            check(std::bit_cast<uint32_t>(value) == std::bit_cast<uint32_t>(expected), "FP8 BF16 bit pattern");
            check(std::bit_cast<uint32_t>(decoded.data<float>()[i]) == std::bit_cast<uint32_t>(expected),
                  "FP8 FP32 bit pattern");
        }
    }
    std::cout << "PASS all 256 FP8 encodings\n";
}

void near(const Array& a, const Array& b, float abs_tol, float rel_tol, const char* name) {
    auto actual = mx::contiguous(mx::astype(a, mx::float32));
    auto ref = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(actual, ref);
    float max_abs = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float v = actual.data<float>()[i];
        const float r = ref.data<float>()[i];
        const float diff = std::abs(v - r);
        if (!std::isfinite(v) || !(diff <= abs_tol + rel_tol * std::abs(r))) {
            std::cerr << name << " index=" << i << " actual=" << v << " reference=" << r << "\n";
            throw std::runtime_error(name);
        }
        max_abs = std::max(max_abs, diff);
    }
    std::cout << "PASS " << name << " max_abs=" << max_abs << " nonfinite=0\n";
}

void scalar_expert_samples(const Array& output, const Array& x, const ExpertBank3D& bank,
                           const Array& ids) {
    auto y = mx::contiguous(mx::astype(output, mx::float32));
    auto input = mx::contiguous(mx::astype(x, mx::float32));
    mx::eval(y, input, bank.weight, bank.scales, ids);
    const auto* a = input.data<float>();
    const auto* weights = bank.weight.data<uint8_t>();
    const auto* block_scales = bank.scales.data<float>();
    const auto* experts = ids.data<uint32_t>();
    const int n = bank.out_dim;
    const int k = bank.in_dim;
    const int mb = (n + 127) / 128;
    const int kb = (k + 127) / 128;
    const int top = ids.shape(1);
    float max_abs = 0.0f;
    for (int token = 0; token < ids.shape(0); token += 5) {
        for (int slot = 0; slot < top; ++slot) {
            const auto idx = size_t(token) * top + slot;
            const uint32_t expert = experts[idx];
            const int row = (token * 53 + slot * 11) % n;
            const size_t w_base = (size_t(expert) * n + row) * k;
            const size_t s_base = (size_t(expert) * mb + row / 128) * kb;
            float result = 0.0f;
            for (int col = 0; col < k; ++col) {
                const float weight = decode_fp8_e4m3_host(weights[w_base + col]) *
                                     block_scales[s_base + col / 128];
                result += a[size_t(token) * k + col] * weight;
            }
            const float diff = std::abs(y.data<float>()[idx * n + row] - result);
            check(diff <= 0.016f + 0.006f * std::abs(result), "CPU scalar FP8 expert reference");
            max_abs = std::max(max_abs, diff);
        }
    }
    std::cout << "PASS CPU scalar FP8 expert max_abs=" << max_abs << "\n";
}

void prefill() {
    for (int m : {16, 64, 256}) {
        const int k = m == 64 ? 259 : 256;
        const int n = 129;
        auto x = bf16({m, k}, 12, 0.2f);
        auto w = fp8({n, k}, 13);
        auto s = scales({2, (k + 127) / 128}, 14);
        auto linear = LinearWeight::make_fp8_block(w, s);
        auto f32_ref = mx::matmul(mx::astype(x, mx::float32),
                                  mx::transpose(dequantize_fp8_block_128_metal(w, s)));
        near(linear_project(x, linear, false, mx::float32), f32_ref, 0.012f, 0.005f, "FP8 prefill linear");

        const int e = m == 256 ? 512 : 16;
        const int ni = m == 256 ? 513 : 128;
        const int ki = m == 256 ? 385 : k;
        const int top_k = m == 64 ? 2 : 8;
        auto bank_w = fp8({e, ni, ki}, 15);
        auto bank_s = scales({e, (ni + 127) / 128, (ki + 127) / 128}, 16);
        auto bank = ExpertBank3D::make_fp8_block(bank_w, bank_s);
        auto ids = route_ids(m, top_k, e);
        auto bx = bf16({m, ki}, 17, 0.2f);
        auto x_slot = bf16({m, top_k, ki}, 18, 0.2f);
        mx::eval(bank_w, bank_s, ids, bx, x_slot);
        mx::synchronize();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        Array y = expert_bank_project(bx, bank, ids);
        mx::eval(y);
        mx::synchronize();
        const auto peak = mx::get_peak_memory() - active;
        check(peak <= y.nbytes() + 1024 * 1024, "expert tile workspace budget");
        std::cout << "M=" << m << " E=" << e << " expert extra peak bytes=" << peak << "\n";
        scalar_expert_samples(y, bx, bank, ids);

        auto check_direct = [&](const Array& input, mx::Dtype dtype) {
            auto tiled = expert_bank_project(input, bank, ids, dtype);
            auto direct = fp8_expert_project_tiled(input, bank_w, bank_s, ids, std::nullopt, dtype);
            check(bits_equal(tiled, direct), "tiled expert reduction matches direct slots");
        };
        check_direct(bx, mx::bfloat16);
        check_direct(x_slot, mx::float32);
        std::cout << "PASS tiled expert bank matches direct slots M=" << m << "\n";

        if (e == 16) {
            MoeLayerWeights weights;
            weights.gate_bank = bank;
            weights.up_bank = ExpertBank3D::make_fp8_block(fp8({e, ni, ki}, 19), bank_s);
            weights.down_bank = ExpertBank3D::make_fp8_block(fp8({e, ki, ni}, 20),
                                                           scales({e, (ki + 127) / 128, 1}, 21));
            auto gate = expert_bank_project(bx, weights.gate_bank, ids);
            auto up = expert_bank_project(bx, weights.up_bank, ids);
            auto ref = expert_bank_project(clip_swiglu(gate, up, 4.0f), weights.down_bank, ids);
            check(bits_equal(moe_expert_project(bx, weights, ids, 4.0f), ref), "tiled routed MLP is exact");
            std::cout << "PASS tiled routed MLP matches unfused M=" << m << "\n";
        }
    }
}

void packed_routes() {
    constexpr int m = 1024;
    constexpr int experts = 512;
    constexpr int top_k = 8;
    auto x = bf16({m, 64}, 24);
    auto w = fp8({experts, 33, 64}, 25);
    auto s = scales({experts, 1, 1}, 26);
    auto ids = route_ids(m, top_k, experts);
    check(!pack_fp8_expert_tiles(rows(ids, 0, 1), experts), "single-token routes use direct slots");
    auto small_tiles = pack_fp8_expert_tiles(rows(ids, 0, 127), experts);
    check(small_tiles && small_tiles->rows == 4, "multi-token routes use four-row tiles");
    auto medium_tiles = pack_fp8_expert_tiles(rows(ids, 0, 128), experts);
    check(medium_tiles && medium_tiles->rows == 4, "reused routes use four-row tiles");
    for (const auto& route : {ids, mx::zeros({m, top_k}, mx::uint32)}) {
        auto tiles = pack_fp8_expert_tiles(route, experts);
        check(tiles && tiles->rows == 8, "dense routes use eight-row tiles");
        mx::eval(route, tiles->table, tiles->sorted_slots);
        const auto* sorted = tiles->sorted_slots.data<uint32_t>();
        const auto* table = tiles->table.data<uint32_t>();
        const auto* expert = route.data<uint32_t>();
        std::vector<bool> seen(m * top_k);
        uint32_t cursor = 0;
        for (uint32_t tile = 0; tile < table[0]; ++tile) {
            const uint32_t eid = table[1 + tile * 3];
            const uint32_t start = table[2 + tile * 3];
            const uint32_t count = table[3 + tile * 3];
            check(start == cursor && count >= 1 && count <= static_cast<uint32_t>(tiles->rows), "expert tile bounds");
            for (uint32_t offset = 0; offset < count; ++offset) {
                const uint32_t slot = sorted[start + offset];
                check(slot < seen.size() && !seen[slot] && expert[slot] == eid, "expert tile slot");
                seen[slot] = true;
            }
            cursor += count;
        }
        check(cursor == m * top_k, "every routed slot has one tile");
        check(bits_equal(fp8_expert_project_tiled(x, w, s, route, tiles, mx::float32),
                         fp8_expert_project_tiled(x, w, s, route, std::nullopt, mx::float32)),
              "M=1024 expert tiles are exact");
    }
    std::cout << "PASS M=1024 E=512 balanced and single-expert routes 0 ULP\n";
}

void matrix_expert_tails(bool nax) {
    constexpr int experts = 11;
    constexpr int top_k = 4;
    constexpr int m = 101;
    constexpr int k = 192;
    constexpr int n = 133;
    const auto ids = route_ids(m, top_k, experts);
    const auto tiles = pack_fp8_expert_tiles(ids, experts, 32);
    const auto scalar_tiles = pack_fp8_expert_tiles(ids, experts);
    check(tiles && scalar_tiles && scalar_tiles->rows == 8, "matrix and scalar tile schedules");
    mx::eval(tiles->table);
    const auto* table = tiles->table.data<uint32_t>();
    check(table[0] == 2 * experts && table[3] == 32 && table[6] > 0 && table[6] < 32,
          "expert schedule contains full and partial matrix tiles");

    const auto g = fp8({experts, n, k}, 27);
    const auto u = fp8({experts, n, k}, 28);
    const auto gs = scales({experts, 2, 2}, 29);
    const auto us = scales({experts, 2, 2}, 30);
    for (const auto& x : {bf16({m, k}, 31, 0.2f), bf16({m, top_k, k}, 32, 0.2f)}) {
        near(fp8_expert_project_matrix(x, g, gs, ids, *tiles, nullptr, nullptr, 0.0f, nax),
             fp8_expert_project_tiled(x, g, gs, ids, scalar_tiles, mx::bfloat16),
             0.004f, 0.009f, "matrix FP8 expert projection");
        for (const float limit : {0.0f, 4.0f}) {
            near(fp8_expert_project_matrix(x, g, gs, ids, *tiles, &u, &us, limit, nax),
                 fp8_expert_bank_gate_up_swiglu_metal(x, g, gs, u, us, ids, limit, scalar_tiles),
                 0.004f, 0.017f, "matrix FP8 gate and up");
        }
    }

    MoeLayerWeights bank;
    bank.gate_bank = ExpertBank3D::make_fp8_block(g, gs);
    bank.up_bank = ExpertBank3D::make_fp8_block(u, us);
    bank.down_bank = ExpertBank3D::make_fp8_block(fp8({experts, k, n}, 38), gs);
    const auto input = bf16({m, k}, 39, 0.2f);
    check(bits_equal(moe_expert_project(input, bank, ids, 4.0f, false),
                     moe_expert_project(input, bank, ids, 4.0f, true)),
          "unaligned down projection keeps the scalar reduction");
}

void nax_expert_16_rows() {
    constexpr int m = 41;
    constexpr int k = 192;
    constexpr int n = 128;
    constexpr int experts = 3;
    const auto ids = route_ids(m, 2, experts);
    const auto narrow = pack_fp8_expert_tiles(ids, experts, 16);
    const auto wide = pack_fp8_expert_tiles(ids, experts, 32);
    check(narrow && wide, "NAX expert tile schedules");
    const auto gate = fp8({experts, n, k}, 64);
    const auto up = fp8({experts, n, k}, 65);
    const auto scale = scales({experts, 1, 2}, 66);
    auto clean = bf16({m, k}, 67, 0.2f);
    auto x = mx::concatenate({rows(clean, 0, m - 1),
                              mx::full({1, k}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16)}, 0);
    mx::eval(x, gate, up, scale, narrow->table, wide->table);
    for (const bool fused : {false, true}) {
        const Array* u = fused ? &up : nullptr;
        const Array* us = fused ? &scale : nullptr;
        const auto ref = fp8_expert_project_matrix(x, gate, scale, ids, *wide, u, us, 4.0f, true);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned_buffers;
        {
            std::vector<Array> poison;
            for (int i = 0; i < 8; ++i) {
                poison.push_back(mx::full(ref.shape(), std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(poison);
            mx::synchronize();
            for (const auto& buffer : poison) poisoned_buffers.insert(buffer.data<void>());
        }
        const auto got = fp8_expert_project_matrix(x, gate, scale, ids, *narrow, u, us, 4.0f, true);
        mx::eval(got);
        check(poisoned_buffers.count(got.data<void>()) == 1, "BM=16 NAX must reuse a poisoned output buffer");
        check(bits_equal(ref, got), "BM=16 and BM=32 NAX must match at 0 ULP");
        check(mx::all(mx::isfinite(rows(got, 0, m - 1))).item<bool>(), "NAX tail poison stays in its row");
        check(mx::all(mx::isnan(rows(got, m - 1, m))).item<bool>(), "NAX tail poison is preserved");
    }
    std::cout << "PASS BM=16 NAX parity and NaN isolation\n";
}

void nax_expert_prefill_dispatch() {
    constexpr int experts = 512;
    constexpr int top_k = 8;
    constexpr int d = 128;
    MoeLayerWeights weights;
    const auto bank = [](uint32_t seed) {
        return ExpertBank3D::make_fp8_block(fp8({experts, d, d}, seed),
                                          scales({experts, 1, 1}, seed + 1));
    };
    weights.gate_bank = bank(68);
    weights.up_bank = bank(70);
    weights.down_bank = bank(72);
    const auto& g = weights.gate_bank;
    const auto& u = weights.up_bank;
    const auto& dwn = weights.down_bank;
    mx::eval(g.weight, g.scales, u.weight, u.scales, dwn.weight, dwn.scales);
    for (const int m : {256, 512, 768}) {
        const auto x = bf16({m, d}, 74, 0.25f);
        const auto ids = route_ids(m, top_k, experts);
        const auto tiles = pack_fp8_expert_tiles(ids, experts, 16);
        check(tiles.has_value(), "NAX prefill tile schedule");
        const auto act = fp8_expert_project_matrix(x, g.weight, g.scales, ids, *tiles,
                                                   &u.weight, &u.scales, 4.0f, true);
        const auto nax = fp8_expert_project_matrix(act, dwn.weight, dwn.scales, ids, *tiles,
                                                   nullptr, nullptr, 0.0f, true);
        const auto scalar = moe_expert_project(x, weights, ids, 4.0f, true);
        const auto dispatched = moe_expert_project(x, weights, ids, 4.0f, false);
        check(!bits_equal(scalar, nax), "prefill fixture must distinguish scalar and NAX routes");
        check(bits_equal(dispatched, m == 256 ? scalar : nax),
              "prefill must keep the scalar route at M=256 and dispatch BM=16 NAX at M=512/768");
    }
    std::cout << "PASS FP8 prefill scalar and BM=16 NAX dispatch\n";
}

void matrix_expert_clipping(bool nax) {
    constexpr int m = 8;
    constexpr int n = 65;
    constexpr int k = 64;
    const auto ids = mx::zeros({m, 1}, mx::uint32);
    const auto tiles = pack_fp8_expert_tiles(ids, 1, nax ? 32 : 8);
    check(tiles.has_value(), "matrix schedule for eight routes");
    const auto x = mx::ones({m, k}, mx::bfloat16);
    const auto w = mx::full({1, n, k}, uint8_t{0x38}, mx::uint8);
    const auto s = mx::full({1, 1, 1}, 0.125f);
    for (const auto& [limit, expected] : {std::pair{0.0f, 64.0f}, {4.0f, 16.0f}}) {
        const auto y = fp8_expert_project_matrix(x, w, s, ids, *tiles, &w, &s, limit, nax);
        check(bits_equal(y, mx::full({m, 1, n}, expected, mx::bfloat16)), "matrix ClipSwiGLU");
    }
    std::cout << "PASS matrix ClipSwiGLU saturated gate and up\n";
}

void exact_routed_mlp() {
    constexpr int experts = 3;
    constexpr int k = 128;
    const auto s = scales({experts, 1, 1}, 33);
    const auto x = bf16({8, k}, 34, 0.2f);
    const auto ids = route_ids(8, experts, experts);
    MoeLayerWeights w;
    w.gate_bank = ExpertBank3D::make_fp8_block(fp8({experts, k, k}, 35), s);
    w.up_bank = ExpertBank3D::make_fp8_block(fp8({experts, k, k}, 36), s);
    w.down_bank = ExpertBank3D::make_fp8_block(fp8({experts, k, k}, 37), s);
    for (int m = 1; m <= 8; ++m) {
        const auto input = rows(x, 0, m);
        const auto routes = rows(ids, 0, m);
        const auto act = clip_swiglu(expert_bank_project(input, w.gate_bank, routes),
                                     expert_bank_project(input, w.up_bank, routes), 4.0f);
        const auto ref = expert_bank_project(act, w.down_bank, routes);
        check(bits_equal(moe_expert_project(input, w, routes, 4.0f, true), ref),
              "exact routed MLP matches separate projections");
        if (m < 8) {
            check(bits_equal(moe_expert_project(input, w, routes, 4.0f, false), ref),
                  "sparse routed MLP stays exact");
        }
    }
    std::cout << "PASS routed MLP M=1..8 0 ULP\n";
}

void prefill_model_shapes() {
    constexpr int experts = 16;
    constexpr int top_k = 8;
    for (const auto& [m, d, inter] : {std::tuple{256, 2560, 768}, {1024, 4096, 1280}}) {
        const auto broadcast_bank = [](int n, int k) {
            auto w = mx::full({experts, n, k}, uint8_t{0x38}, mx::uint8);
            auto s = mx::full({experts, n / 128, k / 128}, 1.0f / static_cast<float>(k));
            return ExpertBank3D::make_fp8_block(w, s);
        };
        auto x = mx::full({m, d}, 0.125f, mx::bfloat16);
        auto ids = route_ids(m, top_k, experts);
        MoeLayerWeights w;
        w.gate_bank = broadcast_bank(inter, d);
        w.up_bank = w.gate_bank;
        w.down_bank = broadcast_bank(d, inter);
        mx::eval(x, ids, w.gate_bank.weight, w.gate_bank.scales, w.down_bank.weight, w.down_bank.scales);
        mx::synchronize();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        Array y = moe_expert_project(x, w, ids, 4.0f, false);
        mx::eval(y);
        mx::synchronize();
        const auto peak = mx::get_peak_memory() - active;
        std::cout << "M=" << m << " E=" << experts << " D=" << d << " inter=" << inter
                  << " input active bytes=" << active << " routed extra peak bytes=" << peak
                  << " cache bytes=" << mx::get_cache_memory() << "\n";
        check(peak <= y.nbytes() + size_t(m) * top_k * inter * 2 + 1024 * 1024, "routed prefill memory budget");
        const float v = 0.125f;
        const float expected = v * v / (1.0f + std::exp(-v));
        near(y, mx::full({m, top_k, d}, expected), 0.0003f, 0.0f, "model-shape routed prefill");
        near(y, moe_expert_project(x, w, ids, 4.0f, true),
             0.0003f, 0.0f, "model-shape matrix versus scalar routed prefill");
    }
}

void widen_16_row_exact_parity_isolation_and_poison() {
    // n_out = 1028 triggers SG = 8 (>= 8 * 128) with a partial tail simdgroup.
    constexpr int n_out = 1028;
    constexpr int n_out_p3 = 384;
    constexpr int k_vec = 256;
    constexpr int k_odd = 130;
    const auto w_fp8 = fp8({n_out, k_vec}, 701);
    const auto s_fp8 = scales({(n_out + 127) / 128, k_vec / 128}, 702);
    const auto w_fp8_p3 = fp8({3 * n_out_p3, k_vec}, 703);
    const auto s_fp8_p3 = scales({(3 * n_out_p3) / 128, k_vec / 128}, 704);
    const auto w_fp8_odd = fp8({n_out, k_odd}, 705);
    const auto s_fp8_odd = scales({(n_out + 127) / 128, (k_odd + 127) / 128}, 706);
    const auto w_bf16 = bf16({n_out, k_vec}, 707, 0.4f);
    const auto w_f32 = f32({n_out, k_vec}, 708, 0.4f);
    const auto w_bf16_odd = bf16({n_out, k_odd}, 709, 0.4f);
    const auto lw_dense = LinearWeight::make_dense(w_bf16);
    mx::eval(w_fp8, s_fp8, w_fp8_p3, s_fp8_p3, w_fp8_odd, s_fp8_odd, w_bf16, w_f32, w_bf16_odd);

    const auto x_big = bf16({22, k_vec}, 710, 0.8f);
    const auto x_odd_big = bf16({22, k_odd}, 711, 0.8f);
    mx::eval(x_big, x_odd_big);

    // Exact 0-ULP parity across M = 1 to 9, 12, 15, 16, 17 against M = 1 baseline.
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17}) {
        const auto xm = rows(x_big, 0, m);
        const auto xm_odd = rows(x_odd_big, 0, m);
        const auto y_fp8 = fp8_block_linear_metal(xm, w_fp8, s_fp8, mx::bfloat16);
        const auto y_fp8_p3 = fp8_block_linear_metal(xm, w_fp8_p3, s_fp8_p3, mx::bfloat16, 3);
        const auto [ys0, ys1] = fp8_block_split2_metal(xm, w_fp8, s_fp8, 512);
        const auto y_fp8_odd = fp8_block_linear_metal(xm_odd, w_fp8_odd, s_fp8_odd, mx::bfloat16);
        const auto y_dn_bf16 = dense_linear_exact_metal(xm, w_bf16, mx::float32);
        const auto y_dn_f32 = dense_linear_exact_metal(xm, w_f32, mx::float32);
        const auto y_dn_odd = dense_linear_exact_metal(xm_odd, w_bf16_odd, mx::float32);
        const auto y_lin_exact = linear_project(xm, lw_dense, true, mx::float32);
        mx::eval(y_fp8, y_fp8_p3, ys0, ys1, y_fp8_odd, y_dn_bf16, y_dn_f32, y_dn_odd, y_lin_exact);

        for (int r = 0; r < m; ++r) {
            const auto xr = rows(x_big, r, r + 1);
            const auto xro = rows(x_odd_big, r, r + 1);
            check(bits_equal(rows(y_fp8, r, r + 1),
                             fp8_block_linear_metal(xr, w_fp8, s_fp8, mx::bfloat16)),
                  "fp8_block_linear_metal 16-row parity");
            const auto r_p3 = fp8_block_linear_metal(xr, w_fp8_p3, s_fp8_p3, mx::bfloat16, 3);
            for (int p = 0; p < 3; ++p) {
                const auto got_p = mx::squeeze(mx::slice(y_fp8_p3, {p, r, 0}, {p + 1, r + 1, n_out_p3}), 0);
                const auto ref_p = mx::squeeze(mx::slice(r_p3, {p, 0, 0}, {p + 1, 1, n_out_p3}), 0);
                check(bits_equal(got_p, ref_p), "fp8_block_linear_metal packed 16-row parity");
            }
            const auto [rs0, rs1] = fp8_block_split2_metal(xr, w_fp8, s_fp8, 512);
            check(bits_equal(rows(ys0, r, r + 1), rs0) && bits_equal(rows(ys1, r, r + 1), rs1),
                  "fp8_block_split2_metal 16-row parity");
            check(bits_equal(rows(y_fp8_odd, r, r + 1),
                             fp8_block_linear_metal(xro, w_fp8_odd, s_fp8_odd, mx::bfloat16)),
                  "fp8_block_linear_metal scalar 16-row parity");
            const auto ref_dn = dense_linear_exact_metal(xr, w_bf16, mx::float32);
            check(bits_equal(rows(y_dn_bf16, r, r + 1), ref_dn),
                  "dense_linear_exact_metal bf16 16-row parity");
            check(bits_equal(rows(y_lin_exact, r, r + 1), ref_dn),
                  "linear_project exact dense 16-row parity");
            check(bits_equal(rows(y_dn_f32, r, r + 1),
                             dense_linear_exact_metal(xr, w_f32, mx::float32)),
                  "dense_linear_exact_metal f32 16-row parity");
            check(bits_equal(rows(y_dn_odd, r, r + 1),
                             dense_linear_exact_metal(xro, w_bf16_odd, mx::float32)),
                  "dense_linear_exact_metal scalar 16-row parity");
        }
    }

    // Unevaluated lazy mx::slice input parity at M = 12 and M = 17.
    for (int m : {12, 17}) {
        const auto lazy_x = mx::slice(x_big, {3, 0}, {3 + m, k_vec});
        check(!lazy_x.is_available(), "lazy slice must remain unevaluated before kernel call");
        const auto got_fp8 = fp8_block_linear_metal(lazy_x, w_fp8, s_fp8, mx::bfloat16);
        const auto [got_s0, got_s1] = fp8_block_split2_metal(lazy_x, w_fp8, s_fp8, 512);
        const auto got_dn = dense_linear_exact_metal(lazy_x, w_bf16, mx::float32);
        mx::eval(got_fp8, got_s0, got_s1, got_dn);
        for (int r = 0; r < m; ++r) {
            const auto xr = rows(x_big, 3 + r, 4 + r);
            check(bits_equal(rows(got_fp8, r, r + 1),
                             fp8_block_linear_metal(xr, w_fp8, s_fp8, mx::bfloat16)),
                  "fp8 lazy slice parity");
            const auto [rs0, rs1] = fp8_block_split2_metal(xr, w_fp8, s_fp8, 512);
            check(bits_equal(rows(got_s0, r, r + 1), rs0) && bits_equal(rows(got_s1, r, r + 1), rs1),
                  "fp8 split2 lazy slice parity");
            check(bits_equal(rows(got_dn, r, r + 1),
                             dense_linear_exact_metal(xr, w_bf16, mx::float32)),
                  "dense exact lazy slice parity");
        }
    }

    // IEEE extreme values and qNaN single-row isolation at M = 12, 15, and 18.
    const float qnan = std::bit_cast<float>(0x7fc01234u);
    const float pos_inf = std::bit_cast<float>(0x7f800000u);
    const float neg_inf = std::bit_cast<float>(0xff800000u);
    const float bf16_max = std::bit_cast<float>(0x7f7f0000u);
    const float subnorm = std::bit_cast<float>(0x00010000u);
    const std::array<float, 7> extremes{0.0f, -0.0f, pos_inf, neg_inf, qnan, subnorm, bf16_max};
    for (int m : {12, 15, 18}) {
        std::vector<uint16_t> base_u16(static_cast<size_t>(m) * k_vec);
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < k_vec; ++k) {
                const float v = (r < static_cast<int>(extremes.size()) && k < 8)
                    ? extremes[static_cast<size_t>(r)]
                    : 0.125f * static_cast<float>((r + k) % 7 - 3);
                base_u16[static_cast<size_t>(r) * k_vec + k] =
                    static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
            }
        }
        const auto x_ext = mx::view(Array(base_u16.data(), {m, k_vec}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        check(x_ext.data<uint16_t>()[static_cast<size_t>(5) * k_vec] == 0x0001u,
              "BF16 subnormal input must remain non-zero");
        const auto y_fp8_ext = fp8_block_linear_metal(x_ext, w_fp8, s_fp8, mx::bfloat16);
        const auto y_dn_ext = dense_linear_exact_metal(x_ext, w_bf16, mx::float32);
        mx::eval(y_fp8_ext, y_dn_ext);
        for (int r = 0; r < m; ++r) {
            const auto xr = rows(x_ext, r, r + 1);
            check(bits_equal(rows(y_fp8_ext, r, r + 1),
                             fp8_block_linear_metal(xr, w_fp8, s_fp8, mx::bfloat16)),
                  "fp8 extreme row parity");
            check(bits_equal(rows(y_dn_ext, r, r + 1),
                             dense_linear_exact_metal(xr, w_bf16, mx::float32)),
                  "dense exact extreme row parity");
        }

        // Inject qNaN into middle row and last row (read by clamped tail lanes at M = 18).
        for (int poison_row : {5, m - 1}) {
            std::vector<float> clean_v(static_cast<size_t>(m) * k_vec, 0.25f);
            for (size_t i = 0; i < clean_v.size(); ++i) {
                clean_v[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 11) - 5);
            }
            std::vector<float> poisoned_v = clean_v;
            for (int k = 0; k < k_vec; ++k) {
                poisoned_v[static_cast<size_t>(poison_row) * k_vec + k] = qnan;
            }
            const auto xc = mx::astype(Array(clean_v.data(), {m, k_vec}, mx::float32), mx::bfloat16);
            const auto xp = mx::astype(Array(poisoned_v.data(), {m, k_vec}, mx::float32), mx::bfloat16);
            const auto fc = fp8_block_linear_metal(xc, w_fp8, s_fp8, mx::bfloat16);
            const auto fp = fp8_block_linear_metal(xp, w_fp8, s_fp8, mx::bfloat16);
            const auto dc = dense_linear_exact_metal(xc, w_bf16, mx::float32);
            const auto dp = dense_linear_exact_metal(xp, w_bf16, mx::float32);
            const auto fp_poison = mx::astype(rows(fp, poison_row, poison_row + 1), mx::float32);
            const auto dp_poison = rows(dp, poison_row, poison_row + 1);
            mx::eval(fc, fp, dc, dp, fp_poison, dp_poison);
            for (int c = 0; c < n_out; ++c) {
                check(std::isnan(fp_poison.data<float>()[c]), "fp8 poison row must produce NaN");
                check(std::isnan(dp_poison.data<float>()[c]), "dense exact poison row must produce NaN");
            }
            for (int r = 0; r < m; ++r) {
                if (r == poison_row) continue;
                check(bits_equal(rows(fc, r, r + 1), rows(fp, r, r + 1)),
                      "fp8 qNaN row injection must not contaminate other rows");
                check(bits_equal(rows(dc, r, r + 1), rows(dp, r, r + 1)),
                      "dense exact qNaN row injection must not contaminate other rows");
            }
        }
    }

    // Real qNaN buffer pool poisoning reuse for M = 15 and M = 17.
    for (int m : {15, 17}) {
        const auto xm = mx::contiguous(rows(x_big, 0, m));
        mx::eval(xm);
        std::vector<Array> ref_fp8_rows, ref_dn_rows;
        for (int r = 0; r < m; ++r) {
            const auto xr = rows(xm, r, r + 1);
            ref_fp8_rows.push_back(fp8_block_linear_metal(xr, w_fp8, s_fp8, mx::bfloat16));
            ref_dn_rows.push_back(dense_linear_exact_metal(xr, w_bf16, mx::float32));
        }
        const auto ref_fp8 = mx::concatenate(ref_fp8_rows, 0);
        const auto ref_dn = mx::concatenate(ref_dn_rows, 0);
        mx::eval(ref_fp8, ref_dn);

        // Poison BF16 output buffer for fp8_block_linear_metal.
        mx::synchronize();
        mx::clear_cache();
        const void* poisoned_bf16 = nullptr;
        {
            const std::vector<uint16_t> qnan_u16(static_cast<size_t>(m) * n_out, 0x7fc1u);
            const auto buf = mx::view(Array(qnan_u16.data(), {m, n_out}, mx::uint16), mx::bfloat16);
            mx::eval(buf);
            mx::synchronize();
            poisoned_bf16 = static_cast<const void*>(buf.data<uint16_t>());
        }
        const auto got_fp8 = fp8_block_linear_metal(xm, w_fp8, s_fp8, mx::bfloat16);
        mx::eval(got_fp8);
        mx::synchronize();
        check(static_cast<const void*>(got_fp8.data<uint16_t>()) == poisoned_bf16,
              "fp8_block_linear_metal reuses qNaN-poisoned output buffer");
        check(bits_equal(got_fp8, ref_fp8), "fp8_block_linear_metal overwrites poisoned output at 0 ULP");

        // Poison F32 output buffer for dense_linear_exact_metal.
        mx::synchronize();
        mx::clear_cache();
        const void* poisoned_f32 = nullptr;
        {
            const std::vector<uint32_t> qnan_u32(static_cast<size_t>(m) * n_out, 0x7fc01234u);
            const auto buf = mx::view(Array(qnan_u32.data(), {m, n_out}, mx::uint32), mx::float32);
            mx::eval(buf);
            mx::synchronize();
            poisoned_f32 = static_cast<const void*>(buf.data<float>());
        }
        const auto got_dn = dense_linear_exact_metal(xm, w_bf16, mx::float32);
        mx::eval(got_dn);
        mx::synchronize();
        check(static_cast<const void*>(got_dn.data<float>()) == poisoned_f32,
              "dense_linear_exact_metal reuses qNaN-poisoned output buffer");
        check(bits_equal(got_dn, ref_dn), "dense_linear_exact_metal overwrites poisoned output at 0 ULP");
    }

    std::cout << "PASS 16-row exact fp8 and dense parity, isolation, lazy slice, and qNaN pool poison\n";
}

struct ScopedEnv {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(std::string key, const char* value) : name(std::move(key)) {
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

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedDefaultDevice {
    mx::Device prev;
    explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~ScopedDefaultDevice() { mx::set_default_device(prev); }
};

void test_fp8_linear_two_row_guards() {
    constexpr int n_out = 131;
    constexpr int k_vec = 512;
    const auto w_fp8 = fp8({n_out, k_vec}, 9101);
    const auto s_fp8 = scales({(n_out + 127) / 128, k_vec / 128}, 9102);
    mx::eval(w_fp8, s_fp8);

    // Pure finite extreme rows (zero NaN) and isolated qNaN row across N=131 and M=1..9,16.
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16}) {
        std::vector<uint16_t> fin_u16(static_cast<size_t>(m) * k_vec);
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < k_vec; ++c) {
                if (r == 0 && c < 4) {
                    fin_u16[static_cast<size_t>(r) * k_vec + c] = (c & 1) ? 0x8000u : 0x0001u;
                } else if (r == 0 && c < 8) {
                    fin_u16[static_cast<size_t>(r) * k_vec + c] = (c & 1) ? 0x4200u : 0xc200u;
                } else {
                    const float v = 0.0625f * static_cast<float>((r * 7 + c) % 9 - 4);
                    fin_u16[static_cast<size_t>(r) * k_vec + c] =
                        static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
                }
            }
        }
        const auto x_fin = mx::view(Array(fin_u16.data(), {m, k_vec}, mx::uint16), mx::bfloat16);
        mx::eval(x_fin);

        Array got_fin(0.0f);
        Array ref_fin(0.0f);
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
            const uint64_t before = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
            got_fin = fp8_block_linear_metal(x_fin, w_fp8, s_fp8, mx::bfloat16);
            mx::eval(got_fin);
            const uint64_t after = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
            if (m <= 8) {
                check(after == before + 1u, "fp8 two-row must hit for M <= 8");
            } else {
                check(after == before, "fp8 two-row must not hit for M > 8");
            }
        }
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
            const uint64_t before = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
            ref_fin = fp8_block_linear_metal(x_fin, w_fp8, s_fp8, mx::bfloat16);
            mx::eval(ref_fin);
            const uint64_t after = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
            check(after == before, "fp8 two-row env=0 must record zero hits");
        }
        const auto got_f32 = mx::astype(got_fin, mx::float32);
        mx::eval(got_f32);
        for (size_t i = 0; i < got_f32.size(); ++i) {
            check(std::isfinite(got_f32.data<float>()[i]),
                  "fp8 two-row finite extreme output must contain zero NaN");
        }
        check(bits_equal(got_fin, ref_fin), "fp8 two-row finite extreme 0-ULP mismatch");

        if (m >= 2) {
            auto nan_u16 = fin_u16;
            const int poison_row = m - 1;
            nan_u16[static_cast<size_t>(poison_row) * k_vec + 13] = 0x7fc1u;
            const auto x_nan = mx::view(Array(nan_u16.data(), {m, k_vec}, mx::uint16), mx::bfloat16);
            mx::eval(x_nan);
            Array got_nan(0.0f);
            Array ref_nan(0.0f);
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
                got_nan = fp8_block_linear_metal(x_nan, w_fp8, s_fp8, mx::bfloat16);
                mx::eval(got_nan);
            }
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
                ref_nan = fp8_block_linear_metal(x_nan, w_fp8, s_fp8, mx::bfloat16);
                mx::eval(ref_nan);
            }
            check(bits_equal(got_nan, ref_nan), "fp8 two-row isolated qNaN 0-ULP mismatch");
            const auto nan_row_f32 = mx::astype(rows(got_nan, poison_row, poison_row + 1), mx::float32);
            mx::eval(nan_row_f32);
            for (int col = 0; col < n_out; ++col) {
                check(std::isnan(nan_row_f32.data<float>()[col]),
                      "fp8 two-row isolated qNaN row must produce NaN");
            }
            check(bits_equal(rows(got_nan, 0, poison_row), rows(got_fin, 0, poison_row)),
                  "fp8 two-row qNaN must not pollute clean rows");
        }
    }

    // Cross-width M=1 vs M=2 FP32 parity at K=4, N=129 including sub-ULP rounding counterexample.
    {
        constexpr int n_k4 = 129;
        constexpr int k_k4 = 4;
        std::vector<uint8_t> w_u8(static_cast<size_t>(n_k4) * k_k4, 0x38u);
        for (size_t i = 0; i < w_u8.size(); ++i) {
            if (i >= static_cast<size_t>(k_k4)) {
                w_u8[i] = static_cast<uint8_t>((i * 29u + 7u) % 0x7eu);
            }
        }
        std::vector<float> s_f32(static_cast<size_t>((n_k4 + 127) / 128), 1.50390625f);
        const Array w_k4(w_u8.data(), {n_k4, k_k4}, mx::uint8);
        const Array s_k4(s_f32.data(), {(n_k4 + 127) / 128, 1}, mx::float32);
        const float x_vals[8] = {
            1.0f, std::ldexp(1.0f, -24), 0.0f, 0.0f,
            0.25f, -0.5f, 0.75f, -0.125f,
        };
        const Array x_m1(x_vals, {1, k_k4}, mx::float32);
        const Array x_m2(x_vals, {2, k_k4}, mx::float32);
        mx::eval(w_k4, s_k4, x_m1, x_m2);

        ScopedEnv env1("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
        const auto y_m1 = fp8_block_linear_metal(x_m1, w_k4, s_k4, mx::float32);
        const auto y_m2 = fp8_block_linear_metal(x_m2, w_k4, s_k4, mx::float32);
        mx::eval(y_m1, y_m2);
        check(bits_equal(y_m1, rows(y_m2, 0, 1)),
              "fp8 K=4 N=129 M=1 vs M=2 row 0 must match at 0 ULP");
        {
            ScopedEnv env0("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
            const auto ref_m1 = fp8_block_linear_metal(x_m1, w_k4, s_k4, mx::float32);
            const auto ref_m2 = fp8_block_linear_metal(x_m2, w_k4, s_k4, mx::float32);
            mx::eval(ref_m1, ref_m2);
            check(bits_equal(y_m1, ref_m1) && bits_equal(y_m2, ref_m2),
                  "fp8 K=4 N=129 env=1 vs env=0 must match at 0 ULP");
        }
    }

    // Constant address-space small inputs (x.size() < 8 and w_u8.size() < 8) and n_out == 1 guard.
    {
        struct SmallCase {
            int m;
            int k;
            int n;
            bool expect_hit;
        };
        for (const SmallCase tc : {SmallCase{1, 4, 2, true}, {2, 3, 2, true}, {4, 4, 1, false}}) {
            const auto xs = bf16({tc.m, tc.k}, 9200u + static_cast<uint32_t>(tc.m * 17 + tc.k), 0.5f);
            const auto ws = fp8({tc.n, tc.k}, 9300u + static_cast<uint32_t>(tc.n * 19 + tc.k));
            const auto ss = scales({1, 1}, 9400u + static_cast<uint32_t>(tc.k));
            mx::eval(xs, ws, ss);
            Array got(0.0f);
            Array ref(0.0f);
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
                const uint64_t before = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
                got = fp8_block_linear_metal(xs, ws, ss, mx::bfloat16);
                mx::eval(got);
                const uint64_t after = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
                check(after == before + (tc.expect_hit ? 1u : 0u),
                      "fp8 constant-space small case hit count mismatch");
            }
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
                const uint64_t before = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
                ref = fp8_block_linear_metal(xs, ws, ss, mx::bfloat16);
                mx::eval(ref);
                const uint64_t after = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
                check(after == before, "fp8 constant-space small case env=0 must record zero hits");
            }
            check(bits_equal(got, ref), "fp8 constant-space small case 0-ULP mismatch");
        }
    }

    // Extended parity: VECTOR=false (K=130), FULL_BLOCKS=false (K=132), SG=8 (N=1027),
    // F32 input, packed parts=3, and fp8_block_split2_metal.
    {
        for (const auto [m, n_ext, k_ext, use_f32] : {std::tuple{4, 131, 130, false},
                                                       std::tuple{4, 131, 132, false},
                                                       std::tuple{4, 1027, 256, false},
                                                       std::tuple{4, 131, 256, true}}) {
            const auto x_ext = use_f32 ? f32({m, k_ext}, 9500u + static_cast<uint32_t>(k_ext), 0.5f)
                                       : bf16({m, k_ext}, 9500u + static_cast<uint32_t>(k_ext), 0.5f);
            const auto w_ext = fp8({n_ext, k_ext}, 9600u + static_cast<uint32_t>(n_ext));
            const auto s_ext = scales({(n_ext + 127) / 128, (k_ext + 127) / 128},
                                      9700u + static_cast<uint32_t>(k_ext));
            mx::eval(x_ext, w_ext, s_ext);
            Array got(0.0f);
            Array ref(0.0f);
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
                got = fp8_block_linear_metal(x_ext, w_ext, s_ext, mx::bfloat16);
                mx::eval(got);
            }
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
                ref = fp8_block_linear_metal(x_ext, w_ext, s_ext, mx::bfloat16);
                mx::eval(ref);
            }
            check(bits_equal(got, ref), "fp8 extended two-row parity 0-ULP mismatch");
        }

        // Packed parts=3 and split2 parity at M=4.
        constexpr int m_pk = 4;
        constexpr int k_pk = 256;
        const auto x_pk = bf16({m_pk, k_pk}, 9801, 0.5f);
        const auto w_p3 = fp8({3 * 128, k_pk}, 9802);
        const auto s_p3 = scales({3, k_pk / 128}, 9803);
        const auto w_sp = fp8({259, k_pk}, 9804);
        const auto s_sp = scales({3, k_pk / 128}, 9805);
        mx::eval(x_pk, w_p3, s_p3, w_sp, s_sp);
        Array got_p3(0.0f);
        Array ref_p3(0.0f);
        Array got_s0(0.0f);
        Array got_s1(0.0f);
        Array ref_s0(0.0f);
        Array ref_s1(0.0f);
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
            got_p3 = fp8_block_linear_metal(x_pk, w_p3, s_p3, mx::bfloat16, 3);
            auto sp = fp8_block_split2_metal(x_pk, w_sp, s_sp, 128);
            got_s0 = sp[0];
            got_s1 = sp[1];
            mx::eval(got_p3, got_s0, got_s1);
        }
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
            ref_p3 = fp8_block_linear_metal(x_pk, w_p3, s_p3, mx::bfloat16, 3);
            auto sp = fp8_block_split2_metal(x_pk, w_sp, s_sp, 128);
            ref_s0 = sp[0];
            ref_s1 = sp[1];
            mx::eval(ref_p3, ref_s0, ref_s1);
        }
        check(bits_equal(got_p3, ref_p3), "fp8 packed parts=3 two-row 0-ULP mismatch");
        check(bits_equal(got_s0, ref_s0) && bits_equal(got_s1, ref_s1),
              "fp8 split2 two-row 0-ULP mismatch");
    }

    // 1D offset slice with 2-byte alignment (ptr % 8 == 2) and row_contiguous == true.
    {
        constexpr int m = 6;
        const auto flat = bf16({1 + m * k_vec}, 9105, 0.5f);
        const auto x_off = mx::reshape(mx::slice(flat, {1}, {1 + m * k_vec}), {m, k_vec});
        mx::eval(x_off);
        check(x_off.flags().row_contiguous &&
                  (reinterpret_cast<uintptr_t>(x_off.data<void>()) % 8u) == 2u,
              "fp8 two-row offset slice must be row_contiguous with ptr % 8 == 2");
        Array got_off(0.0f);
        Array ref_off(0.0f);
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
            got_off = fp8_block_linear_metal(x_off, w_fp8, s_fp8, mx::bfloat16);
            mx::eval(got_off);
        }
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
            ref_off = fp8_block_linear_metal(x_off, w_fp8, s_fp8, mx::bfloat16);
            mx::eval(ref_off);
        }
        check(bits_equal(got_off, ref_off), "fp8 two-row offset slice 0-ULP mismatch");
    }

    // Eight-block qNaN buffer pool poisoning reuse verification.
    {
        constexpr int m = 6;
        const auto x_pool = bf16({m, k_vec}, 9106, 0.5f);
        Array ref_pool(0.0f);
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
            ref_pool = fp8_block_linear_metal(x_pool, w_fp8, s_fp8, mx::bfloat16);
            mx::eval(x_pool, ref_pool);
        }
        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poison_ptrs;
        {
            std::vector<Array> pool;
            const std::vector<uint16_t> qnan_u16(static_cast<size_t>(m) * n_out, 0x7fc1u);
            for (int i = 0; i < 8; ++i) {
                pool.push_back(mx::view(Array(qnan_u16.data(), {m, n_out}, mx::uint16), mx::bfloat16));
            }
            mx::eval(pool);
            mx::synchronize();
            for (const auto& a : pool) poison_ptrs.insert(a.data<void>());
        }
        ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
        const auto got_pool = fp8_block_linear_metal(x_pool, w_fp8, s_fp8, mx::bfloat16);
        mx::eval(got_pool);
        mx::synchronize();
        check(poison_ptrs.count(got_pool.data<void>()) == 1u,
              "fp8 two-row must reuse qNaN poisoned output pool buffer");
        check(bits_equal(got_pool, ref_pool), "fp8 two-row qNaN pool reuse 0-ULP mismatch");
    }

    // Fresh unevaluated lazy strided and negative-stride slices from independent factories.
    {
        constexpr int m = 6;
        const auto wide = bf16({m, 2 * k_vec}, 9107, 0.5f);
        mx::eval(wide);
        auto make_strided = [&]() { return mx::slice(wide, {0, 0}, {m, 2 * k_vec}, {1, 2}); };
        auto make_neg = [&]() {
            return mx::slice(wide, {m - 1, 2 * k_vec - 1}, {-m - 1, -2 * k_vec - 1}, {-1, -2});
        };
        for (const bool neg : {false, true}) {
            const auto cand_x = neg ? make_neg() : make_strided();
            check(!cand_x.is_available() && cand_x.status() == Array::unscheduled &&
                      cand_x.shape(0) == m && cand_x.shape(1) == k_vec,
                  "fp8 two-row lazy slice must be unscheduled with expected shape before dispatch");
            Array got_lazy(0.0f);
            Array ref_lazy(0.0f);
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
                got_lazy = fp8_block_linear_metal(cand_x, w_fp8, s_fp8, mx::bfloat16);
                mx::eval(got_lazy);
            }
            const auto ref_x = mx::contiguous(neg ? make_neg() : make_strided());
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "0");
                ref_lazy = fp8_block_linear_metal(ref_x, w_fp8, s_fp8, mx::bfloat16);
                mx::eval(ref_lazy);
            }
            check(bits_equal(got_lazy, ref_lazy), "fp8 two-row lazy slice 0-ULP mismatch");
        }
    }

    // Single-factor CPU default device negative test must record zero hits.
    {
        constexpr int m = 4;
        const auto x_cpu = bf16({m, k_vec}, 9108, 0.5f);
        mx::eval(x_cpu);
        ScopedEnv env("VESPERFORGE_BAILING_FP8_TWO_ROW", "1");
        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        const uint64_t before = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
        const auto out = fp8_block_linear_metal(x_cpu, w_fp8, s_fp8, mx::bfloat16);
        mx::eval(out);
        const uint64_t after = fp8_linear_two_row_hits.load(std::memory_order_relaxed);
        check(after == before, "fp8 two-row CPU default device must record zero hits");
    }

    std::cout << "PASS fp8 linear two-row 0-ULP guards\n";
}

void test_fp8_expert_small_tiles_guards() {
    constexpr int experts = 512;
    constexpr int top_k = 8;
    constexpr int k_dim = 256;
    constexpr int n_dim = 128;

    // 1. 1D offset == 4u (both BF16 x and uint32 expert_ids) + mx::eval + hit counter +1 + ENV=0 parity.
    {
        const auto g = fp8({experts, n_dim, k_dim}, 9901);
        const auto u = fp8({experts, n_dim, k_dim}, 9902);
        const auto d = fp8({experts, k_dim, n_dim}, 9903);
        const auto gs = scales({experts, 1, k_dim / 128}, 9904, 0.01f);
        const auto us = scales({experts, 1, k_dim / 128}, 9905, 0.01f);
        const auto ds = scales({experts, k_dim / 128, 1}, 9906, 0.01f);
        mx::eval(g, u, d, gs, us, ds);

        MoeLayerWeights w;
        w.gate_bank = ExpertBank3D::make_fp8_block(g, gs);
        w.up_bank = ExpertBank3D::make_fp8_block(u, us);
        w.down_bank = ExpertBank3D::make_fp8_block(d, ds);

        for (int m : {2, 3, 8, 40}) {
            const int routes = m * top_k;
            const auto flat_x = bf16({2 + m * k_dim}, 9910u + static_cast<uint32_t>(m), 0.5f);
            const auto x_off = mx::reshape(mx::slice(flat_x, {2}, {2 + m * k_dim}), {m, k_dim});
            std::vector<uint32_t> flat_id_vec(static_cast<size_t>(1 + routes));
            flat_id_vec[0] = 999u;
            for (int i = 0; i < routes; ++i) {
                flat_id_vec[static_cast<size_t>(1 + i)] = static_cast<uint32_t>((i * 13 + 5) % 24);
            }
            const Array flat_ids(flat_id_vec.data(), {1 + routes}, mx::uint32);
            const auto ids_off = mx::reshape(mx::slice(flat_ids, {1}, {1 + routes}), {m, top_k});
            mx::eval(x_off, ids_off);
            check(x_off.flags().row_contiguous && x_off.offset() == 4u,
                  "fp8 small tiles x offset view must be row_contiguous with offset == 4u");
            check(ids_off.flags().row_contiguous && ids_off.offset() == 4u,
                  "fp8 small tiles ids offset view must be row_contiguous with offset == 4u");

            Array got_proj(0.0f), ref_proj(0.0f);
            Array got_moe(0.0f), ref_moe(0.0f);
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "1");
                const uint64_t b0 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                got_proj = fp8_expert_bank_project_metal(x_off, g, gs, ids_off, mx::bfloat16);
                mx::eval(got_proj);
                const uint64_t a0 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                check(a0 == b0 + 1u, "fp8 small tiles must record +1 hit on expert project");

                const uint64_t b1 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                got_moe = moe_expert_project(x_off, w, ids_off, 4.0f, true);
                mx::eval(got_moe);
                const uint64_t a1 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                check(a1 == b1 + 1u, "fp8 small tiles must record +1 hit on moe_expert_project");
            }
            {
                ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "0");
                const uint64_t b0 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                ref_proj = fp8_expert_bank_project_metal(x_off, g, gs, ids_off, mx::bfloat16);
                ref_moe = moe_expert_project(x_off, w, ids_off, 4.0f, true);
                mx::eval(ref_proj, ref_moe);
                const uint64_t a0 = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
                check(a0 == b0, "fp8 small tiles env=0 must record zero hits");
            }
            check(bits_equal(got_proj, ref_proj), "fp8 small tiles offset view project 0-ULP mismatch");
            check(bits_equal(got_moe, ref_moe), "fp8 small tiles offset view moe 0-ULP mismatch");
        }
    }

    // 2. Out-of-bounds / negative eid, all-same, all-distinct, and interleaved expert order preservation.
    {
        ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "1");

        // All-same expert: 64 routes all targeting expert 7 -> exact 16 tiles of 4, slots 0..63 in order.
        {
            const auto same_ids = mx::full({8, 8}, uint32_t{7u}, mx::uint32);
            const auto tiles = pack_fp8_expert_tiles(same_ids, experts);
            check(tiles.has_value() && tiles->rows == 4, "all-same 64 routes must pack with 4-row tiles");
            mx::eval(tiles->table, tiles->sorted_slots);
            const auto* tbl = tiles->table.data<uint32_t>();
            const auto* srt = tiles->sorted_slots.data<uint32_t>();
            check(tbl[0] == 16u, "all-same 64 routes must produce exact 16 tiles");
            for (uint32_t t = 0; t < 16u; ++t) {
                check(tbl[1 + 3 * t] == 7u && tbl[2 + 3 * t] == t * 4u && tbl[3 + 3 * t] == 4u,
                      "all-same tile descriptor mismatch");
            }
            for (uint32_t s = 0; s < 64u; ++s) {
                check(srt[s] == s, "all-same sorted slots must preserve ascending slot order");
            }
        }

        // All-distinct experts in reverse order: 64 routes -> 64 tiles, ascending eid, reversed slots.
        {
            std::vector<uint32_t> rev(64);
            for (uint32_t i = 0; i < 64u; ++i) rev[i] = 63u - i;
            const Array rev_ids(rev.data(), {8, 8}, mx::uint32);
            const auto tiles = pack_fp8_expert_tiles(rev_ids, experts);
            check(tiles.has_value(), "all-distinct 64 routes must pack");
            mx::eval(tiles->table, tiles->sorted_slots);
            const auto* tbl = tiles->table.data<uint32_t>();
            const auto* srt = tiles->sorted_slots.data<uint32_t>();
            check(tbl[0] == 64u, "all-distinct 64 routes must produce 64 tiles");
            for (uint32_t t = 0; t < 64u; ++t) {
                check(tbl[1 + 3 * t] == t && tbl[2 + 3 * t] == t && tbl[3 + 3 * t] == 1u,
                      "all-distinct tile descriptor mismatch");
                check(srt[t] == 63u - t, "all-distinct sorted slot mismatch");
            }
        }

        // Out-of-bounds and negative int32 eids mixed with interleaved valid eids (Part A <= 256 and Part B > 256).
        for (int m : {8, 40}) {
            const int routes = m * top_k;
            std::vector<int32_t> mixed(static_cast<size_t>(routes));
            std::vector<std::pair<uint32_t, uint32_t>> expected_valid;
            for (int i = 0; i < routes; ++i) {
                if (i % 7 == 0) {
                    mixed[static_cast<size_t>(i)] = -1;
                } else if (i % 11 == 0) {
                    mixed[static_cast<size_t>(i)] = experts + (i % 5);
                } else {
                    const int32_t eid = (i * 19 + 3) % 17;
                    mixed[static_cast<size_t>(i)] = eid;
                    expected_valid.emplace_back(static_cast<uint32_t>(eid), static_cast<uint32_t>(i));
                }
            }
            const Array ids_i32(mixed.data(), {m, top_k}, mx::int32);
            const auto tiles = pack_fp8_expert_tiles(ids_i32, experts);
            check(tiles.has_value(), "mixed oob/valid routes must pack safely");
            mx::eval(tiles->table, tiles->sorted_slots);
            const auto* tbl = tiles->table.data<uint32_t>();
            const auto* srt = tiles->sorted_slots.data<uint32_t>();
            std::sort(expected_valid.begin(), expected_valid.end());
            uint32_t cursor = 0u;
            uint32_t prev_eid = 0u;
            for (uint32_t t = 0; t < tbl[0]; ++t) {
                const uint32_t eid = tbl[1 + 3 * t];
                const uint32_t start = tbl[2 + 3 * t];
                const uint32_t count = tbl[3 + 3 * t];
                check(eid < static_cast<uint32_t>(experts), "packed tile eid must be in bounds");
                check(t == 0 || eid >= prev_eid, "packed tile eids must be non-decreasing");
                check(start == cursor && count >= 1u && count <= static_cast<uint32_t>(tiles->rows),
                      "packed tile cursor/count mismatch");
                prev_eid = eid;
                for (uint32_t o = 0; o < count; ++o) {
                    const uint32_t slot = srt[start + o];
                    check(slot < static_cast<uint32_t>(routes) &&
                              mixed[slot] == static_cast<int32_t>(eid),
                          "packed slot must map back to its valid eid");
                    if (routes <= 256) {
                        check(expected_valid[start + o].first == eid &&
                                  expected_valid[start + o].second == slot,
                              "small pack must preserve exact (eid, slot) order");
                    }
                }
                cursor += count;
            }
            check(cursor == static_cast<uint32_t>(expected_valid.size()),
                  "packed total count must equal valid route count");
        }

        // All-invalid eids must yield 0 tiles and execute cleanly.
        {
            const std::vector<int32_t> bad(16, -1);
            const Array bad_ids(bad.data(), {2, 8}, mx::int32);
            const auto tiles = pack_fp8_expert_tiles(bad_ids, experts);
            check(tiles.has_value(), "all-invalid small routes must return empty tile table");
            mx::eval(tiles->table);
            check(tiles->table.data<uint32_t>()[0] == 0u, "all-invalid routes must yield 0 tiles");
        }
    }

    // 3. Same-tile lane 0 qNaN zero-contamination to lanes 1..3 (and M=2 lane 1), plus +/-Inf & subnormal.
    {
        const auto g = fp8({16, n_dim, k_dim}, 9931);
        const auto u = fp8({16, n_dim, k_dim}, 9932);
        const auto d = fp8({16, k_dim, n_dim}, 9933);
        const auto gs = scales({16, 1, k_dim / 128}, 9934, 0.01f);
        const auto us = scales({16, 1, k_dim / 128}, 9935, 0.01f);
        const auto ds = scales({16, k_dim / 128, 1}, 9936, 0.01f);
        mx::eval(g, u, d, gs, us, ds);

        MoeLayerWeights w;
        w.gate_bank = ExpertBank3D::make_fp8_block(g, gs);
        w.up_bank = ExpertBank3D::make_fp8_block(u, us);
        w.down_bank = ExpertBank3D::make_fp8_block(d, ds);

        for (int m : {2, 4}) {
            // All m tokens route to expert 3 (and expert 5), placing lane 0..m-1 in the exact same tile.
            std::vector<uint32_t> same_e(static_cast<size_t>(m) * 2u);
            for (int r = 0; r < m; ++r) {
                same_e[static_cast<size_t>(r) * 2u] = 3u;
                same_e[static_cast<size_t>(r) * 2u + 1u] = 5u;
            }
            const Array ids_same(same_e.data(), {m, 2}, mx::uint32);

            std::vector<uint16_t> clean_u16(static_cast<size_t>(m) * k_dim);
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < k_dim; ++c) {
                    if (r == 1 && c == 0) {
                        clean_u16[static_cast<size_t>(r) * k_dim + c] = 0x0001u;  // BF16 subnormal
                    } else if (r == 1 && c == 1) {
                        clean_u16[static_cast<size_t>(r) * k_dim + c] = 0x8000u;  // -0.0
                    } else {
                        const float v = 0.0625f * static_cast<float>((r * 13 + c) % 9 - 4);
                        clean_u16[static_cast<size_t>(r) * k_dim + c] =
                            static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
                    }
                }
            }
            auto poisoned_u16 = clean_u16;
            poisoned_u16[7] = 0x7fc1u;  // qNaN in lane 0 of the shared tile

            const auto x_clean = mx::view(Array(clean_u16.data(), {m, k_dim}, mx::uint16), mx::bfloat16);
            const auto x_poison = mx::view(Array(poisoned_u16.data(), {m, k_dim}, mx::uint16), mx::bfloat16);
            mx::eval(x_clean, x_poison, ids_same);

            ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "1");
            const auto p_clean = fp8_expert_bank_project_metal(x_clean, g, gs, ids_same, mx::bfloat16);
            const auto p_poison = fp8_expert_bank_project_metal(x_poison, g, gs, ids_same, mx::bfloat16);
            const auto m_clean = moe_expert_project(x_clean, w, ids_same, 4.0f, true);
            const auto m_poison = moe_expert_project(x_poison, w, ids_same, 4.0f, true);
            const auto p_lane0 = mx::astype(rows(p_poison, 0, 1), mx::float32);
            const auto m_lane0 = mx::astype(rows(m_poison, 0, 1), mx::float32);
            mx::eval(p_clean, p_poison, m_clean, m_poison, p_lane0, m_lane0);

            for (size_t i = 0; i < p_lane0.size(); ++i) {
                check(std::isnan(p_lane0.data<float>()[i]), "poisoned lane 0 project must be NaN");
            }
            for (size_t i = 0; i < m_lane0.size(); ++i) {
                check(std::isnan(m_lane0.data<float>()[i]), "poisoned lane 0 moe must be NaN");
            }
            check(bits_equal(rows(p_poison, 1, m), rows(p_clean, 1, m)),
                  "same-tile lane 0 NaN must not contaminate lanes 1..3 in project");
            check(bits_equal(rows(m_poison, 1, m), rows(m_clean, 1, m)),
                  "same-tile lane 0 NaN must not contaminate lanes 1..3 in moe");
        }
    }

    // 4. M=0, M=1, CPU default device, and ENV=0 fallback assertions.
    {
        const auto g = fp8({16, n_dim, k_dim}, 9941);
        const auto gs = scales({16, 1, k_dim / 128}, 9942, 0.01f);
        const auto x0 = mx::zeros({0, k_dim}, mx::bfloat16);
        const auto ids0 = mx::zeros({0, top_k}, mx::uint32);
        const auto ids1 = route_ids(1, top_k, 16);
        const auto x4 = bf16({4, k_dim}, 9943, 0.5f);
        const auto ids4 = route_ids(4, top_k, 16);
        mx::eval(g, gs, x0, ids0, ids1, x4, ids4);

        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "1");
            const uint64_t before = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(!pack_fp8_expert_tiles(ids0, experts), "M=0 must not pack tiles");
            check(!pack_fp8_expert_tiles(ids1, experts), "M=1 must not pack tiles");
            const auto y0 = fp8_expert_bank_project_metal(x0, g, gs, ids0, mx::bfloat16);
            mx::eval(y0);
            check(y0.shape(0) == 0 && y0.shape(1) == top_k && y0.shape(2) == n_dim,
                  "M=0 expert project must return empty output with expected shape");
            const uint64_t after = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(after == before, "M=0 and M=1 must record zero small-tile hits");
        }
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "1");
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t before = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(!pack_fp8_expert_tiles(ids4, experts), "CPU default device must return nullopt");
            const auto y_cpu = fp8_expert_bank_project_metal(x4, g, gs, ids4, mx::bfloat16);
            mx::eval(y_cpu);
            const uint64_t after = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(after == before, "CPU default device must record zero small-tile hits");
        }
        {
            ScopedEnv env("VESPERFORGE_BAILING_FP8_SMALL_TILES", "0");
            const uint64_t before = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(!pack_fp8_expert_tiles(ids4, experts), "ENV=0 must disable small-route tiling");
            const uint64_t after = fp8_expert_small_tiles_hits.load(std::memory_order_relaxed);
            check(after == before, "ENV=0 must record zero small-tile hits");
        }
    }

    std::cout << "PASS fp8 expert small tiles 0-ULP guards\n";
}

}  // namespace

int main() {
    std::cout << std::unitbuf << "NAX available=" << mx::metal::is_nax_available() << "\n";
    dequant();
    packed_projection_parity<5>(4096, "packed KDA qkvfg");
    packed_projection_parity<2>(768, "packed shared gate/up");
    split_projection_parity();
    widen_16_row_exact_parity_isolation_and_poison();
    test_fp8_linear_two_row_guards();
    test_fp8_expert_small_tiles_guards();
    decode();
    prefill();
    packed_routes();
    matrix_expert_tails(false);
    matrix_expert_clipping(false);
    if (mx::metal::is_nax_available()) {
        matrix_expert_tails(true);
        nax_expert_16_rows();
        nax_expert_prefill_dispatch();
        matrix_expert_clipping(true);
    }
    exact_routed_mlp();
    prefill_model_shapes();
}
