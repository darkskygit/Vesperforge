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
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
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
    check(!pack_fp8_expert_tiles(rows(ids, 0, 127), experts), "sparse routes use direct slots");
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

}  // namespace

int main() {
    std::cout << std::unitbuf << "NAX available=" << mx::metal::is_nax_available() << "\n";
    dequant();
    packed_projection_parity<5>(4096, "packed KDA qkvfg");
    packed_projection_parity<2>(768, "packed shared gate/up");
    split_projection_parity();
    decode();
    prefill();
    packed_routes();
    matrix_expert_tails(false);
    matrix_expert_clipping(false);
    if (mx::metal::is_nax_available()) {
        matrix_expert_tails(true);
        matrix_expert_clipping(true);
    }
    exact_routed_mlp();
    prefill_model_shapes();
}
