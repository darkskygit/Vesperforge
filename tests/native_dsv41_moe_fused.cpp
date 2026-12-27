// DeepSeek-V4.1 fused routed MoE decode 0-ULP parity and adversarial suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_dsv41_moe_fused.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_moe_fused
//   /tmp/native_dsv41_moe_fused

#include "deepseek41_block.hpp"
#include "dsv41_moe_fused.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

namespace mx = mlx::core;
using mx::array;

struct BitDiff {
    size_t count = 0;
    int max_ulp = 0;
    size_t first_idx = 0;
    uint16_t first_a = 0;
    uint16_t first_b = 0;
};

BitDiff compare_bf16(const array& a_in, const array& b_in) {
    auto a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    auto b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval(a, b);
    if (a.shape() != b.shape()) {
        throw std::runtime_error("BF16 shape mismatch");
    }
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    BitDiff diff;
    for (size_t i = 0; i < a.size(); ++i) {
        if (pa[i] != pb[i]) {
            if (diff.count == 0) {
                diff.first_idx = i;
                diff.first_a = pa[i];
                diff.first_b = pb[i];
            }
            ++diff.count;
            const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
            diff.max_ulp = std::max(diff.max_ulp, ulp);
        }
    }
    return diff;
}

void require_zero_diff(const BitDiff& d, const std::string& label) {
    if (d.count != 0) {
        std::fprintf(stderr,
                     "FAIL [%s]: diff=%zu max_ulp=%d first_idx=%zu a=0x%04x b=0x%04x\n",
                     label.c_str(), d.count, d.max_ulp, d.first_idx, d.first_a, d.first_b);
        throw std::runtime_error("0-ULP mismatch in " + label);
    }
}

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("ASSERT FAILED: " + msg);
    }
}

void require_memcmp_bf16(const array& a_in, const array& b_in, const std::string& label) {
    auto a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    auto b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval(a, b);
    require_true(a.shape() == b.shape() && a.nbytes() == b.nbytes(), label + " shape or byte size mismatch");
    if (std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) != 0) {
        require_zero_diff(compare_bf16(a, b), label);
        throw std::runtime_error("memcmp mismatch in " + label);
    }
}

// Full 32-bit uniform packed words covering bits 0..31 including the top 2 bits.
array make_full_u32(const mx::Shape& shape, uint64_t seed) {
    auto lo = mx::random::randint(0, 65536, shape, mx::uint32, mx::random::key(seed));
    auto hi = mx::random::randint(0, 65536, shape, mx::uint32, mx::random::key(seed + 1u));
    return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, array(16u, mx::uint32))));
}

array make_sb_bf16(const mx::Shape& shape, uint64_t seed) {
    auto v = mx::random::normal(shape, mx::float32, 0.0f, 0.08f, mx::random::key(seed));
    return mx::contiguous(mx::astype(v, mx::bfloat16));
}

// Distinct per-lane BF16 inputs with wide dynamic range and spikes to stress FP32 order.
array make_distinct_lanes_bf16(int lanes, int cols, uint64_t seed) {
    std::vector<array> rows;
    rows.reserve(static_cast<size_t>(lanes));
    for (int l = 0; l < lanes; ++l) {
        auto key = mx::random::key(seed + static_cast<uint64_t>(l) * 9973u);
        auto u = mx::random::normal({1, cols}, mx::float32, 0.0f, 1.0f, key);
        auto idx = mx::arange(cols, mx::int32);
        auto spike = mx::equal(mx::remainder(idx + array(l * 5), array(19)), array(0));
        const float scale = static_cast<float>(1u << (3 + (l % 8) * 2));
        auto row = mx::where(spike, u * array(scale), u * array(0.15f * static_cast<float>(l + 1)));
        rows.push_back(mx::astype(row, mx::bfloat16));
    }
    return mx::contiguous(mx::concatenate(std::move(rows), 0));
}

void test_bf16_router_parity() {
    namespace ds = vf::dsv41;
    const auto cfg = ds::Config::production_40();
    const int hidden = cfg.hidden_size;
    const int experts = cfg.moe_experts;
    vf::Weights weights;
    const auto w = make_sb_bf16({experts, hidden}, 211);
    const auto bias = mx::astype(make_sb_bf16({experts}, 212), mx::float32);
    const auto bias_vl = mx::astype(make_sb_bf16({experts}, 213), mx::float32);
    mx::eval(w, bias);
    weights.tensors.emplace("gate.weight", w);
    weights.tensors.emplace("gate.bias", bias);
    weights.tensors.emplace("gate.bias_vl", bias_vl);

    const auto require_same_bits = [](const array& got, const array& ref, const std::string& label) {
        const auto a = mx::contiguous(got);
        const auto b = mx::contiguous(ref);
        mx::eval(a, b);
        require_true(a.dtype() == b.dtype() && a.shape() == b.shape(), label + " metadata");
        require_true(std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) == 0, label + " bits");
    };

    for (int width : {1, 2, 4, 15, 16, 17, 32}) {
        const bool exact_lanes = width > 1;
        const std::vector<int> lanes(width, 1);
        const std::vector<uint8_t> image{1};
        std::vector<const std::vector<uint8_t>*> masks(width, nullptr);
        std::vector<uint8_t> image_rows(width, 0);
        for (int row = 0; row < width; row += 3) {
            masks[row] = &image;
            image_rows[row] = 1;
        }

        const auto check = [&](const array& x, bool direct, const std::string& layout) {
            const auto label = "BF16 router W=" + std::to_string(width) + " " + layout;
            auto logits = ds::moe_gate_cohort_logits(x, lanes, weights, "gate", exact_lanes);
            require_true((std::string_view(logits.primitive().name()) == "CustomKernel") == direct,
                         label + " projection dispatch");
            auto got = ds::moe_gate_cohort(x, lanes, masks, weights, "gate", cfg, exact_lanes);
            auto ref_logits = ds::linear_f32_quant_aware(x, weights, "gate", exact_lanes);
            auto ref = ds::moe_route_stock(ref_logits, image_rows, weights, "gate", cfg);
            require_same_bits(logits, ref_logits, label + " logits");
            require_same_bits(got.indices, ref.indices, label + " expert IDs");
            require_same_bits(got.weights, ref.weights, label + " route weights");
        };

        auto x = make_distinct_lanes_bf16(width, hidden, 214);
        mx::eval(x);
        check(x, true, "row-major");
        const int hc = cfg.hc_mult;
        auto normalized = ds::hc_pre_norm(make_sb_bf16({width, hc, hidden}, 215),
                                          mx::full({width, hc}, array(0.25f)),
                                          mx::ones({hidden}, mx::bfloat16), cfg.norm_eps);
        check(normalized, true, "lazy hc_pre_norm");
        auto transposed = mx::transpose(make_sb_bf16({hidden, width}, 216));
        check(transposed, false, "lazy transpose");
        mx::eval(transposed);
        check(transposed, width == 1, "evaluated transpose");
    }
    std::puts("PASS [bf16_router_parity]: logits, expert IDs and route weights match bit for bit");
}

// Deterministic exhaustive packed words cycling all 2-bit codes (0..3) and
// 3-bit codes (0..7) at every bit offset including bits 30..31.
array make_exhaustive_packed(int experts, int rows, int cols, int bits) {
    const int words_per_row = (cols * bits) / 32;
    std::vector<uint32_t> host(static_cast<size_t>(experts) * rows * words_per_row, 0u);
    uint32_t high2_seen = 0u;
    std::array<bool, 4> seen_b2{};
    std::array<bool, 8> seen_b3{};

    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            uint32_t* dst = host.data() + (static_cast<size_t>(e) * rows + r) * words_per_row;
            if (bits == 2) {
                for (int w = 0; w < words_per_row; ++w) {
                    uint32_t word = 0u;
                    for (int s = 0; s < 16; ++s) {
                        const uint32_t code = static_cast<uint32_t>((e + r * 3 + w * 5 + s) & 3);
                        seen_b2[code] = true;
                        word |= (code << (s * 2));
                    }
                    high2_seen |= (1u << (word >> 30));
                    dst[w] = word;
                }
            } else {
                // Pack 32 3-bit codes into 3 uint32 words (96 bits).
                const int blocks = cols / 32;
                for (int b = 0; b < blocks; ++b) {
                    uint32_t w0 = 0u;
                    uint32_t w1 = 0u;
                    uint32_t w2 = 0u;
                    for (int s = 0; s < 32; ++s) {
                        const uint32_t code = static_cast<uint32_t>((e * 5 + r * 3 + b * 7 + s) & 7);
                        seen_b3[code] = true;
                        const int bit_pos = s * 3;
                        const int word_idx = bit_pos / 32;
                        const int bit_off = bit_pos % 32;
                        auto put = [&](int wi, uint32_t v) {
                            if (wi == 0) w0 |= v;
                            else if (wi == 1) w1 |= v;
                            else w2 |= v;
                        };
                        put(word_idx, code << bit_off);
                        if (bit_off > 29) {
                            put(word_idx + 1, code >> (32 - bit_off));
                        }
                    }
                    high2_seen |= (1u << (w0 >> 30));
                    high2_seen |= (1u << (w1 >> 30));
                    high2_seen |= (1u << (w2 >> 30));
                    dst[b * 3 + 0] = w0;
                    dst[b * 3 + 1] = w1;
                    dst[b * 3 + 2] = w2;
                }
            }
        }
    }
    require_true(high2_seen == 0xFu, "packed weights must cover all 4 values of top 2 bits");
    if (bits == 2) {
        for (int c = 0; c < 4; ++c) {
            require_true(seen_b2[static_cast<size_t>(c)], "missing 2-bit code");
        }
    } else {
        for (int c = 0; c < 8; ++c) {
            require_true(seen_b3[static_cast<size_t>(c)], "missing 3-bit code");
        }
    }
    return mx::contiguous(array(host.data(), {experts, rows, words_per_row}, mx::uint32));
}

void verify_full_u32_coverage(const array& packed) {
    auto slice = mx::contiguous(mx::slice(packed, {0, 0, 0}, {1, std::min(packed.shape(1), 64), packed.shape(2)}));
    mx::eval(slice);
    const uint32_t* p = slice.data<uint32_t>();
    uint32_t high2_seen = 0u;
    for (size_t i = 0; i < slice.size(); ++i) {
        high2_seen |= (1u << (p[i] >> 30));
    }
    require_true(high2_seen == 0xFu, "random packed weights must exercise bits 30..31");
}

enum class OverlapKind {
    full_shared,
    disjoint,
    partial_random,
    uniform,
    global_reverse,
};

// Build deliberately unsorted raw router selections covering boundary expert ids 0 and E-1.
vf::dsv41::GateSelection make_unsorted_routes(int width,
                                              int topk,
                                              int num_experts,
                                              OverlapKind kind,
                                              uint32_t seed) {
    const uint32_t last = static_cast<uint32_t>(num_experts - 1);
    std::vector<uint32_t> idx_host(static_cast<size_t>(width) * topk, 0u);
    std::vector<float> w_host(static_cast<size_t>(width) * topk, 0.0f);

    std::vector<uint32_t> shared_set;
    {
        std::set<uint32_t> seen;
        const std::array<uint32_t, 6> candidates = {
            last,
            0u,
            static_cast<uint32_t>(num_experts / 2),
            static_cast<uint32_t>(std::min(7, num_experts - 1)),
            static_cast<uint32_t>(std::max(0, num_experts - 2)),
            static_cast<uint32_t>(std::min(11, num_experts - 1)),
        };
        for (uint32_t c : candidates) {
            uint32_t id = c % static_cast<uint32_t>(num_experts);
            while (!seen.insert(id).second) {
                id = (id + 1u) % static_cast<uint32_t>(num_experts);
            }
            shared_set.push_back(id);
        }
        while (static_cast<int>(shared_set.size()) < topk) {
            uint32_t id = static_cast<uint32_t>(shared_set.size() * 13u + 1u) %
                          static_cast<uint32_t>(num_experts);
            while (!seen.insert(id).second) {
                id = (id + 1u) % static_cast<uint32_t>(num_experts);
            }
            shared_set.push_back(id);
        }
    }

    require_true(kind != OverlapKind::disjoint || width * topk <= num_experts,
                 "disjoint routing requires one expert per route");
    uint32_t cursor = 1u;
    for (int l = 0; l < width; ++l) {
        std::vector<uint32_t> row;
        row.reserve(static_cast<size_t>(topk));
        if (kind == OverlapKind::full_shared) {
            // Every lane hits the exact same topk experts in a different unsorted rotation.
            for (int t = 0; t < topk; ++t) {
                row.push_back(shared_set[static_cast<size_t>((t + l * 2 + 1) % topk)]);
            }
        } else if (kind == OverlapKind::disjoint) {
            // Completely disjoint across all lanes while covering 0 and E-1.
            if (l == 0) {
                row.push_back(last);
                row.push_back(0u);
            }
            while (static_cast<int>(row.size()) < topk) {
                row.push_back(cursor++);
            }
            // Reverse each row to exercise route sorting.
            std::reverse(row.begin(), row.end());
        } else if (kind == OverlapKind::uniform) {
            // Uniform round-robin spread across all experts.
            std::set<uint32_t> lane_seen;
            for (int t = 0; t < topk; ++t) {
                uint32_t id = static_cast<uint32_t>((l * topk + t) % num_experts);
                while (!lane_seen.insert(id).second) {
                    id = (id + 1u) % static_cast<uint32_t>(num_experts);
                }
                row.push_back(id);
            }
            std::reverse(row.begin(), row.end());
        } else if (kind == OverlapKind::global_reverse) {
            // Globally descending expert ids from E-1 down to 0 across all rows.
            std::set<uint32_t> lane_seen;
            for (int t = 0; t < topk; ++t) {
                const uint32_t flat = static_cast<uint32_t>(l * topk + t);
                uint32_t id = last - (flat % static_cast<uint32_t>(num_experts));
                while (!lane_seen.insert(id).second) {
                    id = (id == 0u) ? last : (id - 1u);
                }
                row.push_back(id);
            }
        } else {
            // Mix of high-overlap and unique hits with boundary ids 0 and E-1.
            std::set<uint32_t> lane_seen;
            auto push_unique = [&](uint32_t id) {
                id %= static_cast<uint32_t>(num_experts);
                while (!lane_seen.insert(id).second) {
                    id = (id + 1u) % static_cast<uint32_t>(num_experts);
                }
                row.push_back(id);
            };
            push_unique(last);
            if (l < 3) push_unique(0u);
            if (l % 2 == 0) push_unique(127u % static_cast<uint32_t>(num_experts));
            if (l >= 1) push_unique(255u % static_cast<uint32_t>(num_experts));
            uint32_t state = seed + static_cast<uint32_t>(l) * 2654435761u;
            while (static_cast<int>(row.size()) < topk) {
                state = state * 1664525u + 1013904223u;
                push_unique((state >> 16) % static_cast<uint32_t>(num_experts));
            }
            // Shuffle into an unsorted order deterministically.
            if (row.size() >= 4) {
                std::swap(row[0], row[3]);
                std::swap(row[1], row[row.size() - 1]);
            }
        }

        float w_sum = 0.0f;
        for (int t = 0; t < topk; ++t) {
            const float v = 0.07f + 0.13f * static_cast<float>((l * 5 + t * 3 + 1) % 7);
            idx_host[static_cast<size_t>(l) * topk + t] = row[static_cast<size_t>(t)];
            w_host[static_cast<size_t>(l) * topk + t] = v;
            w_sum += v;
        }
        for (int t = 0; t < topk; ++t) {
            w_host[static_cast<size_t>(l) * topk + t] =
                (w_host[static_cast<size_t>(l) * topk + t] / w_sum) * 1.5f;
        }
    }

    auto indices = mx::contiguous(array(idx_host.data(), {width, topk}, mx::uint32));
    auto weights = mx::contiguous(array(w_host.data(), {width, topk}, mx::float32));
    mx::eval(indices, weights);
    return {indices, weights};
}

void add_shared_experts(vf::Weights& weights,
                        const std::string& sp,
                        int hidden,
                        int inter,
                        uint64_t seed) {
    auto add_bf16 = [&](const std::string& name, const mx::Shape& shape, uint64_t s) {
        auto w = make_sb_bf16(shape, s);
        mx::eval(w);
        weights.tensors.emplace(name + ".weight", std::move(w));
    };
    add_bf16(sp + ".w1", {inter, hidden}, seed);
    add_bf16(sp + ".w3", {inter, hidden}, seed + 10u);
    add_bf16(sp + ".w2", {hidden, inter}, seed + 20u);
}

void run_production_type_suite(const char* label, int w13_bits, int w2_bits, float swiglu_limit,
                               int num_experts) {
    constexpr int hidden = 5120;
    constexpr int inter = 2304;
    constexpr int topk = 6;
    constexpr int gs = 64;

    vf::Weights weights;
    const std::string ffn = "layer.ffn";
    const std::string ep = ffn + ".experts";
    const uint64_t base_seed = 40000u + static_cast<uint64_t>(w13_bits) * 1000u +
                               static_cast<uint64_t>(w2_bits) * 100u;

    auto w1_w = make_full_u32({num_experts, inter, (hidden * w13_bits) / 32}, base_seed + 1u);
    auto w1_s = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 11u);
    auto w1_b = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 21u);
    auto w3_w = make_full_u32({num_experts, inter, (hidden * w13_bits) / 32}, base_seed + 31u);
    auto w3_s = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 41u);
    auto w3_b = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 51u);
    auto w2_w = make_full_u32({num_experts, hidden, (inter * w2_bits) / 32}, base_seed + 61u);
    auto w2_s = make_sb_bf16({num_experts, hidden, inter / gs}, base_seed + 71u);
    auto w2_b = make_sb_bf16({num_experts, hidden, inter / gs}, base_seed + 81u);
    mx::eval(w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, w2_w, w2_s, w2_b);

    verify_full_u32_coverage(w1_w);
    verify_full_u32_coverage(w3_w);
    verify_full_u32_coverage(w2_w);

    auto attach = [&](const std::string& key, array w, array s, array b, int bits) {
        weights.tensors.emplace(key + ".weight", std::move(w));
        weights.tensors.emplace(key + ".scales", std::move(s));
        weights.tensors.emplace(key + ".biases", std::move(b));
        weights.overrides.emplace(key, vf::Quant{gs, bits});
        weights.modes.emplace(key, vf::QuantMode::affine);
    };
    attach(ep + ".w1", w1_w, w1_s, w1_b, w13_bits);
    attach(ep + ".w3", w3_w, w3_s, w3_b, w13_bits);
    attach(ep + ".w2", w2_w, w2_s, w2_b, w2_bits);
    add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, base_seed + 200u);

    vf::oqh::Topology rotation;
    std::vector<uint32_t> signs(inter / 32, 0xa9854c3eu);
    rotation.add(ep + ".w2", 128, inter, signs.data(), signs.size());
    const auto& mask = *rotation.find(ep)->down;

    vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
    cfg.swiglu_limit = swiglu_limit;

    auto run_width_overlap = [&](int width, OverlapKind overlap, const char* overlap_name, uint32_t route_seed) {
        auto x = make_distinct_lanes_bf16(width, hidden, base_seed + 500u + static_cast<uint64_t>(width) * 31u + route_seed);
        mx::eval(x);

        const auto sel = make_unsorted_routes(
            width, topk, num_experts, overlap,
            static_cast<uint32_t>(base_seed + route_seed));

        // 1. Intermediate BF16 (w1 + w3 + clamped weighted SwiGLU) bit-exact check.
        auto ord = mx::argsort(sel.indices, -1);
        auto sorted_idx = mx::take_along_axis(sel.indices, ord, -1);
        auto sorted_w = mx::take_along_axis(sel.weights, ord, -1);

        auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
        auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sorted_idx, true, gs, w13_bits);
        auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sorted_idx, true, gs, w13_bits);
        auto act_ref = vf::dsv41::swiglu_clamped(g_ref, u_ref, swiglu_limit);
        auto wact_ref = mx::astype(
            mx::multiply(act_ref, mx::expand_dims(mx::expand_dims(sorted_w, -1), -1)),
            mx::bfloat16);

        namespace fused = vf::dsv41::moe_fused;
        const auto wact_got = width == 1
            ? fused::project_w13_swiglu_single(
                x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sorted_idx, sorted_w, w13_bits, swiglu_limit, true, gs)
            : (width <= fused::kSmallMaxRows
                ? fused::project_w13_swiglu_union(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sorted_w,
                    fused::expert_union(sorted_idx), w13_bits, swiglu_limit, true, gs)
                : fused::project_w13_swiglu_union_compact(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sorted_w,
                    fused::expert_union_compact(sorted_idx, num_experts), w13_bits, swiglu_limit, true, gs));
        const std::string tag = std::string(label) + "_R" + std::to_string(width) + "_" + overlap_name;
        require_zero_diff(compare_bf16(wact_ref, wact_got), tag + "_mid_wact");

        for (const vf::oqh::Mask* down : {static_cast<const vf::oqh::Mask*>(nullptr), &mask}) {
            const auto ref_input = down ? vf::oqh::fwht(wact_ref, *down) : wact_ref;
            const auto ref_output = mx::squeeze(weights.expert(ref_input, sorted_idx, ep + ".w2"), 2);
            const auto output = fused::project_routed(x, sorted_idx, sorted_w, weights, ep, swiglu_limit, down);
            const std::string output_tag = tag + (down ? "_rotated_down" : "_down");
            require_true(output.has_value(), output_tag + " did not invoke fused MoE");
            require_zero_diff(compare_bf16(ref_output, *output), output_tag);
        }

        // 2. Full moe_forward_routed (unsorted selection -> sort -> fused vs stock -> moe_sum).
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
        const uint64_t calls_before = vf::dsv41::moe_fused::calls;
        auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
        require_true(vf::dsv41::moe_fused::calls == calls_before + 1,
                     tag + " did not invoke fused MoE kernel");

        setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
        const uint64_t calls_off = vf::dsv41::moe_fused::calls;
        auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
        require_true(vf::dsv41::moe_fused::calls == calls_off,
                     tag + " VESPERFORGE_DSV41_MOE_FUSED=0 did not bypass fused MoE");

        setenv("VESPERFORGE_DSV41_MOE_LUT", "0", 1);
        auto no_lut_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
        unsetenv("VESPERFORGE_DSV41_MOE_LUT");
        require_zero_diff(compare_bf16(stock_out, no_lut_out), tag + "_no_lut_out");

        require_zero_diff(compare_bf16(stock_out, fused_out), tag + "_final_out");
    };

    for (int width : {1, 2, 4, 6, 8, 16, 17, 32, 64, 96, 128}) {
        if (width * topk <= num_experts) {
            run_width_overlap(width, OverlapKind::disjoint, "disjoint", static_cast<uint32_t>(101 + width));
        } else {
            run_width_overlap(width, OverlapKind::uniform, "uniform", static_cast<uint32_t>(101 + width));
        }
        run_width_overlap(width, OverlapKind::partial_random, "partial", static_cast<uint32_t>(201 + width));
        run_width_overlap(width, OverlapKind::full_shared, "shared", static_cast<uint32_t>(301 + width));
        if (width >= 17) {
            run_width_overlap(width, OverlapKind::global_reverse, "reverse", static_cast<uint32_t>(401 + width));
        }
    }

    weights.tensors.clear();
    mx::clear_cache();
    std::printf("PASS [%s]: R=1,2,6,16,17,32,64,96,128 (disjoint/uniform/partial/shared/reverse) mid BF16 + rotated and unrotated output 0-ULP\n", label);
}

// Exhaustively exercise all 4 2-bit codes and all 8 3-bit codes at every bit
// position including bits 30..31, plus w2 V16 (inter % 512 == 0) and limit=0/7.
void run_exhaustive_codes_and_guards() {
    constexpr int num_experts = 384;
    constexpr int hidden = 512;
    constexpr int inter = 512;
    constexpr int topk = 6;
    constexpr int gs = 64;

    for (auto [w13_bits, w2_bits, lim] : std::vector<std::tuple<int, int, float>>{
             {2, 3, 7.0f}, {3, 3, 10.0f}, {2, 2, 0.0f}}) {
        vf::Weights weights;
        const std::string ffn = "layer.ffn";
        const std::string ep = ffn + ".experts";

        auto w1_w = make_exhaustive_packed(num_experts, inter, hidden, w13_bits);
        auto w1_s = make_sb_bf16({num_experts, inter, hidden / gs}, 61001u + w13_bits);
        auto w1_b = make_sb_bf16({num_experts, inter, hidden / gs}, 61011u + w13_bits);
        auto w3_w = make_exhaustive_packed(num_experts, inter, hidden, w13_bits);
        auto w3_s = make_sb_bf16({num_experts, inter, hidden / gs}, 61021u + w13_bits);
        auto w3_b = make_sb_bf16({num_experts, inter, hidden / gs}, 61031u + w13_bits);
        auto w2_w = make_exhaustive_packed(num_experts, hidden, inter, w2_bits);
        auto w2_s = make_sb_bf16({num_experts, hidden, inter / gs}, 61041u + w2_bits);
        auto w2_b = make_sb_bf16({num_experts, hidden, inter / gs}, 61051u + w2_bits);
        mx::eval(w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, w2_w, w2_s, w2_b);

        auto attach = [&](const std::string& key, array w, array s, array b, int bits) {
            weights.tensors.emplace(key + ".weight", std::move(w));
            weights.tensors.emplace(key + ".scales", std::move(s));
            weights.tensors.emplace(key + ".biases", std::move(b));
            weights.overrides.emplace(key, vf::Quant{gs, bits});
            weights.modes.emplace(key, vf::QuantMode::affine);
        };
        attach(ep + ".w1", w1_w, w1_s, w1_b, w13_bits);
        attach(ep + ".w3", w3_w, w3_s, w3_b, w13_bits);
        attach(ep + ".w2", w2_w, w2_s, w2_b, w2_bits);
        add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, 62000u + w13_bits);

        vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
        cfg.hidden_size = hidden;
        cfg.moe_inter_dim = inter;
        cfg.moe_experts = num_experts;
        cfg.moe_topk = topk;
        cfg.swiglu_limit = lim;

        {
            constexpr int width = 1;
            auto x = make_distinct_lanes_bf16(width, hidden, 63019u);
            auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::partial_random, 64001u);
            mx::eval(x);

            auto ord = mx::argsort(sel.indices, -1);
            auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            auto sw = mx::take_along_axis(sel.weights, ord, -1);

            auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
            auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sidx, true, gs, w13_bits);
            auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sidx, true, gs, w13_bits);
            auto act_ref = vf::dsv41::swiglu_clamped(g_ref, u_ref, lim);
            auto wact_ref = mx::astype(
                mx::multiply(act_ref, mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                mx::bfloat16);

            array wact_got = vf::dsv41::moe_fused::project_w13_swiglu_single(
                x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sidx, sw, w13_bits, lim, true, gs);
            const std::string tag = "exhaustive_b" + std::to_string(w13_bits) + "_" +
                                    std::to_string(w2_bits) + "_W1";
            require_zero_diff(compare_bf16(wact_ref, wact_got), tag + "_mid");
            array wact_got_nolut = vf::dsv41::moe_fused::project_w13_swiglu_single(
                x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sidx, sw, w13_bits, lim, false, gs);
            require_zero_diff(compare_bf16(wact_ref, wact_got_nolut), tag + "_mid_nolut");

            auto fused = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, false, 1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            auto stock = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, false, 1);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            require_zero_diff(compare_bf16(stock, fused), tag + "_final");
        }

        // Multirow routing is opt-out within the supported width and declines over the limit.
        for (int multi_w : {2, 3, 4, 5, 6, 7, 16, 17, 32, 64, 96, 128, 129}) {
            auto xm = make_distinct_lanes_bf16(multi_w, hidden, 65000u + static_cast<uint64_t>(multi_w));
            auto selm = make_unsorted_routes(multi_w, topk, num_experts, OverlapKind::partial_random,
                                             65010u + static_cast<uint32_t>(multi_w));
            auto ordm = mx::argsort(selm.indices, -1);
            auto sidxm = mx::take_along_axis(selm.indices, ordm, -1);
            auto swm = mx::take_along_axis(selm.weights, ordm, -1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH", "0", 1);
            require_true(!vf::dsv41::moe_fused::project_routed(xm, sidxm, swm, weights, ep, lim).has_value(),
                         "W >= 2 must decline fused MoE when VESPERFORGE_DSV41_MOE_FUSED_BATCH=0");

            unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
            auto batch_opt = vf::dsv41::moe_fused::project_routed(xm, sidxm, swm, weights, ep, lim);
            if (multi_w <= vf::dsv41::moe_fused::kMaxRows) {
                require_true(batch_opt.has_value(),
                             "R=2..128 must run fused MoE by default");
                auto x_exp = mx::expand_dims(mx::expand_dims(xm, 1), 2);
                auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, w1_b, std::nullopt, sidxm, true, gs, w13_bits);
                auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, w3_b, std::nullopt, sidxm, true, gs, w13_bits);
                auto act_ref = vf::dsv41::swiglu_clamped(g_ref, u_ref, lim);
                auto wact_ref = mx::astype(
                    mx::multiply(act_ref, mx::expand_dims(mx::expand_dims(swm, -1), -1)),
                    mx::bfloat16);
                auto down_ref = mx::squeeze(
                    mx::gather_qmm(wact_ref, w2_w, w2_s, w2_b, std::nullopt, sidxm, true, gs, w2_bits), 2);
                require_zero_diff(compare_bf16(down_ref, *batch_opt),
                                  "exhaustive_batch_W" + std::to_string(multi_w));
            } else {
                require_true(!batch_opt.has_value(),
                             "R=129 must decline fused MoE by default");
            }
        }

        namespace fused = vf::dsv41::moe_fused;
        auto check_union_routes = [&](const array& x, const array& ids, const array& sw, const std::string& tag) {
            auto xp = mx::expand_dims(mx::expand_dims(x, 1), 2);
            auto g = weights.expert(xp, ids, ep + ".w1");
            auto u = weights.expert(xp, ids, ep + ".w3");
            auto expected = mx::astype(
                vf::dsv41::swiglu_clamped(g, u, lim) * mx::expand_dims(mx::expand_dims(sw, -1), -1),
                mx::bfloat16);
            const int r_rows = x.shape(0);
            const bool use_compact = r_rows > fused::kSmallMaxRows;
            array actual(0.0f);
            const auto down = mx::squeeze(weights.expert(expected, ids, ep + ".w2"), 2);
            const int w2_qbits = weights.quant(ep + ".w2").bits;
            if (!use_compact) {
                const auto table = fused::expert_union(ids);
                actual = fused::project_w13_swiglu_union(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sw, table, w13_bits, lim, true, gs);
                require_zero_diff(compare_bf16(expected, actual), tag + "_w13");
                auto actual_nolut = fused::project_w13_swiglu_union(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sw, table, w13_bits, lim, false, gs);
                require_zero_diff(compare_bf16(expected, actual_nolut), tag + "_w13_nolut");
                if (w2_qbits == 2 || w2_qbits == 3) {
                    auto union_down = fused::project_w2_union(actual, w2_w, w2_s, w2_b, table, w2_qbits, true, gs);
                    require_zero_diff(compare_bf16(down, union_down), tag + "_w2_lut");
                    auto union_down_nolut = fused::project_w2_union(actual, w2_w, w2_s, w2_b, table, w2_qbits, false, gs);
                    require_zero_diff(compare_bf16(down, union_down_nolut), tag + "_w2_nolut");
                }
            } else {
                const auto table = fused::expert_union_compact(ids, num_experts);
                actual = fused::project_w13_swiglu_union_compact(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sw, table, w13_bits, lim, true, gs);
                require_zero_diff(compare_bf16(expected, actual), tag + "_w13");
                auto actual_nolut = fused::project_w13_swiglu_union_compact(
                    x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sw, table, w13_bits, lim, false, gs);
                require_zero_diff(compare_bf16(expected, actual_nolut), tag + "_w13_nolut");
                if (w2_qbits == 2 || w2_qbits == 3) {
                    auto union_down = fused::project_w2_union_compact(actual, w2_w, w2_s, w2_b, table, w2_qbits, true, gs);
                    require_zero_diff(compare_bf16(down, union_down), tag + "_w2_lut");
                    auto union_down_nolut =
                        fused::project_w2_union_compact(actual, w2_w, w2_s, w2_b, table, w2_qbits, false, gs);
                    require_zero_diff(compare_bf16(down, union_down_nolut), tag + "_w2_nolut");
                }
            }
            const auto output = fused::project_routed(x, ids, sw, weights, ep, lim);
            require_true(output.has_value(), tag + " did not invoke fused MoE");
            require_zero_diff(compare_bf16(down, *output), tag + "_routed");
        };

        // MLX passes an array with fewer than eight elements in constant address space.
        const auto short_x = make_distinct_lanes_bf16(2, hidden, 65021u);
        const array short_idx({0u, 4u, 7u, 0u, 5u, 7u}, {2, 3}, mx::uint32);
        const array short_w({0.6f, 0.3f, 0.1f, 0.4f, 0.35f, 0.25f}, {2, 3}, mx::float32);
        for (int k : {1, 2, 3}) {
            check_union_routes(short_x, mx::slice(short_idx, {0, 0}, {2, k}),
                               mx::slice(short_w, {0, 0}, {2, k}), "constant_weight_topk" + std::to_string(k));
        }

        // Exercise topk in {3, 6, 16} across wide rows with uniform, high-overlap, shared, and reverse routes.
        for (int k : {3, 6, 16}) {
            for (int rw : {17, 32, 64, 96, 128}) {
                const auto rx = make_distinct_lanes_bf16(rw, hidden, 66000u + static_cast<uint64_t>(rw * 17 + k));
                for (auto [kind, kname] : std::vector<std::pair<OverlapKind, const char*>>{
                         {OverlapKind::uniform, "uniform"},
                         {OverlapKind::partial_random, "partial"},
                         {OverlapKind::full_shared, "shared"},
                         {OverlapKind::global_reverse, "reverse"}}) {
                    const auto rsel = make_unsorted_routes(
                        rw, k, num_experts, kind, static_cast<uint32_t>(67000 + rw * 31 + k));
                    const auto rord = mx::argsort(rsel.indices, -1);
                    const auto rids = mx::take_along_axis(rsel.indices, rord, -1);
                    const auto rsw = mx::take_along_axis(rsel.weights, rord, -1);
                    check_union_routes(rx, rids, rsw,
                                       "wide_R" + std::to_string(rw) + "_k" + std::to_string(k) + "_" + kname);
                }
            }
        }

        // Two duplicated slots per row make this expert's hit count exceed the number of rows (small and wide).
        for (int wide : {fused::kSmallMaxRows, fused::kMaxRows}) {
            const auto wx = make_distinct_lanes_bf16(wide, hidden, 65022u + static_cast<uint64_t>(wide));
            const auto routes = make_unsorted_routes(wide, topk, num_experts, OverlapKind::full_shared,
                                                     65023u + static_cast<uint32_t>(wide));
            const auto repeated = mx::concatenate(
                {mx::zeros({wide, 2}, mx::uint32), mx::slice(mx::sort(routes.indices, -1), {0, 2}, {wide, topk})}, 1);
            check_union_routes(wx, repeated, routes.weights,
                               "same_row_duplicate_experts_R" + std::to_string(wide));

            auto padded = make_distinct_lanes_bf16(wide, hidden + 32, 65024u + static_cast<uint64_t>(wide));
            auto view = mx::slice(padded, {0, 8}, {wide, hidden + 8});
            mx::eval(view);
            require_true(!view.flags().row_contiguous, "multirow activation slice is contiguous");
            const auto order = mx::argsort(routes.indices, -1);
            const auto ids = mx::take_along_axis(routes.indices, order, -1);
            const auto sw = mx::take_along_axis(routes.weights, order, -1);
            check_union_routes(view, ids, sw, "non_contiguous_union_rows_R" + std::to_string(wide));
        }

        const int wide = fused::kMaxRows;
        const auto wx = make_distinct_lanes_bf16(wide, hidden, 65022u);
        const auto routes = make_unsorted_routes(wide, topk, num_experts, OverlapKind::full_shared, 65023u);
        const auto order = mx::argsort(routes.indices, -1);
        const auto ids = mx::take_along_axis(routes.indices, order, -1);
        const auto sw = mx::take_along_axis(routes.weights, order, -1);

        // Guard test: non-contiguous sliced W=1 input must still match 0-ULP.
        auto x_pad = make_distinct_lanes_bf16(1, hidden + 32, 65003u);
        auto x_slice = mx::slice(x_pad, {0, 8}, {1, hidden + 8});
        auto sel1 = make_unsorted_routes(1, topk, num_experts, OverlapKind::partial_random, 65004u);
        mx::eval(x_pad);
        const uint64_t slice_before = vf::dsv41::moe_fused::calls;
        auto fused_slice = vf::dsv41::moe_forward_routed(x_slice, sel1, weights, ffn, cfg, false, 1);
        require_true(vf::dsv41::moe_fused::calls == slice_before + 1, "non_contiguous_slice_w1 did not use fused path");
        setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
        auto stock_slice = vf::dsv41::moe_forward_routed(x_slice, sel1, weights, ffn, cfg, false, 1);
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
        require_zero_diff(compare_bf16(stock_slice, fused_slice), "non_contiguous_slice_w1");

        // The fused gate and up projections also accept a down bank handled by MLX.
        weights.tensors.insert_or_assign(ep + ".w2.weight",
                                         make_full_u32({num_experts, hidden, inter / 8}, 65025u));
        weights.overrides.at(ep + ".w2") = vf::Quant{gs, 4};
        check_union_routes(wx, ids, sw, "union_with_4bit_w2");

        // DSpark draft shape (E=128, topk=3) wide-batch check.
        {
            constexpr int draft_experts = 128;
            constexpr int draft_topk = 3;
            vf::Weights draft_weights;
            auto dw1_w = make_exhaustive_packed(draft_experts, inter, hidden, w13_bits);
            auto dw1_s = make_sb_bf16({draft_experts, inter, hidden / gs}, 68001u + w13_bits);
            auto dw1_b = make_sb_bf16({draft_experts, inter, hidden / gs}, 68011u + w13_bits);
            auto dw3_w = make_exhaustive_packed(draft_experts, inter, hidden, w13_bits);
            auto dw3_s = make_sb_bf16({draft_experts, inter, hidden / gs}, 68021u + w13_bits);
            auto dw3_b = make_sb_bf16({draft_experts, inter, hidden / gs}, 68031u + w13_bits);
            auto dw2_w = make_exhaustive_packed(draft_experts, hidden, inter, w2_bits);
            auto dw2_s = make_sb_bf16({draft_experts, hidden, inter / gs}, 68041u + w2_bits);
            auto dw2_b = make_sb_bf16({draft_experts, hidden, inter / gs}, 68051u + w2_bits);
            mx::eval(dw1_w, dw1_s, dw1_b, dw3_w, dw3_s, dw3_b, dw2_w, dw2_s, dw2_b);
            auto dattach = [&](const std::string& key, array w, array s, array b, int bits) {
                draft_weights.tensors.emplace(key + ".weight", std::move(w));
                draft_weights.tensors.emplace(key + ".scales", std::move(s));
                draft_weights.tensors.emplace(key + ".biases", std::move(b));
                draft_weights.overrides.emplace(key, vf::Quant{gs, bits});
                draft_weights.modes.emplace(key, vf::QuantMode::affine);
            };
            dattach(ep + ".w1", dw1_w, dw1_s, dw1_b, w13_bits);
            dattach(ep + ".w3", dw3_w, dw3_s, dw3_b, w13_bits);
            dattach(ep + ".w2", dw2_w, dw2_s, dw2_b, w2_bits);
            for (int rw : {17, 64, 128}) {
                const auto dx = make_distinct_lanes_bf16(rw, hidden, 68100u + static_cast<uint64_t>(rw));
                const auto dsel = make_unsorted_routes(rw, draft_topk, draft_experts, OverlapKind::partial_random,
                                                       68200u + static_cast<uint32_t>(rw));
                const auto dord = mx::argsort(dsel.indices, -1);
                const auto dids = mx::take_along_axis(dsel.indices, dord, -1);
                const auto dsw = mx::take_along_axis(dsel.weights, dord, -1);
                auto dxp = mx::expand_dims(mx::expand_dims(dx, 1), 2);
                auto dg = draft_weights.expert(dxp, dids, ep + ".w1");
                auto du = draft_weights.expert(dxp, dids, ep + ".w3");
                auto dexp = mx::astype(
                    vf::dsv41::swiglu_clamped(dg, du, lim) * mx::expand_dims(mx::expand_dims(dsw, -1), -1),
                    mx::bfloat16);
                auto ddown = mx::squeeze(draft_weights.expert(dexp, dids, ep + ".w2"), 2);
                auto dout = fused::project_routed(dx, dids, dsw, draft_weights, ep, lim);
                require_true(dout.has_value(), "dspark_E128_k3_R" + std::to_string(rw) + " did not use fused path");
                require_zero_diff(compare_bf16(ddown, *dout), "dspark_E128_k3_R" + std::to_string(rw));
            }
            draft_weights.tensors.clear();
        }

        weights.tensors.clear();
        mx::clear_cache();
    }
    std::printf("PASS [exhaustive_codes_and_guards]: all 2-bit/3-bit codes + bits 30..31 + V16 w2 + guards 0-ULP\n");
}

void test_seg_nax_compact_bm32_parity() {
    if (!mx::metal::is_nax_available()) {
        return;
    }
    namespace gp = vf::glm_prefill_moe;
    namespace seg = vf::dsv41_prefill_seg;
    constexpr int experts = 16;
    constexpr int hidden = 512;
    constexpr int inter = 256;
    constexpr int gs = 64;
    constexpr float lim = 7.0f;
    const gp::Plan base_plan{0, 64, 64, 0, 0};
    const gp::Plan compact_plan = seg::plan_for();
    require_true(compact_plan.sched == 1 && compact_plan.bm == 32 && compact_plan.bk == 64 &&
                 compact_plan.gx == 4 && compact_plan.pad == 0,
                 "unexpected compact seg_nax plan");

    for (const int w13_bits : {2, 3}) {
        for (const int w2_bits : {2, 3}) {
            const uint64_t seed = 79000u + static_cast<uint64_t>(w13_bits * 10 + w2_bits);
            auto w1_w = make_full_u32({experts, inter, (hidden * w13_bits) / 32}, seed + 1u);
            auto w1_s = make_sb_bf16({experts, inter, hidden / gs}, seed + 2u);
            auto w1_b = make_sb_bf16({experts, inter, hidden / gs}, seed + 3u);
            auto w3_w = make_full_u32({experts, inter, (hidden * w13_bits) / 32}, seed + 4u);
            auto w3_s = make_sb_bf16({experts, inter, hidden / gs}, seed + 5u);
            auto w3_b = make_sb_bf16({experts, inter, hidden / gs}, seed + 6u);
            auto w2_w = make_full_u32({experts, hidden, (inter * w2_bits) / 32}, seed + 7u);
            auto w2_s = make_sb_bf16({experts, hidden, inter / gs}, seed + 8u);
            auto w2_b = make_sb_bf16({experts, hidden, inter / gs}, seed + 9u);
            mx::eval(w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, w2_w, w2_s, w2_b);
            const gp::Packed gate{w1_w, w1_s, w1_b}, up{w3_w, w3_s, w3_b}, down{w2_w, w2_s, w2_b};

            // Exercise <=16 rows, 17..32 rows (both row simdgroups active), and >32 rows (split tiles).
            constexpr std::array<int, 8> counts{1, 7, 16, 17, 29, 32, 33, 45};
            constexpr int token_rows = 64;
            const auto x = make_distinct_lanes_bf16(token_rows, hidden, seed + 20u);
            std::vector<uint32_t> ids_v, rmap_v;
            std::vector<float> rw_v;
            for (size_t e = 0; e < counts.size(); ++e) {
                for (int c = 0; c < counts[e]; ++c) {
                    const uint32_t idx = static_cast<uint32_t>(ids_v.size());
                    ids_v.push_back(static_cast<uint32_t>(e * 2));
                    rmap_v.push_back((idx * 13u + 5u) % token_rows);
                    rw_v.push_back(0.15f + 0.07f * static_cast<float>(idx % 9u));
                }
            }
            const int routes = static_cast<int>(ids_v.size());
            const array ids(ids_v.data(), {routes}, mx::uint32);
            const array rmap(rmap_v.data(), {routes}, mx::uint32);
            const array rw(rw_v.data(), {routes}, mx::float32);

            const auto base_tiles = gp::scan_tiles(ids, experts, base_plan);
            const auto compact_tiles = gp::scan_tiles(ids, experts, compact_plan);
            const auto base_act = seg::gate_up(x, gate, up, rmap, rw, base_tiles, w13_bits, lim);
            const auto compact_act = seg::gate_up(x, gate, up, rmap, rw, compact_tiles, w13_bits, lim);
            const auto base_dn = gp::seg_down(base_act, down, base_tiles, gs, w2_bits);
            const auto compact_dn = gp::seg_down(compact_act, down, compact_tiles, gs, w2_bits);
            const std::string tag = "seg_nax_bm32_w13b" + std::to_string(w13_bits) + "_w2b" + std::to_string(w2_bits);
            require_zero_diff(compare_bf16(base_act, compact_act), tag + "_gate_up");
            require_zero_diff(compare_bf16(base_dn, compact_dn), tag + "_down");
        }
    }
    mx::clear_cache();
    mx::synchronize();
    std::printf("PASS [seg_nax_compact_bm32_parity]: 2/3-bit gate_up + down (1..45 rows/expert) 0-ULP\n");
}

array make_e8m0_scales(const mx::Shape& shape, uint64_t seed, int lo = 120, int hi = 132) {
    auto v = mx::random::randint(lo, hi + 1, shape, mx::uint8, mx::random::key(seed));
    return mx::contiguous(v);
}

// Exhaustive MXFP4 packed words covering all 16 E2M1 codes (0..15) at every nibble position.
array make_exhaustive_mxfp4_packed(int experts, int rows, int cols) {
    const int words_per_row = cols / 8;
    std::vector<uint32_t> host(static_cast<size_t>(experts) * rows * words_per_row, 0u);
    uint32_t seen_mask = 0u;
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < rows; ++r) {
            uint32_t* dst = host.data() + (static_cast<size_t>(e) * rows + r) * words_per_row;
            for (int w = 0; w < words_per_row; ++w) {
                uint32_t word = 0u;
                for (int s = 0; s < 8; ++s) {
                    const uint32_t code = static_cast<uint32_t>((e * 3 + r * 5 + w * 7 + s) & 0xFu);
                    seen_mask |= (1u << code);
                    word |= (code << (s * 4));
                }
                dst[w] = word;
            }
        }
    }
    require_true(seen_mask == 0xFFFFu, "MXFP4 packed weights must cover all 16 E2M1 codes");
    return mx::contiguous(array(host.data(), {experts, rows, words_per_row}, mx::uint32));
}

// DSpark-style [anchor, 4x identical noise] per cohort lane, with repeated noise routes.
vf::dsv41::GateSelection make_dspark_routes(int cohort_w, int topk, int num_experts, uint32_t seed) {
    constexpr int block = 5;
    const int total_rows = cohort_w * block;
    std::vector<uint32_t> idx_host(static_cast<size_t>(total_rows) * topk, 0u);
    std::vector<float> w_host(static_cast<size_t>(total_rows) * topk, 0.0f);
    std::array<uint32_t, 3> noise_exp = {
        static_cast<uint32_t>(num_experts - 1),
        0u,
        static_cast<uint32_t>(num_experts / 2),
    };
    for (int lane = 0; lane < cohort_w; ++lane) {
        for (int b = 0; b < block; ++b) {
            const int r = lane * block + b;
            std::vector<uint32_t> row;
            row.reserve(static_cast<size_t>(topk));
            if (b == 0) {
                // Anchor row: partly distinct experts per lane.
                std::set<uint32_t> seen;
                for (int t = 0; t < topk; ++t) {
                    uint32_t id = (seed + static_cast<uint32_t>(lane * 11 + t * 17)) % static_cast<uint32_t>(num_experts);
                    while (!seen.insert(id).second) id = (id + 1u) % static_cast<uint32_t>(num_experts);
                    row.push_back(id);
                }
            } else {
                // All 4 noise rows hit the exact same top-k experts.
                for (int t = 0; t < topk; ++t) {
                    row.push_back(noise_exp[static_cast<size_t>(t % 3)]);
                }
            }
            float sum = 0.0f;
            for (int t = 0; t < topk; ++t) {
                const float v = (b == 0)
                    ? (0.11f + 0.17f * static_cast<float>((lane + t) % 5))
                    : (0.20f + 0.15f * static_cast<float>(t));
                idx_host[static_cast<size_t>(r) * topk + t] = row[static_cast<size_t>(t)];
                w_host[static_cast<size_t>(r) * topk + t] = v;
                sum += v;
            }
            for (int t = 0; t < topk; ++t) {
                w_host[static_cast<size_t>(r) * topk + t] = (w_host[static_cast<size_t>(r) * topk + t] / sum) * 1.5f;
            }
        }
    }
    auto indices = mx::contiguous(array(idx_host.data(), {total_rows, topk}, mx::uint32));
    auto weights = mx::contiguous(array(w_host.data(), {total_rows, topk}, mx::float32));
    mx::eval(indices, weights);
    return {indices, weights};
}

void run_mxfp4_zero_ulp_suite() {
    namespace fused = vf::dsv41::moe_fused;
    // 1. Exhaustive codes + E8M0 subnormal (0) + V16 w2 (inter=512) + guards.
    {
        constexpr int num_experts = 128;
        constexpr int hidden = 512;
        constexpr int inter = 512;
        constexpr int topk = 3;
        constexpr int gs = 32;
        constexpr int bits = 4;

        for (float lim : {10.0f, 0.0f}) {
            vf::Weights weights;
            const std::string ffn = "layer.ffn";
            const std::string ep = ffn + ".experts";
            auto w1_w = make_exhaustive_mxfp4_packed(num_experts, inter, hidden);
            auto w1_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 71001u, 118, 130);
            auto w3_w = make_exhaustive_mxfp4_packed(num_experts, inter, hidden);
            auto w3_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 71002u, 118, 130);
            auto w2_w = make_exhaustive_mxfp4_packed(num_experts, hidden, inter);
            auto w2_s = make_e8m0_scales({num_experts, hidden, inter / gs}, 71003u, 118, 130);
            // Inject E8M0=0 (subnormal 2^-127) into expert 0 to exercise zero-scale decoding.
            w1_s = mx::slice_update(w1_s, mx::zeros({1, inter, 1}, mx::uint8), {0, 0, 0}, {1, inter, 1});
            w2_s = mx::slice_update(w2_s, mx::zeros({1, hidden, 1}, mx::uint8), {0, 0, 0}, {1, hidden, 1});
            mx::eval(w1_w, w1_s, w3_w, w3_s, w2_w, w2_s);

            auto attach = [&](const std::string& key, array w, array s) {
                weights.tensors.emplace(key + ".weight", std::move(w));
                weights.tensors.emplace(key + ".scales", std::move(s));
                weights.overrides.emplace(key, vf::Quant{gs, bits});
                weights.modes.emplace(key, vf::QuantMode::mxfp4);
            };
            attach(ep + ".w1", w1_w, w1_s);
            attach(ep + ".w3", w3_w, w3_s);
            attach(ep + ".w2", w2_w, w2_s);
            add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, 71100u);

            vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
            cfg.hidden_size = hidden;
            cfg.moe_inter_dim = inter;
            cfg.moe_experts = num_experts;
            cfg.moe_topk = topk;
            cfg.swiglu_limit = lim;

            for (int width : {1, 2, 5, 10, 16, 17, 20, 33, 64, 128}) {
                auto x = make_distinct_lanes_bf16(width, hidden, 71200u + static_cast<uint64_t>(width) * 19u);
                mx::eval(x);
                for (auto [kind, kname] : std::vector<std::pair<OverlapKind, const char*>>{
                         {OverlapKind::full_shared, "shared"},
                         {OverlapKind::partial_random, "partial"},
                         {width * topk <= num_experts ? OverlapKind::disjoint : OverlapKind::uniform,
                          width * topk <= num_experts ? "disjoint" : "uniform"}}) {
                    const auto sel = make_unsorted_routes(width, topk, num_experts, kind,
                                                          71300u + static_cast<uint32_t>(width));
                    const auto ord = mx::argsort(sel.indices, -1);
                    const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
                    const auto sw = mx::take_along_axis(sel.weights, ord, -1);

                    auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
                    auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, std::nullopt, std::nullopt, sidx,
                                                true, gs, bits, "mxfp4");
                    auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, std::nullopt, std::nullopt, sidx,
                                                true, gs, bits, "mxfp4");
                    auto wact_ref = mx::astype(
                        mx::multiply(vf::dsv41::swiglu_clamped(g_ref, u_ref, lim),
                                     mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                        mx::bfloat16);
                    auto down_ref = mx::squeeze(
                        mx::gather_qmm(wact_ref, w2_w, w2_s, std::nullopt, std::nullopt, sidx,
                                       true, gs, bits, "mxfp4"), 2);

                    const std::string tag = "mxfp4_v16_lim" + std::to_string(static_cast<int>(lim)) +
                                            "_R" + std::to_string(width) + "_" + kname;
                    const uint64_t before = fused::calls;
                    auto got = fused::project_routed(x, sidx, sw, weights, ep, lim);
                    require_true(got.has_value() && fused::calls == before + 1, tag + " did not invoke fused MXFP4");
                    require_zero_diff(compare_bf16(down_ref, *got), tag + "_down");

                    auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
                    setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
                    auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
                    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
                    require_zero_diff(compare_bf16(stock_out, fused_out), tag + "_final");
                }
            }

            // Guard checks: R=129 declines, VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 declines R>=2.
            auto x129 = make_distinct_lanes_bf16(129, hidden, 71900u);
            auto sel129 = make_unsorted_routes(129, topk, num_experts, OverlapKind::full_shared, 71901u);
            require_true(!fused::project_routed(x129, sel129.indices, sel129.weights, weights, ep, lim).has_value(),
                         "MXFP4 R=129 must decline fused MoE");
            auto x5 = make_distinct_lanes_bf16(5, hidden, 71902u);
            auto sel5 = make_dspark_routes(1, topk, num_experts, 71903u);
            setenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH", "0", 1);
            require_true(!fused::project_routed(x5, sel5.indices, sel5.weights, weights, ep, lim).has_value(),
                         "MXFP4 R=5 must decline when VESPERFORGE_DSV41_MOE_FUSED_BATCH=0");
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");

            // Same-row duplicate expert IDs with distinct route weights (single-row, small union, compact union).
            for (int dup_w : {1, 5, 20}) {
                auto dx = make_distinct_lanes_bf16(dup_w, hidden, 71910u + static_cast<uint64_t>(dup_w));
                std::vector<uint32_t> d_idx(static_cast<size_t>(dup_w) * topk, 0u);
                std::vector<float> d_w(static_cast<size_t>(dup_w) * topk, 0.0f);
                for (int r = 0; r < dup_w; ++r) {
                    d_idx[static_cast<size_t>(r) * topk + 0] = 0u;
                    d_idx[static_cast<size_t>(r) * topk + 1] = 0u;
                    d_idx[static_cast<size_t>(r) * topk + 2] = static_cast<uint32_t>(1 + (r % 5));
                    d_w[static_cast<size_t>(r) * topk + 0] = 0.25f + 0.03f * static_cast<float>(r % 4);
                    d_w[static_cast<size_t>(r) * topk + 1] = 0.75f + 0.05f * static_cast<float>(r % 3);
                    d_w[static_cast<size_t>(r) * topk + 2] = 0.50f;
                }
                auto sidx = mx::contiguous(array(d_idx.data(), {dup_w, topk}, mx::uint32));
                auto sw = mx::contiguous(array(d_w.data(), {dup_w, topk}, mx::float32));
                auto x_exp = mx::expand_dims(mx::expand_dims(dx, 1), 2);
                auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, std::nullopt, std::nullopt, sidx,
                                            true, gs, bits, "mxfp4");
                auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, std::nullopt, std::nullopt, sidx,
                                            true, gs, bits, "mxfp4");
                auto wact_ref = mx::astype(
                    mx::multiply(vf::dsv41::swiglu_clamped(g_ref, u_ref, lim),
                                 mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                    mx::bfloat16);
                auto down_ref = mx::squeeze(
                    mx::gather_qmm(wact_ref, w2_w, w2_s, std::nullopt, std::nullopt, sidx,
                                   true, gs, bits, "mxfp4"), 2);
                auto got = fused::project_routed(dx, sidx, sw, weights, ep, lim);
                require_true(got.has_value(), "MXFP4 duplicate expert IDs R=" + std::to_string(dup_w) + " did not use fused");
                require_zero_diff(compare_bf16(down_ref, *got),
                                  "mxfp4_dup_expert_R" + std::to_string(dup_w) + "_lim" + std::to_string(static_cast<int>(lim)));
            }
            weights.tensors.clear();
            mx::clear_cache();
        }

        // Direct E8M0=0 (subnormal 2^-127) and E8M0=1 (min normal 2^-126) bit-pattern check:
        // all w1/w3 scales share the same low exponent so they cannot be drowned out by normal groups.
        for (const uint8_t e8m0_code : {uint8_t{0u}, uint8_t{1u}}) {
            vf::Weights sub_weights;
            const std::string ep = "sub.ffn.experts";
            auto w1_w = mx::full({4, inter, hidden / 8}, array(0x22222222u, mx::uint32));
            auto w1_s = mx::full({4, inter, hidden / gs}, array(e8m0_code, mx::uint8));
            auto w3_w = mx::full({4, inter, hidden / 8}, array(0x22222222u, mx::uint32));
            auto w3_s = mx::full({4, inter, hidden / gs}, array(e8m0_code, mx::uint8));
            auto w2_w = mx::full({4, hidden, inter / 8}, array(0x22222222u, mx::uint32));
            auto w2_s = mx::full({4, hidden, inter / gs}, array(static_cast<uint8_t>(127u), mx::uint8));
            mx::eval(w1_w, w1_s, w3_w, w3_s, w2_w, w2_s);
            auto attach_sub = [&](const std::string& key, array w, array s) {
                sub_weights.tensors.emplace(key + ".weight", std::move(w));
                sub_weights.tensors.emplace(key + ".scales", std::move(s));
                sub_weights.overrides.emplace(key, vf::Quant{gs, bits});
                sub_weights.modes.emplace(key, vf::QuantMode::mxfp4);
            };
            attach_sub(ep + ".w1", w1_w, w1_s);
            attach_sub(ep + ".w3", w3_w, w3_s);
            attach_sub(ep + ".w2", w2_w, w2_s);
            // At E8M0=1 (2^-126), 2^120 * 1.0 * 512 * 2^-126 = 8.0 (strictly non-zero).
            // At E8M0=0 (2^-127 subnormal), Metal FTZ matches stock MLX gather_qmm bit-for-bit.
            const float big = std::ldexp(1.0f, 120);
            for (int r : {1, 5}) {
                auto x = mx::full({r, hidden}, array(big, mx::bfloat16));
                auto sidx = mx::zeros({r, topk}, mx::uint32);
                auto sw = mx::ones({r, topk}, mx::float32);
                auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
                auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, std::nullopt, std::nullopt, sidx,
                                            true, gs, bits, "mxfp4");
                auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, std::nullopt, std::nullopt, sidx,
                                            true, gs, bits, "mxfp4");
                auto wact_ref = mx::astype(
                    mx::multiply(vf::dsv41::swiglu_clamped(g_ref, u_ref, 0.0f),
                                 mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                    mx::bfloat16);
                auto down_ref = mx::squeeze(
                    mx::gather_qmm(wact_ref, w2_w, w2_s, std::nullopt, std::nullopt, sidx,
                                   true, gs, bits, "mxfp4"), 2);
                auto got = fused::project_routed(x, sidx, sw, sub_weights, ep, 0.0f);
                require_true(got.has_value(), "MXFP4 E8M0 edge R=" + std::to_string(r) + " did not use fused");
                if (e8m0_code == 1u) {
                    auto got_f32 = mx::astype(*got, mx::float32);
                    mx::eval(got_f32);
                    require_true(got_f32.data<float>()[0] > 0.0f, "MXFP4 E8M0=1 min-normal output must be non-zero");
                }
                require_zero_diff(compare_bf16(down_ref, *got),
                                  "mxfp4_e8m0_code" + std::to_string(e8m0_code) + "_R" + std::to_string(r));
            }
            sub_weights.tensors.clear();
            mx::clear_cache();
        }
    }

    // 2. Production DSpark matrix geometry (hidden=5120, inter=2304 -> w2 V=8, E=48, topk=3):
    //    R=1, 5 (W=1 DSpark), 10 (W=2), 15 (W=3), 20 (W=4), 33 + disjoint + rotated down.
    {
        constexpr int num_experts = 48;
        constexpr int hidden = 5120;
        constexpr int inter = 2304;
        constexpr int topk = 3;
        constexpr int gs = 32;
        constexpr int bits = 4;
        constexpr float lim = 10.0f;

        vf::Weights weights;
        const std::string ffn = "mtp.0.ffn";
        const std::string ep = ffn + ".experts";
        auto w1_w = make_full_u32({num_experts, inter, hidden / 8}, 72001u);
        auto w1_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 72002u, 118, 129);
        auto w3_w = make_full_u32({num_experts, inter, hidden / 8}, 72003u);
        auto w3_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 72004u, 118, 129);
        auto w2_w = make_full_u32({num_experts, hidden, inter / 8}, 72005u);
        auto w2_s = make_e8m0_scales({num_experts, hidden, inter / gs}, 72006u, 118, 129);
        mx::eval(w1_w, w1_s, w3_w, w3_s, w2_w, w2_s);

        auto attach = [&](const std::string& key, array w, array s) {
            weights.tensors.emplace(key + ".weight", std::move(w));
            weights.tensors.emplace(key + ".scales", std::move(s));
            weights.overrides.emplace(key, vf::Quant{gs, bits});
            weights.modes.emplace(key, vf::QuantMode::mxfp4);
        };
        attach(ep + ".w1", w1_w, w1_s);
        attach(ep + ".w3", w3_w, w3_s);
        attach(ep + ".w2", w2_w, w2_s);
        add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, 72100u);

        vf::oqh::Topology rotation;
        std::vector<uint32_t> signs(inter / 32, 0xa9854c3eu);
        rotation.add(ep + ".w2", 128, inter, signs.data(), signs.size());
        const auto& mask = *rotation.find(ep)->down;

        vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
        cfg.moe_experts = num_experts;
        cfg.moe_topk = topk;
        cfg.swiglu_limit = lim;

        // DSpark W=1..4 cohort patterns [anchor, 4x noise]
        for (int cw : {1, 2, 3, 4}) {
            const int rows = cw * 5;
            auto x = make_distinct_lanes_bf16(rows, hidden, 72200u + static_cast<uint64_t>(cw) * 37u);
            const auto sel = make_dspark_routes(cw, topk, num_experts, 72300u + static_cast<uint32_t>(cw));
            mx::eval(x);
            const auto ord = mx::argsort(sel.indices, -1);
            const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            const auto sw = mx::take_along_axis(sel.weights, ord, -1);

            auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
            auto g_ref = mx::gather_qmm(x_exp, w1_w, w1_s, std::nullopt, std::nullopt, sidx,
                                        true, gs, bits, "mxfp4");
            auto u_ref = mx::gather_qmm(x_exp, w3_w, w3_s, std::nullopt, std::nullopt, sidx,
                                        true, gs, bits, "mxfp4");
            auto wact_ref = mx::astype(
                mx::multiply(vf::dsv41::swiglu_clamped(g_ref, u_ref, lim),
                             mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                mx::bfloat16);
            for (const vf::oqh::Mask* down : {static_cast<const vf::oqh::Mask*>(nullptr), &mask}) {
                const auto ref_in = down ? vf::oqh::fwht(wact_ref, *down) : wact_ref;
                const auto down_ref = mx::squeeze(weights.expert(ref_in, sidx, ep + ".w2"), 2);
                const auto got = fused::project_routed(x, sidx, sw, weights, ep, lim, down);
                require_true(got.has_value(), "dspark_mxfp4_W" + std::to_string(cw) + " did not use fused");
                require_zero_diff(compare_bf16(down_ref, *got),
                                  "dspark_mxfp4_W" + std::to_string(cw) + (down ? "_rot" : ""));
            }
            auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            require_zero_diff(compare_bf16(stock_out, fused_out), "dspark_mxfp4_W" + std::to_string(cw) + "_final");
        }

        // R=1, 5 (disjoint), 10 (disjoint), 20 (partial), 33 (reverse)
        for (auto [rows, kind, kname] : std::vector<std::tuple<int, OverlapKind, const char*>>{
                 {1, OverlapKind::disjoint, "disjoint"},
                 {5, OverlapKind::disjoint, "disjoint"},
                 {10, OverlapKind::disjoint, "disjoint"},
                 {20, OverlapKind::partial_random, "partial"},
                 {33, OverlapKind::global_reverse, "reverse"}}) {
            auto x = make_distinct_lanes_bf16(rows, hidden, 72500u + static_cast<uint64_t>(rows) * 13u);
            const auto sel = make_unsorted_routes(rows, topk, num_experts, kind,
                                                  72600u + static_cast<uint32_t>(rows));
            mx::eval(x);
            auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, rows > 1, 1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, rows > 1, 1);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            require_zero_diff(compare_bf16(stock_out, fused_out),
                              "dspark_mxfp4_prod_R" + std::to_string(rows) + "_" + kname);
        }
        weights.tensors.clear();
        mx::clear_cache();
    }
    std::printf("PASS [mxfp4_zero_ulp]: all 16 E2M1 codes + E8M0=0 + V16/V8 w2 + DSpark W=1..4 + R=1,5,10,20,33 0-ULP\n");
}

void run_generalized_affine_zero_ulp_suite() {
    namespace fused = vf::dsv41::moe_fused;
    constexpr int num_experts = 16;
    constexpr int hidden = 512;
    constexpr int topk = 6;
    constexpr float swiglu_limit = 7.0f;

    auto make_bank = [&](int inter, int w13_bits, int w13_gs, int w2_bits, int w2_gs,
                         uint64_t seed, bool offset = false) {
        vf::Weights weights;
        const std::string ffn = "layer.ffn";
        const std::string ep = ffn + ".experts";
        auto attach = [&](const std::string& key, int rows, int cols, int bits, int gs, uint64_t s) {
            auto w = make_full_u32({num_experts, rows, (cols * bits) / 32}, s + 1u);
            auto sc = make_sb_bf16({num_experts, rows, cols / gs}, s + 11u);
            auto bi = make_sb_bf16({num_experts, rows, cols / gs}, s + 21u);
            mx::eval(w, sc, bi);
            verify_full_u32_coverage(w);
            if (offset) {
                auto add_offset = [](const array& value) {
                    const int size = static_cast<int>(value.size());
                    const int padding = 4 / value.itemsize();
                    auto padded = mx::concatenate(
                        {mx::zeros({padding}, value.dtype()), mx::reshape(value, {size})});
                    mx::eval(padded);
                    auto view = mx::reshape(mx::slice(padded, {padding}, {size + padding}), value.shape());
                    mx::eval(view);
                    require_true(view.offset() == 4 && view.flags().row_contiguous,
                                 "expected a row-contiguous view with a 4-byte offset");
                    return view;
                };
                w = add_offset(w);
                sc = add_offset(sc);
                bi = add_offset(bi);
            }
            weights.tensors.emplace(key + ".weight", std::move(w));
            weights.tensors.emplace(key + ".scales", std::move(sc));
            weights.tensors.emplace(key + ".biases", std::move(bi));
            weights.overrides.emplace(key, vf::Quant{gs, bits});
            weights.modes.emplace(key, vf::QuantMode::affine);
        };
        attach(ep + ".w1", inter, hidden, w13_bits, w13_gs, seed);
        attach(ep + ".w3", inter, hidden, w13_bits, w13_gs, seed + 100u);
        attach(ep + ".w2", hidden, inter, w2_bits, w2_gs, seed + 200u);
        add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, seed + 300u);
        return weights;
    };

    auto make_cfg = [&](int inter) {
        vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
        cfg.hidden_size = hidden;
        cfg.moe_inter_dim = inter;
        cfg.moe_experts = num_experts;
        cfg.moe_topk = topk;
        cfg.swiglu_limit = swiglu_limit;
        return cfg;
    };

    auto stock_project_routed = [&](const array& x, const array& sidx, const array& sw,
                                    const vf::Weights& weights, const std::string& ep) {
        auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
        auto g = weights.expert(x_exp, sidx, ep + ".w1");
        auto u = weights.expert(x_exp, sidx, ep + ".w3");
        auto act = vf::dsv41::swiglu_clamped(g, u, swiglu_limit);
        auto wact = mx::astype(
            mx::multiply(act, mx::expand_dims(mx::expand_dims(sw, -1), -1)),
            mx::bfloat16);
        return mx::squeeze(weights.expert(wact, sidx, ep + ".w2"), 2);
    };

    const std::string ffn = "layer.ffn";
    const std::string ep = ffn + ".experts";

    // 1. Full {4,5,6,8}-bit x {32,64,128} matrix at W in {1, 4, 8} plus W=20 compact union.
    // Exercise inter=256 (V=8 w2 for 4/5-bit) and inter=512 (V=16 w2 for 4/5-bit).
    for (int inter : {256, 512}) {
        const auto cfg = make_cfg(inter);
        for (int bits : {4, 5, 6, 8}) {
            for (int gs : {32, 64, 128}) {
                const uint64_t seed = 81000u + static_cast<uint64_t>(inter) * 10u +
                                      static_cast<uint64_t>(bits) * 1000u + static_cast<uint64_t>(gs);
                auto weights = make_bank(inter, bits, gs, bits, gs, seed);
                for (int width : {1, 4, 8, 20}) {
                    if (inter == 512 && width == 20 && !(gs == 64 && (bits == 4 || bits == 5))) {
                        continue;
                    }
                    auto x = make_distinct_lanes_bf16(width, hidden, seed + 500u + static_cast<uint64_t>(width));
                    mx::eval(x);
                    const auto sel = make_unsorted_routes(
                        width, topk, num_experts,
                        width == 1 ? OverlapKind::partial_random : OverlapKind::full_shared,
                        static_cast<uint32_t>(seed + 600u + width));
                    const auto ord = mx::argsort(sel.indices, -1);
                    const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
                    const auto sw = mx::take_along_axis(sel.weights, ord, -1);
                    mx::eval(sidx, sw);

                    const bool expect_hit = (width >= 2) || (bits == 5 || bits == 6);
                    const uint64_t expect_w2u = (expect_hit && width >= 2 && width <= fused::kSmallMaxRows) ? 1u : 0u;
                    const uint64_t expect_w2c = (expect_hit && width > fused::kSmallMaxRows) ? 1u : 0u;
                    const std::string tag = "affine_b" + std::to_string(bits) + "_g" + std::to_string(gs) +
                                            "_I" + std::to_string(inter) + "_W" + std::to_string(width);

                    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
                    unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
                    const uint64_t proj_before = fused::calls;
                    const uint64_t w2u_before = fused::w2_union_calls;
                    const uint64_t w2c_before = fused::w2_compact_calls;
                    auto proj = fused::project_routed(x, sidx, sw, weights, ep, swiglu_limit);
                    if (expect_hit) {
                        require_true(proj.has_value() && fused::calls == proj_before + 1,
                                     tag + " must hit fused MoE");
                        require_true(fused::w2_union_calls == w2u_before + expect_w2u &&
                                         fused::w2_compact_calls == w2c_before + expect_w2c,
                                     tag + " W2 fused dispatch counter mismatch");
                        auto ref_proj = stock_project_routed(x, sidx, sw, weights, ep);
                        require_memcmp_bf16(ref_proj, *proj, tag + "_project_routed");
                    } else {
                        require_true(!proj.has_value() && fused::calls == proj_before &&
                                         fused::w2_union_calls == w2u_before &&
                                         fused::w2_compact_calls == w2c_before,
                                     tag + " W=1 4b/8b must fall back without hitting fused MoE");
                    }

                    const uint64_t fwd_before = fused::calls;
                    const uint64_t fwd_w2u = fused::w2_union_calls;
                    const uint64_t fwd_w2c = fused::w2_compact_calls;
                    auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
                    require_true(fused::calls == fwd_before + (expect_hit ? 1u : 0u) &&
                                     fused::w2_union_calls == fwd_w2u + expect_w2u &&
                                     fused::w2_compact_calls == fwd_w2c + expect_w2c,
                                 tag + " moe_forward_routed call count mismatch");

                    setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
                    auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, width > 1, 1);
                    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
                    require_memcmp_bf16(stock_out, fused_out, tag + "_moe_forward");
                }
                weights.tensors.clear();
                mx::clear_cache();
            }
        }
    }

    // 1b. Negative W2 fallback: fused 5-bit g32 w1/w3 with unsupported 3-bit g32 w2.
    {
        constexpr int inter = 256;
        auto weights = make_bank(inter, 5, 32, 3, 32, 83900u);
        for (int width : {4, 20}) {
            auto x = make_distinct_lanes_bf16(width, hidden, 83950u + static_cast<uint64_t>(width));
            const auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::full_shared,
                                                  static_cast<uint32_t>(83970 + width));
            const auto ord = mx::argsort(sel.indices, -1);
            const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            const auto sw = mx::take_along_axis(sel.weights, ord, -1);
            mx::eval(x, sidx, sw);

            const uint64_t before = fused::calls;
            const uint64_t w2u_before = fused::w2_union_calls;
            const uint64_t w2c_before = fused::w2_compact_calls;
            auto got = fused::project_routed(x, sidx, sw, weights, ep, swiglu_limit);
            const std::string tag = "w2_fallback_3b_g32_W" + std::to_string(width);
            require_true(got.has_value() && fused::calls == before + 1 &&
                             fused::w2_union_calls == w2u_before &&
                             fused::w2_compact_calls == w2c_before,
                         tag + " must fuse w1/w3 and fall back on 3-bit g32 w2");
            auto ref = stock_project_routed(x, sidx, sw, weights, ep);
            require_memcmp_bf16(ref, *got, tag + "_memcmp");
        }
        weights.tensors.clear();
        mx::clear_cache();
    }

    // 2. W=4 extreme-value cross-row isolation (sparse 0x7f7f, -0.0, BF16 subnormal 0x0001).
    {
        constexpr int inter = 256;
        constexpr int width = 4;
        const auto cfg = make_cfg(inter);
        for (auto [bits, gs] : std::vector<std::pair<int, int>>{
                 {4, 32}, {5, 64}, {6, 128}, {8, 32}}) {
            const uint64_t seed = 84000u + static_cast<uint64_t>(bits) * 100u + static_cast<uint64_t>(gs);
            auto weights = make_bank(inter, bits, gs, bits, gs, seed);
            auto base_x = make_distinct_lanes_bf16(width, hidden, seed + 50u);
            mx::eval(base_x);
            std::vector<uint16_t> x_bits(static_cast<size_t>(width) * hidden);
            std::memcpy(x_bits.data(), base_x.data<void>(), x_bits.size() * sizeof(uint16_t));
            // Inject extreme BF16 values into sparse single columns of row 1 only.
            x_bits[static_cast<size_t>(1) * hidden + 3] = 0x7f7fu;
            x_bits[static_cast<size_t>(1) * hidden + 71] = 0x8000u;
            x_bits[static_cast<size_t>(1) * hidden + 137] = 0x0001u;
            x_bits[static_cast<size_t>(1) * hidden + 261] = 0x8001u;
            array x(reinterpret_cast<const mx::bfloat16_t*>(x_bits.data()), {width, hidden}, mx::bfloat16);
            mx::eval(x);

            const auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::full_shared,
                                                  static_cast<uint32_t>(seed + 77u));
            const auto ord = mx::argsort(sel.indices, -1);
            const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            const auto sw = mx::take_along_axis(sel.weights, ord, -1);
            mx::eval(sidx, sw);

            const std::string tag = "extreme_isolation_b" + std::to_string(bits) + "_g" + std::to_string(gs);
            auto got_proj = fused::project_routed(x, sidx, sw, weights, ep, swiglu_limit);
            require_true(got_proj.has_value(), tag + " did not hit fused MoE");
            auto ref_proj = stock_project_routed(x, sidx, sw, weights, ep);
            require_memcmp_bf16(ref_proj, *got_proj, tag + "_project_routed");

            auto got_f32 = mx::contiguous(mx::astype(*got_proj, mx::float32));
            mx::eval(got_f32);
            const float* pf = got_f32.data<float>();
            const size_t row_stride = static_cast<size_t>(topk) * hidden;
            for (int r : {0, 2, 3}) {
                for (size_t i = 0; i < row_stride; ++i) {
                    require_true(std::isfinite(pf[static_cast<size_t>(r) * row_stride + i]),
                                 tag + " adjacent normal row became non-finite");
                }
            }

            auto fused_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            auto stock_out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            require_memcmp_bf16(stock_out, fused_out, tag + "_moe_forward");

            weights.tensors.clear();
            mx::clear_cache();
        }
    }

    // 3. True physical qNaN buffer pool poisoning with cache reuse assertion.
    {
        constexpr int inter = 256;
        mx::set_cache_limit(128 << 20);
        for (auto [width, bits, gs] : std::vector<std::tuple<int, int, int>>{
                 {1, 5, 32}, {1, 6, 64}, {4, 4, 32}, {4, 5, 64}, {4, 6, 128}, {4, 8, 64}}) {
            const uint64_t seed = 85000u + static_cast<uint64_t>(width * 1000 + bits * 100 + gs);
            auto weights = make_bank(inter, bits, gs, bits, gs, seed);
            auto x = make_distinct_lanes_bf16(width, hidden, seed + 10u);
            const auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::full_shared,
                                                  static_cast<uint32_t>(seed + 20u));
            const auto ord = mx::argsort(sel.indices, -1);
            const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            const auto sw = mx::take_along_axis(sel.weights, ord, -1);
            mx::eval(x, sidx, sw);
            auto ref_proj = stock_project_routed(x, sidx, sw, weights, ep);
            mx::eval(ref_proj);
            mx::synchronize();

            const size_t elems = static_cast<size_t>(width) * topk * hidden;
            const std::vector<uint16_t> qnan_host(elems, 0x7fc0u);
            std::set<const void*> poisoned;
            {
                std::vector<array> pool;
                pool.reserve(12);
                for (int i = 0; i < 12; ++i) {
                    array p(reinterpret_cast<const mx::bfloat16_t*>(qnan_host.data()),
                            {width, topk, hidden}, mx::bfloat16);
                    mx::eval(p);
                    poisoned.insert(p.data<void>());
                    pool.push_back(std::move(p));
                }
                mx::synchronize();
            }
            mx::synchronize();

            const std::string tag = "qnan_pool_W" + std::to_string(width) + "_b" +
                                    std::to_string(bits) + "_g" + std::to_string(gs);
            if (width == 1) {
                const size_t wact_elems = static_cast<size_t>(width) * topk * inter;
                const std::vector<uint16_t> wact_qnan(wact_elems, 0x7fc0u);
                std::set<const void*> wact_poisoned;
                {
                    std::vector<array> wpool;
                    wpool.reserve(12);
                    for (int i = 0; i < 12; ++i) {
                        array p(reinterpret_cast<const mx::bfloat16_t*>(wact_qnan.data()),
                                {width, topk, 1, inter}, mx::bfloat16);
                        mx::eval(p);
                        wact_poisoned.insert(p.data<void>());
                        wpool.push_back(std::move(p));
                    }
                    mx::synchronize();
                }
                mx::synchronize();
                auto wact = fused::project_w13_swiglu_single(
                    x, weights.get(ep + ".w1.weight"), weights.get(ep + ".w1.scales"),
                    weights.get(ep + ".w1.biases"), weights.get(ep + ".w3.weight"),
                    weights.get(ep + ".w3.scales"), weights.get(ep + ".w3.biases"),
                    sidx, sw, bits, swiglu_limit, true, gs);
                mx::eval(wact);
                mx::synchronize();
                require_true(wact_poisoned.contains(wact.data<void>()),
                             tag + " w13_single output did not reuse a physically qNaN-poisoned allocation");
                auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
                auto wact_ref = mx::astype(
                    mx::multiply(vf::dsv41::swiglu_clamped(
                                     weights.expert(x_exp, sidx, ep + ".w1"),
                                     weights.expert(x_exp, sidx, ep + ".w3"),
                                     swiglu_limit),
                                 mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                    mx::bfloat16);
                require_memcmp_bf16(wact_ref, wact, tag + "_w13_single_memcmp");
            }
            auto out = fused::project_routed(x, sidx, sw, weights, ep, swiglu_limit);
            require_true(out.has_value(), tag + " did not hit fused MoE");
            mx::eval(*out);
            mx::synchronize();
            require_true(poisoned.contains(out->data<void>()),
                         tag + " output buffer did not reuse a physically qNaN-poisoned allocation");
            require_memcmp_bf16(ref_proj, *out, tag + "_memcmp");

            weights.tensors.clear();
            mx::clear_cache();
        }
    }

    // 4. Column-strided non-contiguous lazy mx::slice with independent unevaluated reference copy.
    {
        constexpr int inter = 256;
        const auto cfg = make_cfg(inter);
        for (auto [width, bits, gs] : std::vector<std::tuple<int, int, int>>{
                 {1, 5, 32}, {1, 6, 128}, {4, 4, 64}, {4, 5, 128}, {4, 6, 32}, {4, 8, 128}}) {
            const uint64_t seed = 86000u + static_cast<uint64_t>(width * 1000 + bits * 100 + gs);
            auto weights = make_bank(inter, bits, gs, bits, gs, seed);
            auto padded = make_distinct_lanes_bf16(width, hidden * 2, seed + 15u);
            mx::eval(padded);
            const auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::full_shared,
                                                  static_cast<uint32_t>(seed + 25u));
            const auto ord = mx::argsort(sel.indices, -1);
            const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
            const auto sw = mx::take_along_axis(sel.weights, ord, -1);
            mx::eval(sidx, sw);

            auto x_fused = mx::slice(padded, {0, 1}, {width, hidden * 2}, {1, 2});
            auto x_ref = mx::slice(padded, {0, 1}, {width, hidden * 2}, {1, 2});
            require_true(!x_fused.is_available(), "lazy slice x_fused must start unevaluated");
            require_true(!x_ref.is_available(), "lazy slice x_ref must start unevaluated");

            const std::string tag = "lazy_slice_W" + std::to_string(width) + "_b" +
                                    std::to_string(bits) + "_g" + std::to_string(gs);
            const uint64_t before = fused::calls;
            auto got = fused::project_routed(x_fused, sidx, sw, weights, ep, swiglu_limit);
            require_true(got.has_value() && fused::calls == before + 1, tag + " did not hit fused MoE");
            auto ref = stock_project_routed(x_ref, sidx, sw, weights, ep);
            mx::eval(*got, ref, x_fused, x_ref);
            require_true(!x_fused.flags().row_contiguous, tag + " evaluated x_fused must remain non-contiguous");
            require_true(!x_ref.flags().row_contiguous, tag + " evaluated x_ref must remain non-contiguous");
            require_memcmp_bf16(ref, *got, tag + "_project_routed");

            auto x_fwd_fused = mx::slice(padded, {0, 1}, {width, hidden * 2}, {1, 2});
            auto x_fwd_ref = mx::slice(padded, {0, 1}, {width, hidden * 2}, {1, 2});
            require_true(!x_fwd_fused.is_available() && !x_fwd_ref.is_available(),
                         tag + " forward lazy slices must start unevaluated");
            auto fused_out = vf::dsv41::moe_forward_routed(x_fwd_fused, sel, weights, ffn, cfg, width > 1, 1);
            setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
            auto stock_out = vf::dsv41::moe_forward_routed(x_fwd_ref, sel, weights, ffn, cfg, width > 1, 1);
            unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
            mx::eval(fused_out, stock_out, x_fwd_fused, x_fwd_ref);
            require_true(!x_fwd_fused.flags().row_contiguous && !x_fwd_ref.flags().row_contiguous,
                         tag + " evaluated forward slices must remain non-contiguous");
            require_memcmp_bf16(stock_out, fused_out, tag + "_moe_forward");

            weights.tensors.clear();
            mx::clear_cache();
        }
    }

    // Exercise compact union with real offsets and nonfinite rows sharing experts.
    for (const auto& [bits, down_bits, gs] : std::array{
             std::tuple{2, 2, 64}, std::tuple{2, 2, 32}, std::tuple{3, 3, 32},
             std::tuple{2, 2, 128}, std::tuple{3, 3, 128}, std::tuple{3, 4, 32}}) {
        constexpr int inter = 512;
        auto weights = make_bank(inter, bits, gs, down_bits, gs, 87600, true);
        const auto& w1 = weights.get(ep + ".w1.weight");
        const auto& s1 = weights.get(ep + ".w1.scales");
        const auto& b1 = weights.get(ep + ".w1.biases");
        const auto& w3 = weights.get(ep + ".w3.weight");
        const auto& s3 = weights.get(ep + ".w3.scales");
        const auto& b3 = weights.get(ep + ".w3.biases");
        const auto& w2 = weights.get(ep + ".w2.weight");
        const auto& s2 = weights.get(ep + ".w2.scales");
        const auto& b2 = weights.get(ep + ".w2.biases");
        for (int width : {4, 129, 160, 192, 224, 255}) {
            const auto x = make_distinct_lanes_bf16(width, hidden, 87700 + width);
            const auto [sidx, sw] = vf::dsv41::sort_moe_routes(
                make_unsorted_routes(width, topk, num_experts, OverlapKind::full_shared, 87800 + width));
            const auto tag = "offset_b" + std::to_string(bits) + "_w2b" + std::to_string(down_bits) +
                "_g" + std::to_string(gs) + "_R" + std::to_string(width);
            auto project = [&](const array& input) {
                if (width <= fused::kSmallMaxRows) {
                    auto table = fused::expert_union(sidx);
                    auto act = fused::project_w13_swiglu_union(
                        input, w1, s1, b1, w3, s3, b3, sw, table, bits, swiglu_limit, true, gs);
                    return fused::project_w2_union(act, w2, s2, b2, table, down_bits, true, gs);
                }
                auto table = fused::expert_union_compact(sidx, num_experts);
                auto act = fused::project_w13_swiglu_union_compact(
                    input, w1, s1, b1, w3, s3, b3, sw, table, bits, swiglu_limit, true, gs);
                return fused::project_w2_union_compact(act, w2, s2, b2, table, down_bits, true, gs);
            };
            auto got = project(x);
            require_memcmp_bf16(stock_project_routed(x, sidx, sw, weights, ep), got, tag);
            if (width == 4 || width == 255) {
                mx::eval(x);
                std::vector<mx::bfloat16_t> input(x.data<mx::bfloat16_t>(), x.data<mx::bfloat16_t>() + x.size());
                input[hidden] = mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN());
                input[2 * hidden] = mx::bfloat16_t(std::numeric_limits<float>::infinity());
                input[3 * hidden] = mx::bfloat16_t(-std::numeric_limits<float>::infinity());
                const auto poisoned = project(array(input.data(), {width, hidden}, mx::bfloat16));
                const auto first_clean = mx::slice(poisoned, {0, 0, 0}, {1, topk, hidden});
                require_memcmp_bf16(mx::slice(got, {0, 0, 0}, {1, topk, hidden}), first_clean, tag + "_first_clean");
                if (width > 4) {
                    const auto clean_tail = mx::slice(poisoned, {4, 0, 0}, {width, topk, hidden});
                    require_memcmp_bf16(mx::slice(got, {4, 0, 0}, {width, topk, hidden}), clean_tail, tag + "_clean_tail");
                }
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }

    // Lazy production banks let the dispatch guards run without allocating full expert weights.
    {
        constexpr int experts = 384, dim = 5120, inter = 2304;
        vf::Weights weights;
        auto add = [&](const char* suffix, int n, int k, int bits) {
            const auto key = ep + suffix;
            weights.overrides.emplace(key, vf::Quant{32, bits});
            weights.modes.emplace(key, vf::QuantMode::affine);
            weights.tensors.emplace(key + ".weight", mx::zeros({experts, n, k * bits / 32}, mx::uint32));
            weights.tensors.emplace(key + ".scales", mx::zeros({experts, n, k / 32}, mx::bfloat16));
            weights.tensors.emplace(key + ".biases", mx::zeros({experts, n, k / 32}, mx::bfloat16));
        };
        add(".w1", inter, dim, 3);
        add(".w3", inter, dim, 3);
        add(".w2", dim, inter, 4);
        auto dispatch = [&](int rows) {
            return fused::project_routed(mx::zeros({rows, dim}, mx::bfloat16),
                mx::zeros({rows, topk}, mx::uint32), mx::zeros({rows, topk}, mx::float32),
                weights, ep, swiglu_limit);
        };
        require_true(dispatch(254).has_value() && dispatch(255).has_value(),
                     "qualified compact mixed-bit routes must fuse");
        require_true(!dispatch(256).has_value() && !dispatch(127).has_value() && !dispatch(8).has_value(),
                     "unqualified widths must use stock");
        const auto before = fused::calls;
        setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
        const bool env_fallback = !dispatch(255).has_value();
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
        setenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH", "0", 1);
        const bool batch_fallback = !dispatch(255).has_value();
        unsetenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
        mx::set_default_device(mx::Device::cpu);
        const bool cpu_fallback = !dispatch(255).has_value();
        mx::set_default_device(mx::Device::gpu);
        require_true(env_fallback && batch_fallback && cpu_fallback && fused::calls == before,
                     "disabled, batch-disabled or CPU dispatch must use stock");
    }

    std::printf("PASS [generalized_affine_zero_ulp]: 4/5/6/8-bit x g32/g64/g128 W=1,4,8,20 + extreme isolation + qNaN pool + lazy slice 0-ULP\n");
}

void run_measured_extension_suite() {
    namespace ds = vf::dsv41;
    namespace fused = ds::moe_fused;
    using vf::QuantMode;
    struct Bank {
        QuantMode mode;
        int group, gate, down;
        bool rotated;
        std::vector<std::pair<int, int>> bands;
        bool isolate_every_point = false;
    };
    const Bank banks[] = {
        {QuantMode::mxfp4, 32, 4, 4, false, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 2, 2, false, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 3, 3, false, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 32, 4, 6, false, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 32, 3, 4, false, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 2, 2, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 3, 3, true, {{129, 160}, {161, 192}, {193, 224}}},
        {QuantMode::affine, 64, 4, 4, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 2, 3, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}},
        {QuantMode::affine, 64, 2, 3, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 2, 4, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 2, 2, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 4, 4, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 2, 4, true, {{160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 3, 3, true, {{129, 160}, {160, 192}, {192, 224}}},
        {QuantMode::affine, 64, 5, 5, true, {{129, 160}, {161, 192}}},
    };

    const Bank new_banks[] = {
        {QuantMode::affine, 32, 3, 3, true, {{224, 255}}},
        {QuantMode::affine, 32, 2, 3, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 3, 4, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 4, 4, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 4, 6, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 32, 5, 5, true, {{129, 160}, {160, 192}, {192, 224}}},
        {QuantMode::affine, 64, 3, 4, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 3, 4, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 3, 6, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 3, 6, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
        {QuantMode::affine, 64, 4, 6, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}},
    };

    const Bank qualified_tails[] = {
        {QuantMode::affine, 64, 5, 5, false, {{192, 224}, {224, 255}}, true},
        {QuantMode::affine, 64, 6, 6, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 64, 8, 8, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 32, 5, 5, true, {{224, 255}}, true},
        {QuantMode::affine, 32, 2, 4, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 32, 3, 6, true, {{129, 160}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 64, 4, 6, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 64, 5, 5, false, {{129, 160}, {160, 192}}, true},
        {QuantMode::affine, 64, 5, 6, false, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 64, 5, 6, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 64, 6, 6, true, {{129, 160}, {160, 192}, {192, 224}, {224, 255}}, true},
        {QuantMode::affine, 128, 2, 2, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 2, 3, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 2, 4, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 3, 3, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 3, 4, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 3, 6, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 4, 4, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 4, 6, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 5, 5, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 5, 6, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 6, 6, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 128, 8, 8, true, {{129, 160}, {161, 192}, {193, 224}, {225, 255}}, true},
        {QuantMode::affine, 32, 5, 6, true, {{193, 224}, {225, 255}}, true},
        {QuantMode::affine, 32, 6, 6, true, {{225, 255}}, true},
        {QuantMode::affine, 32, 8, 8, true, {{225, 255}}, true},
    };

    const Bank qualified_rows[] = {
        {QuantMode::affine, 32, 2, 2, false, {{1, 1}, {3, 3}, {5, 7}, {9, 15}}},
        {QuantMode::affine, 32, 2, 2, true, {{2, 14}, {16, 16}}},
        {QuantMode::affine, 32, 2, 3, false, {{3, 3}}},
        {QuantMode::affine, 32, 2, 3, true, {{1, 1}}},
        {QuantMode::affine, 32, 2, 4, false, {{9, 9}}},
        {QuantMode::affine, 32, 2, 4, true, {{1, 1}, {2, 2}}},
        {QuantMode::affine, 32, 3, 3, true, {{1, 1}, {2, 2}}},
        {QuantMode::affine, 32, 3, 4, false, {{1, 1}, {2, 2}}},
        {QuantMode::affine, 32, 3, 4, true, {{1, 1}, {2, 3}, {13, 13}}},
        {QuantMode::affine, 32, 3, 6, false, {{1, 1}}},
        {QuantMode::affine, 32, 3, 6, true, {{3, 3}}},
        {QuantMode::affine, 128, 2, 2, false, {{3, 3}}},
        {QuantMode::affine, 128, 2, 2, true, {{2, 5}, {7, 8}, {11, 16}}},
        {QuantMode::affine, 128, 2, 3, true, {{1, 1}, {12, 12}}},
        {QuantMode::affine, 128, 2, 4, true, {{1, 1}, {2, 3}}},
        {QuantMode::affine, 128, 3, 3, true, {{3, 3}}},
        {QuantMode::affine, 128, 3, 4, true, {{5, 5}}},
        {QuantMode::affine, 128, 3, 6, true, {{3, 3}}},
    };

    const Bank qualified_compact[] = {
        {QuantMode::affine, 32, 2, 2, false, {{17, 17}, {33, 33}, {65, 128}}},
        {QuantMode::affine, 32, 2, 2, true, {{17, 17}, {96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 2, 3, false, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 2, 3, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 2, 4, false, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 2, 4, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 3, 3, true, {{17, 17}, {96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 3, 4, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 32, 3, 6, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 2, 2, false, {{17, 32}, {33, 33}, {48, 48}, {65, 65}, {96, 96}}},
        {QuantMode::affine, 128, 2, 2, true, {{24, 24}, {32, 32}, {33, 64}, {65, 128}}},
        {QuantMode::affine, 128, 2, 3, false, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 2, 3, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 2, 4, false, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 2, 4, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 3, 3, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 3, 4, true, {{96, 96}, {128, 128}}},
        {QuantMode::affine, 128, 3, 6, true, {{96, 96}, {128, 128}}},
    };

    // Compare dispatch with the prior admission table across every supported bank and width.
    constexpr auto base_admitted = [](int rows, fused::W13Layout w13, int down, bool rotated) {
        const bool wide = rows == 129 || rows == 160 || rows == 192 || rows == 224 || rows == 255;
        if (w13.mode == QuantMode::mxfp4) return wide && !rotated && w13.group_size == 32 &&
                                                 w13.bits == 4 && down == 4;
        if (w13.group_size == 64) {
            return wide && ((w13.bits == 2 && down == 3) || (w13.bits == down &&
                (down == 2 || down == 3 || down == 4 || (!rotated && (down == 5 || down == 6 || down == 8)))));
        }
        if (rotated) return false;
        const bool shared = rows == 4 || rows == 16 || rows == 32 || rows == 64 || rows == 128;
        if (w13.group_size == 32 && w13.bits == 4 && down == 6) return wide;
        if (w13.group_size == 32 && w13.bits == 3 && down == 4) return shared || wide;
        if (w13.bits != down) return false;
        const bool tail = w13.group_size == 32 ? wide : rows == 255;
        if (down == 2) return shared || tail || rows == 2 || rows == 8;
        return down == 3 && (shared || tail || rows == 8 ||
                             (w13.group_size == 32 && (rows == 1 || rows == 2)));
    };
    for (const auto mode : {QuantMode::affine, QuantMode::mxfp4}) {
        for (const int group : {32, 64, 128}) for (const int gate : {2, 3, 4, 5, 6, 8}) {
            if (mode == QuantMode::mxfp4 && (group != 32 || gate != 4)) continue;
            for (const int down : {2, 3, 4, 5, 6, 8}) for (const bool rotated : {false, true}) {
                const fused::W13Layout w13{mode, gate, group};
                for (int rows = 0; rows <= 256; ++rows) {
                    const auto covers = [&](const Bank& bank) {
                        return rotated == bank.rotated && mode == bank.mode && group == bank.group &&
                            gate == bank.gate && down == bank.down &&
                            std::ranges::any_of(bank.bands, [&](const auto& band) {
                                return rows >= band.first && rows <= band.second;
                            });
                    };
                    const bool added = std::ranges::any_of(banks, covers) ||
                        std::ranges::any_of(new_banks, covers) ||
                        std::ranges::any_of(qualified_tails, covers) ||
                        std::ranges::any_of(qualified_rows, covers) ||
                        std::ranges::any_of(qualified_compact, covers);
                    require_true(fused::measured_extension(rows, w13, {group, down}, rotated) ==
                                 (added || base_admitted(rows, w13, down, rotated)),
                                 "measured MoE width admission changed outside the qualified bands");
                    for (const int down_group : {32, 64, 128}) {
                        if (down_group == group) continue;
                        require_true(!fused::measured_extension(rows, w13, {down_group, down}, rotated),
                                     "measured MoE admission requires matching group sizes");
                    }
                }
            }
        }
    }

    constexpr int experts = 384, hidden = 5120, inter = 2304, topk = 6;
    constexpr float limit = 10.0f;
    const std::string ep = "layer.ffn.experts";
    std::vector<Bank> gpu_banks(std::begin(banks), std::end(banks));
    gpu_banks.insert(gpu_banks.end(), std::begin(new_banks), std::end(new_banks));
    gpu_banks.insert(gpu_banks.end(), std::begin(qualified_tails), std::end(qualified_tails));
    gpu_banks.insert(gpu_banks.end(), std::begin(qualified_rows), std::end(qualified_rows));
    gpu_banks.insert(gpu_banks.end(), std::begin(qualified_compact), std::end(qualified_compact));
    for (const auto& bank_shape : gpu_banks) {
        const bool mxfp4 = bank_shape.mode == QuantMode::mxfp4;
        const int group = bank_shape.group;
        vf::Weights weights;
        for (const auto& [suffix, out, in, bits, seed] : std::array{
                 std::tuple{".w1", inter, hidden, bank_shape.gate, 480u},
                 std::tuple{".w3", inter, hidden, bank_shape.gate, 490u},
                 std::tuple{".w2", hidden, inter, bank_shape.down, 500u}}) {
            const auto key = ep + suffix;
            const mx::Shape wshape{experts, out, in * bits / 32};
            const int words = experts * out * (in * bits / 32);
            auto padded = mx::random::bits({words + 1}, 4, mx::random::key(seed));
            mx::eval(padded);
            auto packed = mx::reshape(mx::slice(padded, {1}, {words + 1}), wshape);
            const mx::Shape sshape{experts, out, in / group};
            auto scales = mxfp4 ? make_e8m0_scales(sshape, seed + 1, 120, 125)
                                : make_sb_bf16(sshape, seed + 1);
            mx::eval(packed, scales);
            require_true(packed.offset() == 4 && packed.flags().row_contiguous,
                         "expected a row-contiguous expert bank at a 4-byte offset");
            weights.tensors.emplace(key + ".weight", std::move(packed));
            weights.tensors.emplace(key + ".scales", std::move(scales));
            if (!mxfp4) {
                auto biases = make_sb_bf16(sshape, seed + 2);
                mx::eval(biases);
                weights.tensors.emplace(key + ".biases", std::move(biases));
            }
            weights.overrides.emplace(key, vf::Quant{group, bits});
            weights.modes.emplace(key, bank_shape.mode);
            mx::synchronize();
            mx::clear_cache();
        }
        vf::oqh::Topology rotation;
        if (bank_shape.rotated) {
            for (const auto& [suffix, cols] : std::array{
                     std::pair{".w1", hidden}, std::pair{".w3", hidden}, std::pair{".w2", inter}}) {
                const std::vector<uint32_t> signs(cols / 32, 0x1837f64bu);
                rotation.add(ep + suffix, 256, cols, signs.data(), signs.size());
            }
        }
        const auto* masks = rotation.find(ep);
        require_true(bank_shape.rotated == (masks != nullptr), "expected measured bank rotation");
        if (masks) {
            require_true(masks->gate && masks->gate == masks->up && masks->down,
                         "expected shared gate and up rotation plus down rotation");
        }
        const auto check_stock = [&](int rows) {
            if (rows < 1 || rows > fused::kMaxPrefillRows ||
                (rows <= fused::kMaxRows && (mxfp4 || group == 64 || bank_shape.gate > 3)) ||
                fused::measured_extension(rows, {bank_shape.mode, bank_shape.gate, group},
                                          {group, bank_shape.down}, bank_shape.rotated)) return;
            const auto x = make_distinct_lanes_bf16(rows, hidden, 550 + rows);
            const auto [ids, sw] = ds::sort_moe_routes(make_unsorted_routes(
                rows, topk, experts, OverlapKind::partial_random, 560 + rows));
            const auto feed = masks ? vf::oqh::fwht(x, *masks->gate) : x;
            const auto before = fused::calls;
            require_true(!fused::project_routed(feed, ids, sw, weights, ep, limit,
                                               masks ? masks->down.get() : nullptr) &&
                         fused::calls == before, "unqualified width must use stock");
        };
        const auto tail_rows = std::views::iota(129, 256);
        const auto unqualified = std::ranges::find_if(tail_rows, [&](int rows) {
            return !fused::measured_extension(rows, {bank_shape.mode, bank_shape.gate, group},
                                              {group, bank_shape.down}, bank_shape.rotated);
        });
        if (unqualified != tail_rows.end()) check_stock(*unqualified);
        std::set<int> checked_rows;
        for (const auto& [first, last] : bank_shape.bands) {
            check_stock(first - 1);
            check_stock(last + 1);
            const int middle = first == 224 && last == 255 ? 240 : (first + last) / 2;
            for (const int rows : {first, middle, last}) {
                if (!checked_rows.insert(rows).second) continue;
                const auto tag = "measured_extension_g" + std::to_string(group) + "_b" +
                    std::to_string(bank_shape.gate) + "_" + std::to_string(bank_shape.down) +
                    (bank_shape.rotated ? "_rotated_R" : "_R") +
                    std::to_string(rows);
                const auto x = make_distinct_lanes_bf16(rows, hidden, 550 + rows);
                const auto [ids, sw] = ds::sort_moe_routes(make_unsorted_routes(
                    rows, topk, experts, OverlapKind::partial_random, 560 + rows));
                const auto project = [&](const array& input) {
                    const auto before = fused::calls;
                    const auto before_union = fused::w2_union_calls;
                    const auto before_compact = fused::w2_compact_calls;
                    const auto feed = masks ? vf::oqh::fwht(input, *masks->gate) : input;
                    auto got = fused::project_routed(feed, ids, sw, weights, ep, limit,
                                                     masks ? masks->down.get() : nullptr);
                    require_true(got.has_value() && fused::calls == before + 1,
                                 tag + " must use fused expert projections");
                    if (!mxfp4) {
                        const bool compact = rows > fused::kSmallMaxRows;
                        require_true(fused::w2_union_calls == before_union + (rows > 1 && !compact) &&
                                     fused::w2_compact_calls == before_compact + compact,
                                     tag + " must use the width-specific down projection");
                    }
                    return *got;
                };
                const auto feed = masks ? vf::oqh::fwht(x, *masks->gate) : x;
                const auto expanded = mx::expand_dims(mx::expand_dims(feed, 1), 2);
                const auto gate = weights.expert(expanded, ids, ep + ".w1");
                const auto up = weights.expert(expanded, ids, ep + ".w3");
                auto act = mx::astype(mx::multiply(ds::swiglu_clamped(gate, up, limit),
                                                  mx::expand_dims(mx::expand_dims(sw, -1), -1)), mx::bfloat16);
                if (masks) act = vf::oqh::fwht(act, *masks->down);
                const auto ref = mx::squeeze(weights.expert(act, ids, ep + ".w2"), 2);
                const auto got = project(x);
                require_memcmp_bf16(ref, got, tag);
                if (rows > 4 && (rows == middle || bank_shape.isolate_every_point)) {
                    mx::eval(x);
                    std::vector<mx::bfloat16_t> values(x.data<mx::bfloat16_t>(),
                                                      x.data<mx::bfloat16_t>() + x.size());
                    values[hidden] = mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN());
                    values[2 * hidden] = mx::bfloat16_t(std::numeric_limits<float>::infinity());
                    values[3 * hidden] = mx::bfloat16_t(-std::numeric_limits<float>::infinity());
                    const auto poisoned = project(array(values.data(), {rows, hidden}, mx::bfloat16));
                    for (const auto& [lo, hi] : {std::pair{0, 1}, std::pair{4, rows}}) {
                        require_memcmp_bf16(mx::slice(got, {lo, 0, 0}, {hi, topk, hidden}),
                                            mx::slice(poisoned, {lo, 0, 0}, {hi, topk, hidden}),
                                            tag + "_nonfinite_isolation");
                    }
                }
            }
        }
        weights.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }
    std::printf("PASS [measured_extension]: admission, GPU 0-ULP, 4-byte offsets and nonfinite isolation\n");
}

void run_cold_dram_mxfp4_bench() {
    constexpr int num_experts = 128;
    constexpr int hidden = 5120;
    constexpr int inter = 2304;
    constexpr int topk = 3;
    constexpr int gs = 32;
    constexpr int bits = 4;
    constexpr float swiglu_limit = 10.0f;

    // 64 MiB SLC flush buffer to guarantee cold DRAM reads between timed calls.
    auto flush_buf = mx::zeros({16 << 20}, mx::uint32);
    mx::eval(flush_buf);

    vf::Weights weights;
    const std::string ffn = "mtp.0.ffn";
    const std::string ep = ffn + ".experts";
    auto w1_w = make_full_u32({num_experts, inter, hidden / 8}, 95001u);
    auto w1_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 95002u, 120, 129);
    auto w3_w = make_full_u32({num_experts, inter, hidden / 8}, 95003u);
    auto w3_s = make_e8m0_scales({num_experts, inter, hidden / gs}, 95004u, 120, 129);
    auto w2_w = make_full_u32({num_experts, hidden, inter / 8}, 95005u);
    auto w2_s = make_e8m0_scales({num_experts, hidden, inter / gs}, 95006u, 120, 129);
    mx::eval(w1_w, w1_s, w3_w, w3_s, w2_w, w2_s);

    auto attach = [&](const std::string& key, array w, array s) {
        weights.tensors.emplace(key + ".weight", std::move(w));
        weights.tensors.emplace(key + ".scales", std::move(s));
        weights.overrides.emplace(key, vf::Quant{gs, bits});
        weights.modes.emplace(key, vf::QuantMode::mxfp4);
    };
    attach(ep + ".w1", w1_w, w1_s);
    attach(ep + ".w3", w3_w, w3_s);
    attach(ep + ".w2", w2_w, w2_s);
    add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, 95100u);

    vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
    cfg.moe_experts = num_experts;
    cfg.moe_topk = topk;
    cfg.swiglu_limit = swiglu_limit;

    auto flush_slc = [&]() {
        auto s = mx::sum(flush_buf);
        mx::eval(s);
        mx::synchronize();
    };

    struct BenchCase {
        const char* name;
        int rows;
        bool dspark_repeat;
    };
    const std::vector<BenchCase> cases = {
        {"R5_dspark_W1", 5, true},
        {"R10_dspark_W2", 10, true},
        {"R20_dspark_W4", 20, true},
        {"R5_disjoint", 5, false},
        {"R20_disjoint", 20, false},
    };

    for (const auto& bc : cases) {
        auto x = make_distinct_lanes_bf16(bc.rows, hidden, 95200u + static_cast<uint64_t>(bc.rows) * 17u);
        const auto sel = bc.dspark_repeat
            ? make_dspark_routes(bc.rows / 5, topk, num_experts, 95300u + static_cast<uint32_t>(bc.rows))
            : make_unsorted_routes(bc.rows, topk, num_experts, OverlapKind::disjoint,
                                   95400u + static_cast<uint32_t>(bc.rows));
        mx::eval(x);

        const auto ord = mx::argsort(sel.indices, -1);
        const auto sidx = mx::take_along_axis(sel.indices, ord, -1);
        const auto sw = mx::take_along_axis(sel.weights, ord, -1);
        mx::eval(sidx, sw);

        auto run_once = [&](bool use_fused) -> double {
            flush_slc();
            const auto t0 = std::chrono::steady_clock::now();
            array out(0.0f);
            if (use_fused) {
                auto res = vf::dsv41::moe_fused::project_routed(x, sidx, sw, weights, ep, swiglu_limit);
                require_true(res.has_value(), "bench fused must run");
                out = std::move(*res);
            } else {
                auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
                auto g = weights.expert(x_exp, sidx, ep + ".w1");
                auto u = weights.expert(x_exp, sidx, ep + ".w3");
                auto act = vf::dsv41::swiglu_clamped(g, u, swiglu_limit);
                auto wact = mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                                       mx::bfloat16);
                out = mx::squeeze(weights.expert(wact, sidx, ep + ".w2"), 2);
            }
            mx::eval(out);
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        // Warmup both A and B.
        for (int i = 0; i < 3; ++i) {
            (void)run_once(false);
            (void)run_once(true);
        }

        // Alternating AB/BA (10 pairs = 10 A + 10 B).
        constexpr int pairs = 10;
        std::vector<double> stock_us, fused_us;
        stock_us.reserve(pairs);
        fused_us.reserve(pairs);
        for (int p = 0; p < pairs; ++p) {
            if ((p & 1) == 0) {
                stock_us.push_back(run_once(false));
                fused_us.push_back(run_once(true));
            } else {
                fused_us.push_back(run_once(true));
                stock_us.push_back(run_once(false));
            }
        }
        std::sort(stock_us.begin(), stock_us.end());
        std::sort(fused_us.begin(), fused_us.end());
        const double stock_med = 0.5 * (stock_us[pairs / 2 - 1] + stock_us[pairs / 2]);
        const double fused_med = 0.5 * (fused_us[pairs / 2 - 1] + fused_us[pairs / 2]);
        const double pct = (fused_med - stock_med) / stock_med * 100.0;
        std::printf("MXFP4_BENCH [%s E=%d topk=%d]: stock_med=%.1f us fused_med=%.1f us delta=%+.1f%% speedup=%.2fx\n",
                    bc.name, num_experts, topk, stock_med, fused_med, pct, stock_med / fused_med);
    }
    weights.tensors.clear();
    mx::clear_cache();
    mx::synchronize();
}

void run_cold_dram_bench() {
    constexpr int num_experts = 384;
    constexpr int hidden = 5120;
    constexpr int inter = 2304;
    constexpr int topk = 6;
    constexpr int gs = 64;
    constexpr float swiglu_limit = 7.0f;

    // 64 MiB flush buffer to evict SLC between timed calls.
    auto flush_buf = mx::zeros({16 << 20}, mx::uint32);
    mx::eval(flush_buf);

    for (auto [w13_bits, w2_bits, tag] : std::vector<std::tuple<int, int, const char*>>{
             {2, 3, "b2_3"}, {3, 3, "b3_3"}}) {
        vf::Weights weights;
        const std::string ffn = "layer.ffn";
        const std::string ep = ffn + ".experts";
        const uint64_t base_seed = 90000u + static_cast<uint64_t>(w13_bits) * 100u + static_cast<uint64_t>(w2_bits);

        auto w1_w = make_full_u32({num_experts, inter, (hidden * w13_bits) / 32}, base_seed + 1u);
        auto w1_s = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 2u);
        auto w1_b = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 3u);
        auto w3_w = make_full_u32({num_experts, inter, (hidden * w13_bits) / 32}, base_seed + 4u);
        auto w3_s = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 5u);
        auto w3_b = make_sb_bf16({num_experts, inter, hidden / gs}, base_seed + 6u);
        auto w2_w = make_full_u32({num_experts, hidden, (inter * w2_bits) / 32}, base_seed + 7u);
        auto w2_s = make_sb_bf16({num_experts, hidden, inter / gs}, base_seed + 8u);
        auto w2_b = make_sb_bf16({num_experts, hidden, inter / gs}, base_seed + 9u);
        mx::eval(w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, w2_w, w2_s, w2_b);

        auto attach = [&](const std::string& key, array w, array s, array b, int bits) {
            weights.tensors.emplace(key + ".weight", std::move(w));
            weights.tensors.emplace(key + ".scales", std::move(s));
            weights.tensors.emplace(key + ".biases", std::move(b));
            weights.overrides.emplace(key, vf::Quant{gs, bits});
            weights.modes.emplace(key, vf::QuantMode::affine);
        };
        attach(ep + ".w1", w1_w, w1_s, w1_b, w13_bits);
        attach(ep + ".w3", w3_w, w3_s, w3_b, w13_bits);
        attach(ep + ".w2", w2_w, w2_s, w2_b, w2_bits);
        add_shared_experts(weights, ffn + ".shared_experts", hidden, inter, base_seed + 20u);

        vf::dsv41::Config cfg = vf::dsv41::Config::production_40();
        cfg.swiglu_limit = swiglu_limit;

        auto flush_slc = [&]() {
            auto s = mx::sum(flush_buf);
            mx::eval(s);
            mx::synchronize();
        };

        for (int width : {16, 32, 64, 128}) {
            auto x = make_distinct_lanes_bf16(width, hidden, base_seed + 100u + static_cast<uint64_t>(width));
            auto sel = make_unsorted_routes(width, topk, num_experts, OverlapKind::partial_random,
                                            static_cast<uint32_t>(base_seed + 200u + width));
            mx::eval(x);

            auto measure_us = [&](bool use_fused) {
                if (use_fused) {
                    unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
                } else {
                    setenv("VESPERFORGE_DSV41_MOE_FUSED", "0", 1);
                }
                // Warmup
                for (int i = 0; i < 2; ++i) {
                    auto out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
                    mx::eval(out);
                    mx::synchronize();
                }
                constexpr int iters = 7;
                std::vector<double> samples;
                samples.reserve(iters);
                for (int i = 0; i < iters; ++i) {
                    flush_slc();
                    const auto t0 = std::chrono::steady_clock::now();
                    auto out = vf::dsv41::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1);
                    mx::eval(out);
                    mx::synchronize();
                    const auto t1 = std::chrono::steady_clock::now();
                    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
                unsetenv("VESPERFORGE_DSV41_MOE_FUSED");
                std::sort(samples.begin(), samples.end());
                return samples[iters / 2];
            };

            const double stock_us = measure_us(false);
            const double fused_us = measure_us(true);
            std::printf("BENCH [%s E=%d topk=%d R=%d]: stock=%.1f us fused=%.1f us speedup=%.2fx\n",
                        tag, num_experts, topk, width, stock_us, fused_us, stock_us / fused_us);
        }
        weights.tensors.clear();
        mx::clear_cache();
        mx::synchronize();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool full_experts = argc == 2 && std::string_view(argv[1]) == "--full-experts";
        const bool bench_only = argc == 2 && std::string_view(argv[1]) == "--bench";
        const bool bench_mxfp4 = argc == 2 && std::string_view(argv[1]) == "--bench-mxfp4";
        if (argc != 1 && !full_experts && !bench_only && !bench_mxfp4) {
            std::fprintf(stderr, "usage: %s [--full-experts|--bench|--bench-mxfp4]\n", argv[0]);
            return 2;
        }
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(128 << 20);
        if (bench_only) {
            run_cold_dram_bench();
            return 0;
        }
        if (bench_mxfp4) {
            run_cold_dram_mxfp4_bench();
            return 0;
        }
        test_bf16_router_parity();
        run_exhaustive_codes_and_guards();
        run_mxfp4_zero_ulp_suite();
        run_generalized_affine_zero_ulp_suite();
        test_seg_nax_compact_bm32_parity();
        run_measured_extension_suite();
        // Keep production matrix dimensions for each expert while bounding local memory.
        const int experts = full_experts ? 384 : 16 * 6;
        run_production_type_suite("prod_type22_lim7", 2, 2, 7.0f, experts);
        run_production_type_suite("prod_type23_lim7", 2, 3, 7.0f, experts);
        run_production_type_suite("prod_type33_lim10", 3, 3, 10.0f, experts);
        std::printf("ALL native_dsv41_moe_fused TESTS PASSED (0-ULP)\n");
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "ERROR: %s\n", err.what());
        return 1;
    }
}
