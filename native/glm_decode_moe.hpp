#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"

#include "dsv41_moe_fused.hpp"
#include "flash_decode_moe.hpp"
#include "glm_decode_profile.hpp"
#include "oqh_fwht.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>

namespace vf::glm_decode_moe {

inline constexpr int width = 4096;
inline constexpr int intermediate = 2048;
inline constexpr int experts = 288;
inline constexpr int top_k = 8;

using flash_decode_moe::Projection;
using flash_decode_moe::projection;

struct Plan {
    Projection gate;
    Projection up;
    Projection down;
    Projection shared_gate;
    Projection shared_up;
    Projection shared_down;
    int routed_group = 64;
    int shared_group = 64;
    // Rotations of an `omlx_oqh` bank, bound with its weights so every launch applies them.
    // Gate and up read `input` rotated, down reads each routed activation rotated by
    // `down_rotation`, and the shared expert reads the unrotated input and activation.
    std::shared_ptr<const oqh::Mask> input = nullptr;
    std::shared_ptr<const oqh::Mask> down_rotation = nullptr;
    int routed_bits = 4;
    int down_bits = routed_bits;
    int down_group = routed_group;
    int shared_bits = 8;
    int shared_down_bits = shared_bits;
    int shared_down_group = shared_group;

    bool rotated() const { return input || down_rotation; }
    // Whether a launch that wants the shared expert fused can fuse it.
    bool fuses_shared(bool want) const;
};

// VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED=0 disables fusing the shared expert into
// rotated (`omlx_oqh`) GLM decode MoE launches, falling back to the separate shared MLP.
inline bool rotated_shared_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GLM_DECODE_MOE_ROTATED_SHARED");
    return !value || std::string_view(value) != "0";
}

inline bool Plan::fuses_shared(bool want) const {
    return want && (!rotated() || rotated_shared_enabled());
}

// Fused bindings derived from the weights, keyed by the call's precision plan.
struct State {
    precision::PlanCache<Plan> plans;
};

struct Counts {
    uint64_t layers = 0;
    uint64_t verified = 0;
    uint64_t rotated_shared_layers = 0;
    std::array<uint64_t, 5> batched_layers{};
    std::array<uint64_t, 5> batched_verified{};
    std::array<uint64_t, 5> shared_layers{};
    std::array<uint64_t, 5> shared_verified{};
};

inline thread_local Counts counts;

inline bool batched_enabled(int width) {
    return glm_decode_profile::allows(glm_decode_profile::routed_widths(), width);
}

inline bool batch_shared_enabled(int width) {
    return glm_decode_profile::allows(glm_decode_profile::shared_moe_widths(), width);
}

// The rotations a fused plan of bank `name` binds, or null when the fused kernels cannot
// run it: they feed one input row to gate and up, so their signs must be equal.
inline std::optional<std::pair<std::shared_ptr<const oqh::Mask>, std::shared_ptr<const oqh::Mask>>>
fused_rotation(const Weights& w, const std::string& name) {
    const auto* bank = w.rotation(name + ".switch_mlp");
    if (!bank) {
        return std::pair{nullptr, nullptr};
    }
    if (bank->gate != bank->up) {
        return std::nullopt;
    }
    return std::pair{bank->gate, bank->down};
}

inline std::optional<Plan> make_plan(const Weights& w, const std::string& name) {
    const auto rotation = fused_rotation(w, name);
    if (!rotation) {
        return std::nullopt;
    }
    const auto routed = name + ".switch_mlp.";
    const auto shared = name + ".shared_experts.";
    const auto gq = w.quant(routed + "gate_proj");
    const auto uq = w.quant(routed + "up_proj");
    const auto dq = w.quant(routed + "down_proj");
    const auto sgq = w.quant(shared + "gate_proj");
    const auto suq = w.quant(shared + "up_proj");
    const auto sdq = w.quant(shared + "down_proj");
    if (uq.bits != gq.bits || uq.group_size != gq.group_size ||
        suq.bits != sgq.bits || suq.group_size != sgq.group_size ||
        !flash_decode_moe::supported_qmv(gq.bits, gq.group_size, width) ||
        !flash_decode_moe::supported_qmv(dq.bits, dq.group_size, intermediate) ||
        !flash_decode_moe::supported_qmv(sgq.bits, sgq.group_size, width) ||
        !flash_decode_moe::supported_qmv(sdq.bits, sdq.group_size, intermediate)) {
        return std::nullopt;
    }
    auto gate = projection(w, routed + "gate_proj", width, intermediate, gq.bits, gq.group_size, experts, true);
    auto up = projection(w, routed + "up_proj", width, intermediate, uq.bits, uq.group_size, experts, true);
    auto down = projection(w, routed + "down_proj", intermediate, width, dq.bits, dq.group_size, experts, true);
    auto shared_gate = projection(w, shared + "gate_proj", width, intermediate, sgq.bits, sgq.group_size, 0, false);
    auto shared_up = projection(w, shared + "up_proj", width, intermediate, suq.bits, suq.group_size, 0, false);
    auto shared_down = projection(w, shared + "down_proj", intermediate, width, sdq.bits, sdq.group_size, 0, false);
    if (!gate || !up || !down || !shared_gate || !shared_up || !shared_down) {
        return std::nullopt;
    }
    return Plan{*gate, *up, *down, *shared_gate, *shared_up, *shared_down,
                gq.group_size, sgq.group_size, rotation->first, rotation->second,
                gq.bits, dq.bits, dq.group_size, sgq.bits, sdq.bits, sdq.group_size};
}

// Share the affine dot-product helpers and traverse each expert tile for two
// hits at a time. Apply GLM's BF16 clamp and activation before the down projection.
inline constexpr const char* union_gate_up_header = R"metal(
template <int BITS, int GS, int V, int K, int N, int TOPK, int RPS, int H, bool USE_LUT>
inline void glm_union_gate_up_tile(const device bfloat* x, const device uint32_t* w1,
                                   const device bfloat* s1, const device bfloat* b1,
                                   const device uint32_t* w3, const device bfloat* s3,
                                   const device bfloat* b3, const device uint* hits,
                                   uint expert, uint col, uint lane, device bfloat* out,
                                   const threadgroup float2* lut6) {
    constexpr uint STEP = 32 * V;
    constexpr size_t W_STRIDE = size_t(K) * size_t(BITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const size_t word = row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
    const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
    uint routes[H];
    size_t inputs[H];
    float gate[H][RPS] = {};
    float up[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = size_t(routes[h] / TOPK) * size_t(K) + size_t(lane * V);
    }

    for (uint k = 0; k < K; k += STEP) {
        float values[H][V];
        float sums[H];
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            sums[h] = dsv41_load_vec<BITS, V>(x + inputs[h] + k, values[h]);
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const size_t offset = word + size_t(k) * size_t(BITS) / 8 + size_t(r) * W_STRIDE;
            const size_t affine = group + size_t(k / GS) + size_t(r) * G_STRIDE;
            const float gs = float(s1[affine]);
            const float gb = float(b1[affine]);
            const float us = float(s3[affine]);
            const float ub = float(b3[affine]);
            Dsv41Packed<BITS, V> g;
            Dsv41Packed<BITS, V> u;
            g.load((const device uint8_t*)w1 + offset);
            u.load((const device uint8_t*)w3 + offset);
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                gate[h][r] += g.dot(values[h], gs, gb, sums[h], lut6, USE_LUT);
                up[h][r] += u.dot(values[h], us, ub, sums[h], lut6, USE_LUT);
            }
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float gate_sum = simd_sum(gate[h][r]);
            const float up_sum = simd_sum(up[h][r]);
            if (lane == 0) {
                const float gate_value = float(bfloat(gate_sum));
                const float up_value = float(bfloat(up_sum));
                // Comparisons leave NaNs in the original row.
                const bfloat gc = bfloat(gate_value > 10.0f ? 10.0f : gate_value);
                const bfloat uc = bfloat(up_value < -10.0f ? -10.0f :
                                        (up_value > 10.0f ? 10.0f : up_value));
                const float g = float(gc);
                const bfloat denom = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
                const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
                const bfloat sigmoid = g < 0.0f ? y : bfloat(1.0f - float(y));
                const bfloat silu = bfloat(g * float(sigmoid));
                out[size_t(routes[h]) * size_t(N) + size_t(col + r)] =
                    bfloat(float(silu) * float(uc));
            }
        }
    }
}
)metal";

inline Array union_gate_up(const Array& x, const Projection& gate, const Projection& up,
                           const Array& table, const Array& hits, bool compact,
                           int bits, int group) {
    namespace ds = dsv41::moe_fused;
    static const auto kernel = vf::metal_kernel(
        "vf_glm_moe_union_gate_up", {"x", "w1", "s1", "b1", "w3", "s3", "b3", "table", "hits"},
        {"out"}, R"metal(
const size_t slot = threadgroup_position_in_grid.z;
const device uint* entry = table + slot * (COMPACT ? 3 : TABLE_STRIDE);
const uint count = entry[0];
if (count == 0) return;
threadgroup float2 lut6[USE_LUT ? 64 : 1];
if constexpr (USE_LUT) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) lut6[tid] = float2(tid & 7, tid & 56);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = entry[1];
const device uint* routes = COMPACT ? hits + entry[2] : entry + 2;
uint h = 0;
for (; h + 1 < count; h += 2) {
    glm_union_gate_up_tile<BITS, GS, V, H, I, TOPK, RPS, 2, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, routes + h, expert, col, lane, out, lut6);
}
if (h < count) {
    glm_union_gate_up_tile<BITS, GS, V, H, I, TOPK, RPS, 1, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, routes + h, expert, col, lane, out, lut6);
}
)metal", std::string(ds::kMoeQuantHeader) + ds::kPackedQuantHeader + union_gate_up_header);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = ds::affine_values_per_thread(bits, group, width);
    return kernel({x, gate.packed, gate.scales, gate.biases, up.packed, up.scales, up.biases, table, hits},
                  {{x.shape(0), top_k, 1, intermediate}}, {mx::bfloat16},
                  {intermediate / rps * 32, 1, table.shape(0)}, {sg * 32, 1, 1},
                  {{"COMPACT", compact}, {"TABLE_STRIDE", ds::kMaxTableStride}, {"BITS", bits},
                   {"GS", group}, {"V", v}, {"H", width}, {"I", intermediate}, {"TOPK", top_k},
                   {"SG", sg}, {"RPS", rps}, {"USE_LUT", bits == 3 && v == 16}},
                  std::nullopt, false, {})[0];
}

inline constexpr int union_direct_sum_min_rows = 64;

// Reduce the BF16 down outputs in their original slot order. Each lane
// accumulates one output column in FP32.
inline Array union_weighted_sum(const Array& down, const Array& weights) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_moe_union_weighted_sum", {"down", "weights"}, {"out"}, R"metal(
#pragma clang fp contract(off)
const size_t row = thread_position_in_grid.y;
const size_t column = thread_position_in_grid.x;
float sum = 0.0f;
for (uint slot = 0; slot < K; ++slot) {
    const size_t route = row * K + slot;
    const float product = float(down[route * H + column]) * weights[route];
    sum = (product + 0.0f) + sum;
}
out[row * H + column] = bfloat(sum);
)metal");
    return kernel({down, weights}, {{down.shape(0), width}}, {mx::bfloat16},
                  {width, down.shape(0), 1}, {128, 1, 1},
                  {{"H", width}, {"K", top_k}}, std::nullopt, false, {})[0];
}

// Set VESPERFORGE_GLM_UNION_MOE=0 to use the stock expert path.
inline bool union_enabled() {
    const char* value = std::getenv("VESPERFORGE_GLM_UNION_MOE");
    return !value || std::string_view(value) != "0";
}

using UnionKey = std::tuple<int, int, int, int, bool>; // Experts, gate bits, down bits, group, rotation.

struct UnionProfile {
    UnionKey key;
    std::initializer_list<int> prefill;
    std::initializer_list<int> batch;
    std::initializer_list<std::pair<int, int>> prefill_bands = {};
};

// Admit only widths that win in both AB and BA order at 0 ULP and no higher peak.
inline constexpr UnionProfile union_profiles[] = {
    {{288, 2, 2, 64, false}, {2, 4, 8, 16, 32, 64, 128, 143}, {}},
    {{288, 2, 2, 64, true}, {1, 2, 4, 8, 16, 32, 64, 128, 143}, {}},
    {{288, 3, 3, 64, false}, {16, 32, 64}, {}},
    {{288, 3, 3, 64, true}, {32, 64}, {}},
    {{288, 4, 4, 64, false}, {8, 16, 32, 64, 128, 143}, {}},
    {{288, 4, 4, 64, true}, {4, 32, 64, 128, 143}, {}},
    {{288, 4, 6, 32, false}, {4, 16, 32, 64, 128, 143}, {}},
    {{288, 8, 8, 64, false}, {4, 8, 16, 32, 64, 128, 143}, {}},
    {{256, 2, 2, 64, false}, {2, 4, 8, 16, 32, 64, 127}, {4, 6, 8}},
    {{256, 2, 2, 64, true}, {8, 16, 32, 64, 127}, {4, 6, 8}},
    {{256, 3, 3, 64, false}, {4, 8, 16, 32}, {4, 6, 8}},
    {{256, 3, 3, 64, true}, {8, 16, 32}, {4, 6, 8}},
    {{256, 4, 4, 64, false}, {4, 8, 16, 32, 64, 127}, {4, 6, 8}},
    {{256, 4, 4, 64, true}, {4, 8, 16, 32, 64, 127}, {4, 6, 8}},
    {{256, 4, 6, 32, false}, {8, 16, 32, 64, 127}, {4, 6, 8}},
    {{256, 8, 8, 64, false}, {2, 8, 16, 32, 64, 127}, {4, 6, 8}},
};

// Compact tables share their kernel specialization across row counts.
inline constexpr UnionProfile compact_union_profiles[] = {
    {{256, 2, 2, 64, false}, {6, 12}, {3, 5, 7}, {{17, 63}, {65, 126}}},
    {{256, 2, 2, 64, true}, {2, 6, 12}, {2, 3, 5}, {{17, 63}, {65, 126}}},
    {{256, 3, 3, 64, false}, {6}, {}, {{17, 63}}},
    {{256, 4, 4, 64, false}, {}, {2, 3, 5, 7}, {{3, 12}, {17, 63}, {65, 126}}},
    {{256, 4, 4, 64, true}, {12}, {3, 5}, {{17, 63}, {65, 126}}},
    {{256, 5, 5, 64, false}, {2, 6, 12}, {2, 3, 5, 7}, {{17, 63}, {65, 127}}},
    {{256, 5, 5, 64, true}, {}, {2, 3, 7}, {{3, 12}, {17, 63}, {65, 127}}},
    {{256, 5, 6, 64, false}, {12}, {2, 3, 5, 7}, {{17, 63}, {65, 127}}},
    {{256, 5, 6, 64, true}, {3, 12}, {3, 5, 7}, {{17, 63}, {65, 127}}},
    {{256, 6, 6, 64, false}, {6}, {3, 5, 7}, {{17, 63}, {65, 127}}},
    {{256, 6, 6, 64, true}, {}, {2, 3, 5, 7}, {{2, 12}, {17, 63}, {65, 127}}},
    {{288, 2, 2, 64, false}, {6, 12}, {}, {{17, 63}, {65, 142}}},
    {{288, 2, 2, 64, true}, {6, 12, 142}, {}, {{17, 63}, {65, 126}}},
    {{288, 4, 4, 64, false}, {}, {}, {{17, 63}, {65, 142}}},
    {{288, 4, 4, 64, true}, {}, {}, {{3, 12}, {17, 63}, {65, 142}}},
    {{288, 5, 5, 64, false}, {}, {}, {{2, 12}, {17, 63}, {65, 143}}},
    {{288, 5, 5, 64, true}, {6, 12}, {}, {{17, 63}, {65, 143}}},
    {{288, 5, 6, 64, false}, {3, 6}, {}, {{17, 63}, {65, 143}}},
    {{288, 5, 6, 64, true}, {12}, {}, {{17, 63}, {65, 143}}},
    {{288, 6, 6, 64, false}, {6, 12}, {}, {{17, 63}, {65, 143}}},
    {{288, 6, 6, 64, true}, {6, 12}, {}, {{17, 63}, {65, 143}}},
    {{256, 8, 8, 64, false}, {}, {2, 3, 5, 7}, {{3, 7}, {9, 15}, {17, 31}, {33, 63}, {65, 126}}},
    {{288, 8, 8, 64, false}, {}, {}, {{2, 3}, {5, 7}, {9, 15}, {17, 31}, {33, 63}, {65, 127}, {129, 142}}},
    {{256, 2, 4, 64, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
    {{288, 2, 4, 64, false}, {}, {}, {{2, 16}, {17, 143}}},
    {{256, 2, 4, 64, true}, {}, {5, 7}, {{2, 16}, {17, 126}}},
    {{288, 2, 4, 64, true}, {2, 16}, {}, {{17, 143}}},
    {{256, 3, 4, 64, false}, {16, 17}, {2, 3, 5, 7}},
    {{288, 3, 4, 64, false}, {17}, {}, {{2, 16}}},
    {{256, 3, 4, 64, true}, {16, 17}, {2, 3, 5, 7}},
    {{288, 3, 4, 64, true}, {17}, {}, {{2, 16}}},
    {{256, 3, 6, 64, false}, {17}, {2, 3, 5, 7}, {{2, 16}}},
    {{288, 3, 6, 64, false}, {17, 80}, {}, {{2, 16}}},
    {{256, 3, 6, 64, true}, {17}, {2, 3, 5, 7}, {{2, 16}}},
    {{288, 3, 6, 64, true}, {17, 80}, {}, {{2, 16}}},
    {{256, 4, 6, 64, false}, {9, 16, 17, 71}, {3, 7}},
    {{288, 4, 6, 64, false}, {9, 16, 17}, {}},
    {{256, 4, 6, 64, true}, {17}, {2, 3, 7}, {{2, 16}}},
    {{288, 4, 6, 64, true}, {17}, {}, {{2, 16}}},
    {{256, 2, 3, 64, false}, {9, 16, 17}, {3, 5, 7}},
    {{288, 2, 3, 64, false}, {9, 16, 17}, {}},
    {{256, 2, 3, 64, true}, {9, 16, 17}, {2, 3}},
    {{288, 2, 3, 64, true}, {16, 17}, {}},
    {{256, 4, 6, 32, false}, {}, {2, 3, 5, 7}, {{2, 7}, {9, 15}, {17, 31}, {33, 63}}},
    {{288, 4, 6, 32, false}, {65, 96, 142}, {}, {{2, 3}, {5, 15}, {17, 31}, {33, 63}}},
    {{256, 3, 6, 32, false}, {2, 16, 17}, {5, 7}},
    {{288, 3, 6, 32, false}, {2, 16, 17}, {}},
    {{256, 3, 4, 32, false}, {9, 16, 17}, {2, 7}, {}},
    {{288, 3, 4, 32, false}, {17}, {}, {{2, 16}}},
    {{256, 2, 4, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
    {{288, 2, 4, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
    {{256, 4, 4, 32, false}, {9, 16}, {2, 3, 5, 7}, {{17, 126}}},
    {{288, 4, 4, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
    {{256, 8, 8, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
    {{288, 8, 8, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
    {{256, 2, 2, 32, false}, {}, {2, 3, 7}, {{2, 16}, {17, 126}}},
    {{288, 2, 2, 32, false}, {9, 16}, {}, {{17, 143}}},
    {{256, 3, 3, 32, false}, {16, 17}, {2, 3, 5, 7}, {}},
    {{288, 3, 3, 32, false}, {9, 16, 17}, {}, {}},
    {{256, 5, 5, 32, false}, {17, 71}, {2, 5, 7}, {{2, 16}}},
    {{288, 5, 5, 32, false}, {17, 80}, {}, {{2, 16}}},
    {{256, 6, 6, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
    {{288, 6, 6, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
    {{256, 2, 2, 32, true}, {9}, {2, 5, 7}, {{17, 63}, {64, 126}}},
    {{256, 2, 4, 32, true}, {16, 95}, {2, 3, 7}, {{17, 63}}},
    {{256, 3, 3, 32, true}, {40, 63}, {2, 3, 7}, {}},
    {{256, 3, 4, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}}},
    {{256, 3, 6, 32, true}, {9, 16}, {2, 3}, {{17, 63}}},
    {{256, 4, 4, 32, true}, {9, 16}, {2}, {{17, 63}, {64, 126}}},
    {{256, 4, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{256, 5, 5, 32, true}, {2, 16}, {2, 3, 7}, {{17, 63}, {64, 126}}},
    {{256, 6, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 2, 2, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{288, 2, 4, 32, true}, {9, 16, 64}, {}, {{17, 63}}},
    {{288, 3, 3, 32, true}, {16}, {}, {{17, 63}}},
    {{288, 3, 4, 32, true}, {}, {}, {{2, 16}, {17, 63}}},
    {{288, 3, 6, 32, true}, {}, {}, {{2, 16}, {17, 63}}},
    {{288, 4, 4, 32, true}, {9, 16, 64}, {}, {{17, 63}}},
    {{288, 4, 6, 32, true}, {64}, {}, {{2, 16}, {17, 63}}},
    {{288, 5, 5, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{288, 6, 6, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 8, 8, 32, true}, {}, {3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 8, 8, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 2, 3, 32, true}, {9, 17}, {}},
    {{288, 2, 3, 32, true}, {2, 9, 63}, {}},
    {{256, 5, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 5, 6, 32, true}, {103, 143}, {}, {{2, 16}, {17, 63}}},
    {{256, 2, 3, 32, false}, {2, 9}, {}, {{17, 63}}},
    {{288, 2, 3, 32, false}, {40, 63}, {}, {{2, 16}}},
    {{256, 5, 6, 32, false}, {95, 126}, {2, 5, 7}, {{2, 16}, {17, 63}}},
    {{288, 5, 6, 32, false}, {2, 9, 103, 143}, {}, {{17, 63}}},
    {{256, 4, 6, 128, true}, {}, {3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 4, 6, 128, true}, {9, 16}, {}, {{17, 63}, {64, 143}}},
    {{256, 3, 4, 128, true}, {9, 40, 63}, {2, 3, 5}},
    {{288, 3, 4, 128, true}, {9, 40, 63}, {}},
    {{256, 2, 4, 128, true}, {}, {2, 5}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 2, 4, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 3, 6, 128, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}}},
    {{288, 3, 6, 128, true}, {9, 16}, {}, {{17, 63}}},
    {{256, 2, 2, 128, true}, {40, 63}, {3, 5}, {{2, 16}, {64, 126}}},
    {{288, 2, 2, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 3, 3, 128, true}, {9, 63}, {2, 7}},
    {{288, 3, 3, 128, true}, {63}, {}},
    {{256, 4, 4, 128, true}, {}, {2, 7}, {{2, 16}, {17, 63}}},
    {{288, 4, 4, 128, true}, {2}, {}, {{17, 63}}},
    {{256, 2, 3, 128, true}, {16}, {2, 3, 5, 7}, {{17, 63}}},
    {{288, 2, 3, 128, true}, {103, 143}, {}, {{2, 16}, {17, 63}}},
    {{256, 5, 5, 128, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 5, 5, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 5, 6, 128, true}, {2, 9, 95, 126}, {2}, {{17, 63}}},
    {{288, 5, 6, 128, true}, {2, 64, 143}, {}, {{17, 63}}},
    {{256, 6, 6, 128, true}, {2, 16, 40, 63}, {2, 5}, {{64, 126}}},
    {{288, 6, 6, 128, true}, {16}, {}, {{17, 63}, {64, 143}}},
    {{256, 8, 8, 128, true}, {}, {7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 8, 8, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 8, 8, 64, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 8, 8, 64, true}, {2, 9, 16, 17, 40, 63}, {}, {{64, 143}}},
    {{256, 2, 2, 128, false}, {2, 16, 40, 63, 64}, {2}},
    {{288, 2, 2, 128, false}, {9, 16, 17, 40, 63}, {}, {{64, 143}}},
    {{256, 2, 3, 128, false}, {40, 95}, {3}},
    {{256, 3, 3, 128, false}, {63}, {2, 5, 7}},
    {{288, 3, 3, 128, false}, {2, 9, 16, 17, 40, 63}, {}},
    {{256, 3, 4, 128, false}, {2, 9, 40, 63}, {2, 3, 5, 7}},
    {{288, 3, 4, 128, false}, {9, 16, 17, 40, 63}, {}},
    {{256, 3, 6, 128, false}, {9, 16}, {2, 3, 5, 7}, {{17, 63}}},
    {{288, 3, 6, 128, false}, {}, {}, {{2, 16}, {17, 63}}},
    {{256, 4, 4, 128, false}, {2, 9, 16}, {2, 3, 5, 7}, {{17, 63}}},
    {{288, 4, 4, 128, false}, {}, {}, {{2, 16}, {17, 63}}},
    {{256, 4, 6, 128, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    {{288, 4, 6, 128, false}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
    {{256, 5, 5, 128, false}, {2, 9, 16, 64, 95}, {2, 3, 5, 7}, {{17, 63}}},
    {{288, 5, 5, 128, false}, {16, 64, 103, 143}, {}, {{17, 63}}},
    {{256, 5, 6, 128, false}, {2, 9, 16, 17, 40, 63}, {2, 5, 7}, {{64, 126}}},
    {{288, 5, 6, 128, false}, {9, 16, 17, 40, 63}, {}, {{64, 143}}},
    {{256, 6, 6, 128, false}, {9, 16, 17, 63}, {5, 7}, {{64, 126}}},
    {{288, 6, 6, 128, false}, {9, 16, 17, 40, 63, 64, 103, 143}, {}},
    {{256, 8, 8, 128, false}, {2, 9, 16, 17, 40, 63, 64, 95, 126}, {}},
    {{288, 8, 8, 128, false}, {2, 9, 16, 17, 40, 63}, {}, {{64, 143}}},
    {{256, 2, 4, 128, false}, {16, 40, 63, 64, 95}, {7}},
    {{288, 2, 3, 128, false}, {9, 16, 17, 40, 63, 64, 103}, {}},
    {{288, 2, 4, 128, false}, {9, 16, 17, 40, 63, 64, 103, 143}, {}},
};

enum class UnionLaunch { legacy, compact, compact_direct };

struct UnionPlan {
    Projection gate;
    Projection up;
    Projection down;
    Quant gate_quant;
    Quant down_quant;
    std::shared_ptr<const oqh::Mask> input_rotation;
    std::shared_ptr<const oqh::Mask> down_rotation;

    const UnionProfile* profile(std::span<const UnionProfile> profiles = union_profiles) const {
        if (gate_quant.group_size != down_quant.group_size) return nullptr;
        const UnionKey key{gate.packed.shape(0), gate_quant.bits, down_quant.bits,
                           gate_quant.group_size, bool(input_rotation || down_rotation)};
        const auto it = std::ranges::find(profiles, key, &UnionProfile::key);
        return it == profiles.end() ? nullptr : &*it;
    }

    std::optional<UnionLaunch> launch(int rows, bool batch) const {
        const auto admits = [&](const UnionProfile* entry) {
            if (!entry) return false;
            const auto& widths = batch ? entry->batch : entry->prefill;
            return std::ranges::find(widths, rows) != widths.end() ||
                (!batch && std::ranges::any_of(entry->prefill_bands, [&](const auto& band) {
                    return band.first <= rows && rows <= band.second;
                }));
        };
        if (admits(profile())) return UnionLaunch::legacy;
        if (!admits(profile(compact_union_profiles))) return std::nullopt;
        return !batch && rows > dsv41::moe_fused::kSmallMaxRows ?
            UnionLaunch::compact_direct : UnionLaunch::compact;
    }
};

inline std::optional<UnionPlan> make_union_plan(const Weights& w, const std::string& name) {
    namespace ds = dsv41::moe_fused;
    if (!union_enabled() || mx::default_device() != mx::Device::gpu) return std::nullopt;
    const auto rotation = fused_rotation(w, name);
    if (!rotation) return std::nullopt;
    const std::string base = name + ".switch_mlp.";
    const std::string gk = base + "gate_proj", uk = base + "up_proj", dk = base + "down_proj";
    if (!ds::has_packed_affine(w, gk) || !ds::has_packed_affine(w, uk) ||
        !ds::has_packed_affine(w, dk)) {
        return std::nullopt;
    }
    const auto& gw = w.get(gk + ".weight");
    const int e = gw.ndim() == 3 ? gw.shape(0) : 0;
    if (e != 288 && e != 256) return std::nullopt;
    const auto gq = w.quant(gk), uq = w.quant(uk), dq = w.quant(dk);
    if (gq.bits != uq.bits || gq.group_size != uq.group_size ||
        !ds::supported_affine_spec(gq.bits, gq.group_size, 2) ||
        !ds::supported_affine_spec(dq.bits, dq.group_size, 2) ||
        !ds::packed_affine_layout(w, gk, e, intermediate, width, gq.bits, gq.group_size) ||
        !ds::packed_affine_layout(w, uk, e, intermediate, width, uq.bits, uq.group_size) ||
        !ds::packed_affine_layout(w, dk, e, width, intermediate, dq.bits, dq.group_size)) {
        return std::nullopt;
    }
    return UnionPlan{
        {gw, w.get(gk + ".scales"), w.get(gk + ".biases")},
        {w.get(uk + ".weight"), w.get(uk + ".scales"), w.get(uk + ".biases")},
        {w.get(dk + ".weight"), w.get(dk + ".scales"), w.get(dk + ".biases")},
        gq, dq, rotation->first, rotation->second};
}

inline Array union_routed_moe(const UnionPlan& plan, const Array& x, const Array& ids,
                             const Array& weights, UnionLaunch launch = UnionLaunch::legacy) {
    namespace ds = dsv41::moe_fused;
    const auto& [dw, scales, biases] = plan.down;
    const auto& gq = plan.gate_quant;
    const auto& dq = plan.down_quant;
    const auto input = plan.input_rotation ? oqh::fwht(x, *plan.input_rotation) : x;
    const auto rotate_down = [&](const Array& act) {
        return plan.down_rotation ? oqh::fwht(act, *plan.down_rotation) : act;
    };
    const auto down = [&] {
        if (launch == UnionLaunch::legacy && x.shape(0) <= ds::kSmallMaxRows) {
            const auto table = ds::expert_union(ids);
            const auto act = union_gate_up(input, plan.gate, plan.up, table, table, false, gq.bits, gq.group_size);
            return ds::project_w2_union(rotate_down(act), dw, scales, biases, table, dq.bits,
                                        true, dq.group_size);
        }
        const auto table = ds::expert_union_compact(ids, dw.shape(0));
        const auto act = union_gate_up(input, plan.gate, plan.up, table.meta, table.hits, true, gq.bits, gq.group_size);
        return ds::project_w2_union_compact(rotate_down(act), dw, scales, biases, table, dq.bits,
                                            true, dq.group_size);
    }();
    if (x.shape(0) >= union_direct_sum_min_rows || launch == UnionLaunch::compact_direct) {
        return union_weighted_sum(down, weights);
    }
    return mx::astype(mx::sum(mx::astype(down, mx::float32) * mx::expand_dims(weights, -1), 1), x.dtype());
}

inline bool union_input(const Array& x) {
    return x.ndim() == 2 && x.dtype() == mx::bfloat16 && x.shape(1) == width &&
           x.shape(0) >= 1 && x.shape(0) <= 143;
}

inline bool union_routes(const Array& x, const Array& ids, const Array& weights) {
    return ids.shape() == mx::Shape{x.shape(0), top_k} && ids.dtype() == mx::uint32 &&
           weights.shape() == ids.shape() && weights.dtype() == mx::float32;
}

// Router top-k replayed inside the gate/up kernel (the vf_glm_router_select loop of
// vendor/omlx_glm/router_source.hpp, Apache-2.0): descending biased score, ties to the
// lower expert, NaNs after numbers. Every lane ends with the same picked[].
inline constexpr auto select_header = R"metal(
inline void vf_glm_router_topk(const device float* choice, uint lane, thread uint* picked) {
    float local[9];
    bool used[9] = {false};
    for (uint j = 0; j < 9; ++j) {
        local[j] = choice[j * 32 + lane];
    }
    for (uint rank = 0; rank < 8; ++rank) {
        float best = -INFINITY;
        uint index = 0x7fffffffu;
        for (uint j = 0; j < 9; ++j) {
            const uint e = j * 32 + lane;
            const float s = local[j];
            if (!used[j] && !isnan(s) &&
                (index == 0x7fffffffu || s > best || (s == best && e < index))) {
                best = s;
                index = e;
            }
        }
        for (ushort off = 16; off >= 1; off >>= 1) {
            const float other = simd_shuffle_xor(best, off);
            const uint other_index = simd_shuffle_xor(index, off);
            if (other_index != 0x7fffffffu &&
                (index == 0x7fffffffu || other > best ||
                 (other == best && other_index < index))) {
                best = other;
                index = other_index;
            }
        }
        if (index == 0x7fffffffu) {
            for (uint j = 0; j < 9; ++j) {
                if (!used[j]) {
                    index = min(index, j * 32 + lane);
                }
            }
            for (ushort off = 16; off >= 1; off >>= 1) {
                index = min(index, simd_shuffle_xor(index, off));
            }
        }
        picked[rank] = index;
        if (index % 32 == lane) {
            used[index / 32] = true;
        }
    }
}
)metal";

// Gate/up body. R rows of gate and R rows of up per simdgroup, two simdgroups per
// threadgroup; every row keeps the singleton flash_qmv order. When `dual_input` is true,
// the shared expert reads `x` and routed experts read the rotated input `xr`.
inline std::string gate_up_source(bool select, bool dual_input = false) {
    std::string body = R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint group_y = threadgroup_position_in_grid.y;
        constexpr uint TILE = 2 * R;
        const uint token = W == 1 ? 0 : group_y % W;
        const uint slot = W == 1 ? group_y / (I / TILE) : group_y / W;
        const uint tile = W == 1 ? group_y % (I / TILE) : threadgroup_position_in_grid.z;
        const uint row = tile * TILE + simd * R;
)metal";
    if (dual_input) {
        body += R"metal(
        const device T* shared_input = x + size_t(token) * H;
        const device T* routed_input = xr + size_t(token) * H;
        float values[2 * R];
        if (slot == K) {
            flash_qmv<SB, SG, H, R, R>(sgw, sgs, sgb, suw, sus, sub, shared_input, row, lane, values);
        } else {
)metal";
    } else {
        body += R"metal(
        const device T* input = x + size_t(token) * H;
        float values[2 * R];
        if (slot == K) {
            flash_qmv<SB, SG, H, R, R>(sgw, sgs, sgb, suw, sus, sub, input, row, lane, values);
        } else {
)metal";
    }
    if (select) {
        body += R"metal(
            uint picked[8];
            vf_glm_router_topk(biased + token * 288, lane, picked);
            if (slot == 0 && tile == 0 && simd == 0 && lane == 0) {
                const device float* scores = sigmoid + token * 288;
                float total = 0.0f;
                float gathered[8];
                for (uint rank = 0; rank < 8; ++rank) {
                    gathered[rank] = scores[picked[rank]];
                    total = gathered[rank] + total;
                }
                for (uint rank = 0; rank < 8; ++rank) {
                    ids[token * 8 + rank] = picked[rank];
                    weights[token * 8 + rank] = (gathered[rank] / total) * 2.5f;
                }
            }
            const uint expert_row = picked[slot] * I + row;
)metal";
    } else {
        body += R"metal(
            const uint expert_row = ids[token * K + slot] * I + row;
)metal";
    }
    if (dual_input) {
        body += R"metal(
            flash_qmv<RB, RG, H, R, R>(gw, gs, gb, uw, us, ub, routed_input, expert_row, lane, values);
        }
)metal";
    } else {
        body += R"metal(
            flash_qmv<RB, RG, H, R, R>(gw, gs, gb, uw, us, ub, input, expert_row, lane, values);
        }
)metal";
    }
    body += R"metal(
        if (lane == 0) {
            for (uint r = 0; r < R; ++r) {
                const float gate = float(T(values[r]));
                const float up = float(T(values[r + R]));
                const T g = T(gate > 10.0f ? 10.0f : gate);
                const T u = T(up < -10.0f ? -10.0f : (up > 10.0f ? 10.0f : up));
                const T silu = T(float(g) * float(flash_sigmoid(g)));
                out[size_t(token * SLOTS + slot) * I + row + r] = T(float(silu) * float(u));
            }
        }
)metal";
    return body;
}

struct Activated {
    Array out;
    std::optional<Array> ids;     // only for the in-kernel router selection
    std::optional<Array> weights;
};

// rows: gate/up rows per simdgroup (2 is the baseline kernel). With sigmoid/biased the
// kernel selects the routes itself and also returns ids [lanes, 8] and weights.
inline Activated activate_rows(const Plan& plan, const Array& x, const Array* ids, bool shared,
                               int rows, const Array* sigmoid = nullptr,
                               const Array* biased = nullptr) {
    static const auto plain = vf::metal_kernel(
        "vf_glm_decode_expert_gate_up_r",
        {"x", "ids", "gw", "gs", "gb", "uw", "us", "ub", "sgw", "sgs", "sgb", "suw", "sus", "sub"},
        {"out"}, gate_up_source(false, false), flash_decode_moe::metal_header);
    static const auto selecting = vf::metal_kernel(
        "vf_glm_decode_expert_gate_up_select",
        {"x", "sigmoid", "biased", "gw", "gs", "gb", "uw", "us", "ub",
         "sgw", "sgs", "sgb", "suw", "sus", "sub"},
        {"out", "ids", "weights"}, gate_up_source(true, false),
        std::string(flash_decode_moe::metal_header) + select_header);
    static const auto plain_rot = vf::metal_kernel(
        "vf_glm_decode_expert_gate_up_r_rot",
        {"x", "xr", "ids", "gw", "gs", "gb", "uw", "us", "ub",
         "sgw", "sgs", "sgb", "suw", "sus", "sub"},
        {"out"}, gate_up_source(false, true), flash_decode_moe::metal_header);
    static const auto selecting_rot = vf::metal_kernel(
        "vf_glm_decode_expert_gate_up_select_rot",
        {"x", "xr", "sigmoid", "biased", "gw", "gs", "gb", "uw", "us", "ub",
         "sgw", "sgs", "sgb", "suw", "sus", "sub"},
        {"out", "ids", "weights"}, gate_up_source(true, true),
        std::string(flash_decode_moe::metal_header) + select_header);
    const bool select = sigmoid && biased;
    const int slots = top_k + static_cast<int>(shared);
    const int lanes = x.shape(0);
    if (lanes == 0) {
        auto empty = mx::zeros({0, slots, intermediate}, x.dtype());
        if (!select) {
            return {std::move(empty), std::nullopt, std::nullopt};
        }
        return {std::move(empty), mx::zeros({0, top_k}, mx::uint32),
                mx::zeros({0, top_k}, mx::float32)};
    }
    const Array x_contig = is_known_row_contiguous(x) ? x : mx::contiguous(x);
    const bool dual_input = shared && plan.input != nullptr;
    std::vector<Array> inputs;
    inputs.reserve(16);
    if (dual_input) {
        inputs.push_back(x_contig);
        inputs.push_back(oqh::fwht(x_contig, *plan.input));
    } else {
        inputs.push_back(plan.input ? oqh::fwht(x_contig, *plan.input) : x_contig);
    }
    if (select) {
        inputs.insert(inputs.end(), {*sigmoid, *biased});
    } else {
        inputs.push_back(is_known_row_contiguous(*ids) ? *ids : mx::contiguous(*ids));
    }
    for (const auto* p : {&plan.gate, &plan.up, &plan.shared_gate, &plan.shared_up}) {
        p->append(inputs);
    }
    const int tile = 2 * rows;
    const auto shape = lanes == 1 ? mx::Shape{slots * intermediate}
                                 : mx::Shape{lanes, slots, intermediate};
    const auto grid = lanes == 1 ? mx::Shape{32, 2 * slots * intermediate / tile, 1}
                                : mx::Shape{32, 2 * lanes * slots, intermediate / tile};
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> args{
        {"T", x.dtype()}, {"H", width}, {"I", intermediate}, {"K", top_k},
        {"W", lanes}, {"SLOTS", slots}, {"R", rows},
        {"RB", plan.routed_bits}, {"RG", plan.routed_group},
        {"SB", plan.shared_bits}, {"SG", plan.shared_group}};
    if (!select) {
        const auto& kernel = dual_input ? plain_rot : plain;
        auto out = kernel(inputs, {shape}, {x.dtype()}, {grid[0], grid[1], grid[2]}, {32, 2, 1},
                          args, std::nullopt, false, {});
        return {out[0], std::nullopt, std::nullopt};
    }
    const auto& kernel = dual_input ? selecting_rot : selecting;
    auto out = kernel(inputs, {shape, {lanes, top_k}, {lanes, top_k}},
                      {x.dtype(), mx::uint32, mx::float32}, {grid[0], grid[1], grid[2]},
                      {32, 2, 1}, args, std::nullopt, false, {});
    return {out[0], out[1], out[2]};
}

inline Array activate(const Plan& plan, const Array& x, const Array& ids, bool shared = true) {
    return activate_rows(plan, x, &ids, shared, 2).out;
}

inline std::string zero_barrier_source(bool dual_input) {
    std::string body = R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint token = W == 1 ? 0 : threadgroup_position_in_grid.y;
        const uint tile = W == 1 ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.z;
        const uint row = tile * (2 * R) + simd * R;
        const device float* weight = scores + size_t(token) * K;
        float sum[R];
        float values[R];
)metal";
    if (dual_input) {
        body += R"metal(
        const device T* routed_act = xr + size_t(token) * K * I;
        const device T* shared_act = x + (size_t(token) * SLOTS + K) * I;
        for (int j = 0; j < K; ++j) {
            const uint expert_row = ids[size_t(token) * K + j] * H + row;
            flash_qmv<DB, DG, I, R, 0>(dw, ds, db, dw, ds, db, routed_act + size_t(j) * I, expert_row,
                                       lane, values);
)metal";
    } else {
        body += R"metal(
        const device T* activation = x + size_t(token) * SLOTS * I;
        for (int j = 0; j < K; ++j) {
            const uint expert_row = ids[size_t(token) * K + j] * H + row;
            flash_qmv<DB, DG, I, R, 0>(dw, ds, db, dw, ds, db, activation + size_t(j) * I, expert_row,
                                       lane, values);
)metal";
    }
    body += R"metal(
            {
                #pragma clang fp contract(off)
                // Stock MLX rounds down projection to BF16, then multiplies and sums in FP32.
                for (uint r = 0; r < R; ++r) {
                    const float product = float(T(values[r])) * weight[j] + 0.0f;
                    sum[r] = j == 0 ? product : product + sum[r];
                }
            }
        }
        if constexpr (SHARED) {
)metal";
    if (dual_input) {
        body += R"metal(
            flash_qmv<SDB, SDG, I, R, 0>(sw, ss, sb, sw, ss, sb, shared_act, row, lane, values);
)metal";
    } else {
        body += R"metal(
            flash_qmv<SDB, SDG, I, R, 0>(sw, ss, sb, sw, ss, sb, activation + size_t(K) * I, row, lane, values);
)metal";
    }
    body += R"metal(
        }
        if (lane == 0) {
            for (uint r = 0; r < R; ++r) {
                if constexpr (SHARED) {
                    out[size_t(token) * H + row + r] = T(float(T(sum[r])) + float(T(values[r])));
                } else {
                    out[size_t(token) * H + row + r] = T(sum[r]);
                }
            }
        }
)metal";
    return body;
}

// Down + routed reduction without a threadgroup barrier: two simdgroups per
// threadgroup (64 threads), each owning R consecutive output rows and walking the K
// routed experts (then the shared expert) itself. Per row it keeps the slot kernel's
// arithmetic: each expert's down projection rounds to T, then FP32 multiply by its
// weight (+0.0f) and sum = product + sum in route order; the shared expert adds after
// the routed sum rounds to T.
inline Array combine_zero_barrier(const Plan& plan, const Array& activated, const Array& ids,
                                  const Array& scores, bool shared, int rows,
                                  const Array* routed_activated = nullptr) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_nsg2",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        zero_barrier_source(false), flash_decode_moe::metal_header);
    static const auto rot_kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_nsg2_rot",
        {"x", "xr", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        zero_barrier_source(true), flash_decode_moe::metal_header);
    const int lanes = ids.shape(0);
    if (lanes == 0) {
        return mx::zeros({0, width}, activated.dtype());
    }
    std::vector<Array> inputs;
    inputs.reserve(routed_activated ? 10 : 9);
    inputs.push_back(activated);
    if (routed_activated) {
        inputs.push_back(*routed_activated);
    }
    inputs.push_back(ids);
    inputs.push_back(scores);
    plan.down.append(inputs);
    plan.shared_down.append(inputs);
    const int slots = top_k + static_cast<int>(shared);
    const int tiles = width / (2 * rows);
    const int grid_y = 2 * (lanes == 1 ? tiles : lanes);
    const int grid_z = lanes == 1 ? 1 : tiles;
    const auto& selected_kernel = routed_activated ? rot_kernel : kernel;
    return selected_kernel(
        inputs, {{lanes, width}}, {activated.dtype()},
        {32, grid_y, grid_z}, {32, 2, 1},
        {{"T", activated.dtype()}, {"H", width}, {"I", intermediate}, {"K", top_k},
         {"W", lanes}, {"SLOTS", slots}, {"SHARED", static_cast<int>(shared)},
         {"R", rows}, {"DB", plan.down_bits}, {"DG", plan.down_group},
         {"SDB", plan.shared_down_bits}, {"SDG", plan.shared_down_group}},
        std::nullopt, false, {})[0];
}

// `rows` of combine_rows: 2 or 4 rows per simdgroup on the baseline slot kernel, or
// zero_barrier | R for combine_zero_barrier with R rows per simdgroup.
inline constexpr int zero_barrier = 0x100;

inline std::string down_reduce_source(bool dual_input) {
    std::string body = R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint slot = simdgroup_index_in_threadgroup;
        const uint token = W == 1 ? 0 : threadgroup_position_in_grid.y;
        const uint row = (W == 1 ? threadgroup_position_in_grid.y
                                : threadgroup_position_in_grid.z) * R;
)metal";
    if (dual_input) {
        body += R"metal(
        const device T* activation = slot == K
            ? (x + size_t(token * SLOTS + K) * I)
            : (xr + size_t(token * K + slot) * I);
)metal";
    } else {
        body += R"metal(
        const device T* activation = x + size_t(token * SLOTS + slot) * I;
)metal";
    }
    body += R"metal(
        const device float* weight = scores + size_t(token) * K;
        threadgroup T projected[(K + 1) * R];
        float values[R];
        if (slot == K) {
            flash_qmv<SDB, SDG, I, R, 0>(sw, ss, sb, sw, ss, sb, activation, row, lane, values);
        } else {
            const uint expert_row = ids[size_t(token) * K + slot] * H + row;
            flash_qmv<DB, DG, I, R, 0>(dw, ds, db, dw, ds, db, activation, expert_row, lane, values);
        }
        if (lane == 0) {
            for (uint r = 0; r < R; ++r) {
                projected[slot * R + r] = T(values[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == 0 && lane < R) {
            #pragma clang fp contract(off)
            // Stock MLX rounds down projection to BF16, then multiplies and sums in FP32.
            float sum = float(projected[lane]) * weight[0] + 0.0f;
            for (int j = 1; j < K; ++j) {
                const float product = float(projected[j * R + lane]) * weight[j] + 0.0f;
                sum = product + sum;
            }
            if constexpr (SHARED) {
                out[size_t(token) * H + row + lane] = T(float(T(sum)) + float(projected[K * R + lane]));
            } else {
                out[size_t(token) * H + row + lane] = T(sum);
            }
        }
)metal";
    return body;
}

// Down + routed reduction. Each simdgroup (one per slot) computes R output rows.
inline Array combine_rows(const Plan& plan, const Array& activated, const Array& ids,
                          const Array& scores, bool shared, int rows) {
    const int lanes = ids.shape(0);
    if (lanes == 0) {
        return mx::zeros({0, width}, activated.dtype());
    }
    const Array act_contig = is_known_row_contiguous(activated) ? activated : mx::contiguous(activated);
    std::optional<Array> routed_rotated;
    if (plan.down_rotation) {
        if (!shared) {
            Plan bare = plan;
            bare.down_rotation.reset();
            const auto rows2d = mx::reshape(act_contig, {lanes, top_k * intermediate});
            const auto rotated = mx::reshape(oqh::fwht(rows2d, *plan.down_rotation), act_contig.shape());
            return combine_rows(bare, rotated, ids, scores, false, rows);
        }
        // Rotate only the leading K * I routed columns per lane and leave slot K unrotated.
        const auto rows2d = mx::reshape(act_contig, {lanes, (top_k + 1) * intermediate});
        routed_rotated = oqh::fwht(rows2d, *plan.down_rotation, top_k * intermediate);
    }
    const Array ids_contig = is_known_row_contiguous(ids) ? ids : mx::contiguous(ids);
    const Array scores_contig = is_known_row_contiguous(scores) ? scores : mx::contiguous(scores);
    if (rows & zero_barrier) {
        auto out = combine_zero_barrier(plan, act_contig, ids_contig, scores_contig, shared,
                                        rows & ~zero_barrier,
                                        routed_rotated ? &*routed_rotated : nullptr);
        if (shared && plan.rotated()) {
            ++counts.rotated_shared_layers;
        }
        return out;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_r",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        down_reduce_source(false), flash_decode_moe::metal_header);
    static const auto rot_kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_r_rot",
        {"x", "xr", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        down_reduce_source(true), flash_decode_moe::metal_header);
    std::vector<Array> inputs;
    inputs.reserve(routed_rotated ? 10 : 9);
    inputs.push_back(act_contig);
    if (routed_rotated) {
        inputs.push_back(*routed_rotated);
    }
    inputs.push_back(ids_contig);
    inputs.push_back(scores_contig);
    plan.down.append(inputs);
    plan.shared_down.append(inputs);
    const int slots = top_k + static_cast<int>(shared);
    const int grid_y = slots * (lanes == 1 ? width / rows : lanes);
    const int grid_z = lanes == 1 ? 1 : width / rows;
    const auto& selected_kernel = routed_rotated ? rot_kernel : kernel;
    auto out = selected_kernel(
        inputs, {{lanes, width}}, {act_contig.dtype()},
        {32, grid_y, grid_z}, {32, slots, 1},
        {{"T", act_contig.dtype()}, {"H", width}, {"I", intermediate}, {"K", top_k},
         {"W", lanes}, {"SLOTS", slots}, {"SHARED", static_cast<int>(shared)},
         {"R", rows}, {"DB", plan.down_bits}, {"DG", plan.down_group},
         {"SDB", plan.shared_down_bits}, {"SDG", plan.shared_down_group}},
        std::nullopt, false, {})[0];
    if (shared && plan.rotated()) {
        ++counts.rotated_shared_layers;
    }
    return out;
}

inline Array combine(const Plan& plan, const Array& activated, const Array& ids,
                     const Array& scores, bool shared = true) {
    return combine_rows(plan, activated, ids, scores, shared, 2);
}

// Decode expert routes: rows per simdgroup and the in-kernel route selection,
// each enabled by a one-time bitwise probe against the baseline kernels above. The
// preferences record the M5 Max microbenchmark (tests/native_glm_decode.cpp --bench,
// 42 chained layers): four rows per simdgroup measured -0.3%..+2.4% (gate/up) and
// -0.8%..+0.5% (down), so both stay at two rows; in-kernel routes measured -0.9% at
// width 1, -0.2% at width 2 and +11.8% at width 4 (every gate/up simdgroup replays the
// top-k), so they run at width 1 only. A variant runs only when preferred and bitwise.
//
// Adds combine_zero_barrier (two simdgroups of R rows, each walking every route
// itself, no threadgroup barrier). It is bitwise with the slot kernel but not faster:
// on M5 Max (tests/native_glm_moe_schedule.cpp --bench, 288 experts, no cache
// reuse, three runs) the slot kernel already streams 610-626 / 693-709 / 668-675 GB/s
// at widths 1 / 2 / 4 (rated 614 GB/s), and the zero-barrier kernel measured
// -0.8%..+1.0% at width 1 and +15%..+28% at widths 2 and 4 (one simdgroup per row tile
// keeps fewer loads in flight). Gate/up R=4 measured +1.9%..+4.4%, and slot R=4 in the
// chained MoE +0.4%..+1.8%. So the baseline kernels stay the default;
// VESPERFORGE_GLM_DECODE_MOE_DOWN=nsg2 and VESPERFORGE_GLM_DECODE_MOE_GATE_ROWS=4 opt
// in for ablation (each still behind its bitwise probe).
inline constexpr bool prefer_gate_rows4 = false;
inline constexpr bool prefer_down_rows4 = false;
inline constexpr bool prefer_down_zero_barrier = false;
inline constexpr int zero_barrier_rows = 4;
inline constexpr bool prefer_select = true;
inline constexpr int select_max_lanes = 1;

inline std::string_view v2_setting(const char* name) {
    const char* value = std::getenv(name);
    return value ? std::string_view(value) : std::string_view();
}

struct V2Status {
    bool probed = false;
    int gate_rows = 2;
    int down_rows = 2;
    bool select = false;
    bool gate_rows4_exact = false;
    bool down_rows4_exact = false;
    bool down_zero_barrier_exact = false;
    bool select_exact = false;
    std::string failure;
};

struct V2Counts {
    std::array<uint64_t, 5> layers{};
    std::array<uint64_t, 5> selected{};
    uint64_t probes = 0;
};
inline thread_local V2Counts v2_counts;

struct V2Probe {
    V2Status status;
    std::mutex mutex;
    std::atomic<bool> done{false};
};

inline V2Probe& v2_probe(const Plan& plan) {
    using Key = std::array<int, 10>;
    static std::mutex cache_mutex;
    static std::map<Key, std::unique_ptr<V2Probe>> probes;
    const Key key{plan.routed_bits, plan.routed_group, plan.down_bits, plan.down_group,
                  plan.shared_bits, plan.shared_group, plan.shared_down_bits, plan.shared_down_group,
                  static_cast<int>(plan.input != nullptr),
                  static_cast<int>(plan.down_rotation != nullptr)};
    std::lock_guard lock(cache_mutex);
    auto& slot = probes[key];
    if (!slot) {
        slot = std::make_unique<V2Probe>();
    }
    return *slot;
}

inline bool v2_same(const Array& lhs, const Array& rhs) {
    if (lhs.dtype() != rhs.dtype() || lhs.shape() != rhs.shape()) {
        return false;
    }
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(lhs, bits), mx::view(rhs, bits)).item<bool>();
}

// Score(x) -> {sigmoid, biased}; Select(sigmoid, biased) -> {ids, weights}: the
// two-launch decode router.
template<class Score, class Select>
const V2Status& v2_status(const Plan& bound, Score&& score, Select&& select) {
    // Probe the bound plan directly, including any input or down rotation, with and without
    // the shared expert so both plain and rotated kernels pass the bitwise check and compile
    // their pipelines at load.
    const Plan& plan = bound;
    auto& probe = v2_probe(plan);
    auto& status = probe.status;
    if (probe.done.load(std::memory_order_acquire)) {
        return status;
    }
    std::lock_guard lock(probe.mutex);
    if (status.probed) {
        return status;
    }
    status.probed = true;
    struct Publish {
        std::atomic<bool>& done;
        ~Publish() { done.store(true, std::memory_order_release); }
    } publish{probe.done};
    struct CounterGuard {
        uint64_t saved = counts.rotated_shared_layers;
        ~CounterGuard() { counts.rotated_shared_layers = saved; }
    } counter_guard;
    const auto probe_stream = vf::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
    ++v2_counts.probes;
    bool gate_ok = true, down_ok = true, select_ok = true, select4_ok = true, zero_ok = true;
    try {
        for (int lanes : {1, 2, 3, 4}) {
            const auto x = mx::astype(mx::random::normal({lanes, width}, mx::float32, 0.f, 1.f,
                                                         mx::random::key(0x6d6f6500u + lanes)),
                                      mx::bfloat16);
            mx::eval(x);
            auto [sigmoid, biased] = score(x);
            auto [ids, weights] = select(sigmoid, biased);
            mx::eval(sigmoid, biased, ids, weights);
            for (bool shared : {false, true}) {
                const auto ref_act = activate_rows(plan, x, &ids, shared, 2).out;
                const auto ref_out = combine_rows(plan, ref_act, ids, weights, shared, 2);
                mx::eval(ref_act, ref_out);
                if (gate_ok) {
                    gate_ok = v2_same(activate_rows(plan, x, &ids, shared, 4).out, ref_act);
                }
                if (down_ok) {
                    down_ok = v2_same(combine_rows(plan, ref_act, ids, weights, shared, 4), ref_out);
                }
                if (zero_ok) {
                    zero_ok = v2_same(combine_rows(plan, ref_act, ids, weights, shared,
                                                   zero_barrier | zero_barrier_rows),
                                      ref_out);
                }
                for (int rows : {2, 4}) {
                    bool& ok = rows == 2 ? select_ok : select4_ok;
                    if (!ok) {
                        continue;
                    }
                    auto fused = activate_rows(plan, x, nullptr, shared, rows, &sigmoid, &biased);
                    mx::eval(fused.out, *fused.ids, *fused.weights);
                    ok = v2_same(fused.out, ref_act) && v2_same(*fused.ids, ids) &&
                        v2_same(*fused.weights, weights);
                }
            }
        }
    } catch (const std::exception& error) {
        status.failure = error.what();
        gate_ok = down_ok = select_ok = select4_ok = zero_ok = false;
    }
    const auto gate_setting = v2_setting("VESPERFORGE_GLM_DECODE_MOE_GATE_ROWS");
    const bool want_gate4 = gate_setting == "4" || (gate_setting != "2" && prefer_gate_rows4);
    const auto down_setting = v2_setting("VESPERFORGE_GLM_DECODE_MOE_DOWN");
    const bool want_zero = down_setting == "nsg2" ||
                           (down_setting != "slots" && prefer_down_zero_barrier);
    status.gate_rows = gate_ok && want_gate4 ? 4 : 2;
    status.down_rows = zero_ok && want_zero ? zero_barrier | zero_barrier_rows
                       : down_ok && prefer_down_rows4 ? 4 : 2;
    status.select = prefer_select && (status.gate_rows == 4 ? select4_ok : select_ok);
    status.gate_rows4_exact = gate_ok;
    status.down_rows4_exact = down_ok;
    status.down_zero_barrier_exact = zero_ok;
    status.select_exact = select_ok && select4_ok;
    if (!gate_ok || !down_ok || !select_ok || !select4_ok || !zero_ok) {
        std::fprintf(stderr,
                     "vesperforge: GLM decode MoE v2 probe gate_rows4=%d down_rows4=%d "
                     "down_zero_barrier=%d select=%d%s%s; failed parts keep the baseline kernels.\n",
                     gate_ok, down_ok, zero_ok, select_ok && select4_ok,
                     status.failure.empty() ? "" : ": ",
                     status.failure.c_str());
    }
    return status;
}

}  // namespace vf::glm_decode_moe
