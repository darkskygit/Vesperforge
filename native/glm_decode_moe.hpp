#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"

#include "flash_decode_moe.hpp"
#include "glm_decode_profile.hpp"
#include "oqh_fwht.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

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
    // Rotations of an `omlx_oqh` bank, bound with its weights so that every launch applies
    // them: gate and up read `input` rotated, down reads each routed activation rotated by
    // `down_rotation`. The shared expert reads the unrotated input, so a rotated plan never
    // fuses it.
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
    bool fuses_shared(bool want) const { return want && !rotated(); }
};

// Fused bindings derived from the weights, keyed by the call's precision plan.
struct State {
    precision::PlanCache<Plan> plans;
};

struct Counts {
    uint64_t layers = 0;
    uint64_t verified = 0;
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
// threadgroup; every row keeps the singleton flash_qmv order.
inline std::string gate_up_source(bool select) {
    std::string body = R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint group_y = threadgroup_position_in_grid.y;
        constexpr uint TILE = 2 * R;
        const uint token = W == 1 ? 0 : group_y % W;
        const uint slot = W == 1 ? group_y / (I / TILE) : group_y / W;
        const uint tile = W == 1 ? group_y % (I / TILE) : threadgroup_position_in_grid.z;
        const uint row = tile * TILE + simd * R;
        const device T* input = x + size_t(token) * H;
        float values[2 * R];
        if (slot == K) {
            flash_qmv<SB, SG, H, R, R>(sgw, sgs, sgb, suw, sus, sub, input, row, lane, values);
        } else {
)metal";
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
    body += R"metal(
            flash_qmv<RB, RG, H, R, R>(gw, gs, gb, uw, us, ub, input, expert_row, lane, values);
        }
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
        {"out"}, gate_up_source(false), flash_decode_moe::metal_header);
    static const auto selecting = vf::metal_kernel(
        "vf_glm_decode_expert_gate_up_select",
        {"x", "sigmoid", "biased", "gw", "gs", "gb", "uw", "us", "ub",
         "sgw", "sgs", "sgb", "suw", "sus", "sub"},
        {"out", "ids", "weights"}, gate_up_source(true),
        std::string(flash_decode_moe::metal_header) + select_header);
    if (shared && plan.rotated()) {
        throw std::logic_error("a rotated GLM expert bank cannot fuse the shared expert");
    }
    const bool select = sigmoid && biased;
    std::vector<Array> inputs{plan.input ? oqh::fwht(x, *plan.input) : x};
    if (select) {
        inputs.insert(inputs.end(), {*sigmoid, *biased});
    } else {
        inputs.push_back(*ids);
    }
    inputs.reserve(15);
    for (const auto* p : {&plan.gate, &plan.up, &plan.shared_gate, &plan.shared_up}) {
        p->append(inputs);
    }
    const int slots = top_k + static_cast<int>(shared);
    const int lanes = x.shape(0);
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
        auto out = plain(inputs, {shape}, {x.dtype()}, {grid[0], grid[1], grid[2]}, {32, 2, 1},
                         args, std::nullopt, false, {});
        return {out[0], std::nullopt, std::nullopt};
    }
    auto out = selecting(inputs, {shape, {lanes, top_k}, {lanes, top_k}},
                         {x.dtype(), mx::uint32, mx::float32}, {grid[0], grid[1], grid[2]},
                         {32, 2, 1}, args, std::nullopt, false, {});
    return {out[0], out[1], out[2]};
}

inline Array activate(const Plan& plan, const Array& x, const Array& ids, bool shared = true) {
    return activate_rows(plan, x, &ids, shared, 2).out;
}

// Down + routed reduction without a threadgroup barrier: two simdgroups per
// threadgroup (64 threads), each owning R consecutive output rows and walking the K
// routed experts (then the shared expert) itself. Per row it keeps the slot kernel's
// arithmetic: each expert's down projection rounds to T, then FP32 multiply by its
// weight (+0.0f) and sum = product + sum in route order; the shared expert adds after
// the routed sum rounds to T.
inline Array combine_zero_barrier(const Plan& plan, const Array& activated, const Array& ids,
                                  const Array& scores, bool shared, int rows) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_nsg2",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint token = W == 1 ? 0 : threadgroup_position_in_grid.y;
        const uint tile = W == 1 ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.z;
        const uint row = tile * (2 * R) + simd * R;
        const device T* activation = x + size_t(token) * SLOTS * I;
        const device float* weight = scores + size_t(token) * K;
        float sum[R];
        float values[R];
        for (int j = 0; j < K; ++j) {
            const uint expert_row = ids[size_t(token) * K + j] * H + row;
            flash_qmv<DB, DG, I, R, 0>(dw, ds, db, dw, ds, db, activation + size_t(j) * I, expert_row,
                                       lane, values);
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
            flash_qmv<SDB, SDG, I, R, 0>(sw, ss, sb, sw, ss, sb, activation + size_t(K) * I, row, lane, values);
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
        )metal", flash_decode_moe::metal_header);
    std::vector<Array> inputs{activated, ids, scores};
    inputs.reserve(9);
    plan.down.append(inputs);
    plan.shared_down.append(inputs);
    const int slots = top_k + static_cast<int>(shared);
    const int lanes = ids.shape(0);
    const int tiles = width / (2 * rows);
    const int grid_y = 2 * (lanes == 1 ? tiles : lanes);
    const int grid_z = lanes == 1 ? 1 : tiles;
    return kernel(inputs, {{lanes, width}}, {activated.dtype()},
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

// Down + routed reduction. Each simdgroup (one per slot) computes R output rows.
inline Array combine_rows(const Plan& plan, const Array& activated, const Array& ids,
                          const Array& scores, bool shared, int rows) {
    if (plan.down_rotation) {
        // The activations of one lane lie end to end ([lanes, K, I] or [K * I] without the
        // shared slot), and every slot of I columns reads the same signs.
        if (shared) {
            throw std::logic_error("a rotated GLM expert bank cannot fuse the shared expert");
        }
        Plan bare = plan;
        bare.down_rotation.reset();
        const int lanes = ids.shape(0);
        const auto rows2d = mx::reshape(activated, {lanes, top_k * intermediate});
        const auto rotated = mx::reshape(oqh::fwht(rows2d, *plan.down_rotation), activated.shape());
        return combine_rows(bare, rotated, ids, scores, shared, rows);
    }
    if (rows & zero_barrier) {
        return combine_zero_barrier(plan, activated, ids, scores, shared, rows & ~zero_barrier);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_expert_down_reduce_r",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint slot = simdgroup_index_in_threadgroup;
        const uint token = W == 1 ? 0 : threadgroup_position_in_grid.y;
        const uint row = (W == 1 ? threadgroup_position_in_grid.y
                                : threadgroup_position_in_grid.z) * R;
        const device T* activation = x + size_t(token * SLOTS + slot) * I;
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
        )metal", flash_decode_moe::metal_header);
    std::vector<Array> inputs{activated, ids, scores};
    inputs.reserve(9);
    plan.down.append(inputs);
    plan.shared_down.append(inputs);
    const int slots = top_k + static_cast<int>(shared);
    const int lanes = ids.shape(0);
    const int grid_y = slots * (lanes == 1 ? width / rows : lanes);
    const int grid_z = lanes == 1 ? 1 : width / rows;
    return kernel(inputs, {{lanes, width}}, {activated.dtype()},
                  {32, grid_y, grid_z}, {32, slots, 1},
                  {{"T", activated.dtype()}, {"H", width}, {"I", intermediate}, {"K", top_k},
                   {"W", lanes}, {"SLOTS", slots}, {"SHARED", static_cast<int>(shared)},
                   {"R", rows}, {"DB", plan.down_bits}, {"DG", plan.down_group},
                   {"SDB", plan.shared_down_bits}, {"SDG", plan.shared_down_group}},
                  std::nullopt, false, {})[0];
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
    using Key = std::array<int, 8>;
    static std::mutex cache_mutex;
    static std::map<Key, std::unique_ptr<V2Probe>> probes;
    const Key key{plan.routed_bits, plan.routed_group, plan.down_bits, plan.down_group,
                  plan.shared_bits, plan.shared_group, plan.shared_down_bits, plan.shared_down_group};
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
    // The variants differ only in their kernels, which a rotation does not change, so the
    // probe compares them on the unrotated bank with and without the shared expert.
    Plan plan = bound;
    plan.input.reset();
    plan.down_rotation.reset();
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
    const auto probe_stream = vf::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
    ++v2_counts.probes;
    bool gate_ok = true, down_ok = true, select_ok = true, select4_ok = true, zero_ok = true;
    try {
        for (int lanes : {1, 2, 4}) {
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
