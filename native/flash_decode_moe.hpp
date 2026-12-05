#pragma once

#include "precision.hpp"

#include "text_weights.hpp"
#include "vendor/omlx_router/gemv_source.hpp"
#include "vendor/omlx_router/softmax_source.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::flash_decode_moe {

// Flash-Next 80B geometry. Qwen4-35B-A3B runs the same kernels at hidden 2048,
// intermediate 512, 256 experts and top-8; a plan records the geometry of its layer.
inline constexpr int width = 2560;
inline constexpr int intermediate = 640;
inline constexpr int expert_count = 512;
inline constexpr int top_k = 10;

// Router selection: up to 512 experts (9-bit ids in the sort key, whole 128-wide softmax
// strips) and up to 16 picks.
inline constexpr bool supported_router(int experts, int k) {
    return (experts == 512 || experts == 256) && k >= 1 && k <= 16 && k < experts;
}

struct Counts {
    uint64_t layers = 0;
    uint64_t alias_layers = 0;
    uint64_t verified_layers = 0;
};

inline thread_local Counts counts;
inline thread_local std::array<uint64_t, 9> router_gemv_calls{};
inline thread_local std::array<uint64_t, 9> router_select_calls{};
inline thread_local std::array<uint64_t, 9> router_softmax_calls{};

inline bool flag(const char* name, bool default_on = false) {
    const auto* value = std::getenv(name);
    return value ? std::string_view(value) == "1" : default_on;
}

struct Projection {
    Array packed;
    Array scales;
    Array biases;

    void append(std::vector<Array>& operands) const {
        operands.insert(operands.end(), {packed, scales, biases});
    }
};

struct Plan {
    Projection gate;
    Projection up;
    Projection down;
    Projection shared_gate;
    Projection shared_up;
    Projection shared_down;
    Projection shared_selector;
    bool aliases;
    // Layer geometry and affine groups: routed Q4, shared and selector Q8.
    int hidden = width;
    int intermediate = flash_decode_moe::intermediate;
    int experts = expert_count;
    int routed_group = 64;
    int shared_group = 128;
    int selector_group = 64;
};

// Fused bindings derived from the weights, keyed by the call's precision plan.
struct State {
    precision::PlanCache<Plan> plans;
};

inline Array binding(const Array& weight, bool alias) {
    if (!alias) {
        return weight;
    }
    auto shape = weight.shape();
    shape[0] = 1;
    Array view(std::move(shape), weight.dtype(), nullptr, {});
    // The kernel indexes the original, retained Metal buffer. The logical view
    // keeps MLX's per-command-buffer accounting to one expert.
    view.copy_shared_buffer(weight, weight.strides(), weight.flags(), view.size());
    view.set_status(mx::array::Status::available);
    return view;
}

inline std::optional<Projection> projection(const Weights& w, const std::string& base, int k,
                                            int n, int bits, int group, int experts, bool alias) {
    const auto quant = w.quant(base);
    if (quant.bits != bits || quant.group_size != group ||
        !w.has(base + ".weight") || !w.has(base + ".scales") || !w.has(base + ".biases")) {
        return std::nullopt;
    }
    const auto& packed = w.get(base + ".weight");
    const auto& scales = w.get(base + ".scales");
    const auto& biases = w.get(base + ".biases");
    mx::Shape packed_shape{n, k * bits / 32};
    mx::Shape scale_shape{n, k / group};
    if (experts > 0) {
        packed_shape.insert(packed_shape.begin(), experts);
        scale_shape.insert(scale_shape.begin(), experts);
    }
    if (packed.shape() != packed_shape || scales.shape() != scale_shape ||
        biases.shape() != scale_shape || packed.dtype() != mx::uint32 ||
        scales.dtype() != mx::bfloat16 || biases.dtype() != scales.dtype()) {
        return std::nullopt;
    }
    for (const auto* array : {&packed, &scales, &biases}) {
        if (!array->is_available() || !array->flags().row_contiguous ||
            array->data_size() != array->size()) {
            return std::nullopt;
        }
    }
    return Projection{binding(packed, alias), binding(scales, alias), binding(biases, alias)};
}

inline constexpr bool supported_group(int group) {
    return group == 32 || group == 64 || group == 128;
}

// Fused bindings of one MoE layer: routed experts Q4 and the shared expert and its selector
// Q8, each with affine groups of 32, 64 or 128, at (H 2560, I 640, E 512) or (H 2048, I 512,
// E 256). Any other bit width or geometry keeps the stock gathered QMM (no plan).
inline std::optional<Plan> make_plan(const Weights& w, const std::string& prefix, bool use_aliases) {
    const auto routed = prefix + ".switch_mlp.";
    const auto shared = prefix + ".shared_expert.";
    const auto gate_name = routed + "gate_proj";
    if (!w.has(gate_name + ".weight") || !w.has(gate_name + ".scales")) {
        return std::nullopt;
    }
    const auto& routed_packed = w.get(gate_name + ".weight");
    const auto routed_quant = w.quant(gate_name);
    if (routed_packed.ndim() != 3 || routed_quant.bits != 4) {
        return std::nullopt;
    }
    const int experts = routed_packed.shape(0);
    const int inner = routed_packed.shape(1);
    const int hidden = routed_packed.shape(2) * 32 / routed_quant.bits;
    const bool flash_80b = hidden == width && inner == intermediate && experts == expert_count;
    const bool qwen4_a3b = hidden == 2048 && inner == 512 && experts == 256;
    if (!flash_80b && !qwen4_a3b) {
        return std::nullopt;
    }
    const int rg = routed_quant.group_size;
    const int sg = w.quant(shared + "gate_proj").group_size;
    const int selg = w.quant(prefix + ".shared_expert_gate").group_size;
    if (!supported_group(rg) || !supported_group(sg) || !supported_group(selg) ||
        w.quant(shared + "up_proj").group_size != sg || w.quant(shared + "down_proj").group_size != sg ||
        w.quant(routed + "up_proj").group_size != rg || w.quant(routed + "down_proj").group_size != rg) {
        return std::nullopt;
    }
    auto gate = projection(w, routed + "gate_proj", hidden, inner, 4, rg, experts, use_aliases);
    auto up = projection(w, routed + "up_proj", hidden, inner, 4, rg, experts, use_aliases);
    auto down = projection(w, routed + "down_proj", inner, hidden, 4, rg, experts, use_aliases);
    auto shared_gate = projection(w, shared + "gate_proj", hidden, inner, 8, sg, 0, false);
    auto shared_up = projection(w, shared + "up_proj", hidden, inner, 8, sg, 0, false);
    auto shared_down = projection(w, shared + "down_proj", inner, hidden, 8, sg, 0, false);
    auto selector = projection(w, prefix + ".shared_expert_gate", hidden, 1, 8, selg, 0, false);
    if (!gate || !up || !down || !shared_gate || !shared_up || !shared_down || !selector) {
        return std::nullopt;
    }
    return Plan{*gate, *up, *down, *shared_gate, *shared_up, *shared_down, *selector, use_aliases,
                hidden, inner, experts, rg, sg, selg};
}

inline constexpr auto metal_header = R"metal(
// Match MLX's affine QMV lane partition and FP32 accumulation.
// Q4 packs use scaled activation lanes to multiply unshifted masked nibbles.
template <int Bits, int Group, int K, int A, int B, typename T>
inline void flash_qmv(const device uint32_t* wa, const device T* sa, const device T* ba,
                      const device uint32_t* wb, const device T* sb, const device T* bb,
                      const device T* x, uint row, uint lane, thread float* results) {
    constexpr int words = (K % (32 * (32 / Bits) * 2) == 0) ? 2 : 1;
    constexpr int values = (32 / Bits) * words;
    constexpr int block = 32 * values;
    constexpr int packed_stride = K * Bits / 32;
    constexpr int group_stride = K / Group;
    static_assert(K % values == 0 && Group % values == 0);

    for (int r = 0; r < A + B; ++r) {
        results[r] = 0;
    }
    for (int k = 0; k < K; k += block) {
        const uint offset = k + lane * values;
        if (offset >= K) {
            break;
        }
        float activations[values];
        float sum = 0;
        if constexpr (Bits == 4) {
            for (int i = 0; i < values; i += 4) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 16.0f;
                activations[i + 2] = float(a[2]) / 256.0f;
                activations[i + 3] = float(a[3]) / 4096.0f;
            }
        } else {
            for (int i = 0; i < values; ++i) {
                activations[i] = float(x[offset + i]);
                sum += activations[i];
            }
        }
        for (int r = 0; r < A + B; ++r) {
            const uint out = row + (r < A ? r : r - A);
            const uint word = out * packed_stride + offset / (32 / Bits);
            const uint group = out * group_stride + offset / Group;
            const device uint32_t* w = r < A ? wa : wb;
            const device T* scales = r < A ? sa : sb;
            const device T* biases = r < A ? ba : bb;
            float dot = 0;
            if constexpr (Bits == 4) {
                const device uint16_t* p = reinterpret_cast<const device uint16_t*>(w + word);
                for (int i = 0; i < values / 4; ++i) {
                    dot += (activations[4 * i] * (p[i] & 0x000f) +
                            activations[4 * i + 1] * (p[i] & 0x00f0) +
                            activations[4 * i + 2] * (p[i] & 0x0f00) +
                            activations[4 * i + 3] * (p[i] & 0xf000));
                }
            } else {
                const device uint8_t* p = reinterpret_cast<const device uint8_t*>(w + word);
                for (int i = 0; i < values; ++i) {
                    dot += activations[i] * p[i];
                }
            }
            const float part = float(scales[group]) * dot + sum * float(biases[group]);
            results[r] += part;
        }
    }
    for (int r = 0; r < A + B; ++r) {
        results[r] = simd_sum(results[r]);
    }
}

template <typename T>
inline T flash_sigmoid(T x) {
    const float g = float(x);
    const T denom = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
    const T y = T(metal::precise::divide(1.0f, float(denom)));
    return g < 0.0f ? y : T(1.0f - float(y));
}

template <typename T>
inline T flash_swiglu(float gate, float up) {
    const T g = T(gate);
    const T silu = T(float(g) * float(flash_sigmoid(g)));
    return T(float(silu) * float(T(up)));
}
)metal";

// BF16 router logits x [rows, H] @ w[E, H]^T; E and H come from the gate weight.
inline Array router_logits(const Array& x, const Array& w) {
    constexpr int groups = 4;
    static const auto projection = mx::fast::metal_kernel(
        "vf_flash_decode_router_gemv", {"x", "w"}, {"y"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const int M = int(x_shape[0]);
        const int s = int(threadgroup_position_in_grid.y) * NSG +
                      int(simdgroup_index_in_threadgroup);
        const int expert = s / M;
        const int m = s % M;
        if (expert < N && m < M) {
          float result[1];
          omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + size_t(m) * K, lane, result);
          if (lane == 0) {
            y[size_t(m) * N + expert] = static_cast<T>(result[0]);
          }
        }
        )metal",
        omlx_router::header);
    const int rows = x.shape(0);
    const int experts = w.shape(0);
    const int hidden = w.shape(1);
    const int dispatch_rows = ((rows * experts + groups - 1) / groups) * groups;
    ++router_gemv_calls.at(rows);
    return projection({x, w}, {{rows, experts}}, {x.dtype()},
        {32, dispatch_rows, 1}, {32, groups, 1},
        {{"T", x.dtype()}, {"K", hidden}, {"N", experts}, {"NSG", groups}},
        std::nullopt, false, {})[0];
}

inline Array fused_swiglu(const Array& gate, const Array& up, mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_flash_swiglu", {"gate", "up", "size"}, {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < uint(size)) {
            out[i] = flash_swiglu<T>(float(gate[i]), float(up[i]));
        }
        )metal", metal_header);
    const int size = static_cast<int>(gate.size());
    return kernel({gate, up, Array(size)}, {gate.shape()}, {gate.dtype()},
                  {size, 1, 1}, {256, 1, 1}, {{"T", gate.dtype()}},
                  std::nullopt, false, stream)[0];
}

inline bool prefill_swiglu_qualified() {
    static const bool passed = [] {
        try {
            const auto stream = mx::new_stream(mx::default_device());
            const auto i = mx::arange(64 * 640, mx::float32, stream);
            const auto gate = mx::reshape(mx::astype(
                mx::multiply(mx::sin(i, stream), Array(24.0f), stream), mx::bfloat16, stream),
                {64, 640}, stream);
            const auto up = mx::reshape(mx::astype(mx::cos(i, stream), mx::bfloat16, stream),
                                        {64, 640}, stream);
            const auto ref = mx::multiply(mx::multiply(gate, mx::sigmoid(gate, stream), stream),
                                          up, stream);
            return mx::array_equal(mx::view(fused_swiglu(gate, up, stream), mx::uint16, stream),
                                   mx::view(ref, mx::uint16, stream), false, stream).item<bool>();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: prefill SwiGLU probe failed: %s\n", error.what());
            return false;
        }
    }();
    return passed;
}

inline Array prefill_swiglu(const Array& gate, const Array& up, mx::StreamOrDevice stream = {}) {
    if (gate.shape() == up.shape() && gate.dtype() == mx::bfloat16 && up.dtype() == gate.dtype() &&
        gate.size() > 0 && gate.size() <= INT32_MAX && mx::default_device() == mx::Device::gpu &&
        prefill_swiglu_qualified()) {
        return fused_swiglu(gate, up, stream);
    }
    return mx::multiply(mx::multiply(gate, mx::sigmoid(gate, stream), stream), up, stream);
}

// Top-k router ids and scores of [rows, E] probabilities (or logits with the fused
// softmax), E in {256, 512}: stable ascending MLX partition order, ties included.
inline std::pair<Array, Array> select_top_k(const Array& input, int k, bool from_logits = false,
                                           bool normalize = false, mx::StreamOrDevice stream = {}) {
    // Match the stable ascending MLX partition order, including tied BF16 probabilities.
    static const auto kernel = mx::fast::metal_kernel(
        "vf_flash_decode_router_partition", {"input"}, {"ids", "scores"},
        R"metal(
        constexpr uint per_lane = NE / 32;
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.y;
        const auto row_input = input + row * NE;
        const uint output_base = row * TOPK;
        float vals[per_lane];
        if constexpr (FromLogits) {
            omlx_router_softmax_row<T, NE>(row_input, lane, vals);
        }
        uint keys[per_lane];
        for (uint j = 0; j < per_lane; ++j) {
            const uint index = FromLogits ? ((j / 4) * 32 + lane) * 4 + (j % 4)
                                          : j * 32 + lane;
            const T score = FromLogits ? T(vals[j]) : row_input[index];
            keys[j] = (uint(as_type<ushort>(score)) << 9) | index;
        }
        T picked = T(0);
        for (int output = TOPK - 1; output >= 0; --output) {
            uint best = 0;
            for (uint j = 0; j < per_lane; ++j) {
                best = metal::max(best, keys[j]);
            }
            const uint winner = simd_max(best);
            const uint index = winner & 511;
            if (lane == 0) {
                ids[output_base + output] = index;
                if constexpr (!Normalize) {
                    scores[output_base + output] = as_type<T>(ushort(winner >> 9));
                }
            }
            if constexpr (Normalize) {
                if (lane == uint(output)) {
                    picked = as_type<T>(ushort(winner >> 9));
                }
                if (output == 0) {
                    // MLX's small-row reducer accumulates in the output dtype.
                    T sum = T(0);
                    for (int i = 0; i < TOPK; ++i) {
                        sum = as_type<T>(simd_shuffle(as_type<ushort>(picked), i)) + sum;
                    }
                    if (lane < TOPK) scores[output_base + lane] = picked / sum;
                }
            }
            if constexpr (FromLogits) {
                if (lane == ((index >> 2) & 31)) {
                    keys[(index >> 7) * 4 + (index & 3)] = 0;
                }
            } else if (lane == (index & 31)) {
                keys[index >> 5] = 0;
            }
        }
        )metal", omlx_router::softmax_header);
    const int rows = input.shape(0);
    const int experts = input.shape(1);
    if (!supported_router(experts, k)) {
        throw std::invalid_argument("unsupported fused router geometry");
    }
    if (rows <= 8) {
        ++(from_logits ? router_softmax_calls : router_select_calls).at(rows);
    }
    const auto out = kernel({input}, {{rows, k}, {rows, k}},
                            {mx::uint32, input.dtype()}, {32, rows, 1}, {32, 1, 1},
                            {{"T", input.dtype()}, {"FromLogits", int(from_logits)},
                             {"NE", experts}, {"TOPK", k}, {"Normalize", int(normalize)}},
                            std::nullopt, false, stream);
    return {out[0], out[1]};
}

inline bool prefill_router_probe(int experts, int k, bool normalize, mx::Stream stream) {
    // Include tied, nearly uniform, and sharply peaked distributions.
    constexpr int rows = 257;
    std::vector<float> values(rows * experts);
    uint32_t random = 29;
    for (int r = 0; r < rows; ++r) {
        for (int e = 0; e < experts; ++e) {
            random = random * 1664525u + 1013904223u;
            const auto v = float(random >> 16) / 32768.0f - 1.0f;
            values[r * experts + e] = v * (r % 5 == 0 ? 0.0f : r % 5 == 1 ? 0.01f : r % 5 == 2 ? 120.0f : 9.0f);
        }
    }
    auto logits = mx::astype(Array(values.data(), {rows, experts}, mx::float32), mx::bfloat16, stream);
    const auto probs = mx::softmax(logits, -1, true, stream);
    const auto order = mx::argpartition(probs, experts - k, -1, stream);
    const auto ids = mx::slice(order, {0, experts - k}, {rows, experts}, stream);
    auto scores = mx::take_along_axis(probs, ids, -1, stream);
    if (normalize) {
        scores = mx::divide(scores, mx::sum(scores, -1, true, stream), stream);
    }
    const auto [actual_ids, actual_scores] = select_top_k(logits, k, true, normalize, stream);
    return mx::array_equal(actual_ids, ids, false, stream).item<bool>() &&
        mx::array_equal(mx::view(actual_scores, mx::uint16, stream),
                        mx::view(scores, mx::uint16, stream), false, stream).item<bool>();
}

inline bool prefill_router_qualified(int experts, int k, bool normalize) {
    struct Verdict {
        int experts, k;
        bool normalize, passed;
    };
    static thread_local std::vector<Verdict> verdicts;
    for (const auto& v : verdicts) {
        if (v.experts == experts && v.k == k && v.normalize == normalize) {
            return v.passed;
        }
    }
    bool passed = false;
    try {
        passed = prefill_router_probe(experts, k, normalize, mx::new_stream(mx::default_device()));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: prefill router probe failed: %s\n", error.what());
    }
    verdicts.push_back({experts, k, normalize, passed});
    return passed;
}

// Flash-Next 80B router: 512 experts, top-10.
inline std::pair<Array, Array> select_top10(const Array& input, bool from_logits = false) {
    return select_top_k(input, top_k, from_logits);
}

inline Array activate(const Plan& plan, const Array& x, const Array& ids, bool shared = true) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_flash_decode_expert_gate_up",
        {"x", "ids", "gw", "gs", "gb", "uw", "us", "ub", "sgw", "sgs", "sgb",
         "suw", "sus", "sub", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint tile = threadgroup_position_in_grid.y;
        const uint request = threadgroup_position_in_grid.z;
        x += request * H;
        ids += request * K;
        out += request * (SLOTS * I + SHARED);
        constexpr int tiles_per_expert = I / 4;
        float values[4];
        if (SHARED && tile == 0) {
            if (simd == 0) {
                flash_qmv<8, SELG, H, 1, 0>(sw, ss, sb, sw, ss, sb, x, 0, lane, values);
                if (lane == 0) {
                    out[(K + 1) * I] = T(values[0]);
                }
            }
            return;
        }
        const uint index = tile - SHARED;
        const uint slot = index / tiles_per_expert;
        const uint row = (index % tiles_per_expert) * 4 + simd * 2;
        if (slot == K) {
            flash_qmv<8, SG, H, 2, 2>(sgw, sgs, sgb, suw, sus, sub, x, row, lane, values);
        } else {
            const uint expert_row = ids[slot] * I + row;
            flash_qmv<4, RG, H, 2, 2>(gw, gs, gb, uw, us, ub, x, expert_row, lane, values);
        }
        if (lane == 0) {
            out[slot * I + row] = flash_swiglu<T>(values[0], values[2]);
            out[slot * I + row + 1] = flash_swiglu<T>(values[1], values[3]);
        }
        )metal", metal_header);
    std::vector<Array> inputs{x, ids};
    inputs.reserve(17);
    for (const auto* projection : {&plan.gate, &plan.up, &plan.shared_gate, &plan.shared_up,
                                   &plan.shared_selector}) {
        projection->append(inputs);
    }
    const int requests = x.shape(0);
    const int k = ids.shape(1);
    const int slots = k + static_cast<int>(shared);
    const int inner = plan.intermediate;
    return kernel(inputs, {{requests, slots * inner + shared}}, {x.dtype()},
                  {32, 2 * (shared + slots * inner / 4), requests}, {32, 2, 1},
                  {{"T", x.dtype()}, {"H", plan.hidden}, {"I", inner}, {"K", k},
                   {"SLOTS", slots}, {"SHARED", static_cast<int>(shared)},
                   {"RG", plan.routed_group}, {"SG", plan.shared_group},
                   {"SELG", plan.selector_group}},
                  std::nullopt, false, {})[0];
}

inline Array combine(const Plan& plan, const Array& activations, const Array& ids,
                     const Array& scores, bool shared = true) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_flash_decode_expert_down_reduce",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint slot = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y * 2;
        const uint request = threadgroup_position_in_grid.z;
        x += request * (SLOTS * I + SHARED);
        ids += request * K;
        scores += request * K;
        out += request * H;
        threadgroup T projected[SLOTS * 2];
        float values[2];
        if (slot == K) {
            flash_qmv<8, SG, I, 2, 0>(sw, ss, sb, sw, ss, sb, x + slot * I, row, lane, values);
        } else {
            const uint expert_row = ids[slot] * H + row;
            flash_qmv<4, RG, I, 2, 0>(dw, ds, db, dw, ds, db, x + slot * I, expert_row, lane, values);
        }
        if (lane == 0) {
            projected[slot * 2] = T(values[0]);
            projected[slot * 2 + 1] = T(values[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == 0 && lane < 2) {
            // MLX small strided sum distributes the K ranks (10 or 8) over eight lanes.
            T sums[8] = {T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0)};
            for (int j = 0; j < K; ++j) {
                const T p = T(float(projected[j * 2 + lane]) * float(scores[j]));
                sums[j % 8] = T(float(p) + float(sums[j % 8]));
            }
            T routed = sums[0];
            for (int j = 1; j < 8; ++j) {
                routed = T(float(sums[j]) + float(routed));
            }
            if (SHARED) {
                const T sg = flash_sigmoid(x[(K + 1) * I]);
                const T shared = T(float(sg) * float(projected[K * 2 + lane]));
                routed = T(float(routed) + float(shared));
            }
            out[row + lane] = routed;
        }
        )metal", metal_header);
    std::vector<Array> inputs{activations, ids, scores};
    inputs.reserve(9);
    plan.down.append(inputs);
    plan.shared_down.append(inputs);
    const int requests = activations.shape(0);
    const int k = ids.shape(1);
    const int slots = k + static_cast<int>(shared);
    const int hidden = plan.hidden;
    return kernel(inputs, {{requests, hidden}}, {activations.dtype()},
                  {32, slots * hidden / 2, requests}, {32, slots, 1},
                  {{"T", activations.dtype()}, {"H", hidden}, {"I", plan.intermediate}, {"K", k},
                   {"SLOTS", slots}, {"SHARED", static_cast<int>(shared)},
                   {"RG", plan.routed_group}, {"SG", plan.shared_group}},
                  std::nullopt, false, {})[0];
}

} // namespace vf::flash_decode_moe
