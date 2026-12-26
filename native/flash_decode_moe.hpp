#pragma once

#include "stream_sync.hpp"
#include "device_verdicts.hpp"
#include "metal_kernel.hpp"
#include "precision.hpp"

#include "text_weights.hpp"
#include "vendor/omlx_router/gemv_source.hpp"
#include "vendor/omlx_router/softmax_source.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string_view>
#include <tuple>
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
    uint64_t shared_layers = 0;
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
    std::optional<Projection> shared_gate;
    std::optional<Projection> shared_up;
    std::optional<Projection> shared_down;
    std::optional<Projection> shared_selector;
    bool aliases = false;
    // Layer geometry and affine quantization specs.
    int hidden = width;
    int intermediate = flash_decode_moe::intermediate;
    int experts = expert_count;
    int gu_bits = 4;
    int gu_group = 64;
    int down_bits = 4;
    int down_group = 64;
    int shared_group = 128;
    int selector_group = 64;
    int shared_bits = 8;
    int shared_down_bits = 8;
    int shared_down_group = 128;
    int selector_bits = 8;
    std::optional<Array> dense_selector = std::nullopt;

    bool fuse_shared() const {
        return shared_gate && shared_up && shared_down && (shared_selector || dense_selector);
    }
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
    if (!w.affine(base) || quant.bits != bits || quant.group_size != group ||
        !w.has(base + ".weight") || !w.has(base + ".scales") || !w.has(base + ".biases")) {
        return std::nullopt;
    }
    const auto& packed = w.get(base + ".weight");
    const auto& scales = w.get(base + ".scales");
    const auto& biases = w.get(base + ".biases");
    mx::Shape packed_shape{n, int(int64_t(k) * bits / 32)};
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

inline constexpr bool supported_bits(int bits) {
    return (bits >= 2 && bits <= 6) || bits == 8;
}

inline constexpr bool supported_qmv(int bits, int group, int k) {
    if (!supported_bits(bits) || !supported_group(group) || k <= 0 || k % group != 0 ||
        (int64_t(k) * bits) % 32 != 0) {
        return false;
    }
    const int pack = (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits);
    const int words = (bits > 2 && k % (32 * pack * 2) == 0 && group % (pack * 2) == 0) ? 2 : 1;
    const int values = pack * words;
    return k % values == 0 && group % values == 0;
}

inline bool dense_selector_qualified(int hidden);

// The down kernel uses one 32-thread SIMD group per selected expert and one
// for the shared expert. Keep the launch within 512 threads and 64 bytes of threadgroup memory.
inline constexpr bool supported_top_k(int k, int experts) {
    constexpr int max_slots = 512 / 32;
    return k >= 1 && k <= max_slots - 1 && k <= experts;
}

inline std::optional<Plan> make_plan(const Weights& w, const std::string& prefix, bool use_aliases) {
    const auto routed = prefix + ".switch_mlp.";
    const auto shared = prefix + ".shared_expert.";
    const auto gate_name = routed + "gate_proj";
    const auto up_name = routed + "up_proj";
    const auto down_name = routed + "down_proj";
    if (!w.has(gate_name + ".weight") || !w.has(gate_name + ".scales") ||
        !w.has(up_name + ".weight") || !w.has(down_name + ".weight")) {
        return std::nullopt;
    }
    const auto& routed_packed = w.get(gate_name + ".weight");
    const auto gate_quant = w.quant(gate_name);
    const auto up_quant = w.quant(up_name);
    const auto down_quant = w.quant(down_name);
    const int gu_bits = gate_quant.bits;
    const int gu_group = gate_quant.group_size;
    const int down_bits = down_quant.bits;
    const int down_group = down_quant.group_size;
    if (routed_packed.ndim() != 3 || !supported_bits(gu_bits) || !supported_bits(down_bits) ||
        up_quant.bits != gu_bits || up_quant.group_size != gu_group ||
        !supported_group(gu_group) || !supported_group(down_group)) {
        return std::nullopt;
    }
    const int experts = routed_packed.shape(0);
    const int inner = routed_packed.shape(1);
    const int64_t packed_bits = int64_t(routed_packed.shape(2)) * 32;
    if (packed_bits % gu_bits || packed_bits / gu_bits > INT32_MAX) return std::nullopt;
    const int hidden = int(packed_bits / gu_bits);
    // The kernels use uint row offsets and int dispatch dimensions.
    if (experts <= 0 || int64_t(experts) * std::max(hidden, inner) > UINT32_MAX ||
        std::max(hidden, inner) > INT32_MAX / 32 || inner % 4 || hidden % 2 ||
        !supported_qmv(gu_bits, gu_group, hidden) ||
        !supported_qmv(down_bits, down_group, inner)) {
        return std::nullopt;
    }
    auto gate = projection(w, gate_name, hidden, inner, gu_bits, gu_group, experts, use_aliases);
    auto up = projection(w, up_name, hidden, inner, gu_bits, gu_group, experts, use_aliases);
    auto down = projection(w, down_name, inner, hidden, down_bits, down_group, experts, use_aliases);
    if (!gate || !up || !down) {
        return std::nullopt;
    }
    std::optional<Projection> shared_gate;
    std::optional<Projection> shared_up;
    std::optional<Projection> shared_down;
    std::optional<Projection> selector;
    std::optional<Array> dense_selector;
    auto sg = gate_quant;
    auto sd = down_quant;
    auto sel = gate_quant;
    const auto selector_name = prefix + ".shared_expert_gate";
    if (w.has(shared + "gate_proj.weight") && w.has(shared + "up_proj.weight") &&
        w.has(shared + "down_proj.weight") && w.has(selector_name + ".weight")) {
        const auto cand_sg = w.quant(shared + "gate_proj");
        const auto cand_sd = w.quant(shared + "down_proj");
        const auto cand_selq = w.quant(selector_name);
        if (supported_qmv(cand_sg.bits, cand_sg.group_size, hidden) &&
            supported_qmv(cand_sd.bits, cand_sd.group_size, inner)) {
            auto cand_gate = projection(w, shared + "gate_proj", hidden, inner,
                                        cand_sg.bits, cand_sg.group_size, 0, false);
            auto cand_up = projection(w, shared + "up_proj", hidden, inner,
                                      cand_sg.bits, cand_sg.group_size, 0, false);
            auto cand_down = projection(w, shared + "down_proj", inner, hidden,
                                        cand_sd.bits, cand_sd.group_size, 0, false);
            const auto& weight = w.get(selector_name + ".weight");
            const bool fast_selector = w.has(selector_name + ".fast.weight");
            const bool dense = !w.has(selector_name + ".scales") && !w.has(selector_name + ".biases") &&
                !fast_selector && weight.dtype() == mx::bfloat16 &&
                weight.shape() == mx::Shape{1, hidden} && weight.is_available() &&
                weight.flags().row_contiguous && weight.data_size() == weight.size();
            auto cand_sel = !fast_selector && supported_qmv(cand_selq.bits, cand_selq.group_size, hidden)
                ? projection(w, selector_name, hidden, 1, cand_selq.bits, cand_selq.group_size, 0, false)
                : std::nullopt;
            const bool use_dense = dense && cand_gate && cand_up && cand_down &&
                dense_selector_qualified(hidden);
            if (cand_gate && cand_up && cand_down && (use_dense || cand_sel)) {
                shared_gate = std::move(cand_gate);
                shared_up = std::move(cand_up);
                shared_down = std::move(cand_down);
                selector = std::move(cand_sel);
                sg = cand_sg;
                sd = cand_sd;
                sel = use_dense ? cand_sg : cand_selq;
                if (use_dense) {
                    dense_selector = weight;
                }
            }
        }
    }
    return Plan{*gate, *up, *down, std::move(shared_gate), std::move(shared_up),
                std::move(shared_down), std::move(selector), use_aliases,
                hidden, inner, experts, gu_bits, gu_group, down_bits, down_group,
                sg.group_size, sel.group_size, sg.bits, sd.bits, sd.group_size, sel.bits,
                std::move(dense_selector)};
}

inline constexpr auto metal_header = R"metal(
// Match MLX's affine QMV lane partition and FP32 accumulation.
// Packed widths prescale activation lanes to multiply unshifted masked bitfields.
template <int Bits, int Group, int K, int A, int B, typename T, typename W, typename S, typename Bias>
inline void flash_qmv(W wa, S sa, Bias ba, W wb, S sb, Bias bb,
                      const device T* x, uint row, uint lane, thread float* results) {
    using Bytes = metal::conditional_t<metal::is_same_v<W, const constant uint32_t*>,
                                       const constant uint8_t*, const device uint8_t*>;
    using Words = metal::conditional_t<metal::is_same_v<W, const constant uint32_t*>,
                                       const constant uint16_t*, const device uint16_t*>;
    constexpr int pack = (Bits == 3 || Bits == 5) ? 8 : (Bits == 6 ? 4 : 32 / Bits);
    constexpr int words = (Bits > 2 && K % (32 * pack * 2) == 0 && Group % (pack * 2) == 0) ? 2 : 1;
    constexpr int values = pack * words;
    constexpr int block = 32 * values;
    constexpr int packed_bytes = K * Bits / 8;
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
        if constexpr (Bits == 2) {
            for (int i = 0; i < values; i += 4) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 4.0f;
                activations[i + 2] = float(a[2]) / 16.0f;
                activations[i + 3] = float(a[3]) / 64.0f;
            }
        } else if constexpr (Bits == 3) {
            for (int i = 0; i < values; i += 8) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]) +
                       float(a[4]) + float(a[5]) + float(a[6]) + float(a[7]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 8.0f;
                activations[i + 2] = float(a[2]) / 64.0f;
                activations[i + 3] = float(a[3]) / 2.0f;
                activations[i + 4] = float(a[4]) / 16.0f;
                activations[i + 5] = float(a[5]) / 128.0f;
                activations[i + 6] = float(a[6]) / 4.0f;
                activations[i + 7] = float(a[7]) / 32.0f;
            }
        } else if constexpr (Bits == 4) {
            for (int i = 0; i < values; i += 4) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 16.0f;
                activations[i + 2] = float(a[2]) / 256.0f;
                activations[i + 3] = float(a[3]) / 4096.0f;
            }
        } else if constexpr (Bits == 5) {
            for (int i = 0; i < values; i += 8) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]) +
                       float(a[4]) + float(a[5]) + float(a[6]) + float(a[7]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 32.0f;
                activations[i + 2] = float(a[2]) / 4.0f;
                activations[i + 3] = float(a[3]) / 128.0f;
                activations[i + 4] = float(a[4]) / 16.0f;
                activations[i + 5] = float(a[5]) / 2.0f;
                activations[i + 6] = float(a[6]) / 64.0f;
                activations[i + 7] = float(a[7]) / 8.0f;
            }
        } else if constexpr (Bits == 6) {
            for (int i = 0; i < values; i += 4) {
                const device T* a = x + offset + i;
                sum += float(a[0]) + float(a[1]) + float(a[2]) + float(a[3]);
                activations[i] = float(a[0]);
                activations[i + 1] = float(a[1]) / 64.0f;
                activations[i + 2] = float(a[2]) / 16.0f;
                activations[i + 3] = float(a[3]) / 4.0f;
            }
        } else {
            for (int i = 0; i < values; ++i) {
                activations[i] = float(x[offset + i]);
                sum += activations[i];
            }
        }
        for (int r = 0; r < A + B; ++r) {
            const uint out = row + (r < A ? r : r - A);
            const size_t byte_off = size_t(out) * packed_bytes + size_t(offset) * Bits / 8;
            const uint group = out * group_stride + offset / Group;
            const auto wb_ptr = reinterpret_cast<Bytes>(r < A ? wa : wb) + byte_off;
            const auto scales = r < A ? sa : sb;
            const auto biases = r < A ? ba : bb;
            float dot = 0;
            if constexpr (Bits == 2) {
                for (int i = 0; i < values / 4; ++i) {
                    const thread float* xt = activations + 4 * i;
                    const auto p = wb_ptr[i];
                    dot += (xt[0] * (p & 0x03) + xt[1] * (p & 0x0c) +
                            xt[2] * (p & 0x30) + xt[3] * (p & 0xc0));
                }
            } else if constexpr (Bits == 3) {
                for (int i = 0; i < values / 8; ++i) {
                    const thread float* xt = activations + 8 * i;
                    const auto p = wb_ptr + 3 * i;
                    dot += (p[0] & 0x07) * xt[0];
                    dot += (p[0] & 0x38) * xt[1];
                    dot += (p[0] & 0xc0) * xt[2];
                    dot += (p[1] & 0x01) * (xt[2] * 256.0f);
                    dot += (p[1] & 0x0e) * xt[3];
                    dot += (p[1] & 0x70) * xt[4];
                    dot += (p[1] & 0x80) * xt[5];
                    dot += (p[2] & 0x03) * (xt[5] * 256.0f);
                    dot += (p[2] & 0x1c) * xt[6];
                    dot += (p[2] & 0xe0) * xt[7];
                }
            } else if constexpr (Bits == 4) {
                const auto p = reinterpret_cast<Words>(wb_ptr);
                for (int i = 0; i < values / 4; ++i) {
                    dot += (activations[4 * i] * (p[i] & 0x000f) +
                            activations[4 * i + 1] * (p[i] & 0x00f0) +
                            activations[4 * i + 2] * (p[i] & 0x0f00) +
                            activations[4 * i + 3] * (p[i] & 0xf000));
                }
            } else if constexpr (Bits == 5) {
                for (int i = 0; i < values / 8; ++i) {
                    const thread float* xt = activations + 8 * i;
                    const auto p = wb_ptr + 5 * i;
                    dot += (p[0] & 0x1f) * xt[0];
                    dot += (p[0] & 0xe0) * xt[1];
                    dot += (p[1] & 0x03) * (xt[1] * 256.0f);
                    dot += (p[1] & 0x7c) * xt[2];
                    dot += (p[1] & 0x80) * xt[3];
                    dot += (p[2] & 0x0f) * (xt[3] * 256.0f);
                    dot += (p[2] & 0xf0) * xt[4];
                    dot += (p[3] & 0x01) * (xt[4] * 256.0f);
                    dot += (p[3] & 0x3e) * xt[5];
                    dot += (p[3] & 0xc0) * xt[6];
                    dot += (p[4] & 0x07) * (xt[6] * 256.0f);
                    dot += (p[4] & 0xf8) * xt[7];
                }
            } else if constexpr (Bits == 6) {
                for (int i = 0; i < values / 4; ++i) {
                    const thread float* xt = activations + 4 * i;
                    const auto p = wb_ptr + 3 * i;
                    dot += (p[0] & 0x3f) * xt[0];
                    dot += (p[0] & 0xc0) * xt[1];
                    dot += (p[1] & 0x0f) * (xt[1] * 256.0f);
                    dot += (p[1] & 0xf0) * xt[2];
                    dot += (p[2] & 0x03) * (xt[2] * 256.0f);
                    dot += (p[2] & 0xfc) * xt[3];
                }
            } else {
                for (int i = 0; i < values; ++i) {
                    dot += activations[i] * wb_ptr[i];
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

template <int GB, int RG, int SB, int SG, int SELB, int SELG, int H, int I, int K, int SLOTS, int SHARED, bool DENSE, typename T,
          typename Ids, typename W, typename S, typename Bias>
inline void flash_decode_gate_up_body(
    const device T* x_shared, const device T* x_routed, Ids ids,
    const device uint32_t* gw, const device T* gs, const device T* gb,
    const device uint32_t* uw, const device T* us, const device T* ub,
    const device uint32_t* sgw, const device T* sgs, const device T* sgb,
    const device uint32_t* suw, const device T* sus, const device T* sub,
    W sw, S ss, Bias sb,
    const device T* dense, device T* out, uint lane, uint simd, uint tile) {
    constexpr int tiles_per_expert = I / 4;
    float values[4];
    if (SHARED && tile == 0) {
        if (simd == 0) {
            if constexpr (DENSE) {
                omlx_router_gemv_rows<T, H, 1>(dense, x_shared, lane, values);
            } else {
                flash_qmv<SELB, SELG, H, 1, 0>(sw, ss, sb, sw, ss, sb, x_shared, 0, lane, values);
            }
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
        flash_qmv<SB, SG, H, 2, 2>(sgw, sgs, sgb, suw, sus, sub, x_shared, row, lane, values);
    } else {
        const uint expert_row = ids[slot] * I + row;
        flash_qmv<GB, RG, H, 2, 2>(gw, gs, gb, uw, us, ub, x_routed, expert_row, lane, values);
    }
    if (lane == 0) {
        out[slot * I + row] = flash_swiglu<T>(values[0], values[2]);
        out[slot * I + row + 1] = flash_swiglu<T>(values[1], values[3]);
    }
}

template <int DB, int DG, int SB, int SG, int H, int I, int K, int SLOTS, int SHARED, typename T, typename Ids, typename Scores>
inline void flash_decode_down_reduce_body(
    const device T* x_shared, const device T* x_routed, Ids ids,
    Scores scores, const device uint32_t* dw, const device T* ds, const device T* db,
    const device uint32_t* sw, const device T* ss, const device T* sb,
    device T* out, threadgroup T* projected, uint lane, uint slot, uint row) {
    float values[2];
    if (slot == K) {
        flash_qmv<SB, SG, I, 2, 0>(sw, ss, sb, sw, ss, sb, x_shared + slot * I, row, lane, values);
    } else {
        const uint expert_row = ids[slot] * H + row;
        flash_qmv<DB, DG, I, 2, 0>(dw, ds, db, dw, ds, db, x_routed + slot * I, expert_row, lane, values);
    }
    if (lane == 0) {
        projected[slot * 2] = T(values[0]);
        projected[slot * 2 + 1] = T(values[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 2) {
        // MLX small strided sum distributes ranks over eight accumulators.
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
            const T sg = flash_sigmoid(x_shared[(K + 1) * I]);
            const T shared = T(float(sg) * float(projected[K * 2 + lane]));
            routed = T(float(routed) + float(shared));
        }
        out[row + lane] = routed;
    }
}
)metal";

// BF16 logits x [rows, H] @ w[E, H]^T with a fixed reduction for every row.
inline Array dense_logits(const Array& x, const Array& w, mx::StreamOrDevice stream = {}) {
    constexpr int groups = 4;
    static const auto projection = vf::metal_kernel(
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
    return projection({x, w}, {{rows, experts}}, {x.dtype()},
        {32, dispatch_rows, 1}, {32, groups, 1},
        {{"T", x.dtype()}, {"K", hidden}, {"N", experts}, {"NSG", groups}},
        std::nullopt, false, stream)[0];
}

inline Array router_logits(const Array& x, const Array& w) {
    ++router_gemv_calls.at(x.shape(0));
    return dense_logits(x, w);
}

template <int Hidden>
inline bool dense_selector_probe() {
    static const bool exact = [] {
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            const auto sample = [&](const mx::Shape& shape, uint64_t seed) {
                return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 0.2f,
                                                    mx::random::key(seed), stream),
                                  mx::bfloat16, stream);
            };
            const auto weight = sample({1, Hidden}, 3911);
            const auto transposed = mx::transpose(weight, stream);
            bool matches = true;
            for (int rows = 1; rows <= 8 && matches; ++rows) {
                const auto input = sample({rows, Hidden}, 6793 + rows);
                const auto lane_exact = mx::squeeze(
                    mx::matmul(mx::expand_dims(input, 1, stream),
                               mx::expand_dims(transposed, 0, stream), stream), 1, stream);
                const auto bits = mx::view(dense_logits(input, weight, stream), mx::uint16, stream);
                const auto equal = [&](const Array& reference) {
                    return mx::array_equal(bits, mx::view(reference, mx::uint16, stream),
                                           false, stream).template item<bool>();
                };
                matches = equal(lane_exact) && (rows != 1 || equal(mx::matmul(input, transposed, stream)));
            }
            mx::synchronize(stream);
            return matches;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return exact;
}

inline bool dense_selector_qualified(int hidden) {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    return hidden == 2048 ? dense_selector_probe<2048>() : hidden == 2560 && dense_selector_probe<2560>();
}

inline Array fused_swiglu(const Array& gate, const Array& up, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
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
            const auto stream = vf::new_stream(mx::default_device());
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
    static const auto kernel = vf::metal_kernel(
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
    static DeviceVerdicts<std::tuple<int, int, bool>, bool> verdicts;
    return verdicts.get({experts, k, normalize}, [&] {
        try {
            return prefill_router_probe(experts, k, normalize, vf::new_stream(mx::default_device()));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: prefill router probe failed: %s\n", error.what());
        }
        return false;
    });
}

inline Array activate(const Plan& plan, const Array& x, const Array& ids, bool shared = true,
                      const Array* x_routed = nullptr) {
    static const auto header = std::string(omlx_router::header) + metal_header;
    static const auto plain_kernel = vf::metal_kernel(
        "vf_flash_decode_expert_gate_up",
        {"x", "ids", "gw", "gs", "gb", "uw", "us", "ub", "sgw", "sgs", "sgb",
         "suw", "sus", "sub", "sw", "ss", "sb", "dense"}, {"out"},
        R"metal(
        const uint request = threadgroup_position_in_grid.y;
        const device T* x_row = x + request * H;
        flash_decode_gate_up_body<GB, RG, SB, SG, SELB, SELG, H, I, K, SLOTS, SHARED, DENSE, T>(
            x_row, x_row, ids + request * K, gw, gs, gb, uw, us, ub,
            sgw, sgs, sgb, suw, sus, sub, sw, ss, sb, dense,
            out + request * (SLOTS * I + SHARED),
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
            threadgroup_position_in_grid.x);
        )metal", header);
    static const auto rotated_kernel = vf::metal_kernel(
        "vf_flash_decode_expert_gate_up_rotated",
        {"x", "xr", "ids", "gw", "gs", "gb", "uw", "us", "ub", "sgw", "sgs", "sgb",
         "suw", "sus", "sub", "sw", "ss", "sb", "dense"}, {"out"},
        R"metal(
        const uint request = threadgroup_position_in_grid.y;
        flash_decode_gate_up_body<GB, RG, SB, SG, SELB, SELG, H, I, K, SLOTS, SHARED, DENSE, T>(
            x + request * H, xr + request * H, ids + request * K, gw, gs, gb, uw, us, ub,
            sgw, sgs, sgb, suw, sus, sub, sw, ss, sb, dense,
            out + request * (SLOTS * I + SHARED),
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
            threadgroup_position_in_grid.x);
        )metal", header);
    const bool use_shared = shared && plan.fuse_shared();
    std::vector<Array> inputs;
    inputs.reserve(x_routed ? 19 : 18);
    inputs.push_back(x);
    if (x_routed) {
        inputs.push_back(*x_routed);
    }
    inputs.push_back(ids);
    const auto& sg = use_shared ? *plan.shared_gate : plan.gate;
    const auto& su = use_shared ? *plan.shared_up : plan.up;
    const bool dense = use_shared && plan.dense_selector.has_value();
    const auto& sel = use_shared && !dense ? *plan.shared_selector : plan.gate;
    for (const auto* projection : {&plan.gate, &plan.up, &sg, &su, &sel}) {
        projection->append(inputs);
    }
    inputs.push_back(dense ? *plan.dense_selector : plan.gate.scales);
    const int requests = x.shape(0);
    const int k = ids.shape(1);
    const int slots = k + static_cast<int>(use_shared);
    const int inner = plan.intermediate;
    const int n_tiles = static_cast<int>(use_shared) + slots * inner / 4;
    const auto& kernel = x_routed ? rotated_kernel : plain_kernel;
    return kernel(inputs, {{requests, slots * inner + use_shared}}, {x.dtype()},
                  {32 * n_tiles, 2 * requests, 1}, {32, 2, 1},
                  {{"T", x.dtype()}, {"H", plan.hidden}, {"I", inner}, {"K", k},
                   {"SLOTS", slots}, {"SHARED", static_cast<int>(use_shared)},
                   {"GB", plan.gu_bits}, {"RG", plan.gu_group},
                   {"SB", plan.shared_bits}, {"SG", plan.shared_group},
                   {"SELB", plan.selector_bits}, {"SELG", plan.selector_group}, {"DENSE", dense}},
                  std::nullopt, false, {})[0];
}

inline Array combine(const Plan& plan, const Array& activations, const Array& ids,
                     const Array& scores, bool shared = true,
                     const Array* routed_activations = nullptr) {
    static const auto plain_kernel = vf::metal_kernel(
        "vf_flash_decode_expert_down_reduce",
        {"x", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint request = threadgroup_position_in_grid.y;
        const device T* x_row = x + request * (SLOTS * I + SHARED);
        threadgroup T projected[SLOTS * 2];
        flash_decode_down_reduce_body<DB, DG, SB, SG, H, I, K, SLOTS, SHARED, T>(
            x_row, x_row, ids + request * K, scores + request * K,
            dw, ds, db, sw, ss, sb, out + request * H, projected,
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
            threadgroup_position_in_grid.x * 2);
        )metal", metal_header);
    static const auto rotated_kernel = vf::metal_kernel(
        "vf_flash_decode_expert_down_reduce_rotated",
        {"x", "xr", "ids", "scores", "dw", "ds", "db", "sw", "ss", "sb"}, {"out"},
        R"metal(
        const uint request = threadgroup_position_in_grid.y;
        threadgroup T projected[SLOTS * 2];
        flash_decode_down_reduce_body<DB, DG, SB, SG, H, I, K, SLOTS, SHARED, T>(
            x + request * (SLOTS * I + SHARED), xr + request * (K * I),
            ids + request * K, scores + request * K,
            dw, ds, db, sw, ss, sb, out + request * H, projected,
            thread_index_in_simdgroup, simdgroup_index_in_threadgroup,
            threadgroup_position_in_grid.x * 2);
        )metal", metal_header);
    const bool use_shared = shared && plan.fuse_shared();
    std::vector<Array> inputs;
    inputs.reserve(routed_activations ? 10 : 9);
    inputs.push_back(activations);
    if (routed_activations) {
        inputs.push_back(*routed_activations);
    }
    inputs.push_back(ids);
    inputs.push_back(scores);
    plan.down.append(inputs);
    counts.shared_layers += use_shared;
    const auto& sd = use_shared ? *plan.shared_down : plan.down;
    sd.append(inputs);
    const int requests = activations.shape(0);
    const int k = ids.shape(1);
    const int slots = k + static_cast<int>(use_shared);
    const int hidden = plan.hidden;
    const auto& kernel = routed_activations ? rotated_kernel : plain_kernel;
    return kernel(inputs, {{requests, hidden}}, {activations.dtype()},
                  {32 * (hidden / 2), slots * requests, 1}, {32, slots, 1},
                  {{"T", activations.dtype()}, {"H", hidden}, {"I", plan.intermediate}, {"K", k},
                   {"SLOTS", slots}, {"SHARED", static_cast<int>(use_shared)},
                   {"DB", plan.down_bits}, {"DG", plan.down_group},
                   {"SB", plan.shared_down_bits}, {"SG", plan.shared_down_group}},
                  std::nullopt, false, {})[0];
}

} // namespace vf::flash_decode_moe
