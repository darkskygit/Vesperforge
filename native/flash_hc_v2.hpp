#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_hc/v2_source.hpp"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string_view>

namespace vf::flash_hc_v2 {

// Flash-Next 80B geometry; Qwen4-35B-A3B runs the same kernels at hidden 2048, rank 256.
inline constexpr int hc = 4, hidden = 2560, width = hc * hidden, rank = 320;

// Low rank of a supported hidden width (0 when the kernels are not instantiated for it).
inline constexpr int rank_for(int hidden_width) {
    return hidden_width == 2560 ? 320 : hidden_width == 2048 ? 256 : 0;
}
inline constexpr int max_rows = 32;
inline thread_local uint64_t calls = 0, write_calls = 0;
inline thread_local uint64_t calls_by_width[9]{};
inline thread_local uint64_t writes_by_width[9]{};

struct ResidualWrite {
    const Array& branch;
    const Array& gate;
};

struct Result {
    Array mixed;
    Array injection;
    Array residual;
};

inline bool enabled(bool batch_default = false) {
    static const auto flag = []() -> std::optional<bool> {
        const auto* value = std::getenv("VESPERFORGE_FLASH_HC_V2");
        if (value) return std::string_view(value) == "1";
        return std::nullopt;
    }();
    return flag.value_or(batch_default)
           && mx::default_device() == mx::Device::gpu;
}

inline bool cross_write_enabled(bool batch_default) {
    static const auto flag = []() -> std::optional<bool> {
        const auto* value = std::getenv("VESPERFORGE_FLASH_HC_CROSS_WRITE");
        if (value) return std::string_view(value) == "1";
        return std::nullopt;
    }();
    return flag.value_or(batch_default);
}

inline bool affine(const Weights& w, const std::string& key, int in, int out) {
    if (!w.has(key + ".scales") || !w.has(key + ".biases") || w.has(key + ".bias")) {
        return false;
    }
    const auto q = w.quant(key);
    if ((q.group_size != 32 && q.group_size != 64)
        || (q.bits != 4 && q.bits != 5 && q.bits != 6 && q.bits != 8)) {
        return false;
    }
    const auto& packed = w.get(key + ".weight");
    const auto& scales = w.get(key + ".scales");
    const auto& biases = w.get(key + ".biases");
    const mx::Shape affine_shape{out, in / q.group_size};
    return packed.dtype() == mx::uint32 && packed.shape() == mx::Shape{out, in * q.bits / 32}
        && scales.shape() == affine_shape && biases.shape() == affine_shape
        && scales.dtype() == mx::bfloat16 && biases.dtype() == mx::bfloat16;
}

inline bool dense_bf16(const Weights& w, const std::string& key, int in, int out) {
    if (w.has(key + ".scales") || w.has(key + ".biases") || w.has(key + ".bias") ||
        w.has_trellis_projection(key) || w.has_fast(key) || w.is_iq4_nl(key) ||
        !w.has(key + ".weight")) {
        return false;
    }
    const auto& weight = w.get(key + ".weight");
    return weight.dtype() == mx::bfloat16 && weight.shape() == mx::Shape{out, in} &&
           weight.flags().row_contiguous;
}

inline std::string dense_norm_down_source(bool with_write) {
    std::string source = R"metal(
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    static_assert(HC == 4 && K == HC * H && H % 512 == 0 && R % 8 == 0 &&
                  H / 256 <= R / 8 && TILE_R >= 1 && TILE_R <= 4, "dense down geometry");
    constexpr int PER = H / 256;
    constexpr int NDG = R / 8;
    constexpr bool CACHE_ROWS = TILE_R <= 2;
    constexpr int CHUNK = CACHE_ROWS ? H : H / 2;
    constexpr bool FULL_TILE = ROWS % TILE_R == 0;
    const int r0 = int(threadgroup_position_in_grid.z) * TILE_R;
    const int gy = threadgroup_position_in_grid.y;
    const int s = gy & 3;
    const int g = gy >> 2;
    const int tid = thread_index_in_threadgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const bool down_tg = g < NDG;
    const bool active_sg = down_tg || (INJ != 0 && sg < HC);
    const int col = down_tg ? g * 8 + sg : R + sg;
    const device T* weight_row = !active_sg ? down_w :
        (down_tg ? down_w + size_t(col) * K : inject_w + size_t(sg) * K) + size_t(s) * H;
    threadgroup T xs[TILE_R][CHUNK];
    threadgroup float npart[TILE_R][8];
    T y_reg[TILE_R][CACHE_ROWS ? PER : 1];
    float w_reg[CACHE_ROWS ? PER : 1];
    float inv[TILE_R];
    float acc[TILE_R] = {};
    if constexpr (CACHE_ROWS) {
        #pragma unroll
        for (int i = 0; i < PER; ++i) {
            w_reg[i] = 1.0f + float(w[size_t(s) * H + tid + i * 256]);
        }
    }
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        const int row = r0 + r;
        if (FULL_TILE || row < ROWS) {
            const size_t base = size_t(row) * K + size_t(s) * H;
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const int k = tid + i * 256;
    )metal";
    source += with_write ? R"metal(
                const T y = T(float(x[base + k]) +
                              float(T(float(branch[size_t(row) * H + k]) * float(gate[row * HC + s]))));
                if (g == i) y_out[base + k] = y;
    )metal" : R"metal(
                const T y = x[base + k];
    )metal";
    source += R"metal(
                if constexpr (CACHE_ROWS) y_reg[r][i] = y;
                const float v = float(y);
                ss += v * v;
            }
            ss = simd_sum(ss);
            if (lane == 0) npart[r][sg] = ss;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (FULL_TILE || r0 + r < ROWS) {
            const threadgroup float* pp = npart[r];
            const float total = ((pp[0] + pp[1]) + (pp[2] + pp[3])) +
                                ((pp[4] + pp[5]) + (pp[6] + pp[7]));
            inv[r] = metal::rsqrt(total / float(H) + eps[0]);
        }
    }
    for (int c0 = 0; c0 < H; c0 += CHUNK) {
        #pragma unroll
        for (int j = 0; j < CHUNK / 256; ++j) {
            const int c = tid + j * 256;
            const int k = c0 + c;
            float scale;
            if constexpr (CACHE_ROWS) scale = w_reg[j];
            else scale = 1.0f + float(w[size_t(s) * H + k]);
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                const int row = r0 + r;
                if (FULL_TILE || row < ROWS) {
                    const size_t at = size_t(row) * K + size_t(s) * H + k;
                    T y;
                    if constexpr (CACHE_ROWS) {
                        y = y_reg[r][j];
                    } else {
    )metal";
    source += with_write ? R"metal(
                        y = T(float(x[at]) +
                              float(T(float(branch[size_t(row) * H + k]) * float(gate[row * HC + s]))));
    )metal" : R"metal(
                        y = x[at];
    )metal";
    source += R"metal(
                    }
                    const T value = T(float(y) * inv[r] * scale);
                    xs[r][c] = value;
                    if (g == k / 256) xn[at] = value;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sg) {
            for (int off = lane * 4; off < CHUNK; off += 128) {
                const float4 weight = float4(*(const device packed_bfloat4*)(weight_row + size_t(c0 + off)));
                #pragma unroll
                for (int r = 0; r < TILE_R; ++r) {
                    if (FULL_TILE || r0 + r < ROWS) {
                        const float4 v = float4(*(const threadgroup packed_bfloat4*)(xs[r] + off));
                        acc[r] = metal::fma(v.x, weight.x, acc[r]);
                        acc[r] = metal::fma(v.y, weight.y, acc[r]);
                        acc[r] = metal::fma(v.z, weight.z, acc[r]);
                        acc[r] = metal::fma(v.w, weight.w, acc[r]);
                    }
                }
            }
        }
        if (c0 + CHUNK < H) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_sg) {
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || r0 + r < ROWS) {
                const float value = simd_sum(acc[r]);
                if (lane == 0) parts[(size_t(r0 + r) * HC + s) * (R + HC) + col] = value;
            }
        }
    }
    )metal";
    return source;
}

inline constexpr auto dense_up_mix_source = R"metal(
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    static_assert(HC == 4 && H % 16 == 0 && R % 64 == 0 && TILE_R >= 1 && TILE_R <= 4,
                  "dense up geometry");
    constexpr int PR = R + HC;
    constexpr int HB = 16;
    constexpr int NO = HC * HB;
    constexpr bool FULL_TILE = ROWS % TILE_R == 0;
    const int r0 = int(threadgroup_position_in_grid.z) * TILE_R;
    const int tg_y = threadgroup_position_in_grid.y;
    const int h0 = tg_y * HB;
    const int tid = thread_index_in_threadgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int sub_lane = lane & 15;
    const int hw = sg * 2 + (lane >> 4);
    threadgroup T acts[TILE_R][R];
    threadgroup float q_out[TILE_R][NO];
    for (int r = 0; r < TILE_R; ++r) {
        if (FULL_TILE || r0 + r < ROWS) {
            const device float* pp = parts + size_t(r0 + r) * HC * PR;
            for (int i = tid; i < R; i += 256) {
                const float v = (pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i]) * 0.25f;
                acts[r][i] = T(v / (1.0f + metal::exp(-v)));
            }
        }
    }
    if (tg_y == 0 && tid < TILE_R * HC) {
        const int row = r0 + (tid >> 2);
        const int s = tid & 3;
        if (FULL_TILE || row < ROWS) {
            if (INJ != 0) {
                const int i = R + s;
                const device float* pp = parts + size_t(row) * HC * PR;
                const float v = (pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i]) * 0.25f;
                inj[size_t(row) * HC + s] = T(2.0f / (1.0f + metal::exp(-v)));
            } else {
                inj[size_t(row) * HC + s] = T(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; s < HC; ++s) {
        const int out = s * HB + hw;
        const int nj = s * H + h0 + hw;
        float acc[TILE_R] = {};
        for (int k = sub_lane * 4; k < R; k += 64) {
            const float4 weight = float4(*(const device packed_bfloat4*)(up_w + size_t(nj) * R + size_t(k)));
            #pragma unroll
            for (int r = 0; r < TILE_R; ++r) {
                if (FULL_TILE || r0 + r < ROWS) {
                    const float4 v = float4(*(const threadgroup packed_bfloat4*)(acts[r] + k));
                    acc[r] = metal::fma(v.x, weight.x, acc[r]);
                    acc[r] = metal::fma(v.y, weight.y, acc[r]);
                    acc[r] = metal::fma(v.z, weight.z, acc[r]);
                    acc[r] = metal::fma(v.w, weight.w, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (FULL_TILE || r0 + r < ROWS) {
                float v = acc[r];
                v += simd_shuffle_xor(v, 8);
                v += simd_shuffle_xor(v, 4);
                v += simd_shuffle_xor(v, 2);
                v += simd_shuffle_xor(v, 1);
                if (sub_lane == 0) q_out[r][out] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < TILE_R * HB) {
        const int r = tid >> 4;
        const int row = r0 + r;
        if (FULL_TILE || row < ROWS) {
            const int dh = tid & 15;
            const int h = h0 + dh;
            float v[HC];
            for (int s = 0; s < HC; ++s) {
                const float gate = 1.0f / (1.0f + metal::exp(-q_out[r][s * HB + dh]));
                v[s] = gate * float(xn[size_t(row) * K + size_t(s) * H + h]);
            }
            mixed[size_t(row) * H + h] = T(((v[0] + v[1]) + (v[2] + v[3])) * 0.25f);
        }
    }
)metal";

inline std::optional<Result> project(const Weights& w, const std::string& prefix, const Array& x,
                                     bool inject, const ResidualWrite* write = nullptr) {
    const auto dtype = x.dtype();
    if (dtype != mx::bfloat16 || x.ndim() != 2 || x.shape(1) % hc != 0 ||
        x.shape(0) < 1 || x.shape(0) > max_rows) {
        return std::nullopt;
    }
    const int hidden = x.shape(1) / hc;
    const int width = x.shape(1);
    const int rank = rank_for(hidden);
    if (rank == 0) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    if (write && (write->branch.shape() != mx::Shape{rows, hidden}
                  || write->gate.shape() != mx::Shape{rows, hc}
                  || write->branch.dtype() != dtype || write->gate.dtype() != dtype)) {
        return std::nullopt;
    }
    const auto down = prefix + ".input_mix_weight_down";
    const auto up = prefix + ".input_mix_weight_up";
    const auto injection = prefix + ".block_inject_weight";
    const auto& norm = w.get(prefix + ".hc_norm.weight");
    const bool pass1_affine = affine(w, down, width, rank) &&
                              (!inject || affine(w, injection, width, hc));
    const bool pass1_dense = !pass1_affine && dense_bf16(w, down, width, rank) &&
                             (!inject || dense_bf16(w, injection, width, hc));
    const bool up_affine = affine(w, up, rank, width);
    const bool up_dense = !up_affine && dense_bf16(w, up, rank, width);
    if (norm.dtype() != dtype || norm.shape() != mx::Shape{width} ||
        (!pass1_affine && !pass1_dense) || (!up_affine && !up_dense)) {
        return std::nullopt;
    }

    static const auto ndn = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_norm_down",
        {"x", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"},
        {"xn", "parts"}, omlx_hc::norm_down, omlx_hc::header, true);
    static const auto ndnw = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_write_norm_down",
        {"x", "branch", "gate", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"},
        {"y_out", "xn", "parts"}, omlx_hc::write_norm_down, omlx_hc::header, true);
    static const auto up_kernel = vf::metal_kernel(
        "vesperforge_omlx_hc_v2_up_mix", {"xn", "parts", "up_w", "up_s", "up_b"},
        {"mixed", "inj"}, omlx_hc::up_mix, omlx_hc::header, true);
    static const Array eps({1e-6f});
    const auto& i = inject ? injection : down;
    std::vector<Array> inputs{x};
    if (write) {
        inputs.push_back(write->branch);
        inputs.push_back(write->gate);
    }
    std::vector<mx::Shape> shapes{{rows, width}, {rows, hc, rank + hc}};
    std::vector<mx::Dtype> types{dtype, mx::float32};
    if (write) {
        shapes.insert(shapes.begin(), {rows, width});
        types.insert(types.begin(), dtype);
    }
    const int tile_rows = std::min(rows, 4);
    const int grid_z = (rows + 3) / 4;
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> dense_specs{
        {"T", dtype}, {"K", width}, {"H", hidden}, {"R", rank}, {"HC", hc},
        {"INJ", static_cast<int>(inject)}, {"ROWS", rows}, {"TILE_R", tile_rows}
    };
    const auto parts = [&] {
        if (pass1_dense) {
            static const auto ndn_dense = vf::metal_kernel(
                "vf_flash_hc_v2_norm_down_dense", {"x", "w", "eps", "down_w", "inject_w"},
                {"xn", "parts"}, dense_norm_down_source(false), "", true);
            static const auto ndnw_dense = vf::metal_kernel(
                "vf_flash_hc_v2_write_norm_down_dense",
                {"x", "branch", "gate", "w", "eps", "down_w", "inject_w"},
                {"y_out", "xn", "parts"}, dense_norm_down_source(true), "", true);
            inputs.insert(inputs.end(), {norm, eps, w.get(down + ".weight"), w.get(i + ".weight")});
            return (write ? ndnw_dense : ndn_dense)(inputs, shapes, types,
                {256, hc * (rank / 8 + static_cast<int>(inject)), grid_z},
                {256, 1, 1}, dense_specs, std::nullopt, false, {});
        }
        const auto dq = w.quant(down), iq = w.quant(i);
        const std::vector<std::pair<std::string, mx::fast::TemplateArg>> specs{
            {"T", dtype}, {"BITS_D", dq.bits}, {"BITS_I", iq.bits}, {"GS_D", dq.group_size},
            {"GS_I", iq.group_size}, {"K", width}, {"H", hidden}, {"R", rank}, {"HC", hc},
            {"INJ", static_cast<int>(inject)}, {"RPS", 1}
        };
        inputs.insert(inputs.end(), {norm, eps, w.get(down + ".weight"), w.get(down + ".scales"),
            w.get(down + ".biases"), w.get(i + ".weight"), w.get(i + ".scales"), w.get(i + ".biases")});
        return (write ? ndnw : ndn)(inputs, shapes, types,
            {256, hc * (rank / 8 + static_cast<int>(inject)), rows},
            {256, 1, 1}, specs, std::nullopt, false, {});
    }();
    const auto mixed = [&] {
        if (up_dense) {
            static const auto up_mix_dense = vf::metal_kernel(
                "vf_flash_hc_v2_up_mix_dense", {"xn", "parts", "up_w"},
                {"mixed", "inj"}, dense_up_mix_source, "", true);
            return up_mix_dense({parts[parts.size() - 2], parts.back(), w.get(up + ".weight")},
                {{rows, hidden}, {rows, hc}}, {dtype, dtype}, {256, hidden / 16, grid_z},
                {256, 1, 1}, dense_specs, std::nullopt, false, {});
        }
        const auto uq = w.quant(up);
        constexpr int threads = 320, outputs = 32;
        return up_kernel(
            {parts[parts.size() - 2], parts.back(), w.get(up + ".weight"), w.get(up + ".scales"), w.get(up + ".biases")},
            {{rows, hidden}, {rows, hc}}, {dtype, dtype}, {threads, width / outputs, rows}, {threads, 1, 1},
            {{"T", dtype}, {"BITS_U", uq.bits}, {"GS_U", uq.group_size}, {"K", width}, {"R", rank}, {"HC", hc},
             {"H", hidden}, {"INJ", static_cast<int>(inject)}, {"NO", outputs}, {"TGS", threads}},
            std::nullopt, false, {});
    }();
    ++calls;
    write_calls += write != nullptr;
    if (rows <= 8) {
        ++calls_by_width[rows];
        writes_by_width[rows] += write != nullptr;
    }
    return Result{mixed[0], mixed[1], write ? parts[0] : x};
}

} // namespace vf::flash_hc_v2
