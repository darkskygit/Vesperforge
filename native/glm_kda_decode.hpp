#pragma once

// GLM-5.3 KDA decode for one to four independent lanes with affine Q4/Q6/Q8 G64.
//
// Stock decode runs four dependent stages per KDA layer: six input QMVs on the
// same hidden row, the q|k|v concatenation beside the f_b / g_b QMVs, the fused
// recurrent kernel, and o_proj. This path runs three:
//
//   project : one dispatch binds the six original affine weights (no packed
//             copy), specializes each projection's bit width and writes combined [rows, 24576] (q|k|v), f_a [rows, 128],
//             g_a [rows, 128] and b [rows, 64]. Every row keeps the
//             row-exact QMV arithmetic (the single-token qmv_fast order).
//   step    : the glm_g6 recurrent kernel with f_b and g_b evaluated inside it
//             (each head reads its 128 f_b rows and 128 g_b rows, two G64 groups
//             each, in the single-token K = 128 QMV order) and one threadgroup row
//             per lane. Every lane binds its own convolution tail and FP32 state;
//             nothing is stacked or split.
//   pairs   : the step kernel over two consecutive tokens of each of two to four lanes
//             (step_pairs). It reads the state S0 once and writes S1 once. The state S2
//             after the second token stays a rank-one update of S1 (see Deferred state).
//
//   chain   : the step kernel over two to five consecutive tokens of one lane
//             (step_chain). It reads the state S0 once, writes S1 once, and stores
//             compact rank-1 factors for tokens 1..M-1 so materialize_chain_state
//             forms only the committed state Sc.
//
// Each bit-width signature probes both stages against stock on the first layer
// using that signature, for all four lane counts on a separate GPU stream.
// A failed probe or VESPERFORGE_GLM_DECODE_KDA_V2=0 keeps the stock path.

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "glm_decode_profile.hpp"
#include "precision.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vf::glm_kda_decode {

inline constexpr int hidden = 4096;
inline constexpr int heads = 64;
inline constexpr int dim = 128;
inline constexpr int width = heads * dim;  // 8192
inline constexpr int channels = 3 * width; // 24576
inline constexpr int max_lanes = 4;

// Set VESPERFORGE_GLM_KDA_STATE_VEC4=0 to use the scalar state loads and stores.
inline bool state_vec4_enabled() {
    const char* v = std::getenv("VESPERFORGE_GLM_KDA_STATE_VEC4");
    return !(v && v[0] == '0' && v[1] == '\0');
}

using KernelFunction = decltype(vf::metal_kernel("", {}, {}, ""));

struct Projection {
    const Array& weight;
    const Array& scales;
    const Array& biases;
    Quant quant;
};

struct Inputs {
    Array combined; // [rows, 24576]
    Array fa;       // [rows, 128]
    Array ga;       // [rows, 128]
    Array beta;     // [rows, 64] (b_proj output, before its sigmoid)
};

struct Status {
    bool probed = false;
    bool enabled = false;
    int fb_mode = 0; // 0: quad QMV order (K = 128), 1: generic simdgroup QMV order
    std::string failure;
};

struct Counts {
    uint64_t layers = 0;
    std::array<uint64_t, 9> layers_by_width{};
    uint64_t probes = 0;
    uint64_t probe_failures = 0;
    uint64_t temporal_pairs = 0;
    uint64_t temporal_chains = 0;
};
inline thread_local Counts counts;

inline bool projection_supported(const Projection& p, int n, int k) {
    const int bits = p.quant.bits, group = p.quant.group_size;
    if ((bits != 4 && bits != 5 && bits != 6 && bits != 8) ||
        (group != 32 && group != 64 && group != 128) ||
        (int64_t(k) * bits) % 32 != 0 || k % group != 0 ||
        p.weight.dtype() != mx::uint32 || p.scales.dtype() != mx::bfloat16 ||
        p.biases.dtype() != mx::bfloat16) {
        return false;
    }
    return p.weight.shape() == mx::Shape{n, k * bits / 32} &&
        p.scales.shape() == mx::Shape{n, k / group} && p.biases.shape() == p.scales.shape();
}

// q, k, v, f_a, g_a, b
inline bool inputs_supported(const std::array<Projection, 6>& p) {
    constexpr std::array<int, 6> n{width, width, width, dim, dim, heads};
    for (int i = 0; i < 6; ++i) {
        if (!projection_supported(p[i], n[i], hidden)) {
            return false;
        }
    }
    return true;
}

inline bool gates_supported(const Projection& fb, const Projection& gb) {
    return fb.quant.bits == gb.quant.bits &&
        projection_supported(fb, width, dim) && projection_supported(gb, width, dim);
}

inline std::string row_exact_header(int bits, int group, bool fast, bool qualify_name) {
    std::string code = omlx_row_exact_qmv::header;
    const auto set = [&code](std::string_view key, int value) {
        code.replace(code.find(key), key.size(), std::to_string(value));
    };
    set("__BITS__", bits);
    set("__GS__", group);
    set("__FAST__", fast);
    const auto prefix = "\nnamespace q" + std::to_string(bits)
        + (qualify_name ? "g" + std::to_string(group) : "") + " {\n";
    if (!fast) return prefix + code + "\n}\n";
    return prefix + code + R"metal(
// row_exact_tile (FAST) with an output row stride, so q|k|v land in one buffer.
template <typename T, int ROWS, int RPS>
METAL_FUNC void tile(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* y,
    int y_stride,
    int tile,
    int skip,
    uint simd_gid,
    uint simd_lid) {
  constexpr int K_SIZE = 4096;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int out_row = tile * (2 * RPS) + int(simd_gid) * RPS;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc = scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs = biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;

  float result[ROWS][RPS];
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      result[i][r] = 0;
    }
  }
  for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  for (int i = skip; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      float v = simd_sum(result[i][r]);
      if (simd_lid == 0) {
        y[i * y_stride + out_row + r] = static_cast<T>(v);
      }
    }
  }
}
} // namespace
)metal";
}

inline std::string row_exact_header(int bits, bool fast = true) {
    return row_exact_header(bits, 64, fast, false);
}

inline const KernelFunction& project_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_kda_decode_project_mixed",
        {"x", "qw", "qs", "qb", "kw", "ks", "kb", "vw", "vs", "vb",
         "aw", "as", "ab", "gw", "gs", "gb", "bw", "bs", "bb"},
        {"combined", "fa", "ga", "beta"},
        R"metal(
        // Tiles of 8 output rows: q, k, v 1024 each, f_a and g_a 16 each, b 8.
        const int raw_row = int(threadgroup_position_in_grid.y) * ROWS;
        const int row = (raw_row + ROWS > TOTAL) ? (TOTAL - ROWS) : raw_row;
        const int skip = raw_row - row;
        const device T* xr = x + size_t(row) * 4096;
        const int z = int(threadgroup_position_in_grid.z);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (z < 1024) {
          vf_kda_tile<B0, G0, T, ROWS>(xr, qw, qs, qb, combined + size_t(row) * 24576, 24576, z, skip, sg, lane);
        } else if (z < 2048) {
          vf_kda_tile<B1, G1, T, ROWS>(xr, kw, ks, kb, combined + size_t(row) * 24576 + 8192, 24576, z - 1024, skip, sg, lane);
        } else if (z < 3072) {
          vf_kda_tile<B2, G2, T, ROWS>(xr, vw, vs, vb, combined + size_t(row) * 24576 + 16384, 24576, z - 2048, skip, sg, lane);
        } else if (z < 3088) {
          vf_kda_tile<B3, G3, T, ROWS>(xr, aw, as, ab, fa + size_t(row) * 128, 128, z - 3072, skip, sg, lane);
        } else if (z < 3104) {
          vf_kda_tile<B4, G4, T, ROWS>(xr, gw, gs, gb, ga + size_t(row) * 128, 128, z - 3088, skip, sg, lane);
        } else {
          vf_kda_tile<B5, G5, T, ROWS>(xr, bw, bs, bb, beta + size_t(row) * 64, 64, z - 3104, skip, sg, lane);
        }
        )metal", std::string("#define ROW_EXACT_UNROLL\n") +
            row_exact_header(4, 32, true, true) + row_exact_header(5, 32, true, true) +
            row_exact_header(6, 32, true, true) + row_exact_header(8, 32, true, true) +
            row_exact_header(4, 64, true, true) + row_exact_header(5, 64, true, true) +
            row_exact_header(6, 64, true, true) + row_exact_header(8, 64, true, true) +
            row_exact_header(4, 128, true, true) + row_exact_header(5, 128, true, true) +
            row_exact_header(6, 128, true, true) + row_exact_header(8, 128, true, true) + R"metal(
        template<int Bits, int Group, typename T, int Rows>
        METAL_FUNC void vf_kda_tile(
            const device T* x, const device uint32_t* w, const device T* scales,
            const device T* biases, device T* y, int stride, int tile, int skip, uint sg, uint lane) {
          if constexpr (Bits == 4) {
            if constexpr (Group == 32) {
              q4g32::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else if constexpr (Group == 64) {
              q4g64::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else {
              q4g128::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            }
          } else if constexpr (Bits == 5) {
            if constexpr (Group == 32) {
              q5g32::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else if constexpr (Group == 64) {
              q5g64::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else {
              q5g128::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            }
          } else if constexpr (Bits == 6) {
            if constexpr (Group == 32) {
              q6g32::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else if constexpr (Group == 64) {
              q6g64::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else {
              q6g128::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            }
          } else {
            if constexpr (Group == 32) {
              q8g32::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else if constexpr (Group == 64) {
              q8g64::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            } else {
              q8g128::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, skip, sg, lane);
            }
          }
        }
        )metal", true);
    return kernel;
}

inline Inputs project(const Array& x, const std::array<Projection, 6>& p, int tile_rows = 0) {
    const int rows = x.shape(0);
    if (tile_rows == 0) {
        tile_rows = rows <= 4 ? rows : (rows % 4 == 0 ? 4 : (rows + 1) / 2);
    } else if (tile_rows > rows) {
        tile_rows = rows;
    }
    const int row_tiles = (rows + tile_rows - 1) / tile_rows;
    std::vector<Array> inputs{mx::contiguous(x)};
    inputs.reserve(19);
    for (const auto& projection : p) {
        inputs.insert(inputs.end(), {projection.weight, projection.scales, projection.biases});
    }
    auto out = project_kernel()(inputs, {{rows, channels}, {rows, dim}, {rows, dim}, {rows, heads}},
                                {x.dtype(), x.dtype(), x.dtype(), x.dtype()},
                                {32, 2 * row_tiles, 3112}, {32, 2, 1},
                                {{"T", x.dtype()}, {"ROWS", tile_rows}, {"TOTAL", rows},
                                 {"B0", p[0].quant.bits}, {"G0", p[0].quant.group_size}, {"B1", p[1].quant.bits}, {"G1", p[1].quant.group_size},
                                 {"B2", p[2].quant.bits}, {"G2", p[2].quant.group_size}, {"B3", p[3].quant.bits}, {"G3", p[3].quant.group_size},
                                 {"B4", p[4].quant.bits}, {"G4", p[4].quant.group_size}, {"B5", p[5].quant.bits}, {"G5", p[5].quant.group_size}},
                                std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

inline constexpr auto step_header = R"metal(
template <typename T>
inline T vf_glm_sigmoid(T x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// MLX K=128 affine QMV: four lanes of 32 values for Q4/Q8 quad,
// or generic simdgroup order for Q5 (one 5-byte pack per lane) and Q6 (one 3-byte pack per lane).
template <typename T, int Bits, bool Quad, int Group = 64>
inline T vf_kda_gate_qmv(const device uint32_t* w, const device T* scales,
                         const device T* biases, const device T* x, uint out_row, uint lane) {
  constexpr int values = Quad ? 32 : ((Bits == 4 || Bits == 5) ? 8 : 4);
  const uint key = lane * values;
  float result = 0;
  if (Quad || key < 128) {
    const device uint8_t* wl = (const device uint8_t*)w + (out_row * 128 + key) * Bits / 8;
    const device T* sl = scales + out_row * (128 / Group) + key / Group;
    const device T* bl = biases + out_row * (128 / Group) + key / Group;
    const device T* xl = x + key;
    float xs[values];
    if constexpr (Bits == 4) {
      const float sum = q4::load_vector_safe<T>(xl, xs, values);
      result += q4::qdot_n(wl, xs, sl[0], bl[0], sum, values);
    } else if constexpr (Bits == 5) {
      const float sum = q5::load_vector_safe<T>(xl, xs, values);
      result += q5::qdot_n(wl, xs, sl[0], bl[0], sum, values);
    } else if constexpr (Bits == 6) {
      const float sum = q6::load_vector_safe<T>(xl, xs, values);
      result += q6::qdot_n(wl, xs, sl[0], bl[0], sum, values);
    } else {
      const float sum = q8::load_vector_safe<T>(xl, xs, values);
      result += q8::qdot_n(wl, xs, sl[0], bl[0], sum, values);
    }
  }
  return static_cast<T>(Quad ? quad_sum(result) : simd_sum(result));
}
)metal";

// The vf_glm53_kda_decode body with f_b / g_b inside and one grid row per lane.
inline std::string step_source(int lanes, bool pair = false) {
    std::string select;
    for (int lane = 0; lane < lanes; ++lane) {
        const auto l = std::to_string(lane);
        select += (lane == 0 ? "        if" : "        else if");
        select += " (sequence == " + l + ") { conv = conv" + l + "; state = state" + l +
            "; conv_next = conv_next" + l + "; state_next = state_next" + l + "; }\n";
    }
    const auto second = pair
        ? "device T* conv_second = conv_next1; device float* state_second = state_next1;"
        : "device T* conv_second = conv_next; device float* state_second = state_next;";
    return R"metal(
        constexpr uint width = 8192, channels = 24576;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.x;
        const uint sequence = threadgroup_position_in_grid.y;
        const device T* conv = conv0;
        const device float* state = state0;
        device T* conv_next = conv_next0;
        device float* state_next = state_next0;
)metal" + select + second + R"metal(
        threadgroup T forget[128];
        threadgroup T gate[128];
        threadgroup T signal[3][128];
        threadgroup T output[128];
        threadgroup float decay[128];

        // Each simdgroup owns the same value rows in both token steps.
        // Keep the first state in registers and also write the rollback copy.
        float previous[8][4];
        for (uint token = 0; token < TOKENS; ++token) {
            const uint row = TOKENS == 2 ? token : sequence;
            const device T* qkv = qkv_all + row * channels;
            const device T* fa_row = fa + row * 128;
            const device T* ga_row = ga + row * 128;
            if constexpr (FB == 0 && BITS != 5 && BITS != 6) {
              const uint quad = tid / 4;
              const uint quad_lid = tid % 4;
              const T f = vf_kda_gate_qmv<T, BITS, true, FG>(fbw, fbs, fbb, fa_row, head * 128 + quad, quad_lid);
              const T g = vf_kda_gate_qmv<T, BITS, true, GG>(gbw, gbs, gbb, ga_row, head * 128 + quad, quad_lid);
              if (quad_lid == 0) {
                forget[quad] = f;
                gate[quad] = g;
              }
            } else {
              for (uint r = sg; r < 128; r += 16) {
                const T f = vf_kda_gate_qmv<T, BITS, false, FG>(fbw, fbs, fbb, fa_row, head * 128 + r, lane);
                const T g = vf_kda_gate_qmv<T, BITS, false, GG>(gbw, gbs, gbb, ga_row, head * 128 + r, lane);
                if (lane == 0) {
                  forget[r] = f;
                  gate[r] = g;
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 384) {
                const uint part = tid / 128;
                const uint d = tid % 128;
                const uint c = part * width + head * 128 + d;
                const T input0 = conv[token * channels + c];
                const T input1 = conv[(token + 1) * channels + c];
                const T input2 = token == 0 ? conv[2 * channels + c] : qkv_all[c];
                const T input3 = qkv[c];
                const T input[4] = {input0, input1, input2, input3};
                float value = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    value += float(input[t]) * float(conv_weight[c * 4 + t]);
                }
                const T cval = static_cast<T>(value);
                signal[part][d] = cval * vf_glm_sigmoid<T>(cval);
                device T* tail = token == 0 ? conv_next : conv_second;
                tail[c] = input1;
                tail[channels + c] = input2;
                tail[2 * channels + c] = input3;
            }
            if (tid < 128) {
                const uint c = head * 128 + tid;
                const float rate = metal::precise::exp(float(a_log[head]));
                const float offset = float(forget[tid]) + float(dt_bias[c]);
                decay[tid] = metal::precise::exp(-5.0f * vf_glm_sigmoid<float>(offset * rate));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(signal[sg][4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) + 1e-6f);
                for (uint t = 0; t < 4; ++t) {
                    const float normalized = v[t] * inv;
                    signal[sg][4 * lane + t] = static_cast<T>(
                        normalized * (sg == 0 ? 0.0883883461356163f : 1.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b = float(vf_glm_sigmoid<T>(beta[row * 64 + head]));
            if constexpr (TOKENS == 2 && VEC4 != 0) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                const uint key = 4 * lane;
                const bool aligned16 =
                    ((uintptr_t(state) | uintptr_t(state_next) | uintptr_t(state_second)) & 15ul) == 0ul;
                for (uint c = sg; c < 128; c += 16) {
                    const uint base = (head * 128 + c) * 128 + key;
                    float stored[4];
                    if (token == 0) {
                        if (aligned16) {
                            const float4 s4 = *(const device float4*)(state + base);
                            stored[0] = s4.x; stored[1] = s4.y; stored[2] = s4.z; stored[3] = s4.w;
                        } else {
                            for (uint t = 0; t < 4; ++t) stored[t] = state[base + t];
                        }
                    } else {
                        for (uint t = 0; t < 4; ++t) stored[t] = previous[c / 16][t];
                    }
                    float memory[4];
                    float prediction = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = stored[t] * decay[key + t];
                        prediction = metal::fma(memory[t], float(signal[1][key + t]), prediction);
                    }
                    const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
                    float value = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = metal::fma(float(signal[1][key + t]), delta, memory[t]);
                        value = metal::fma(memory[t], float(signal[0][key + t]), value);
                    }
                    if (token == 0) {
                        if (aligned16) {
                            *(device float4*)(state_next + base) =
                                float4(memory[0], memory[1], memory[2], memory[3]);
                        } else {
                            for (uint t = 0; t < 4; ++t) state_next[base + t] = memory[t];
                        }
                        for (uint t = 0; t < 4; ++t) previous[c / 16][t] = memory[t];
                    } else {
                        if (aligned16) {
                            *(device float4*)(state_second + base) =
                                float4(memory[0], memory[1], memory[2], memory[3]);
                        } else {
                            for (uint t = 0; t < 4; ++t) state_second[base + t] = memory[t];
                        }
                    }
                    value = simd_sum(value);
                    if (lane == 0) {
                        output[c] = static_cast<T>(value);
                    }
                }
            } else {
                for (uint c = sg; c < 128; c += 16) {
                    const uint key = 4 * lane;
                    const uint base = (head * 128 + c) * 128 + key;
                    float memory[4];
                    float prediction = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        const float stored = token == 0 ? state[base + t] : previous[c / 16][t];
                        memory[t] = stored * decay[key + t];
                        prediction += memory[t] * float(signal[1][key + t]);
                    }
                    const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
                    float value = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] += float(signal[1][key + t]) * delta;
                        value += memory[t] * float(signal[0][key + t]);
                        if (token == 0) {
                            state_next[base + t] = memory[t];
                            if constexpr (TOKENS == 2) {
                                previous[c / 16][t] = memory[t];
                            }
                        } else {
                            state_second[base + t] = memory[t];
                        }
                    }
                    value = simd_sum(value);
                    if (lane == 0) {
                        output[c] = static_cast<T>(value);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(output[4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
                for (uint t = 0; t < 4; ++t) {
                    const uint c = 4 * lane + t;
                    const float normalized = v[t] * inv;
                    const float weighted = float(norm[c]) * normalized;
                    const float gated = weighted * vf_glm_sigmoid<float>(float(gate[c]));
                    mixed[row * width + head * 128 + c] = static_cast<T>(gated);
                }
            }
            if constexpr (TOKENS == 2) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
)metal";
}

inline const KernelFunction& step_kernel(int lanes, bool pair) {
    static const auto kernels = [] {
        const auto header = std::string("#define ROW_EXACT_UNROLL\n") +
            row_exact_header(4, false) + row_exact_header(5, false) +
            row_exact_header(6, false) + row_exact_header(8, false) + step_header;
        std::vector<KernelFunction> all;
        for (int variant = 1; variant <= max_lanes + 1; ++variant) {
            const bool pair = variant > max_lanes;
            const int lanes = pair ? 1 : variant;
            const int outputs_per_cache = pair ? 2 : lanes;
            std::vector<std::string> inputs{"qkv_all", "fa", "ga", "beta", "fbw", "fbs", "fbb",
                                            "gbw", "gbs", "gbb", "conv_weight", "a_log",
                                            "dt_bias", "norm"};
            std::vector<std::string> outputs{"mixed"};
            for (int lane = 0; lane < lanes; ++lane) {
                inputs.push_back("conv" + std::to_string(lane));
            }
            for (int lane = 0; lane < lanes; ++lane) {
                inputs.push_back("state" + std::to_string(lane));
            }
            for (int lane = 0; lane < outputs_per_cache; ++lane) {
                outputs.push_back("conv_next" + std::to_string(lane));
            }
            for (int lane = 0; lane < outputs_per_cache; ++lane) {
                outputs.push_back("state_next" + std::to_string(lane));
            }
            all.push_back(vf::metal_kernel(
                pair ? "vf_glm_kda_decode_step_pair" : "vf_glm_kda_decode_step_w" + std::to_string(lanes),
                inputs, outputs, step_source(lanes, pair), header));
        }
        return all;
    }();
    return kernels.at(pair ? max_lanes : lanes - 1);
}

struct Lane {
    const Array& conv;  // [3, 24576]
    const Array& state; // [64, 128, 128] FP32
};

struct Result {
    Array mixed; // [rows, 8192]
    std::vector<Array> conv;
    std::vector<Array> state;
};

struct Layer {
    const Array& conv_weight;
    const Array& a_log;
    const Array& dt_bias;
    const Array& norm;
    Projection fb;
    Projection gb;
};

inline bool lane_supported(const Lane& lane, mx::Dtype dtype) {
    return lane.conv.shape() == mx::Shape{3, channels} && lane.conv.dtype() == dtype &&
        lane.state.shape() == mx::Shape{heads, dim, dim} && lane.state.dtype() == mx::float32;
}

inline Result step(const Inputs& in, std::span<const Lane> lanes, const Layer& layer, int fb_mode,
                   bool pair = false) {
    const int sequences = static_cast<int>(lanes.size());
    const int rows = pair ? 2 : sequences;
    std::vector<Array> inputs{in.combined, in.fa, in.ga, in.beta,
                              layer.fb.weight, layer.fb.scales, layer.fb.biases,
                              layer.gb.weight, layer.gb.scales, layer.gb.biases,
                              layer.conv_weight, layer.a_log, layer.dt_bias, layer.norm};
    std::vector<mx::Shape> shapes{{rows, width}};
    std::vector<mx::Dtype> dtypes{in.combined.dtype()};
    for (const auto& lane : lanes) {
        inputs.push_back(lane.conv);
    }
    for (const auto& lane : lanes) {
        inputs.push_back(lane.state);
    }
    for (int row = 0; row < rows; ++row) {
        const auto& lane = lanes[pair ? 0 : row];
        shapes.push_back(lane.conv.shape());
        dtypes.push_back(lane.conv.dtype());
    }
    for (int row = 0; row < rows; ++row) {
        const auto& lane = lanes[pair ? 0 : row];
        shapes.push_back(lane.state.shape());
        dtypes.push_back(mx::float32);
    }
    const int vec4 = (pair && state_vec4_enabled()) ? 1 : 0;
    auto out = step_kernel(sequences, pair)(inputs, shapes, dtypes, {512 * heads, sequences, 1},
                                 {512, 1, 1}, {{"T", in.combined.dtype()}, {"FB", fb_mode},
                                 {"BITS", layer.fb.quant.bits}, {"FG", layer.fb.quant.group_size},
                                 {"GG", layer.gb.quant.group_size}, {"TOKENS", pair ? 2 : 1},
                                 {"VEC4", vec4}},
                                 std::nullopt, false, {});
    Result result{out[0], {}, {}};
    for (int row = 0; row < rows; ++row) {
        result.conv.push_back(out[1 + row]);
        result.state.push_back(out[1 + rows + row]);
    }
    ++counts.layers;
    if (rows >= 0 && rows < static_cast<int>(counts.layers_by_width.size())) {
        ++counts.layers_by_width.at(rows);
    }
    counts.temporal_pairs += pair;
    return result;
}

// Advance the same cache across all input rows using the qualified singleton step.
inline Result step_sequential(const Inputs& in, const Lane& lane, const Layer& layer, int mode) {
    const int rows = in.combined.shape(0);
    const auto input = [&](int row) {
        const auto slice = [row](const Array& x) {
            return mx::slice(x, {row, 0}, {row + 1, x.shape(1)});
        };
        return Inputs{slice(in.combined), slice(in.fa), slice(in.ga), slice(in.beta)};
    };
    std::vector<Array> mixed, convs, states;
    mixed.reserve(rows);
    convs.reserve(rows);
    states.reserve(rows);
    Array cur_conv = lane.conv;
    Array cur_state = lane.state;
    for (int row = 0; row < rows; ++row) {
        const Lane current{cur_conv, cur_state};
        auto out = step(input(row), {&current, 1}, layer, mode);
        mixed.push_back(std::move(out.mixed));
        cur_conv = out.conv[0];
        cur_state = out.state[0];
        convs.push_back(cur_conv);
        states.push_back(cur_state);
    }
    return {mx::concatenate(std::move(mixed), 0), std::move(convs), std::move(states)};
}

// --- Deferred state --------------------------------------------------------------
//
// Batched verification needs the state after the first token (S1, kept when the draft is
// rejected) and after the second (S2, kept when it is accepted). Per head,
//   S2 = S1 diag(decay) + delta key^T
// so step_pairs writes S1 (4 MiB) and the three [64, 128] FP32 factors (96 KiB) into one
// buffer per lane, and second_state returns S2 as an unevaluated array over that buffer.
// Any reader of S2 (a singleton step, a snapshot, a rollback to a savepoint) evaluates it
// like every other array. The next step_pairs reads the buffer instead and forms S2 in
// registers, so steady batched verification never writes S2. All three places use
// vf_kda_advance and give the same bits.

inline constexpr int state_size = heads * dim * dim;
inline constexpr int record_size = state_size + 3 * width; // S1 | decay | key | delta

// Contraction is off so that the rounding of S2 does not depend on the code around it. The
// explicit fma is the one the compiler forms in the singleton step.
inline constexpr auto advance_header = R"metal(
inline float vf_kda_advance(float decayed, float key, float delta) {
  #pragma clang fp contract(off)
  return metal::fma(key, delta, decayed);
}
inline float vf_kda_decay(float stored, float decay) {
  #pragma clang fp contract(off)
  return stored * decay;
}
)metal";

inline Array second_state(const Array& record) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_kda_second_state", {"record"}, {"state"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint size = 1048576, width = 8192;
        const device float* decay = record + size;
        const device float* keys = decay + width;
        const device float* delta = keys + width;
        if constexpr (VEC4 != 0) {
            const uint j = thread_position_in_grid.x;
            const uint base = j * 4;
            const uint head = j / 4096, row = j / 32;
            const uint key = head * 128 + (j & 31u) * 4;
            const float dl = delta[row];
            const bool aligned16 = ((uintptr_t(record) | uintptr_t(state)) & 15ul) == 0ul;
            if (aligned16) {
                const float4 s1 = *(const device float4*)(record + base);
                const float4 d4 = *(const device float4*)(decay + key);
                const float4 k4 = *(const device float4*)(keys + key);
                *(device float4*)(state + base) = float4(
                    vf_kda_advance(vf_kda_decay(s1.x, d4.x), k4.x, dl),
                    vf_kda_advance(vf_kda_decay(s1.y, d4.y), k4.y, dl),
                    vf_kda_advance(vf_kda_decay(s1.z, d4.z), k4.z, dl),
                    vf_kda_advance(vf_kda_decay(s1.w, d4.w), k4.w, dl));
            } else {
                for (uint t = 0; t < 4; ++t) {
                    state[base + t] = vf_kda_advance(
                        vf_kda_decay(record[base + t], decay[key + t]), keys[key + t], dl);
                }
            }
        } else {
            const uint i = thread_position_in_grid.x;
            const uint head = i / 16384, row = i / 128;
            const uint key = head * 128 + i % 128;
            state[i] = vf_kda_advance(vf_kda_decay(record[i], decay[key]), keys[key], delta[row]);
        }
        )metal", advance_header);
    const bool vec4 = state_vec4_enabled();
    return kernel({record}, {{heads, dim, dim}}, {mx::float32},
                  {vec4 ? state_size / 4 : state_size, 1, 1}, {256, 1, 1},
                  {{"VEC4", vec4 ? 1 : 0}}, std::nullopt, false, {})[0];
}

// The record behind a state that second_state made and nothing has evaluated yet. Only
// second_state reads an array of record_size elements into a [64, 128, 128] state directly.
inline const Array* deferred_record(const Array& state) {
    if (state.status() != Array::Status::unscheduled || !state.has_primitive() ||
        state.inputs().size() != 1 || state.shape() != mx::Shape{heads, dim, dim}) {
        return nullptr;
    }
    const auto& record = state.inputs()[0];
    return record.shape() == mx::Shape{record_size} ? &record : nullptr;
}

struct ChainResult {
    Array mixed;   // [M, 8192]
    Array tail;    // [M + 2, 24576] conv history slice [c - 1, c + 2) for committed c
    Array state1;  // [64, 128, 128] FP32 state after token 0
    Array factors; // [M - 1, 3, 64, 128] FP32 rank-1 factors for tokens 1..M-1
};

inline const KernelFunction& chain_kernel() {
    static const auto kernel = [] {
        const auto header = std::string("#define ROW_EXACT_UNROLL\n") +
            row_exact_header(4, false) + row_exact_header(5, false) +
            row_exact_header(6, false) + row_exact_header(8, false) +
            step_header + advance_header;
        return vf::metal_kernel(
            "vf_glm_kda_decode_step_chain",
            {"qkv_all", "fa", "ga", "beta", "fbw", "fbs", "fbb",
             "gbw", "gbs", "gbb", "conv_weight", "a_log", "dt_bias", "norm",
             "conv0", "state0"},
            {"mixed", "tail", "state1", "factors"},
            R"metal(
        constexpr uint width = 8192, channels = 24576;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.x;
        threadgroup T forget[128];
        threadgroup T gate[128];
        threadgroup T signal[3][128];
        threadgroup T output[128];
        threadgroup float decay[128];

        float previous[8][4];
        for (uint token = 0; token < TOKENS; ++token) {
            const device T* qkv = qkv_all + size_t(token) * channels;
            const device T* fa_row = fa + size_t(token) * 128;
            const device T* ga_row = ga + size_t(token) * 128;
            if constexpr (FB == 0 && BITS != 5 && BITS != 6) {
              const uint quad = tid / 4;
              const uint quad_lid = tid % 4;
              const T f = vf_kda_gate_qmv<T, BITS, true, FG>(fbw, fbs, fbb, fa_row, head * 128 + quad, quad_lid);
              const T g = vf_kda_gate_qmv<T, BITS, true, GG>(gbw, gbs, gbb, ga_row, head * 128 + quad, quad_lid);
              if (quad_lid == 0) {
                forget[quad] = f;
                gate[quad] = g;
              }
            } else {
              for (uint r = sg; r < 128; r += 16) {
                const T f = vf_kda_gate_qmv<T, BITS, false, FG>(fbw, fbs, fbb, fa_row, head * 128 + r, lane);
                const T g = vf_kda_gate_qmv<T, BITS, false, GG>(gbw, gbs, gbb, ga_row, head * 128 + r, lane);
                if (lane == 0) {
                  forget[r] = f;
                  gate[r] = g;
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 384) {
                const uint part = tid / 128;
                const uint d = tid % 128;
                const uint c = part * width + head * 128 + d;
                const T input0 = token < 3 ? conv0[size_t(token) * channels + c]
                                           : qkv_all[size_t(token - 3) * channels + c];
                const T input1 = token < 2 ? conv0[size_t(token + 1) * channels + c]
                                           : qkv_all[size_t(token - 2) * channels + c];
                const T input2 = token < 1 ? conv0[size_t(token + 2) * channels + c]
                                           : qkv_all[size_t(token - 1) * channels + c];
                const T input3 = qkv[c];
                const T input[4] = {input0, input1, input2, input3};
                float value = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    value += float(input[t]) * float(conv_weight[c * 4 + t]);
                }
                const T cval = static_cast<T>(value);
                signal[part][d] = cval * vf_glm_sigmoid<T>(cval);
                if (token == 0) {
                    tail[c] = input1;
                    tail[channels + c] = input2;
                }
                tail[size_t(2 + token) * channels + c] = input3;
            }
            if (tid < 128) {
                const uint c = head * 128 + tid;
                const float rate = metal::precise::exp(float(a_log[head]));
                const float offset = float(forget[tid]) + float(dt_bias[c]);
                decay[tid] = metal::precise::exp(-5.0f * vf_glm_sigmoid<float>(offset * rate));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(signal[sg][4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) + 1e-6f);
                for (uint t = 0; t < 4; ++t) {
                    const float normalized = v[t] * inv;
                    signal[sg][4 * lane + t] = static_cast<T>(
                        normalized * (sg == 0 ? 0.0883883461356163f : 1.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b = float(vf_glm_sigmoid<T>(beta[token * 64 + head]));
            const uint key = 4 * lane;
            const size_t fbase = token > 0 ? size_t(token - 1) * (3 * width) : 0ul;
            if (token > 0 && sg == 0) {
                if constexpr (VEC4 != 0) {
                    if ((uintptr_t(factors) & 15ul) == 0ul) {
                        *(device float4*)(factors + fbase + head * 128 + key) = float4(
                            decay[key + 0], decay[key + 1], decay[key + 2], decay[key + 3]);
                        *(device float4*)(factors + fbase + width + head * 128 + key) = float4(
                            float(signal[1][key + 0]), float(signal[1][key + 1]),
                            float(signal[1][key + 2]), float(signal[1][key + 3]));
                    } else {
                        for (uint t = 0; t < 4; ++t) {
                            factors[fbase + head * 128 + key + t] = decay[key + t];
                            factors[fbase + width + head * 128 + key + t] = float(signal[1][key + t]);
                        }
                    }
                } else {
                    for (uint t = 0; t < 4; ++t) {
                        factors[fbase + head * 128 + key + t] = decay[key + t];
                        factors[fbase + width + head * 128 + key + t] = float(signal[1][key + t]);
                    }
                }
            }
            {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                const bool aligned16 = VEC4 != 0 && ((uintptr_t(state0) | uintptr_t(state1)) & 15ul) == 0ul;
                for (uint c = sg; c < 128; c += 16) {
                    const uint base = (head * 128 + c) * 128 + key;
                    float stored[4];
                    if (token == 0) {
                        if (aligned16) {
                            const float4 s4 = *(const device float4*)(state0 + base);
                            stored[0] = s4.x; stored[1] = s4.y; stored[2] = s4.z; stored[3] = s4.w;
                        } else {
                            for (uint t = 0; t < 4; ++t) stored[t] = state0[base + t];
                        }
                    } else {
                        for (uint t = 0; t < 4; ++t) stored[t] = previous[c / 16][t];
                    }
                    float memory[4];
                    float prediction = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = vf_kda_decay(stored[t], decay[key + t]);
                        prediction = metal::fma(memory[t], float(signal[1][key + t]), prediction);
                    }
                    const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
                    float value = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = vf_kda_advance(memory[t], float(signal[1][key + t]), delta);
                        value = metal::fma(memory[t], float(signal[0][key + t]), value);
                    }
                    if (token == 0) {
                        if (aligned16) {
                            *(device float4*)(state1 + base) =
                                float4(memory[0], memory[1], memory[2], memory[3]);
                        } else {
                            for (uint t = 0; t < 4; ++t) state1[base + t] = memory[t];
                        }
                    }
                    if (token + 1 < TOKENS) {
                        for (uint t = 0; t < 4; ++t) previous[c / 16][t] = memory[t];
                    }
                    value = simd_sum(value);
                    if (lane == 0) {
                        output[c] = static_cast<T>(value);
                        if (token > 0) {
                            factors[fbase + 2 * width + head * 128 + c] = delta;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(output[4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
                for (uint t = 0; t < 4; ++t) {
                    const uint c = 4 * lane + t;
                    const float normalized = v[t] * inv;
                    const float weighted = float(norm[c]) * normalized;
                    const float gated = weighted * vf_glm_sigmoid<float>(float(gate[c]));
                    mixed[size_t(token) * width + head * 128 + c] = static_cast<T>(gated);
                }
            }
            if (token + 1 < TOKENS) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
            )metal", header);
    }();
    return kernel;
}

template <int M>
inline ChainResult step_chain(const Inputs& in, const Lane& lane, const Layer& layer, int fb_mode) {
    static_assert(M >= 2 && M <= 5, "step_chain supports M in [2, 5]");
    std::vector<Array> inputs{in.combined, in.fa, in.ga, in.beta,
                              layer.fb.weight, layer.fb.scales, layer.fb.biases,
                              layer.gb.weight, layer.gb.scales, layer.gb.biases,
                              layer.conv_weight, layer.a_log, layer.dt_bias, layer.norm,
                              lane.conv, lane.state};
    const int vec4 = state_vec4_enabled() ? 1 : 0;
    auto out = chain_kernel()(
        inputs,
        {{M, width}, {M + 2, channels}, {heads, dim, dim}, {M - 1, 3, heads, dim}},
        {in.combined.dtype(), in.combined.dtype(), mx::float32, mx::float32},
        {512 * heads, 1, 1}, {512, 1, 1},
        {{"T", in.combined.dtype()}, {"FB", fb_mode},
         {"BITS", layer.fb.quant.bits}, {"FG", layer.fb.quant.group_size},
         {"GG", layer.gb.quant.group_size}, {"TOKENS", M}, {"VEC4", vec4}},
        std::nullopt, false, {});
    ++counts.layers;
    if (M < static_cast<int>(counts.layers_by_width.size())) {
        ++counts.layers_by_width.at(M);
    }
    ++counts.temporal_pairs;
    ++counts.temporal_chains;
    return {std::move(out[0]), std::move(out[1]), std::move(out[2]), std::move(out[3])};
}

inline ChainResult step_chain_rows(const Inputs& in, const Lane& lane, const Layer& layer,
                                   int fb_mode, int rows) {
    switch (rows) {
        case 2: return step_chain<2>(in, lane, layer, fb_mode);
        case 3: return step_chain<3>(in, lane, layer, fb_mode);
        case 4: return step_chain<4>(in, lane, layer, fb_mode);
        case 5: return step_chain<5>(in, lane, layer, fb_mode);
        default: throw std::invalid_argument("GLM KDA step_chain requires 2 to 5 rows");
    }
}

inline Array materialize_chain_state(const Array& state1, const Array& factors, int committed) {
    if (committed <= 1) {
        return state1;
    }
    const int steps = committed - 1;
    static const auto kernel = vf::metal_kernel(
        "vf_glm_kda_materialize_chain", {"state1", "factors"}, {"state"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint width = 8192;
        if constexpr (VEC4 != 0) {
            const uint j = thread_position_in_grid.x;
            const uint base = j * 4;
            const uint head = j / 4096, row = j / 32;
            const uint key = head * 128 + (j & 31u) * 4;
            const bool aligned16 =
                ((uintptr_t(state1) | uintptr_t(factors) | uintptr_t(state)) & 15ul) == 0ul;
            float s[4];
            if (aligned16) {
                const float4 s1 = *(const device float4*)(state1 + base);
                s[0] = s1.x; s[1] = s1.y; s[2] = s1.z; s[3] = s1.w;
            } else {
                for (uint t = 0; t < 4; ++t) s[t] = state1[base + t];
            }
            for (uint step = 0; step < STEPS; ++step) {
                const size_t fbase = size_t(step) * (3 * width);
                const device float* decay = factors + fbase;
                const device float* keys = decay + width;
                const device float* delta = keys + width;
                const float dl = delta[row];
                if (aligned16) {
                    const float4 d4 = *(const device float4*)(decay + key);
                    const float4 k4 = *(const device float4*)(keys + key);
                    s[0] = vf_kda_advance(vf_kda_decay(s[0], d4.x), k4.x, dl);
                    s[1] = vf_kda_advance(vf_kda_decay(s[1], d4.y), k4.y, dl);
                    s[2] = vf_kda_advance(vf_kda_decay(s[2], d4.z), k4.z, dl);
                    s[3] = vf_kda_advance(vf_kda_decay(s[3], d4.w), k4.w, dl);
                } else {
                    for (uint t = 0; t < 4; ++t) {
                        s[t] = vf_kda_advance(vf_kda_decay(s[t], decay[key + t]), keys[key + t], dl);
                    }
                }
            }
            if (aligned16) {
                *(device float4*)(state + base) = float4(s[0], s[1], s[2], s[3]);
            } else {
                for (uint t = 0; t < 4; ++t) state[base + t] = s[t];
            }
        } else {
            const uint i = thread_position_in_grid.x;
            const uint head = i / 16384, row = i / 128;
            const uint key = head * 128 + i % 128;
            float s = state1[i];
            for (uint step = 0; step < STEPS; ++step) {
                const size_t fbase = size_t(step) * (3 * width);
                const device float* decay = factors + fbase;
                const device float* keys = decay + width;
                const device float* delta = keys + width;
                s = vf_kda_advance(vf_kda_decay(s, decay[key]), keys[key], delta[row]);
            }
            state[i] = s;
        }
        )metal", advance_header);
    const bool vec4 = state_vec4_enabled();
    return kernel({state1, factors}, {{heads, dim, dim}}, {mx::float32},
                  {vec4 ? state_size / 4 : state_size, 1, 1}, {256, 1, 1},
                  {{"STEPS", steps}, {"VEC4", vec4 ? 1 : 0}}, std::nullopt, false, {})[0];
}

inline std::string pairs_source(int lanes) {
    std::string select;
    for (int lane = 0; lane < lanes; ++lane) {
        const auto l = std::to_string(lane);
        select += (lane == 0 ? "        if" : "        else if");
        select += " (sequence == " + l + ") { conv = conv" + l + "; state = state" + l +
            "; tail = tail" + l + "; record = record" + l + "; }\n";
    }
    return R"metal(
        constexpr uint width = 8192, channels = 24576, size = 1048576;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.x;
        const uint sequence = threadgroup_position_in_grid.y;
        const device T* conv = conv0;
        const device float* state = state0;
        device T* tail = tail0;
        device float* record = record0;
)metal" + select + R"metal(
        const device float* a_log = constants;
        const device float* dt_bias = constants + 64;
        const device float* norm = constants + 64 + width;
        const bool fold = folded[sequence] != 0;
        threadgroup T forget[128];
        threadgroup T gate[128];
        threadgroup T signal[3][128];
        threadgroup T output[128];
        threadgroup float decay[128];

        // Each simdgroup owns the same value rows in both token steps.
        float previous[8][4];
        for (uint token = 0; token < 2; ++token) {
            const uint row = sequence * 2 + token;
            const device T* qkv = qkv_all + row * channels;
            const device T* fa_row = fa + row * 128;
            const device T* ga_row = ga + row * 128;
            if constexpr (FB == 0 && BITS != 5 && BITS != 6) {
              const uint quad = tid / 4;
              const uint quad_lid = tid % 4;
              const T f = vf_kda_gate_qmv<T, BITS, true, FG>(fbw, fbs, fbb, fa_row, head * 128 + quad, quad_lid);
              const T g = vf_kda_gate_qmv<T, BITS, true, GG>(gbw, gbs, gbb, ga_row, head * 128 + quad, quad_lid);
              if (quad_lid == 0) {
                forget[quad] = f;
                gate[quad] = g;
              }
            } else {
              for (uint r = sg; r < 128; r += 16) {
                const T f = vf_kda_gate_qmv<T, BITS, false, FG>(fbw, fbs, fbb, fa_row, head * 128 + r, lane);
                const T g = vf_kda_gate_qmv<T, BITS, false, GG>(gbw, gbs, gbb, ga_row, head * 128 + r, lane);
                if (lane == 0) {
                  forget[r] = f;
                  gate[r] = g;
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 384) {
                const uint part = tid / 128;
                const uint d = tid % 128;
                const uint c = part * width + head * 128 + d;
                const T input0 = conv[token * channels + c];
                const T input1 = conv[(token + 1) * channels + c];
                const T input2 = token == 0 ? conv[2 * channels + c] : qkv_all[(sequence * 2) * channels + c];
                const T input3 = qkv[c];
                const T input[4] = {input0, input1, input2, input3};
                float value = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    value += float(input[t]) * float(conv_weight[c * 4 + t]);
                }
                const T cval = static_cast<T>(value);
                signal[part][d] = cval * vf_glm_sigmoid<T>(cval);
                // Rows 0..2 are the history after the first token and rows 1..3 after the second.
                if (token == 0) {
                    tail[c] = input1;
                    tail[channels + c] = input2;
                }
                tail[(2 + token) * channels + c] = input3;
            }
            if (tid < 128) {
                const uint c = head * 128 + tid;
                const float rate = metal::precise::exp(a_log[head]);
                const float offset = float(forget[tid]) + dt_bias[c];
                decay[tid] = metal::precise::exp(-5.0f * vf_glm_sigmoid<float>(offset * rate));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < 2) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(signal[sg][4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) + 1e-6f);
                for (uint t = 0; t < 4; ++t) {
                    const float normalized = v[t] * inv;
                    signal[sg][4 * lane + t] = static_cast<T>(
                        normalized * (sg == 0 ? 0.0883883461356163f : 1.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b = float(vf_glm_sigmoid<T>(beta[row * 64 + head]));
            const uint key = 4 * lane;
            if constexpr (VEC4 != 0) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                const bool aligned16 = ((uintptr_t(state) | uintptr_t(record)) & 15ul) == 0ul;
                float folded_decay[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float folded_key[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (token == 0 && fold) {
                    if (aligned16) {
                        const float4 fd = *(const device float4*)(state + size + head * 128 + key);
                        const float4 fk = *(const device float4*)(state + size + width + head * 128 + key);
                        folded_decay[0] = fd.x; folded_decay[1] = fd.y;
                        folded_decay[2] = fd.z; folded_decay[3] = fd.w;
                        folded_key[0] = fk.x; folded_key[1] = fk.y;
                        folded_key[2] = fk.z; folded_key[3] = fk.w;
                    } else {
                        for (uint t = 0; t < 4; ++t) {
                            folded_decay[t] = state[size + head * 128 + key + t];
                            folded_key[t] = state[size + width + head * 128 + key + t];
                        }
                    }
                }
                if (token == 1 && sg == 0) {
                    if (aligned16) {
                        const float4 d4 = float4(
                            decay[key + 0], decay[key + 1], decay[key + 2], decay[key + 3]);
                        const float4 k4 = float4(
                            float(signal[1][key + 0]), float(signal[1][key + 1]),
                            float(signal[1][key + 2]), float(signal[1][key + 3]));
                        *(device float4*)(record + size + head * 128 + key) = d4;
                        *(device float4*)(record + size + width + head * 128 + key) = k4;
                    } else {
                        for (uint t = 0; t < 4; ++t) {
                            record[size + head * 128 + key + t] = decay[key + t];
                            record[size + width + head * 128 + key + t] = float(signal[1][key + t]);
                        }
                    }
                }
                for (uint c = sg; c < 128; c += 16) {
                    const uint base = (head * 128 + c) * 128 + key;
                    const float folded_delta =
                        token == 0 && fold ? state[size + 2 * width + head * 128 + c] : 0.0f;
                    float stored[4];
                    if (token == 0) {
                        if (aligned16) {
                            const float4 s4 = *(const device float4*)(state + base);
                            stored[0] = s4.x; stored[1] = s4.y; stored[2] = s4.z; stored[3] = s4.w;
                        } else {
                            for (uint t = 0; t < 4; ++t) stored[t] = state[base + t];
                        }
                    } else {
                        for (uint t = 0; t < 4; ++t) stored[t] = previous[c / 16][t];
                    }
                    float memory[4];
                    float prediction = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        float st = stored[t];
                        if (token == 0 && fold) {
                            st = vf_kda_advance(vf_kda_decay(st, folded_decay[t]),
                                                folded_key[t], folded_delta);
                        }
                        memory[t] = vf_kda_decay(st, decay[key + t]);
                        prediction = metal::fma(memory[t], float(signal[1][key + t]), prediction);
                    }
                    const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
                    float value = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = vf_kda_advance(memory[t], float(signal[1][key + t]), delta);
                        value = metal::fma(memory[t], float(signal[0][key + t]), value);
                    }
                    if (token == 0) {
                        if (aligned16) {
                            *(device float4*)(record + base) =
                                float4(memory[0], memory[1], memory[2], memory[3]);
                        } else {
                            for (uint t = 0; t < 4; ++t) record[base + t] = memory[t];
                        }
                        for (uint t = 0; t < 4; ++t) previous[c / 16][t] = memory[t];
                    }
                    value = simd_sum(value);
                    if (lane == 0) {
                        output[c] = static_cast<T>(value);
                        if (token == 1) {
                            record[size + 2 * width + head * 128 + c] = delta;
                        }
                    }
                }
            } else {
                // The factors of the previous verification for this lane's four key columns.
                float folded_decay[4], folded_key[4];
                for (uint t = 0; t < 4; ++t) {
                    const bool read = token == 0 && fold;
                    folded_decay[t] = read ? state[size + head * 128 + key + t] : 0.0f;
                    folded_key[t] = read ? state[size + width + head * 128 + key + t] : 0.0f;
                }
                if (token == 1 && sg == 0) {
                    for (uint t = 0; t < 4; ++t) {
                        record[size + head * 128 + key + t] = decay[key + t];
                        record[size + width + head * 128 + key + t] = float(signal[1][key + t]);
                    }
                }
                for (uint c = sg; c < 128; c += 16) {
                    const uint base = (head * 128 + c) * 128 + key;
                    const float folded_delta =
                        token == 0 && fold ? state[size + 2 * width + head * 128 + c] : 0.0f;
                    float memory[4];
                    float prediction = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        float stored = token == 0 ? state[base + t] : previous[c / 16][t];
                        if (token == 0 && fold) {
                            stored = vf_kda_advance(vf_kda_decay(stored, folded_decay[t]),
                                                    folded_key[t], folded_delta);
                        }
                        memory[t] = vf_kda_decay(stored, decay[key + t]);
                        prediction += memory[t] * float(signal[1][key + t]);
                    }
                    const float delta = (float(signal[2][c]) - simd_sum(prediction)) * b;
                    float value = 0.0f;
                    for (uint t = 0; t < 4; ++t) {
                        memory[t] = vf_kda_advance(memory[t], float(signal[1][key + t]), delta);
                        value += memory[t] * float(signal[0][key + t]);
                        if (token == 0) {
                            record[base + t] = memory[t];
                            previous[c / 16][t] = memory[t];
                        }
                    }
                    value = simd_sum(value);
                    if (lane == 0) {
                        output[c] = static_cast<T>(value);
                        if (token == 1) {
                            record[size + 2 * width + head * 128 + c] = delta;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                float v[4];
                float sum = 0.0f;
                for (uint t = 0; t < 4; ++t) {
                    v[t] = float(output[4 * lane + t]);
                    sum += v[t] * v[t];
                }
                const float inv = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-5f);
                for (uint t = 0; t < 4; ++t) {
                    const uint c = 4 * lane + t;
                    const float normalized = v[t] * inv;
                    const float weighted = norm[c] * normalized;
                    const float gated = weighted * vf_glm_sigmoid<float>(float(gate[c]));
                    mixed[row * width + head * 128 + c] = static_cast<T>(gated);
                }
            }
            if (token == 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
)metal";
}

inline const KernelFunction& pairs_kernel(int lanes) {
    static const auto kernels = [] {
        const auto header = std::string("#define ROW_EXACT_UNROLL\n") +
            row_exact_header(4, false) + row_exact_header(5, false) +
            row_exact_header(6, false) + row_exact_header(8, false) +
            step_header + advance_header;
        std::vector<KernelFunction> all;
        for (int count = 2; count <= max_lanes; ++count) {
            std::vector<std::string> inputs{"qkv_all", "fa", "ga", "beta", "fbw", "fbs", "fbb",
                                            "gbw", "gbs", "gbb", "conv_weight", "constants",
                                            "folded"};
            std::vector<std::string> outputs{"mixed"};
            for (const auto* name : {"conv", "state"}) {
                for (int lane = 0; lane < count; ++lane) {
                    inputs.push_back(name + std::to_string(lane));
                }
            }
            for (const auto* name : {"tail", "record"}) {
                for (int lane = 0; lane < count; ++lane) {
                    outputs.push_back(name + std::to_string(lane));
                }
            }
            all.push_back(vf::metal_kernel("vf_glm_kda_decode_pairs_w" + std::to_string(count),
                                           inputs, outputs, pairs_source(count), header));
        }
        return all;
    }();
    return kernels.at(lanes - 2);
}

// A_log, dt_bias and the output norm as one FP32 array. Four lanes otherwise need more than
// the 31 buffers a Metal kernel can bind. The kernel reads all three as FP32 anyway.
inline Array pair_constants(const Layer& layer) {
    const auto flat = [](const Array& x) { return mx::astype(mx::flatten(x), mx::float32); };
    auto out = mx::concatenate({flat(layer.a_log), flat(layer.dt_bias), flat(layer.norm)}, 0);
    mx::eval(out);
    return out;
}

struct PairState {
    Array conv;
    Array state;
};

struct PairResult {
    Array mixed; // [2 * lanes, 8192], ordered by (lane, token)
    std::vector<PairState> first;
    std::vector<PairState> second; // `state` is deferred (second_state)
};

// Two consecutive tokens for each of two to four lanes. `in` holds 2 * lanes rows.
inline PairResult step_pairs(const Inputs& in, std::span<const Lane> lanes, const Layer& layer,
                             const Array& constants, int fb_mode) {
    const int count = static_cast<int>(lanes.size());
    std::array<int, max_lanes> folded{};
    std::vector<Array> states;
    for (int lane = 0; lane < count; ++lane) {
        const auto* record = deferred_record(lanes[lane].state);
        folded[lane] = record != nullptr;
        states.push_back(record ? *record : lanes[lane].state);
    }
    std::vector<Array> inputs{in.combined, in.fa, in.ga, in.beta,
                              layer.fb.weight, layer.fb.scales, layer.fb.biases,
                              layer.gb.weight, layer.gb.scales, layer.gb.biases,
                              layer.conv_weight, constants,
                              Array(folded.data(), {count}, mx::int32)};
    for (const auto& lane : lanes) {
        inputs.push_back(lane.conv);
    }
    inputs.insert(inputs.end(), states.begin(), states.end());
    std::vector<mx::Shape> shapes{{2 * count, width}};
    std::vector<mx::Dtype> dtypes{in.combined.dtype()};
    shapes.insert(shapes.end(), count, mx::Shape{4, channels});
    dtypes.insert(dtypes.end(), count, in.combined.dtype());
    shapes.insert(shapes.end(), count, mx::Shape{record_size});
    dtypes.insert(dtypes.end(), count, mx::float32);
    const int vec4 = state_vec4_enabled() ? 1 : 0;
    auto out = pairs_kernel(count)(inputs, shapes, dtypes, {512 * heads, count, 1}, {512, 1, 1},
                                   {{"T", in.combined.dtype()}, {"FB", fb_mode},
                                    {"BITS", layer.fb.quant.bits}, {"FG", layer.fb.quant.group_size},
                                    {"GG", layer.gb.quant.group_size}, {"VEC4", vec4}},
                                   std::nullopt, false, {});
    PairResult result{out[0], {}, {}};
    for (int lane = 0; lane < count; ++lane) {
        const auto& tail = out[1 + lane];
        const auto& record = out[1 + count + lane];
        result.first.push_back({mx::slice(tail, {0, 0}, {3, channels}),
                                mx::reshape(mx::slice(record, {0}, {state_size}), {heads, dim, dim})});
        result.second.push_back({mx::slice(tail, {1, 0}, {4, channels}), second_state(record)});
    }
    ++counts.layers;
    counts.temporal_pairs += count;
    return result;
}

inline bool same_bits(const Array& lhs, const Array& rhs) {
    if (lhs.dtype() != rhs.dtype() || lhs.shape() != rhs.shape()) {
        return false;
    }
    const auto bits = lhs.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(lhs, bits), mx::view(rhs, bits)).item<bool>();
}

inline Status& last_status() {
    static thread_local Status last;
    return last;
}

inline uint64_t& last_generation() {
    static thread_local uint64_t gen = 0;
    return gen;
}

// Diagnostic view of the most recent signature used on this host thread.
inline Status& status_slot() {
    static thread_local Status unprobed;
    const uint64_t current = vf::precision::current().model_generation;
    if (current != 0 && current != last_generation()) {
        unprobed = Status{};
        return unprobed;
    }
    return last_status();
}

inline void purge_tls_state() {
    last_status() = Status{};
    last_generation() = 0;
}

struct Probe {
    std::once_flag once;
    Status result;
    std::once_flag pair_once;
    bool pair_enabled = false;
    std::once_flag chain_once;
    bool chain_enabled = false;
    std::once_flag pairs_once;
    bool pairs_enabled = false;
};

struct ProbeKey {
    uint64_t generation = 0;
    uint64_t signature = 0;

    bool operator==(const ProbeKey&) const = default;
};

struct ProbeKeyHash {
    size_t operator()(const ProbeKey& key) const noexcept {
        size_t h = std::hash<uint64_t>{}(key.generation);
        return h ^ (static_cast<size_t>(key.signature) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    }
};

inline std::unordered_map<ProbeKey, std::shared_ptr<Probe>, ProbeKeyHash>& probe_cache() {
    static std::unordered_map<ProbeKey, std::shared_ptr<Probe>, ProbeKeyHash> probes;
    return probes;
}

inline std::mutex& probe_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void erase_generation(uint64_t generation) {
    if (generation == 0) {
        return;
    }
    std::lock_guard lock(probe_mutex());
    std::erase_if(probe_cache(), [generation](const auto& entry) {
        return entry.first.generation == generation;
    });
}

inline std::shared_ptr<Probe> probe_for(const std::array<Projection, 6>& p, const Layer& layer,
                                        uint64_t generation = 0) {
    auto append = [](uint64_t key, Quant quant) {
        const uint64_t bits = quant.bits == 4 ? 0u : quant.bits == 5 ? 1u : quant.bits == 6 ? 2u : 3u;
        const uint64_t group = quant.group_size == 32 ? 0u : quant.group_size == 64 ? 1u : 2u;
        return (key << 4) | bits | (group << 2);
    };
    uint64_t signature = 0;
    for (const auto& projection : p) signature = append(signature, projection.quant);
    signature = append(append(signature, layer.fb.quant), layer.gb.quant);
    const uint64_t active_gen = generation ? generation : vf::precision::current().model_generation;
    std::lock_guard lock(probe_mutex());
    auto& slot = probe_cache()[ProbeKey{active_gen, signature}];
    if (!slot) {
        slot = std::make_shared<Probe>();
    }
    return slot;
}

// Stock(x [rows, 4096], lanes) -> {mixed [rows, 8192], conv per lane, state per lane}
// on the stock decode operators (shared row-exact projections at rows >= 2).
template<class Stock>
void probe_status(const std::array<Projection, 6>& p, const Layer& layer, Stock&& stock,
                  Status& status) {
    status.probed = true;
    ++counts.probes;
    const auto saved = counts;
    std::string failed;
    bool chosen = false;
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        for (int rows = 1; rows <= max_lanes; ++rows) {
            auto normal = [](mx::Shape shape, uint64_t seed, float scale, mx::Dtype dtype) {
                return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                                     mx::random::key(seed)), dtype);
            };
            const auto x = normal({rows, hidden}, 0x6b646100u + rows, 1.f, mx::bfloat16);
            std::vector<Array> convs, states;
            for (int lane = 0; lane < rows; ++lane) {
                convs.push_back(normal({3, channels}, 0x6b646200u + 16 * rows + lane, 1.f,
                                       mx::bfloat16));
                states.push_back(normal({heads, dim, dim}, 0x6b646300u + 16 * rows + lane, 0.05f,
                                        mx::float32));
            }
            {
                std::vector<Array> all{x};
                all.insert(all.end(), convs.begin(), convs.end());
                all.insert(all.end(), states.begin(), states.end());
                mx::eval(all);
            }
            std::vector<Lane> lanes;
            for (int lane = 0; lane < rows; ++lane) {
                lanes.push_back({convs[lane], states[lane]});
            }
            const auto [ref_mixed, ref_conv, ref_state] = stock(x, std::span<const Lane>(lanes));
            {
                std::vector<Array> all{ref_mixed};
                all.insert(all.end(), ref_conv.begin(), ref_conv.end());
                all.insert(all.end(), ref_state.begin(), ref_state.end());
                mx::eval(all);
            }
            const auto in = project(x, p);
            for (int mode : {0, 1}) {
                if ((mode == 0 && (layer.fb.quant.bits == 5 || layer.fb.quant.bits == 6)) ||
                    (chosen && mode != status.fb_mode)) {
                    continue;
                }
                auto out = step(in, lanes, layer, mode);
                {
                    std::vector<Array> all{out.mixed};
                    all.insert(all.end(), out.conv.begin(), out.conv.end());
                    all.insert(all.end(), out.state.begin(), out.state.end());
                    mx::eval(all);
                }
                bool same = same_bits(out.mixed, ref_mixed);
                for (int lane = 0; same && lane < rows; ++lane) {
                    same = same_bits(out.conv[lane], ref_conv[lane]) &&
                        same_bits(out.state[lane], ref_state[lane]);
                }
                if (same) {
                    status.fb_mode = mode;
                    chosen = true;
                    break;
                }
                if (chosen) {
                    failed += " step(rows=" + std::to_string(rows) + ")";
                }
            }
            if (!chosen) {
                failed += " step(rows=" + std::to_string(rows) + ")";
            }
            if (!failed.empty()) {
                break;
            }
        }
    } catch (const std::exception& error) {
        failed += std::string(" error: ") + error.what();
    }
    counts = saved;
    status.enabled = chosen && failed.empty();
    status.failure = failed;
    if (!status.enabled) {
        ++counts.probe_failures;
        std::fprintf(stderr,
                     "vesperforge: GLM KDA decode v2 probe failed for Q%d/%d/%d/%d/%d/%d gates Q%d/%d"
                     " (%s); decode keeps the stock KDA path.\n",
                     p[0].quant.bits, p[1].quant.bits, p[2].quant.bits, p[3].quant.bits,
                     p[4].quant.bits, p[5].quant.bits, layer.fb.quant.bits, layer.gb.quant.bits,
                     failed.c_str());
    }
}

template<class Stock>
const Status& status(const std::array<Projection, 6>& p, const Layer& layer, Stock&& stock,
                     uint64_t generation = 0) {
    const uint64_t active_gen = generation ? generation : vf::precision::current().model_generation;
    auto probe = probe_for(p, layer, active_gen);
    std::call_once(probe->once, [&] { probe_status(p, layer, stock, probe->result); });
    last_status() = probe->result;
    last_generation() = active_gen;
    return last_status();
}

inline bool pair_ready(const std::array<Projection, 6>& p, const Layer& layer, int mode,
                       uint64_t generation = 0) {
    auto probe = probe_for(p, layer, generation);
    std::call_once(probe->pair_once, [&] {
        const auto saved = counts;
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            mx::StreamContext context(stream);
            const auto normal = [](mx::Shape shape, uint64_t seed, float scale, mx::Dtype dtype) {
                return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                                      mx::random::key(seed)), dtype);
            };
            const auto x = normal({2, hidden}, 0x6b646400u, 1.f, mx::bfloat16);
            const auto conv = normal({3, channels}, 0x6b646401u, 1.f, mx::bfloat16);
            const auto recurrent = normal({heads, dim, dim}, 0x6b646402u, 0.05f, mx::float32);
            const Lane lane{conv, recurrent};
            const auto projected = project(x, p);
            const auto expected = step_sequential(projected, lane, layer, mode);
            const auto candidate = step(projected, {&lane, 1}, layer, mode, true);
            probe->pair_enabled = same_bits(candidate.mixed, expected.mixed);
            for (int row = 0; row < 2; ++row) {
                probe->pair_enabled = probe->pair_enabled &&
                    same_bits(candidate.conv[row], expected.conv[row]) &&
                    same_bits(candidate.state[row], expected.state[row]);
            }
        } catch (const std::exception&) {
            probe->pair_enabled = false;
        }
        counts = saved;
        if (!probe->pair_enabled) {
            std::fprintf(stderr, "vesperforge: GLM KDA pair probe failed; using two singleton steps.\n");
        }
    });
    return probe->pair_enabled;
}

inline bool chain_ready(const std::array<Projection, 6>& p, const Layer& layer, int mode,
                        uint64_t generation = 0) {
    auto probe = probe_for(p, layer, generation);
    std::call_once(probe->chain_once, [&] {
        const auto saved = counts;
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            mx::StreamContext context(stream);
            const auto normal = [](mx::Shape shape, uint64_t seed, float scale, mx::Dtype dtype) {
                return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                                      mx::random::key(seed)), dtype);
            };
            bool ok = true;
            for (int rows = 2; rows <= 5 && ok; ++rows) {
                const auto x = normal({rows, hidden}, 0x6b646700u + rows, 1.f, mx::bfloat16);
                const auto conv = normal({3, channels}, 0x6b646710u + rows, 1.f, mx::bfloat16);
                const auto recurrent = normal({heads, dim, dim}, 0x6b646720u + rows, 0.05f, mx::float32);
                const Lane lane{conv, recurrent};
                const auto projected = project(x, p);
                const auto expected = step_sequential(projected, lane, layer, mode);
                const auto candidate = step_chain_rows(projected, lane, layer, mode, rows);
                ok = same_bits(candidate.mixed, expected.mixed);
                for (int c = 1; c <= rows && ok; ++c) {
                    auto conv_c = mx::slice(candidate.tail, {c - 1, 0}, {c + 2, channels});
                    auto state_c = materialize_chain_state(candidate.state1, candidate.factors, c);
                    ok = same_bits(conv_c, expected.conv[c - 1]) &&
                         same_bits(state_c, expected.state[c - 1]);
                }
            }
            probe->chain_enabled = ok;
        } catch (const std::exception&) {
            probe->chain_enabled = false;
        }
        counts = saved;
        if (!probe->chain_enabled) {
            std::fprintf(stderr, "vesperforge: GLM KDA chain probe failed, using sequential steps.\n");
        }
    });
    return probe->chain_enabled;
}

// step_pairs against the singleton step for two to four lanes. The second round starts from
// a deferred state on some lanes and from the state after the first token on the others, as
// accepted and rejected drafts leave them.
inline bool pairs_match(const Layer& layer, const Array& constants, int mode) {
    const auto normal = [](mx::Shape shape, uint64_t seed, float scale, mx::Dtype dtype) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                          dtype);
    };
    for (int count = 2; count <= max_lanes; ++count) {
        std::vector<PairState> fused, reference;
        for (int lane = 0; lane < count; ++lane) {
            fused.push_back({normal({3, channels}, 0x6b646500u + lane, 1.f, mx::bfloat16),
                             normal({heads, dim, dim}, 0x6b646510u + lane, 0.05f, mx::float32)});
        }
        reference = fused;
        for (int round = 0; round < 2; ++round) {
            const uint64_t seed = 0x6b646600u + 16 * count + 4 * round;
            const Inputs in{normal({2 * count, channels}, seed, 1.f, mx::bfloat16),
                            normal({2 * count, dim}, seed + 1, 1.f, mx::bfloat16),
                            normal({2 * count, dim}, seed + 2, 1.f, mx::bfloat16),
                            normal({2 * count, heads}, seed + 3, 1.f, mx::bfloat16)};
            std::vector<Lane> lanes;
            for (const auto& lane : fused) {
                lanes.push_back({lane.conv, lane.state});
            }
            const auto out = step_pairs(in, lanes, layer, constants, mode);
            std::vector<PairState> next_fused, next_reference;
            for (int lane = 0; lane < count; ++lane) {
                const auto rows = [lane](const Array& x) {
                    return mx::slice(x, {2 * lane, 0}, {2 * lane + 2, x.shape(1)});
                };
                const auto expected = step_sequential(
                    {rows(in.combined), rows(in.fa), rows(in.ga), rows(in.beta)},
                    {reference[lane].conv, reference[lane].state}, layer, mode);
                // Compare S2 through its own node so that second[lane].state stays deferred.
                const auto* record = deferred_record(out.second[lane].state);
                if (!record || !same_bits(rows(out.mixed), expected.mixed) ||
                    !same_bits(out.first[lane].conv, expected.conv[0]) ||
                    !same_bits(out.second[lane].conv, expected.conv[1]) ||
                    !same_bits(out.first[lane].state, expected.state[0]) ||
                    !same_bits(second_state(*record), expected.state[1])) {
                    return false;
                }
                const bool accepted = lane % 2 == 0;
                next_fused.push_back(accepted ? out.second[lane] : out.first[lane]);
                next_reference.push_back({expected.conv[accepted], expected.state[accepted]});
            }
            fused = std::move(next_fused);
            reference = std::move(next_reference);
        }
    }
    return true;
}

inline bool pairs_ready(const std::array<Projection, 6>& p, const Layer& layer,
                        const Array& constants, int mode, uint64_t generation = 0) {
    auto probe = probe_for(p, layer, generation);
    std::call_once(probe->pairs_once, [&] {
        const auto saved = counts;
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            mx::StreamContext context(stream);
            probe->pairs_enabled = pairs_match(layer, constants, mode);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: GLM KDA lane pair probe threw: %s\n", error.what());
        }
        counts = saved;
        if (!probe->pairs_enabled) {
            std::fprintf(stderr, "vesperforge: GLM KDA lane pair probe failed; using singleton steps.\n");
        }
    });
    return probe->pairs_enabled;
}

} // namespace vf::glm_kda_decode
