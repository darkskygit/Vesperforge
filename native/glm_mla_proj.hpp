#pragma once

// GLM-5.3 decode projections for one to four rows (multi_qmv: one to eight).
//
//   C1 gate_up   : dense / shared-expert MLP gate_proj and up_proj in one dispatch.
//                  Each 32-lane simdgroup loads its x block once and accumulates four
//                  gate rows and four up rows; lane 0 rounds both to T and applies the
//                  clamped SwiGLU (limit 10) in the stock MLX operator order.
//   C2 multi_qmv : one dispatch for up to four affine matrices that read the same
//                  input (same K, bits and group). Every output keeps its own
//                  [rows, N_i] array. The dispatch grid covers a prefix of the
//                  matrices, so optional trailing outputs (the indexer projections in
//                  dense MLA) cost nothing when unused and share one pipeline. Five to
//                  eight rows run as two threadgroups of at most four rows per weight
//                  tile, so a thread holds no more registers than at four rows.
//   C3 head      : the MLA kv_b_proj head contractions on a packed decode hot
//                  weight overlay (W_HOT_HI*): unembed_out as a 64-head batched
//                  qmv_fast, embed_q as a 64-head batched qvm. Both index the packed
//                  [heads * 512, rank] weights in place.
//
// Arithmetic: rows == 1 follows MLX qmv_fast (two simdgroups x four rows per
// threadgroup, FP32 lane accumulation, simd_sum); rows 2..4 follow row_exact_qmv
// (the same order per row, shared weight decode). embed_q follows MLX qvm_impl.
// MLX 0.32.5 runs another kernel for 2..4 rows, so glm53 binds these routes for one
// decode row (the singleton path and each batch lane) and keeps stock above it.
// Every route is probed bitwise on real weights and random BF16 activations on a
// private GPU stream before use; a failed probe keeps the stock operators.
//
// Switches (unset = on unless noted):
//   VESPERFORGE_GLM_DENSE_FUSED=0      stock gate/up QMVs and MLX clamped SwiGLU
//   VESPERFORGE_GLM_MLA_MULTI_QMV=0|1  0 stock MLA input and q_resid QMVs, 1 both fused;
//                                      unset: q_resid fused, inputs stock (multi_default)
//   VESPERFORGE_GLM_MLA_HEAD_QMV=0|1   0 stock both head contractions, 1 both fused;
//                                      unset: the directions measured faster (head_default)

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "flash_decode_moe.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace vf::glm_proj {
namespace mx = mlx::core;
using Array = mx::array;
using KernelFunction = decltype(vf::metal_kernel("", {}, {}, ""));

inline constexpr int max_rows = 8;
// Rows one threadgroup accumulates. Eight rows in one threadgroup spill registers.
inline constexpr int max_tile_rows = 4;
inline constexpr int tile_rows(int rows) {
    return rows <= max_tile_rows ? rows : (rows + 1) / 2;
}
inline constexpr float swiglu_limit = 10.0f;

struct Projection {
    Array weight;
    Array scales;
    Array biases;
    Quant quant;
};

struct Counts {
    std::array<uint64_t, max_tile_rows + 1> gate_up{};
    std::array<uint64_t, max_rows + 1> multi{};
    std::array<uint64_t, max_tile_rows + 1> unembed{};
    std::array<uint64_t, max_tile_rows + 1> embed{};
    uint64_t multi_matrices = 0;
    uint64_t probes = 0;
    uint64_t probe_failures = 0;
};
inline thread_local Counts counts;

inline bool env_flag(const char* name, bool fallback = true) {
    const auto* value = std::getenv(name);
    if (!value) {
        return fallback;
    }
    const std::string_view setting(value);
    return setting == "1" ? true : setting == "0" ? false : fallback;
}

inline bool gate_up_enabled() {
    static const bool on = env_flag("VESPERFORGE_GLM_DENSE_FUSED");
    return on;
}
// C2 sides: {x projections (q_a | kv_a | wk | weights_proj), q_resid projections
// (q_b | wq_b)}. Unset runs the sides measured no slower than stock in a dependent
// 11-layer decode chain on M5 Max (multi_default); 1 runs both, 0 neither.
inline constexpr std::array<bool, 2> multi_default{false, true};
inline bool multi_enabled(bool input_side) {
    const auto* setting = std::getenv("VESPERFORGE_GLM_MLA_MULTI_QMV");
    if (setting && std::string_view(setting) == "0") {
        return false;
    }
    if (setting && std::string_view(setting) == "1") {
        return true;
    }
    return multi_default[input_side ? 0 : 1];
}

// Directions of the head contraction that run fused when the switch is unset:
// {unembed_out, embed_q}. Set from the M5 Max microbenchmark (tests/native_glm_mla_dense.cpp).
inline constexpr std::array<bool, 2> head_default{true, true};
inline bool head_enabled(bool value) {
    const auto* setting = std::getenv("VESPERFORGE_GLM_MLA_HEAD_QMV");
    if (setting && std::string_view(setting) == "0") {
        return false;
    }
    if (setting && std::string_view(setting) == "1") {
        return true;
    }
    return head_default[value ? 0 : 1];
}

// --- Bindings ------------------------------------------------------------------

inline bool usable(const Array& a) {
    return a.is_available() && a.flags().row_contiguous && a.data_size() == a.size();
}

// The weights Weights::linear would bind for `prefix`, or nullopt where it takes another
// route (hot overlay companion, unquantized weight) or the layout is unsupported.
inline std::optional<Projection> bind(const Weights& w, const std::string& prefix, int k) {
    if (w.has_fast(prefix) || !w.has(prefix + ".weight") || !w.has(prefix + ".scales") ||
        !w.has(prefix + ".biases")) {
        return std::nullopt;
    }
    Projection p{w.get(prefix + ".weight"), w.get(prefix + ".scales"), w.get(prefix + ".biases"),
                 w.quant(prefix)};
    const int bits = p.quant.bits, group = p.quant.group_size;
    if ((bits != 4 && bits != 6 && bits != 8) || (group != 32 && group != 64 && group != 128) ||
        p.weight.dtype() != mx::uint32 || p.scales.dtype() != mx::bfloat16 ||
        p.biases.dtype() != mx::bfloat16 || p.weight.ndim() != 2 ||
        p.weight.shape(1) * 32 != int64_t(k) * bits || p.scales.ndim() != 2 ||
        p.scales.shape() != mx::Shape{p.weight.shape(0), k / group} ||
        p.biases.shape() != p.scales.shape() || p.weight.shape(0) % 8 != 0 ||
        !usable(p.weight) || !usable(p.scales) || !usable(p.biases)) {
        return std::nullopt;
    }
    // MLX selects qmv_fast for K % 512 == 0 (and N % 8 == 0); other shapes stay stock.
    if (k % 512 != 0) {
        return std::nullopt;
    }
    return p;
}

inline bool same_quant(std::span<const Projection> ps) {
    for (const auto& p : ps) {
        if (p.quant.bits != ps[0].quant.bits || p.quant.group_size != ps[0].quant.group_size) {
            return false;
        }
    }
    return !ps.empty();
}

inline bool input_ok(const Array& x, int k) {
    return mx::default_device() == mx::Device::gpu && x.ndim() == 2 && x.shape(0) >= 1 &&
        x.shape(0) <= max_rows && x.shape(1) == k && x.dtype() == mx::bfloat16;
}

// --- Metal sources -------------------------------------------------------------

inline constexpr auto tile_header = R"metal(
// The row_exact_qmv FAST tile for ROWS rows and RPS output rows starting at out_row,
// returning simd_sum results in every lane: result[i * RPS + r].
template <typename T, int K, int ROWS, int RPS>
METAL_FUNC void vf_proj_rows(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    int out_row,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const device T* sc = scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* bs = biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    result[i] = 0;
  }
  for (int k = 0; k < K; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K, xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        result[i * RPS + r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    result[i] = simd_sum(result[i]);
  }
}

// Two matrices on the same rows of x: each x block is loaded once. Every output keeps
// the vf_proj_rows accumulation order.
template <typename T, int K, int ROWS, int RPS>
METAL_FUNC void vf_proj_pair_rows(
    const device T* x,
    const device uint32_t* wa, const device T* sa, const device T* ba,
    const device uint32_t* wb, const device T* sb, const device T* bb,
    int out_row,
    uint simd_lid,
    thread float* ra,
    thread float* rb) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int w_offset = out_row * in_vec_size_w + int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int g_offset = out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device uint8_t* wsa = (const device uint8_t*)wa + w_offset;
  const device uint8_t* wsb = (const device uint8_t*)wb + w_offset;
  const device T* sca = sa + g_offset;
  const device T* bsa = ba + g_offset;
  const device T* scb = sb + g_offset;
  const device T* bsb = bb + g_offset;
  const device T* xp = x + int(simd_lid) * VALUES_PER_THREAD;

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    ra[i] = 0;
    rb[i] = 0;
  }
  for (int k = 0; k < K; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K, xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      float wq[W_TERMS];
      decode_w(wsa + r * in_vec_size_w, wq);
      float s = sca[r * in_vec_size_g];
      float b = bsa[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        ra[i * RPS + r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
      decode_w(wsb + r * in_vec_size_w, wq);
      s = scb[r * in_vec_size_g];
      b = bsb[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        rb[i * RPS + r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    wsa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wsb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sca += BLOCK_SIZE / GS;
    bsa += BLOCK_SIZE / GS;
    scb += BLOCK_SIZE / GS;
    bsb += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS * RPS; i++) {
    ra[i] = simd_sum(ra[i]);
    rb[i] = simd_sum(rb[i]);
  }
}
)metal";

inline std::string qmv_header(int bits, int group) {
    std::string code = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
    const auto set = [&code](std::string_view key, int value) {
        code.replace(code.find(key), key.size(), std::to_string(value));
    };
    set("__BITS__", bits);
    set("__GS__", group);
    set("__FAST__", 1);
    return code + tile_header;
}

inline std::mutex& kernel_mutex() {
    static std::mutex mutex;
    return mutex;
}

template<class Make>
const KernelFunction& cached_kernel(const std::string& name, Make&& make) {
    static std::map<std::string, KernelFunction> kernels;
    std::lock_guard lock(kernel_mutex());
    auto it = kernels.find(name);
    if (it == kernels.end()) {
        it = kernels.emplace(name, make()).first;
    }
    return it->second;
}

// C2: up to four matrices on one input.
inline const KernelFunction& multi_kernel(int count, int bits, int group) {
    const auto name = "vf_glm_proj_multi_qmv" + std::to_string(count) + "_b" +
        std::to_string(bits) + "_g" + std::to_string(group);
    return cached_kernel(name, [&] {
        std::vector<std::string> inputs{"x"};
        std::vector<std::string> outputs;
        // Select the matrix first, then run one tile body (one inlined copy of the loop).
        std::string body = R"metal(
        int tile = int(threadgroup_position_in_grid.z);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint32_t* w = w0;
        const device T* s = s0;
        const device T* b = b0;
        device T* y = y0;
        int n = N0;
)metal";
        for (int i = 0; i < count; ++i) {
            const auto s = std::to_string(i);
            inputs.insert(inputs.end(), {"w" + s, "s" + s, "b" + s});
            outputs.push_back("y" + s);
            if (i > 0) {
                const auto prev = std::to_string(i - 1);
                body += "        if (tile >= N" + prev + " / 8) {\n"
                        "          tile -= N" + prev + " / 8;\n"
                        "          w = w" + s + "; s = s" + s + "; b = b" + s + "; y = y" + s +
                        "; n = N" + s + ";\n";
            }
        }
        for (int i = 1; i < count; ++i) {
            body += "        }\n";
        }
        body += R"metal(
        const int out_row = tile * 8 + int(sg) * 4;
        // An odd row count makes the second tile start on the last row of the first. Only the
        // first tile writes that row.
        const bool second = TOTAL > ROWS && threadgroup_position_in_grid.y > 0;
        const int first_row = second ? TOTAL - ROWS : 0;
        const int skip = second ? 2 * ROWS - TOTAL : 0;
        float result[ROWS * 4];
        vf_proj_rows<T, K, ROWS, 4>(x + first_row * K, w, s, b, out_row, lane, result);
        if (lane == 0) {
          for (int i = skip; i < ROWS; i++) {
            for (int r = 0; r < 4; r++) {
              y[(first_row + i) * n + out_row + r] = static_cast<T>(result[i * 4 + r]);
            }
          }
        }
)metal";
        return vf::metal_kernel(name, inputs, outputs, body, qmv_header(bits, group), true);
    });
}

// C1: gate/up with the clamped SwiGLU epilogue (glm_decode_moe's shared-expert epilogue).
inline const KernelFunction& gate_up_kernel(int bits, int group) {
    const auto name = "vf_glm_proj_gate_up_b" + std::to_string(bits) + "_g" + std::to_string(group);
    return cached_kernel(name, [&] {
        return vf::metal_kernel(name, {"x", "gw", "gs", "gb", "uw", "us", "ub"}, {"out"},
            R"metal(
        const int out_row = int(threadgroup_position_in_grid.z) * 8 +
            int(simdgroup_index_in_threadgroup) * 4;
        const uint lane = thread_index_in_simdgroup;
        float gate[ROWS * 4];
        float up[ROWS * 4];
        vf_proj_pair_rows<T, K, ROWS, 4>(x, gw, gs, gb, uw, us, ub, out_row, lane, gate, up);
        if (lane == 0) {
          for (int i = 0; i < ROWS; i++) {
            for (int r = 0; r < 4; r++) {
              const float gv = float(T(gate[i * 4 + r]));
              const float uv = float(T(up[i * 4 + r]));
              const T g = T(gv > 10.0f ? 10.0f : gv);
              const T u = T(uv < -10.0f ? -10.0f : (uv > 10.0f ? 10.0f : uv));
              const T silu = T(float(g) * float(flash_sigmoid(g)));
              out[i * I + out_row + r] = T(float(silu) * float(u));
            }
          }
        }
)metal", qmv_header(bits, group) + flash_decode_moe::metal_header, true);
    });
}

// C3 unembed_out: per head h, y[h, i, n] = sum_k x[h, i, k] * W[h * 2N + N + n, k].
inline const KernelFunction& unembed_kernel(int bits, int group) {
    const auto name = "vf_glm_proj_mla_unembed_b" + std::to_string(bits) + "_g" + std::to_string(group);
    return cached_kernel(name, [&] {
        return vf::metal_kernel(name, {"x", "w", "s", "b"}, {"y"}, R"metal(
        const int z = int(threadgroup_position_in_grid.z);
        const int head = z / (N / 8);
        const int out_row = (z % (N / 8)) * 8 + int(simdgroup_index_in_threadgroup) * 4;
        const uint lane = thread_index_in_simdgroup;
        float result[ROWS * 4];
        vf_proj_rows<T, K, ROWS, 4>(x + head * ROWS * K, w, s, b, head * (2 * N) + N + out_row,
                                   lane, result);
        if (lane == 0) {
          for (int i = 0; i < ROWS; i++) {
            for (int r = 0; r < 4; r++) {
              y[(head * ROWS + i) * N + out_row + r] = static_cast<T>(result[i * 4 + r]);
            }
          }
        }
)metal", qmv_header(bits, group), true);
    });
}

// C3 embed_q: MLX qvm_impl per head and row, all rows of a head in one threadgroup.
// x [H, ROWS, K] with K = q_dim, weights W[h * 2K + k, n] quantized along n (N = rank).
inline const KernelFunction& embed_kernel(int bits, int group) {
    const auto name = "vf_glm_proj_mla_embed_b" + std::to_string(bits) + "_g" + std::to_string(group);
    return cached_kernel(name, [&] {
        const std::string header = "constant constexpr int BITS = " + std::to_string(bits) +
            ";\nconstant constexpr int GS = " + std::to_string(group) + ";\n" + R"metal(
template <int values_per_thread>
inline void vf_proj_qouter(const thread uint8_t* w, float x, float scale, float bias,
                          thread float* result) {
  if (BITS == 4) {
    float s[2] = {scale, scale / 16.0f};
    for (int i = 0; i < (values_per_thread / 2); i++) {
      result[2 * i] += x * (s[0] * (w[i] & 0x0f) + bias);
      result[2 * i + 1] += x * (s[1] * (w[i] & 0xf0) + bias);
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      result[i] += x * (scale * w[i] + bias);
    }
  }
}
)metal";
        return vf::metal_kernel(name, {"x", "w", "s", "b"}, {"y"}, R"metal(
        constexpr int pack_factor = 32 / BITS;
        constexpr int tn = 32 / pack_factor;
        constexpr int cols = tn * pack_factor;
        constexpr int out_vec_size_w = N / pack_factor;
        constexpr int out_vec_size_g = N / GS;
        typedef struct { uint32_t wi[tn]; } vec_w;
        const uint simd_lid = thread_index_in_simdgroup;
        const int head = int(threadgroup_position_in_grid.z);
        const int out_col = cols * (int(threadgroup_position_in_grid.y) * 2 +
                                    int(simdgroup_index_in_threadgroup));
        if (out_col >= N) {
          return;
        }
        const int first = head * (2 * K);
        const device uint32_t* ws = w + first * out_vec_size_w + out_col / pack_factor +
            int(simd_lid) * out_vec_size_w;
        const device T* sc = s + first * out_vec_size_g + out_col / GS + int(simd_lid) * out_vec_size_g;
        const device T* bs = b + first * out_vec_size_g + out_col / GS + int(simd_lid) * out_vec_size_g;
        const device T* xp = x + head * ROWS * K + int(simd_lid);
        float result[ROWS][cols];
        for (int i = 0; i < ROWS; i++) {
          for (int c = 0; c < cols; c++) {
            result[i][c] = 0;
          }
        }
        for (int k = 0; k < K; k += 32) {
          const float scale = *sc;
          const float bias = *bs;
          vec_w w_local = *((const device vec_w*)ws);
          for (int i = 0; i < ROWS; i++) {
            const float x_local = xp[i * K];
            vf_proj_qouter<cols>((thread uint8_t*)&w_local, x_local, scale, bias, result[i]);
          }
          xp += 32;
          sc += 32 * out_vec_size_g;
          bs += 32 * out_vec_size_g;
          ws += 32 * out_vec_size_w;
        }
        for (int i = 0; i < ROWS; i++) {
          for (int c = 0; c < cols; c++) {
            result[i][c] = simd_sum(result[i][c]);
          }
        }
        if (simd_lid == 0) {
          for (int i = 0; i < ROWS; i++) {
            for (int c = 0; c < cols; c++) {
              y[(head * ROWS + i) * N + out_col + c] = static_cast<T>(result[i][c]);
            }
          }
        }
)metal", header, true);
    });
}

// --- Dispatch ------------------------------------------------------------------

// Outputs of the first `active` projections (the rest stay unwritten and unused).
inline std::vector<Array> multi_qmv(const Array& x, std::span<const Projection> ps, int active) {
    const int rows = x.shape(0), k = x.shape(1), count = static_cast<int>(ps.size());
    std::vector<Array> inputs{x};
    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> dtypes;
    std::vector<std::pair<std::string, mx::fast::TemplateArg>> args{
        {"T", x.dtype()}, {"K", k}, {"ROWS", tile_rows(rows)}, {"TOTAL", rows}};
    const int row_tiles = rows > max_tile_rows ? 2 : 1;
    int tiles = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = ps[i];
        inputs.insert(inputs.end(), {p.weight, p.scales, p.biases});
        const int n = p.weight.shape(0);
        shapes.push_back({rows, n});
        dtypes.push_back(x.dtype());
        args.emplace_back("N" + std::to_string(i), n);
        if (i < active) {
            tiles += n / 8;
        }
    }
    const auto& kernel = multi_kernel(count, ps[0].quant.bits, ps[0].quant.group_size);
    ++counts.multi[rows];
    counts.multi_matrices += active;
    return kernel(inputs, shapes, dtypes, {32, 2 * row_tiles, tiles}, {32, 2, 1}, args, std::nullopt, false, {});
}

inline Array gate_up(const Array& x, const Projection& gate, const Projection& up) {
    const int rows = x.shape(0), n = gate.weight.shape(0);
    const auto& kernel = gate_up_kernel(gate.quant.bits, gate.quant.group_size);
    ++counts.gate_up[rows];
    return kernel({x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases},
                  {{rows, n}}, {x.dtype()}, {32, 2, n / 8}, {32, 2, 1},
                  {{"T", x.dtype()}, {"K", x.shape(1)}, {"I", n}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

// input [heads, rows, rank] -> [heads, rows, q_dim]. `p` is the whole packed kv_b_proj.
inline Array unembed(const Array& input, const Projection& p, int q_dim) {
    const int heads = input.shape(0), rows = input.shape(1), k = input.shape(2);
    const auto& kernel = unembed_kernel(p.quant.bits, p.quant.group_size);
    ++counts.unembed[rows];
    return kernel({input, p.weight, p.scales, p.biases}, {{heads, rows, q_dim}}, {input.dtype()},
                  {32, 2, heads * q_dim / 8}, {32, 2, 1},
                  {{"T", input.dtype()}, {"K", k}, {"N", q_dim}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

inline Array embed(const Array& input, const Projection& p, int rank) {
    const int heads = input.shape(0), rows = input.shape(1), k = input.shape(2);
    const auto& kernel = embed_kernel(p.quant.bits, p.quant.group_size);
    ++counts.embed[rows];
    return kernel({input, p.weight, p.scales, p.biases}, {{heads, rows, rank}}, {input.dtype()},
                  {32, 2 * (rank / 64), heads}, {32, 2, 1},
                  {{"T", input.dtype()}, {"K", k}, {"N", rank}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

// --- Probes --------------------------------------------------------------------

inline bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(a, bits), mx::view(b, bits)).item<bool>();
}

inline Array random_rows(mx::Shape shape, uint64_t seed) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 1.f, mx::random::key(seed)),
                      mx::bfloat16);
}

// One verdict per route key (kernel, shapes, rows), shared by all threads and layers.
inline std::mutex& status_mutex() {
    static std::mutex mutex;
    return mutex;
}
inline std::map<std::string, bool>& statuses() {
    static std::map<std::string, bool> map;
    return map;
}

// Runs `check()` (true when bitwise equal) once for `key` on a private GPU stream.
template<class Check>
bool qualified(const std::string& key, Check&& check) {
    {
        std::lock_guard lock(status_mutex());
        if (auto it = statuses().find(key); it != statuses().end()) {
            return it->second;
        }
    }
    bool ok = false;
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const mx::StreamContext scope(stream);
        ok = check();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM projection probe %s threw: %s\n", key.c_str(), error.what());
        ok = false;
    }
    ++counts.probes;
    if (!ok) {
        ++counts.probe_failures;
        std::fprintf(stderr, "vesperforge: GLM projection route %s differs from stock; keeping stock.\n",
                     key.c_str());
    }
    std::lock_guard lock(status_mutex());
    return statuses().emplace(key, ok).first->second;
}

inline std::string shape_key(std::span<const Projection> ps, int k, int rows) {
    std::string key = "k" + std::to_string(k) + "r" + std::to_string(rows) + "b" +
        std::to_string(ps[0].quant.bits) + "g" + std::to_string(ps[0].quant.group_size);
    for (const auto& p : ps) {
        key += "n" + std::to_string(p.weight.shape(0));
    }
    return key;
}

// Stock(x, i) -> the stock output of projection i for x.
template<class Stock>
bool multi_ready(std::span<const Projection> ps, int k, int rows, Stock&& stock) {
    if (!same_quant(ps)) {
        return false;
    }
    return qualified("multi:" + shape_key(ps, k, rows), [&] {
        const auto x = random_rows({rows, k}, 0x77313063u + k + rows);
        mx::eval(x);
        const auto out = multi_qmv(x, ps, static_cast<int>(ps.size()));
        --counts.multi[rows];
        counts.multi_matrices -= ps.size();
        for (size_t i = 0; i < ps.size(); ++i) {
            if (!same_bits(out[i], stock(x, static_cast<int>(i)))) {
                return false;
            }
        }
        return true;
    });
}

// Stock(x) -> the stock activated [rows, I].
template<class Stock>
bool gate_up_ready(const Projection& gate, const Projection& up, int k, int rows, Stock&& stock) {
    const std::array ps{gate, up};
    if (!gate_up_enabled() || !same_quant(ps) || gate.weight.shape() != up.weight.shape()) {
        return false;
    }
    return qualified("gate_up:" + shape_key(ps, k, rows), [&] {
        // Large activations exercise both clamps of the SwiGLU.
        const auto x = mx::astype(mx::multiply(random_rows({rows, k}, 0x77316775u + rows),
                                               Array(8.0f)), mx::bfloat16);
        mx::eval(x);
        const auto fused = gate_up(x, gate, up);
        --counts.gate_up[rows];
        return same_bits(fused, stock(x));
    });
}

// Stock(input, value) -> the stock head contraction. `value` selects unembed_out.
template<class Stock>
bool head_ready(const Projection& p, bool value, int heads, int rows, int q_dim, int rank,
                Stock&& stock) {
    if (!head_enabled(value) || mx::default_device() != mx::Device::gpu ||
        p.weight.shape(0) != heads * 2 * q_dim || p.scales.shape(1) * p.quant.group_size != rank ||
        q_dim % 8 != 0 || rank % 64 != 0 || q_dim % 32 != 0) {
        return false;
    }
    if (value && rank % 512 != 0) {
        return false;
    }
    const std::array ps{p};
    return qualified(std::string(value ? "unembed:" : "embed:") + shape_key(ps, rank, rows), [&] {
        const auto input = random_rows({heads, rows, value ? rank : q_dim}, 0x77316864u + rows + value);
        mx::eval(input);
        const auto fused = value ? unembed(input, p, q_dim) : embed(input, p, rank);
        --(value ? counts.unembed : counts.embed)[rows];
        return same_bits(fused, stock(input, value));
    });
}

} // namespace vf::glm_proj
