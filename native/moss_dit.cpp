#include "stream_sync.hpp"
#include "moss_dit.hpp"
#include "image_projection.hpp"
#include "metal_kernel.hpp"
#include "moss_norm_residual.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include <mlx/primitives.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace vf::moss {
namespace {

Array pack_attention_heads(const Array& a, mx::StreamOrDevice stream = {}) {
    return mx::transpose(mx::expand_dims(a, 0, stream), {0, 2, 1, 3}, stream);
}

constexpr int stock_hidden = 3072;
constexpr int stock_heads = 24;
constexpr int stock_dim = 128;
constexpr int stock_ffn = 8192;

Array interval(const Array& matrix, int first, int last) {
    return mx::slice(matrix, {0, first}, {matrix.shape(0), last});
}

Array rows(const Array& matrix, int begin, int end) {
    return mx::slice(matrix, {begin, 0}, {end, matrix.shape(1)});
}

// Set VESPERFORGE_MOSS_PIPE_STAGE=0 to disable 4-stage pipelined DiT evaluation and fall back to
// 7-block async flushing. Read dynamically so tests and callers can toggle it without restart.
bool dit_pipe_stage_enabled(bool async_blocks) {
    if (!async_blocks || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_PIPE_STAGE");
    return !(value && std::string_view(value) == "0");
}

void pipe_stage_step(std::vector<Array>* prev_roots, std::vector<Array> cur, DenoiseStats* stats) {
    if (!prev_roots) {
        return;
    }
    vf::async_eval(cur);
    if (stats) {
        ++stats->async_evals;
    }
    if (!prev_roots->empty()) {
        mx::eval(*prev_roots);
    }
    *prev_roots = std::move(cur);
}

struct ScopedCursorInvalidateOnThrow {
    DitStepCursor& cursor;
    Array empty_x{0.0f};
    bool committed = false;

    ~ScopedCursorInvalidateOnThrow() {
        if (!committed) {
            cursor.active = false;
            cursor.x = std::move(empty_x);
            cursor.pre_norm1.reset();
            cursor.mod.reset();
            cursor.pending_async = 0;
        }
    }
};

inline constexpr auto qk_norm_rope_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline float vf_rope_sub(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b - c * d;
}

inline float vf_rope_add(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b + c * d;
}
)metal";

inline constexpr auto qk_norm_rope_d128_source = R"metal(
#pragma clang fp reassociate(off)
const uint lid = thread_position_in_threadgroup.x;
const uint y_idx = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const bool is_k = y_idx >= uint(H);
const uint head = is_k ? (y_idx - uint(H)) : y_idx;
const size_t qkv_step = size_t(qkv_strides[1]);
const size_t qkv_base = size_t(row) * size_t(qkv_strides[0])
    + size_t(((is_k ? uint(H) : 0u) + head) * 128u) * qkv_step;
const uint base = lid * 4u;

float vals[4];
float sum = 0.0f;
if (qkv_step == 1u) {
    const device T* in_ptr = qkv + qkv_base + base;
    for (uint i = 0u; i < 4u; ++i) {
        const float v = float(in_ptr[i]);
        vals[i] = v;
        sum += v * v;
    }
} else {
    for (uint i = 0u; i < 4u; ++i) {
        const float v = float(qkv[qkv_base + size_t(base + i) * qkv_step]);
        vals[i] = v;
        sum += v * v;
    }
}
sum = simd_sum(sum);
const float inv = metal::precise::rsqrt(sum * (1.0f / 128.0f) + 1e-6f);

float normed[4];
if (is_k) {
    const size_t kw_step = size_t(k_w_strides[0]);
    for (uint i = 0u; i < 4u; ++i) {
        const float wv = float(k_w[size_t(base + i) * kw_step]);
        if constexpr (K_ROUND_T == 1) {
            normed[i] = float(T(vals[i] * inv) * T(wv));
        } else {
            normed[i] = (vals[i] * inv) * wv;
        }
    }
} else {
    const size_t qw_step = size_t(q_w_strides[0]);
    for (uint i = 0u; i < 4u; ++i) {
        const float wv = float(q_w[size_t(base + i) * qw_step]);
        if constexpr (Q_ROUND_T == 1) {
            normed[i] = float(T(vals[i] * inv) * T(wv));
        } else {
            normed[i] = (vals[i] * inv) * wv;
        }
    }
}

const uint rot_col = (lid & 15u) * 4u;
const size_t c_base = size_t(row) * size_t(cosine_strides[0]);
const size_t c_step = size_t(cosine_strides[2]);
const size_t s_base = size_t(row) * size_t(sine_strides[0]);
const size_t s_step = size_t(sine_strides[2]);
const size_t out_off = (size_t(row) * size_t(H) + size_t(head)) * 128u + size_t(base);
device T* dst = (is_k ? k_out : q_out) + out_off;

for (uint i = 0u; i < 4u; ++i) {
    const float self_f = normed[i];
    const float mate_f = simd_shuffle_xor(self_f, 16u);
    const float c = float(cosine[c_base + size_t(rot_col + i) * c_step]);
    const float s = float(sine[s_base + size_t(rot_col + i) * s_step]);
    dst[i] = T(lid < 16u ? vf_rope_sub(self_f, c, mate_f, s) : vf_rope_add(self_f, c, mate_f, s));
}
)metal";

bool fused_qk_rope_enabled() {
    // Select stock RMSNorm + RoPE with VESPERFORGE_MOSS_FUSED_QK_ROPE=0 for A/B runs.
    const char* value = std::getenv("VESPERFORGE_MOSS_FUSED_QK_ROPE");
    return !(value && std::string_view(value) == "0");
}

bool moss_qk_rope_vec4_enabled() {
    // Select scalar QK norm and RoPE kernel with VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4=0.
    const char* value = std::getenv("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4");
    return !(value && std::string_view(value) == "0");
}

bool moss_fused_situ_enabled() {
    // Select compiled SiTU with VESPERFORGE_MOSS_FUSED_SITU=0.
    const char* value = std::getenv("VESPERFORGE_MOSS_FUSED_SITU");
    return !(value && std::string_view(value) == "0");
}

bool moss_text_fused_situ_enabled() {
    // Select stock text projection SiTU with VESPERFORGE_MOSS_TEXT_FUSED_SITU=0.
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_TEXT_FUSED_SITU");
    return !(value && std::string_view(value) == "0");
}

std::atomic<uint64_t>& moss_text_situ_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

std::atomic<uint64_t>& moss_dit_situ_vec4_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

std::atomic<uint64_t>& moss_qk_norm_rope_vec4_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline constexpr auto qk_norm_rope_d128_vec4_source = R"metal(
#pragma clang fp reassociate(off)
const uint lid = thread_position_in_threadgroup.x;
const uint y_idx = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const bool is_k = y_idx >= uint(H);
const uint head = is_k ? (y_idx - uint(H)) : y_idx;
const size_t qkv_base = size_t(row) * size_t(3 * H * 128)
    + size_t(((is_k ? uint(H) : 0u) + head) * 128u);
const uint base = lid * 4u;

const float4 vv = float4(*(const device packed_vec<T, 4>*)(qkv + qkv_base + base));
float sum = 0.0f;
sum += vv.x * vv.x;
sum += vv.y * vv.y;
sum += vv.z * vv.z;
sum += vv.w * vv.w;
sum = simd_sum(sum);
const float inv = metal::precise::rsqrt(sum / 128.0f + 1e-6f);

const float4 wv = is_k
    ? float4(*(const device packed_vec<KW_T, 4>*)(k_w + base))
    : float4(*(const device packed_vec<QW_T, 4>*)(q_w + base));
const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
const float w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
float normed[4];
if (is_k) {
    for (uint i = 0u; i < 4u; ++i) {
        if constexpr (K_ROUND_T == 1) {
            normed[i] = float(T(w_arr[i]) * T(v_arr[i] * inv));
        } else {
            normed[i] = w_arr[i] * (v_arr[i] * inv);
        }
    }
} else {
    for (uint i = 0u; i < 4u; ++i) {
        if constexpr (Q_ROUND_T == 1) {
            normed[i] = float(T(w_arr[i]) * T(v_arr[i] * inv));
        } else {
            normed[i] = w_arr[i] * (v_arr[i] * inv);
        }
    }
}

const uint rot_col = (lid & 15u) * 4u;
#ifdef VF_MOSS_PAIR
const device int* pair_params = params;
const uint length = uint(pair_params[0]);
const bool negative = row >= length;
const uint origin = negative ? length : 0u;
const size_t cs_off = size_t(row - origin) * 64u + size_t(rot_col);
const device float* cosine = negative ? cos_neg : cos_pos;
const device float* sine = negative ? sin_neg : sin_pos;
#else
const size_t cs_off = size_t(row) * 64u + size_t(rot_col);
#endif
const float4 cv = float4(*(const device packed_float4*)(cosine + cs_off));
const float4 sv = float4(*(const device packed_float4*)(sine + cs_off));
const float c_arr[4] = {cv.x, cv.y, cv.z, cv.w};
const float s_arr[4] = {sv.x, sv.y, sv.z, sv.w};

T res[4];
for (uint i = 0u; i < 4u; ++i) {
    const float self_f = normed[i];
    const float mate_f = simd_shuffle_xor(self_f, 16u);
    res[i] = T(lid < 16u ? vf_rope_sub(self_f, c_arr[i], mate_f, s_arr[i])
                         : vf_rope_add(self_f, c_arr[i], mate_f, s_arr[i]));
}
#ifdef VF_MOSS_PAIR
const size_t out_row = size_t(origin) * size_t(H) + size_t(head) * size_t(length)
    + size_t(row - origin);
#else
const size_t out_row = OUT_BHLD ? size_t(head) * size_t(params[0]) + size_t(row)
                                : size_t(row) * size_t(H) + size_t(head);
#endif
const size_t out_off = out_row * 128u + size_t(base);
*(device packed_vec<T, 4>*)((is_k ? k_out : q_out) + out_off) =
    packed_vec<T, 4>(res[0], res[1], res[2], res[3]);
)metal";

bool qk_norm_rope_supported(
    const Array& qkv,
    const Array& q_w,
    const Array& k_w,
    const DitConfig& cfg,
    bool round_norm) {
    if (cfg.head_dim != 128) {
        return false;
    }
    const auto supported_dtype = [](mx::Dtype dtype) { return dtype == mx::float32 || dtype == mx::bfloat16; };
    if (qkv.dtype() == mx::bfloat16 && round_norm) {
        return q_w.dtype() == mx::bfloat16 && k_w.dtype() == mx::bfloat16;
    }
    return supported_dtype(qkv.dtype()) && supported_dtype(q_w.dtype()) && supported_dtype(k_w.dtype());
}

std::pair<Array, Array> qk_norm_rope_d128_pair_vec4(
    const Array& qkv, const Array& q_w, const Array& k_w,
    const Array& cos_pos, const Array& sin_pos, const Array& cos_neg, const Array& sin_neg,
    const DitConfig& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_moss_qk_norm_rope_d128_pair_vec4",
        {"qkv", "q_w", "k_w", "cos_pos", "sin_pos", "cos_neg", "sin_neg", "params"},
        {"q_out", "k_out"}, qk_norm_rope_d128_vec4_source,
        std::string(qk_norm_rope_header) + "\n#define VF_MOSS_PAIR 1\n", true);
    const int split = cos_pos.shape(0);
    const mx::Shape shape{2, cfg.heads, split, cfg.head_dim};
    const Array params({split, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    moss_qk_norm_rope_vec4_counter().fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel(
        {qkv, q_w, k_w, cos_pos, sin_pos, cos_neg, sin_neg, params}, {shape, shape},
        {qkv.dtype(), qkv.dtype()}, {32, 2 * cfg.heads, qkv.shape(0)}, {32, 1, 1},
        {{"T", qkv.dtype()}, {"H", cfg.heads}, {"QW_T", q_w.dtype()}, {"KW_T", k_w.dtype()},
         {"Q_ROUND_T", 0}, {"K_ROUND_T", 0}},
        std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1])};
}

Array packed_sdpa(const Array& q, const Array& k, const Array& v, float scale,
                  mx::StreamOrDevice stream = {}) {
    return mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "", {}, {}, false, stream);
}

Array flatten_sdpa(const Array& y, mx::StreamOrDevice stream = {}) {
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}, stream),
                       {y.shape(0) * y.shape(2), y.shape(1) * y.shape(3)}, stream);
}

bool batched_sdpa_qualified() {
    static const bool qualified = [] {
        const auto stream = vf::new_stream(mx::Device::gpu);
        struct StreamDrainGuard {
            mx::Stream stream;
            ~StreamDrainGuard() {
                try { mx::synchronize(stream); } catch (...) {}
            }
        } drain{stream};
        try {
            for (const int n : {1, 33}) {
                const auto random = [&](const mx::Shape& shape, uint32_t seed) {
                    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 1.f,
                                      mx::random::key(seed), stream), mx::bfloat16, stream);
                };
                const auto q = random({2, stock_heads, n, stock_dim}, 152);
                const auto k = random(q.shape(), 153);
                const auto qkv = random({2 * n, 3 * stock_hidden}, 154);
                const auto values = mx::slice(qkv, {0, 2 * stock_hidden}, {2 * n, 3 * stock_hidden}, stream);
                const auto v = mx::transpose(mx::reshape(values, {2, n, stock_heads, stock_dim}, stream),
                                             {0, 2, 1, 3}, stream);
                const float scale = 1.f / std::sqrt(float(stock_dim));
                const auto y = packed_sdpa(q, k, v, scale, stream);
                const auto flat = mx::contiguous(flatten_sdpa(y, stream), false, stream);
                const auto single = [&](int branch) {
                    const auto view = [&](const Array& a) {
                        return mx::slice(a, {branch, 0, 0, 0},
                                         {branch + 1, stock_heads, n, stock_dim}, stream);
                    };
                    return flatten_sdpa(packed_sdpa(view(q), view(k), view(v), scale, stream), stream);
                };
                const auto reference = mx::concatenate({single(0), single(1)}, 0, stream);
                mx::eval(y, flat, reference);
                if (flat.data<uint16_t>() != y.data<uint16_t>() ||
                    std::memcmp(flat.data<uint16_t>(), reference.data<uint16_t>(), flat.nbytes()) != 0) {
                    return false;
                }
            }
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return qualified;
}

Array rotate(const Array& x, const Array& cosine, const Array& sine, const DitConfig& cfg) {
    const int n = x.shape(0);
    const int half = cfg.head_dim / 2;
    const auto re = mx::astype(mx::slice(x, {0, 0, 0}, {n, cfg.heads, half}), mx::float32);
    const auto im = mx::astype(mx::slice(x, {0, 0, half}, {n, cfg.heads, cfg.head_dim}), mx::float32);
    return mx::astype(mx::concatenate({re * cosine - im * sine, im * cosine + re * sine}, -1), x.dtype());
}

Array self_attention(const Weights& w, const Array& qkv, const std::string& name,
                     const Array& cos, const Array& sin, const DitConfig& cfg,
                     bool bf16_fused = false) {
    const int n = qkv.shape(0);
    const int h = cfg.hidden;
    const auto v = mx::reshape(interval(qkv, 2 * h, 3 * h), {n, cfg.heads, cfg.head_dim});
    const auto& q_w = w.get(name + ".q_norm.weight");
    const auto& k_w = w.get(name + ".k_norm.weight");
    Array q_rot(0.0f), k_rot(0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    if (fused_qk_rope_enabled() && mx::default_device() == mx::Device::gpu
        && qk_norm_rope_supported(qkv, q_w, k_w, cfg, !bf16_fused)) {
        auto [qf, kf] = qk_norm_rope_fused(qkv, q_w, k_w, cos, sin, cfg, {}, !bf16_fused, true);
        const auto y = mx::fast::scaled_dot_product_attention(
            qf, kf, pack_attention_heads(v), scale, -1, "");
        return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {n, h});
    }
    const auto q = mx::reshape(interval(qkv, 0, h), {n, cfg.heads, cfg.head_dim});
    const auto k = mx::reshape(interval(qkv, h, 2 * h), q.shape());
    if (bf16_fused) {
        const auto norm_rotate = [&](const Array& x, const Array& weight) {
            const auto normed = mx::fast::rms_norm(mx::astype(x, mx::float32),
                                                   mx::astype(weight, mx::float32), 1e-6f);
            return mx::astype(rotate(normed, cos, sin, cfg), mx::bfloat16);
        };
        q_rot = norm_rotate(q, q_w);
        k_rot = norm_rotate(k, k_w);
    } else {
        q_rot = rotate(rms(w, q, name + ".q_norm"), cos, sin, cfg);
        k_rot = rotate(rms(w, k, name + ".k_norm"), cos, sin, cfg);
    }
    return attention_heads(q_rot, k_rot, v, scale);
}

Array situ(const Array& x, const Array& gate) {
    return (4.0f * mx::tanh(gate / 4.0f) * mx::sigmoid(gate)) * (25.0f * mx::tanh(x / 25.0f));
}

Array packed_situ_width(const Array& packed, int ffn) {
    return situ(interval(packed, 0, ffn), interval(packed, ffn, 2 * ffn));
}

} // namespace

uint64_t moss_dit_situ_vec4_dispatch_count() {
    return moss_dit_situ_vec4_counter().load(std::memory_order_relaxed);
}

uint64_t moss_qk_norm_rope_vec4_dispatch_count() {
    return moss_qk_norm_rope_vec4_counter().load(std::memory_order_relaxed);
}

uint64_t moss_text_situ_count() {
    return moss_text_situ_counter().load(std::memory_order_relaxed);
}

Array text_situ(const Array& up, const Array& gate) {
    if (moss_text_fused_situ_enabled() && up.shape() == gate.shape() && up.dtype() == gate.dtype() &&
        (up.dtype() == mx::float32 || up.dtype() == mx::bfloat16)) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{situ(inputs[0], inputs[1])};
        }, true);
        moss_text_situ_counter().fetch_add(1, std::memory_order_relaxed);
        return compiled({up, gate})[0];
    }
    return situ(up, gate);
}

constexpr auto situ_header = R"metal(
            inline float vf_moss_sigmoid_f32(float x) {
                const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                return (x < 0.0f) ? y : 1.0f - y;
            }
            inline float vf_moss_situ_elem(float x, float g) {
                #pragma clang fp contract(off)
                const float tg = metal::precise::tanh(g / 4.0f);
                const float sg = vf_moss_sigmoid_f32(g);
                const float tx = metal::precise::tanh(x / 25.0f);
                return ((4.0f * tg) * sg) * (25.0f * tx);
            }
            )metal";

bool packed_situ_kernel_enabled(const Array& packed, const DitConfig& cfg, const DenoiseOptions& options) {
    const auto dtype = packed.dtype();
    return options.compiled_situ && cfg.ffn == stock_ffn && moss_fused_situ_enabled()
        && (dtype == mx::float32 || dtype == mx::bfloat16)
        && mx::default_device() == mx::Device::gpu
        && packed.ndim() == 2 && packed.shape(0) > 0 && packed.shape(1) == 2 * cfg.ffn
        && is_known_row_contiguous(packed);
}

bool moss_w8a8_enabled() {
    const auto* env = std::getenv("VESPERFORGE_MOSS_FUSED_W8A8");
    return !env || std::string_view(env) != "0";
}

std::optional<image_proj::RotatedQuantActivation> dit_situ_w8a8(
    const Array& packed, const DitConfig& cfg, const DenoiseOptions& options) {
    // Set VESPERFORGE_MOSS_FUSED_W8A8=0 to materialize activations before rotation.
    if (!moss_w8a8_enabled() || !packed_situ_kernel_enabled(packed, cfg, options)) {
        return std::nullopt;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_moss_packed_situ_h256_quant", {"packed", "params"}, {"out_q", "out_scale"},
        R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const int groups = params[0];
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(groups) * 256ul;

    threadgroup float tg_max[32];
    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
            float h[8];
            const size_t base = row_base + off0;
            const size_t gate = base + size_t(groups) * 256ul;
            #pragma clang loop unroll(full)
            for (int chunk = 0; chunk < 2; ++chunk) {
                const size_t offset = size_t(chunk) * 4ul;
                const auto xv = *(const device packed_vec<T, 4>*)(packed + base + offset);
                const auto gv = *(const device packed_vec<T, 4>*)(packed + gate + offset);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    h[4 * chunk + i] = float(T(vf_moss_situ_elem(float(xv[i]), float(gv[i]))));
                }
            }

            vf_moss_h256_sg_nr8(h, local_nonfinite, local_amax);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                saved[it][i] = h[i];
            }
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < SG_COUNT; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    auto q_byte = [&](float v) -> int8_t {
        const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
        return int8_t(int(qf));
    };

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
            *reinterpret_cast<device packed_char4*>(out_q + off0) = packed_char4(
                q_byte(saved[it][0]), q_byte(saved[it][1]),
                q_byte(saved[it][2]), q_byte(saved[it][3]));
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) = packed_char4(
                q_byte(saved[it][4]), q_byte(saved[it][5]),
                q_byte(saved[it][6]), q_byte(saved[it][7]));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal",
        std::string(norm_residual::moss_h256_header) + situ_header,
        true);
    const int rows = packed.shape(0);
    const Array params({32, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    auto out = kernel({packed, params}, {{rows, stock_ffn}, {rows, 1}},
        {mx::int8, mx::float32}, {512, rows, 1}, {512, 1, 1},
        {{"T", packed.dtype()}, {"SG_COUNT", 16}, {"ITERS", 2}},
        std::nullopt, false, {});
    image_proj::RotatedQuantActivation qx;
    qx.x_q = std::move(out[0]);
    qx.x_scale = std::move(out[1]);
    return qx;
}

Array dit_situ(const Array& packed, const DitConfig& cfg, const DenoiseOptions& options, DenoiseStats* stats) {
    const auto dtype = packed.dtype();
    if (stats) {
        stats->fp32_inputs += dtype == mx::float32;
        stats->bf16_inputs += dtype == mx::bfloat16;
    }
    if (packed_situ_kernel_enabled(packed, cfg, options)) {
        static const auto k_situ = vf::metal_kernel(
            "vf_moss_dit_situ_vec4",
            {"packed", "params"},
            {"out"},
            R"metal(
            const uint col4 = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const uint vecs = uint(FFN / 4);
            if (col4 >= vecs || row >= uint(params[0])) return;
            const size_t row_base = size_t(row) * size_t(2 * FFN);
            const size_t col = size_t(col4) * 4u;
            const float4 xv = float4(*(const device packed_vec<T, 4>*)(packed + row_base + col));
            const float4 gv = float4(*(const device packed_vec<T, 4>*)(packed + row_base + size_t(FFN) + col));
            const float4 ov(
                vf_moss_situ_elem(xv.x, gv.x),
                vf_moss_situ_elem(xv.y, gv.y),
                vf_moss_situ_elem(xv.z, gv.z),
                vf_moss_situ_elem(xv.w, gv.w));
            *(device packed_vec<T, 4>*)(out + size_t(row) * size_t(FFN) + col) =
                packed_vec<T, 4>(T(ov.x), T(ov.y), T(ov.z), T(ov.w));
            )metal",
            situ_header,
            true);
        const int n = packed.shape(0);
        moss_dit_situ_vec4_counter().fetch_add(1, std::memory_order_relaxed);
        const Array params({n, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
        return k_situ(
            {packed, params},
            {{n, cfg.ffn}},
            {dtype},
            {cfg.ffn / 4, n, 1},
            {256, 1, 1},
            {{"T", dtype}, {"FFN", cfg.ffn}},
            std::nullopt,
            false,
            {})[0];
    }
    if (options.compiled_situ && cfg.ffn == stock_ffn
        && (dtype == mx::float32 || dtype == mx::bfloat16)
        && mx::default_device() == mx::Device::gpu) {
        // Preserve FP32 from the native text conditioning.
        static const auto compiled = [] {
            const auto* timing = std::getenv("VESPERFORGE_MOSS_TIMING");
            if (timing && std::string_view(timing) == "1") {
                std::fprintf(stderr, "moss_route compiled_situ=float32_math\n");
            }
            return mx::compile(+[](const std::vector<Array>& inputs) {
                const auto& first = inputs[0];
                const auto x = mx::astype(first, mx::float32);
                const auto activated = inputs.size() == 2
                    ? situ(x, mx::astype(inputs[1], mx::float32))
                    : packed_situ_width(x, stock_ffn);
                return std::vector<Array>{mx::astype(activated, first.dtype())};
            });
        }();
        // Slice BF16 first so the compiled activation casts the two views as it reads them.
        auto output = dtype == mx::bfloat16
            ? compiled({interval(packed, 0, stock_ffn), interval(packed, stock_ffn, 2 * stock_ffn)})[0]
            : compiled({packed})[0];
        if (stats && output.has_primitive()
            && dynamic_cast<const mx::Compiled*>(&output.primitive())
            && output.primitive().stream().device == mx::Device::gpu) {
            ++stats->compiled_gpu_outputs;
        }
        return output;
    }
    const Array x32 = dtype != mx::float32
        ? mx::astype(packed, mx::float32)
        : packed;
    const Array activated = packed_situ_width(x32, cfg.ffn);
    return mx::astype(activated, dtype);
}

namespace {

Array detach_gain(const Weights& w, const Array& x, const std::string& name,
                  const Array& shift, const Array& scale, const DenoiseOptions& options) {
    const auto& weight = w.get(name + ".weight");
    if (options.compiled_residual && x.dtype() == mx::float32
        && shift.dtype() == mx::float32 && scale.dtype() == mx::float32
        && mx::default_device() == mx::Device::gpu) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            // Comfy folds the learned norm scale into the conditioning scale.
            const auto gain = inputs[1] * (1.0f + mx::squeeze(inputs[3], 0));
            return std::vector<Array>{mx::fast::rms_norm(inputs[0], gain, 1e-6f) + inputs[2]};
        });
        return compiled({x, weight, shift, scale})[0];
    }
    // Comfy folds the learned norm scale into the conditioning scale.
    return mx::fast::rms_norm(x, weight * (1.0f + mx::squeeze(scale, 0)), 1e-6f) + shift;
}

Array gated_residual(const Array& x, const Array& gate, const Array& proj,
                     const DenoiseOptions& options) {
    if (options.compiled_residual && x.dtype() == mx::float32
        && gate.dtype() == mx::float32 && (proj.dtype() == mx::float32 || proj.dtype() == mx::bfloat16)
        && mx::default_device() == mx::Device::gpu) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] + inputs[1] * mx::astype(inputs[2], mx::float32)};
        });
        return compiled({x, gate, proj})[0];
    }
    return x + gate * proj;
}

std::pair<Array, Array> rope(int height, int width, int text, const DitConfig& cfg) {
    const auto pixels = height * width;
    const int count = pixels + text;
    const int half = cfg.head_dim / 2;
    const int axis_dim = std::max(1, half / 4);
    std::vector<float> angles(count * half);
    for (int row = 0; row < count; ++row) {
        const bool image = row < pixels;
        const float position[] = {
            0.0f,
            image ? static_cast<float>(text) : static_cast<float>(row - pixels),
            image ? row / width - (height - 1) / 2.0f : 0.0f,
            image ? row % width - (width - 1) / 2.0f : 0.0f};
        for (int j = 0; j < half; ++j) {
            const int axis = std::min(3, j / axis_dim);
            angles[row * half + j] = position[axis]
                * std::pow(10000.0f, -static_cast<float>(j % axis_dim) / static_cast<float>(axis_dim));
        }
    }
    const Array theta(angles.data(), {count, 1, half});
    return {mx::cos(theta), mx::sin(theta)};
}

Array dit_linear(const Weights& w, const Array& x, const std::string& prefix) {
    if (vf::image_proj::is_int8_convrot_layer(w, prefix)) {
        return vf::image_proj::linear_auto(x, w, prefix);
    }
    return linear(w, x, prefix);
}

bool is_moss_u8_metadata_key(std::string_view name) {
    return name.ends_with(".comfy_quant") || name.ends_with(".comfy_attention.config");
}

void validate_and_prepare_dit_weights(Weights& w) {
    for (const auto& [name, tensor] : w.tensors) {
        if (tensor.dtype() == mx::uint8 && !is_moss_u8_metadata_key(name)) {
            throw std::runtime_error(
                "Unsupported uint8 MOSS DiT tensor " + name
                + " (only .comfy_quant or .comfy_attention.config metadata may be uint8)");
        }
    }
    vf::image_proj::prepare_convrot_weights(w);
}

Array text_projection(const Weights& w, const Array& encoded, const Array& cos, const Array& sin,
                      const DitConfig& cfg) {
    auto x = dit_linear(w, encoded, "text_embedder.proj");
    for (int i = 0; i < 2; ++i) {
        const auto name = "text_embedder.blocks." + std::to_string(i);
        if (!w.has(name + ".qkv.weight")) {
            break;
        }
        const auto qkv = dit_linear(w, rms(w, x, name + ".norm1"), name + ".qkv");
        x = x + dit_linear(w, self_attention(w, qkv, name, cos, sin, cfg), name + ".proj");
        const auto y = rms(w, x, name + ".norm2");
        const auto up_key = name + ".ffn_up";
        const auto gate_key = name + ".ffn_gate";
        std::optional<vf::image_proj::RotatedQuantActivation> y_qx;
        if (vf::image_proj::is_int8_convrot_layer(w, up_key)
            && vf::image_proj::is_int8_convrot_layer(w, gate_key)) {
            y_qx = vf::image_proj::rotate_quantize_h256(y);
        }
        const auto ffn_up = y_qx
            ? vf::image_proj::linear_auto_shared(y, &*y_qx, w, up_key)
            : dit_linear(w, y, up_key);
        const auto ffn_gate = y_qx
            ? vf::image_proj::linear_auto_shared(y, &*y_qx, w, gate_key)
            : dit_linear(w, y, gate_key);
        x = x + dit_linear(w, text_situ(ffn_up, ffn_gate), name + ".ffn_down");
    }
    return x;
}

Modulation compute_modulation(const Weights& w, float sigma, mx::Dtype dtype, const DitConfig& cfg) {
    const int time_half = cfg.time_in_dim / 2;
    const auto phases = (1000.0f * sigma)
        * mx::exp(mx::arange(time_half, mx::float32) * (-std::log(10000.0f) / static_cast<float>(time_half)));
    const auto encoding = mx::astype(
        mx::reshape(mx::concatenate({mx::cos(phases), mx::sin(phases)}), {1, cfg.time_in_dim}),
        dtype);
    auto time = dit_linear(w, silu(dit_linear(w, encoding, "time_embedding.0")), "time_embedding.2");
    const auto mod = dit_linear(w, time, "shared_block_modulation");
    const auto part = [&](int i) { return interval(mod, i * cfg.hidden, (i + 1) * cfg.hidden); };
    return {std::move(time), part(0), part(1), part(2), part(3), part(4), part(5)};
}

Array image_projection(const Weights& w, const Array& latent, int pixels, mx::Dtype dtype, const DitConfig& cfg) {
    const auto x0 = mx::astype(latent, dtype);
    return dit_linear(w, mx::reshape(x0, {pixels, cfg.latent_channels}), "video_embedder");
}

Array block_projection(const Weights& w, const Array& x, const std::string& name,
                       ProjectionMode mode, DenoiseStats* stats,
                       const image_proj::RotatedQuantActivation* w8a8 = nullptr) {
    if (vf::image_proj::is_int8_convrot_layer(w, name)) {
        const mx::Dtype out_dtype =
            (mode == ProjectionMode::bf16_fused) ? mx::bfloat16 : x.dtype();
        if (mode == ProjectionMode::bf16_fused && stats) {
            ++stats->bf16_projections;
        }
        if (w8a8 != nullptr) {
            return vf::image_proj::linear_w8a8(*w8a8, w, name, out_dtype);
        }
        const auto qx = vf::image_proj::rotate_quantize_h256(x);
        return vf::image_proj::linear_w8a8(qx, w, name, out_dtype);
    }
    if (mode == ProjectionMode::fp32) {
        return linear(w, x, name);
    }
    if (mode == ProjectionMode::bf16_fused) {
        const auto y = w.linear(mx::astype(x, mx::bfloat16), name);
        if (stats) {
            ++stats->bf16_projections;
        }
        const auto bias = name + ".bias";
        return w.has(bias) ? y + mx::astype(w.get(bias), mx::bfloat16) : y;
    }
    if (x.dtype() != mx::float32) {
        throw std::runtime_error("Mixed-precision MOSS expects an FP32 projection boundary");
    }
    const auto projected = w.linear(mx::astype(x, mx::bfloat16), name);
    if (projected.dtype() != mx::bfloat16) {
        throw std::runtime_error("MOSS block projection did not use BF16 operands");
    }
    const auto output = mx::astype(projected, mx::float32);
    if (stats) {
        ++stats->bf16_projections;
    }
    const auto bias = name + ".bias";
    return w.has(bias) ? output + mx::astype(w.get(bias), mx::float32) : output;
}

void append_norm_roots(std::vector<Array>& roots, const DitNormInput& norm) {
    if (norm.w8a8) {
        roots.push_back(norm.w8a8->x_q);
        roots.push_back(norm.w8a8->x_scale);
    } else {
        roots.push_back(norm.original);
    }
}

template <typename Attend>
std::pair<Array, std::optional<DitNormInput>> block(
    const Weights& w, const DitConfig& cfg, Array x, int layer, const Modulation& m,
    const DenoiseOptions& options, DenoiseStats* stats, ProjectionMode projection_mode,
    Attend attend, std::optional<DitNormInput> pre_norm1 = std::nullopt,
    const std::string* next_norm1 = nullptr,
    std::vector<Array>* pipe_prev = nullptr,
    const bool* next_qkv_convrot_override = nullptr) {
    const auto name = "layers." + std::to_string(layer);
    const auto norm_dtype = projection_mode == ProjectionMode::bf16_fused ? mx::bfloat16 : mx::float32;
    const auto project = [&](const Array& input, const char* suffix,
                             const image_proj::RotatedQuantActivation* w8a8 = nullptr) {
        return block_projection(w, input, name + suffix, projection_mode, stats, w8a8);
    };

    const bool fuse_w8a8 = moss_w8a8_enabled();

    // Stage 0: norm1, QKV projection, and self-attention.
    std::optional<image_proj::RotatedQuantActivation> o_w8a8;
    Array attn_out = [&] {
        const auto a = pre_norm1
            ? std::move(pre_norm1->original)
            : detach_gain(w, x, name + ".norm1", m.shift1, m.scale1, options);
        const auto* a_w8a8 = pre_norm1 && pre_norm1->w8a8 ? &*pre_norm1->w8a8 : nullptr;
        const auto qkv = project(a, ".proj.qkv", a_w8a8);
        auto attention = attend(qkv, name);
        if constexpr (std::is_same_v<decltype(attention), std::pair<Array, std::optional<Array>>>) {
            auto& [pos, neg] = attention;
            if (!neg) {
                return pos;
            }
            // Set VESPERFORGE_MOSS_FUSED_PAIR_H256=0 to materialize the paired attention output.
            const auto* pair_env = std::getenv("VESPERFORGE_MOSS_FUSED_PAIR_H256");
            const auto* rot_env = std::getenv("VESPERFORGE_ROTATE_QUANT_H256_SG_NR8");
            if (fuse_w8a8 && mx::default_device() == mx::Device::gpu &&
                (!pair_env || std::string_view(pair_env) != "0") &&
                (!rot_env || std::string_view(rot_env) != "0") &&
                image_proj::is_int8_convrot_layer(w, name + ".proj.o")) {
                o_w8a8 = norm_residual::rotate_quantize_h256_pair(pos, *neg);
                if (o_w8a8) {
                    return Array(0.0f, pos.dtype());
                }
            }
            return mx::concatenate({pos, *neg}, 0);
        } else {
            return attention;
        }
    }();
    pre_norm1.reset();
    if (pipe_prev) {
        if (o_w8a8) {
            pipe_stage_step(pipe_prev, {o_w8a8->x_q, o_w8a8->x_scale}, stats);
        } else {
            pipe_stage_step(pipe_prev, {attn_out}, stats);
        }
    }

    // Stage 1: attention output projection, residual add, and norm2.
    Array y(0.0f), b(0.0f);
    std::optional<image_proj::RotatedQuantActivation> b_w8a8;
    {
        const auto attn_proj = project(attn_out, ".proj.o",
                                       o_w8a8 ? &*o_w8a8 : nullptr);
        o_w8a8.reset();
        attn_out = Array(0.0f);
        const auto& norm2_w = w.get(name + ".norm2.weight");
        if (norm_residual::enabled(options.compiled_residual, x, m.gate1, attn_proj,
                                   norm2_w, m.shift2, m.scale2)) {
            if (fuse_w8a8 && image_proj::is_int8_convrot_layer(w, name + ".proj.ffn_up_gate")) {
                auto [residual, quantized] = norm_residual::apply_w8a8(x, m.gate1, attn_proj,
                    norm2_w, m.shift2, m.scale2, norm_residual::probe_result().selected_fma, norm_dtype);
                y = std::move(residual);
                b = Array(0.0f, norm_dtype);
                b_w8a8 = std::move(quantized);
            } else {
                auto fused = norm_residual::apply(
                    x, m.gate1, attn_proj, norm2_w, m.shift2, m.scale2, norm_dtype);
                y = std::move(fused.y);
                b = std::move(fused.b);
            }
        } else {
            y = gated_residual(x, m.gate1, attn_proj, options);
            b = detach_gain(w, y, name + ".norm2", m.shift2, m.scale2, options);
        }
        x = Array(0.0f);
    }
    if (pipe_prev) {
        std::vector<Array> roots{y};
        if (b_w8a8) {
            roots.push_back(b_w8a8->x_q);
            roots.push_back(b_w8a8->x_scale);
        } else {
            roots.push_back(b);
        }
        pipe_stage_step(pipe_prev, std::move(roots), stats);
    }

    // Stage 2: FFN up-gate projection and SiTu activation.
    const auto down = name + ".proj.ffn_down";
    std::optional<image_proj::RotatedQuantActivation> s_w8a8;
    Array s_out(0.0f);
    {
        const auto h = project(b, ".proj.ffn_up_gate", b_w8a8 ? &*b_w8a8 : nullptr);
        b = Array(0.0f);
        b_w8a8.reset();
        if (fuse_w8a8 && image_proj::is_int8_convrot_layer(w, down)) {
            s_w8a8 = dit_situ_w8a8(h, cfg, options);
        }
        if (s_w8a8) {
            if (stats) {
                stats->fp32_inputs += h.dtype() == mx::float32;
                stats->bf16_inputs += h.dtype() == mx::bfloat16;
            }
            s_out = Array(0.0f, h.dtype());
        } else {
            s_out = dit_situ(h, cfg, options, stats);
        }
    }
    if (pipe_prev) {
        std::vector<Array> roots;
        if (s_w8a8) {
            roots = {s_w8a8->x_q, s_w8a8->x_scale};
        } else {
            roots.push_back(s_out);
        }
        pipe_stage_step(pipe_prev, std::move(roots), stats);
    }

    // Stage 3: FFN down projection, residual add, and next block norm1.
    Array x_next(0.0f);
    std::optional<DitNormInput> next_a;
    {
        const auto ffn_proj = project(s_out, ".proj.ffn_down", s_w8a8 ? &*s_w8a8 : nullptr);
        s_out = Array(0.0f);
        s_w8a8.reset();
        bool fused_next = false;
        if (next_norm1) {
            const auto& next_w = w.get(*next_norm1);
            if (norm_residual::enabled(options.compiled_residual, y, m.gate2, ffn_proj,
                                       next_w, m.shift1, m.scale1)) {
                const bool next_qkv_convrot = next_qkv_convrot_override != nullptr
                    ? *next_qkv_convrot_override
                    : image_proj::is_int8_convrot_layer(
                          w, "layers." + std::to_string(layer + 1) + ".proj.qkv");
                if (fuse_w8a8 && next_qkv_convrot) {
                    auto [residual, quantized] = norm_residual::apply_w8a8(y, m.gate2, ffn_proj,
                        next_w, m.shift1, m.scale1, norm_residual::probe_result().selected_fma, norm_dtype);
                    x_next = std::move(residual);
                    next_a = DitNormInput{Array(0.0f, norm_dtype), std::move(quantized)};
                } else {
                    auto fused = norm_residual::apply(
                        y, m.gate2, ffn_proj, next_w, m.shift1, m.scale1, norm_dtype);
                    x_next = std::move(fused.y);
                    next_a = DitNormInput{std::move(fused.b), std::nullopt};
                }
                fused_next = true;
            }
        }
        if (!fused_next) {
            x_next = gated_residual(y, m.gate2, ffn_proj, options);
        }
        y = Array(0.0f);
    }
    if (pipe_prev) {
        std::vector<Array> roots{x_next};
        if (next_a) {
            append_norm_roots(roots, *next_a);
        }
        pipe_stage_step(pipe_prev, std::move(roots), stats);
    }
    return {std::move(x_next), std::move(next_a)};
}

Array output_projection(const Weights& w, const DitConfig& cfg, const Array& image, const Modulation& m,
                        const DenoiseOptions& options) {
    const auto out_mod = dit_linear(w, m.time, "video_head_modulation");
    const auto out = detach_gain(w, image, "final_norm_video",
                                 interval(out_mod, 0, cfg.hidden), interval(out_mod, cfg.hidden, 2 * cfg.hidden),
                                 options);
    return dit_linear(w, out, "final_linear_video");
}

double percentile_sorted(std::span<const double> sorted, double fraction) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double index = fraction * (sorted.size() - 1);
    const size_t low = static_cast<size_t>(index);
    return std::lerp(sorted[low], sorted[std::min(low + 1, sorted.size() - 1)], index - low);
}

Weights load_safetensors_filtered(const char* path, std::string_view prefix = {}) {
    auto [tensors, metadata] = vf::load_safetensors_nocache(std::filesystem::path(path), "MOSS safetensors");
    (void)metadata;
    Weights weights;
    for (auto& [name, tensor] : tensors) {
        if (name.starts_with(prefix)) {
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    return weights;
}

bool parse_nonneg_int(const char* text, int& out) {
    if (!text || text[0] == '\0') {
        return false;
    }
    int value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const int digit = *p - '0';
        if (value > (std::numeric_limits<int>::max() - digit) / 10) {
            return false;
        }
        value = value * 10 + digit;
    }
    out = value;
    return true;
}

int parse_moss_layer_index(std::string_view key, int num_layers) {
    if (!key.starts_with("layers.")) {
        return -1;
    }
    const std::string_view rest = key.substr(7);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot > 9) {
        return -1;
    }
    int layer = 0;
    for (size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') {
            return -1;
        }
        const int digit = ch - '0';
        if (layer > (std::numeric_limits<int>::max() - digit) / 10) {
            return -1;
        }
        layer = layer * 10 + digit;
    }
    return (layer >= 0 && layer < num_layers) ? layer : -1;
}

Array fresh_load(const Array& source) {
    return Array(source.shape(), source.dtype(), source.primitive_ptr(), source.inputs());
}

bool is_unevaluated_load(const Array& a) {
    return a.has_primitive() && !a.is_available() && a.inputs().empty()
        && std::string_view(a.primitive().name()) == "Load";
}

bool is_streamable_moss_block_weight(
    std::string_view key, const Array& tensor, std::string_view layer_prefix) {
    return key.starts_with(layer_prefix)
        && is_block_weight_name(key)
        && tensor.ndim() == 2
        && is_unevaluated_load(tensor);
}

void async_eval_streamed_weights(
    const Weights& lw, const MossDitLayerStream& stream, int layer) {
    std::vector<Array> pending;
    const auto& sources = stream.sources[static_cast<size_t>(layer)];
    pending.reserve(sources.size());
    for (const auto& [key, unused] : sources) {
        (void)unused;
        if (auto it = lw.tensors.find(key); it != lw.tensors.end() && !it->second.is_available()) {
            pending.push_back(it->second);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

void reattach_stream_sources(Weights& target, const MossDitLayerStream& stream) {
    for (const auto& layer_sources : stream.sources) {
        for (const auto& [key, source] : layer_sources) {
            if (!target.has(key)) {
                target.tensors.emplace(key, fresh_load(source));
            }
        }
    }
}

} // namespace

bool has_streamable_moss_blocks(const Weights& w, const DitConfig& cfg) {
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string prefix = "layers." + std::to_string(i) + ".";
        for (const auto& [key, tensor] : w.tensors) {
            if (is_streamable_moss_block_weight(key, tensor, prefix)) {
                return true;
            }
        }
    }
    return false;
}

int moss_dit_seq_rows(int pixels, int pos_len, int neg_len, bool paired) {
    const int p = std::max(pixels, 0);
    const int a = std::max(pos_len, 0);
    const int b = std::max(neg_len, 0);
    return paired ? (2 * p + a + b) : (p + std::max(a, b));
}

size_t moss_dit_activation_bytes(int seq_rows, const DitConfig& cfg) {
    const size_t rows = static_cast<size_t>(std::max(seq_rows, 0));
    const size_t hidden = static_cast<size_t>(cfg.hidden) * 8u * sizeof(float);
    const size_t ffn = static_cast<size_t>(cfg.ffn) * 3u * sizeof(float);
    return rows * (hidden + ffn);
}

size_t moss_dit_resident_budget_bytes(size_t working_set_bytes) {
    if (working_set_bytes == 0) {
        return 0;
    }
    constexpr size_t kTwoGiB = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    const size_t pct70 = working_set_bytes <= std::numeric_limits<size_t>::max() / 70u
        ? (working_set_bytes * 70u) / 100u
        : (working_set_bytes / 100u) * 70u;
    const size_t reserve_cap = working_set_bytes > kTwoGiB
        ? (working_set_bytes - kTwoGiB)
        : (working_set_bytes / 2u);
    return std::min(pct70, reserve_cap);
}

int moss_dit_resident_layers(
    const Weights& w,
    const DitConfig& cfg,
    bool cast_fp32,
    size_t activation_bytes,
    size_t budget_bytes) {
    size_t total = 0;
    std::vector<size_t> streamable(static_cast<size_t>(std::max(0, cfg.num_layers)), 0);
    bool any_streamable = false;
    for (const auto& [key, tensor] : w.tensors) {
        size_t bytes = tensor.nbytes();
        const bool is_block = is_block_weight_name(key);
        if (cast_fp32 && is_block && tensor.dtype() == mx::bfloat16) {
            bytes *= 2u;
        }
        total += bytes;
        if (is_block && tensor.ndim() == 2 && is_unevaluated_load(tensor)) {
            const int layer = parse_moss_layer_index(key, cfg.num_layers);
            if (layer >= 0) {
                streamable[static_cast<size_t>(layer)] += bytes;
                any_streamable = true;
            }
        }
    }
    if (!any_streamable || total + activation_bytes <= budget_bytes) {
        return cfg.num_layers;
    }
    size_t resident = total;
    size_t max1 = 0;
    size_t max2 = 0;
    for (int r = cfg.num_layers - 1; r >= 0; --r) {
        const size_t s = streamable[static_cast<size_t>(r)];
        resident -= s;
        if (s >= max1) {
            max2 = max1;
            max1 = s;
        } else if (s > max2) {
            max2 = s;
        }
        const size_t window = max1 + max2;
        if (resident + window + activation_bytes <= budget_bytes) {
            return r;
        }
    }
    return 0;
}

int resolve_moss_resident_layers(
    const Weights& w,
    const DitConfig& cfg,
    bool cast_fp32,
    size_t activation_bytes) {
    // Set VESPERFORGE_MOSS_RESIDENT_LAYERS=0..num_layers for A/B runs.
    if (const char* forced = std::getenv("VESPERFORGE_MOSS_RESIDENT_LAYERS");
        forced != nullptr) {
        int value = -1;
        if (std::strlen(forced) > 6 || !parse_nonneg_int(forced, value) || value > cfg.num_layers) {
            throw std::runtime_error(
                "VESPERFORGE_MOSS_RESIDENT_LAYERS must be an integer from 0 to "
                + std::to_string(cfg.num_layers));
        }
        return value;
    }
    const size_t working_set = static_cast<size_t>(vf::gpu_working_set_bytes());
    if (working_set == 0) {
        return cfg.num_layers;
    }
    const size_t budget = moss_dit_resident_budget_bytes(working_set);
    return moss_dit_resident_layers(w, cfg, cast_fp32, activation_bytes, budget);
}

MossDitLayerStream split_moss_streamed_layers(
    Weights& w,
    const DitConfig& cfg,
    int resident_layers,
    bool cast_fp32) {
    if (resident_layers < 0 || resident_layers > cfg.num_layers) {
        throw std::runtime_error("MOSS resident DiT layer count out of range");
    }
    validate_and_prepare_dit_weights(w);
    MossDitLayerStream stream;
    stream.resident_layers = resident_layers;
    stream.cast_fp32 = cast_fp32;
    stream.sources.resize(static_cast<size_t>(cfg.num_layers));
    for (int i = resident_layers; i < cfg.num_layers; ++i) {
        const std::string prefix = "layers." + std::to_string(i) + ".";
        auto& sources = stream.sources[static_cast<size_t>(i)];
        for (auto it = w.tensors.begin(); it != w.tensors.end();) {
            if (is_streamable_moss_block_weight(it->first, it->second, prefix)) {
                sources.emplace_back(it->first, std::move(it->second));
                it = w.tensors.erase(it);
            } else {
                ++it;
            }
        }
    }
    return stream;
}

Weights materialize_moss_streamed_block(
    const Weights& w,
    const MossDitLayerStream& stream,
    int layer) {
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    Weights lw;
    for (const auto& [key, value] : w.tensors) {
        if (key.starts_with(prefix)) {
            lw.tensors.emplace(key, value);
        }
    }
    const std::string next_norm1 = "layers." + std::to_string(layer + 1) + ".norm1.weight";
    if (auto it = w.tensors.find(next_norm1); it != w.tensors.end()) {
        lw.tensors.emplace(next_norm1, it->second);
    }
    for (const auto& [key, id] : w.validated_convrot_prefixes) {
        if (key.starts_with(prefix)) {
            lw.validated_convrot_prefixes.emplace(key, id);
        }
    }
    for (const auto& [key, source] : stream.sources[static_cast<size_t>(layer)]) {
        Array loaded = fresh_load(source);
        if (stream.cast_fp32 && loaded.dtype() != mx::float32) {
            loaded = mx::astype(loaded, mx::float32);
        }
        lw.tensors.emplace(key, std::move(loaded));
    }
    return lw;
}

DitConfig DitConfig::from_weights(const Weights& w) {
    DitConfig cfg{};
    int layers = 0;
    while (w.has("layers." + std::to_string(layers) + ".proj.qkv.weight")) {
        ++layers;
    }
    if (layers <= 0) {
        throw std::runtime_error("MOSS DiT checkpoint has zero layers.N.proj.qkv.weight tensors");
    }
    cfg.num_layers = layers;
    cfg.hidden = w.get("layers.0.proj.o.weight").shape(0);
    cfg.head_dim = w.get("layers.0.q_norm.weight").shape(0);
    if (cfg.head_dim <= 0 || cfg.head_dim % 8 != 0 || cfg.hidden <= 0 || cfg.hidden % cfg.head_dim != 0) {
        throw std::runtime_error("Invalid MOSS DiT head_dim / hidden dimensions");
    }
    cfg.heads = cfg.hidden / cfg.head_dim;
    cfg.ffn = w.get("layers.0.proj.ffn_down.weight").shape(1);
    cfg.latent_channels = w.get("video_embedder.weight").shape(1);
    cfg.time_in_dim = w.get("time_embedding.0.weight").shape(1);
    return cfg;
}

bool DitConfig::is_stock_layout() const {
    return num_layers == 42
        && hidden == stock_hidden
        && heads == stock_heads
        && head_dim == stock_dim
        && ffn == stock_ffn
        && latent_channels == 128
        && time_in_dim == 256;
}

bool is_block_weight_name(std::string_view name) {
    return name.starts_with("layers.")
        && (name.ends_with(".proj.qkv.weight") || name.ends_with(".proj.o.weight")
            || name.ends_with(".proj.ffn_up_gate.weight") || name.ends_with(".proj.ffn_down.weight"));
}

bool supports_bf16_projections_for_config(const Weights& weights, const DitConfig& cfg) {
    size_t count = 0;
    for (const auto& [name, weight] : weights.tensors) {
        if (is_block_weight_name(name)) {
            const std::string prefix = name.substr(0, name.size() - 7);
            if (weight.dtype() != mx::bfloat16 || weight.ndim() != 2
                || weights.has(prefix + ".scales")
                || weights.has(prefix + ".comfy_quant")
                || weights.has(prefix + ".weight_scale")) {
                return false;
            }
            ++count;
        }
    }
    return count == static_cast<size_t>(cfg.num_layers) * 4;
}

bool supports_bf16_fused_for_config(const Weights& weights, const DitConfig& cfg) {
    size_t count = 0;
    for (const auto& [name, weight] : weights.tensors) {
        if (!is_block_weight_name(name)) {
            continue;
        }
        const std::string prefix = name.substr(0, name.size() - 7);
        const bool dense_bf16 = weight.dtype() == mx::bfloat16 && weight.ndim() == 2
            && !weights.has(prefix + ".scales")
            && !weights.has(prefix + ".comfy_quant")
            && !weights.has(prefix + ".weight_scale");
        const bool convrot_i8 = weight.ndim() == 2
            && vf::image_proj::is_int8_convrot_layer(weights, prefix);
        if (!dense_bf16 && !convrot_i8) {
            return false;
        }
        ++count;
    }
    return count == static_cast<size_t>(cfg.num_layers) * 4;
}

bool online_convrot_enabled_for_config(
    const Weights& weights, const DitConfig& cfg, const DenoiseOptions& options) {
    // Set VESPERFORGE_MOSS_W8A8=0 to fall back to native BF16 block projections on NAX GPUs.
    const auto* env = std::getenv("VESPERFORGE_MOSS_W8A8");
    const bool env_on = !env || std::string_view(env) != "0";
    return env_on
        && options.bf16_fused
        && cfg.hidden > 0 && (cfg.hidden % 256) == 0
        && cfg.ffn > 0 && (cfg.ffn % 256) == 0
        && supports_bf16_projections_for_config(weights, cfg)
        && vf::image_proj::w8a8_nax_available(mx::Device::gpu);
}

namespace {

Array make_online_convrot_comfy_quant() {
    static constexpr const char kComfyQuantJson[] =
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    Array comfy_quant(
        reinterpret_cast<const uint8_t*>(kComfyQuantJson),
        {static_cast<int>(std::strlen(kComfyQuantJson))},
        mx::uint8);
    mx::eval(comfy_quant);
    return comfy_quant;
}

void quantize_single_block_weight_to_convrot(
    Weights& weights, const std::string& weight_key, const Array& w_bf16) {
    if (w_bf16.dtype() != mx::bfloat16 || w_bf16.ndim() != 2
        || w_bf16.shape(1) <= 0 || (w_bf16.shape(1) % 256) != 0) {
        throw std::runtime_error(
            "Online int8_convrot quantization expects 2D BF16 block weight with K % 256 == 0: "
            + weight_key);
    }
    const std::string prefix = weight_key.substr(0, weight_key.size() - 7);
    auto q = vf::image_proj::rotate_quantize_h256(w_bf16);
    Array scale_1d = mx::contiguous(mx::reshape(q.x_scale, {w_bf16.shape(0)}));
    const Array finite = mx::all(mx::isfinite(scale_1d));
    mx::eval(q.x_q, scale_1d, finite);
    if (!finite.item<bool>()) {
        throw std::runtime_error("Non-finite scale during online int8_convrot quantization for " + prefix);
    }
    Array cq = make_online_convrot_comfy_quant();
    weights.tensors.insert_or_assign(weight_key, std::move(q.x_q));
    weights.tensors.insert_or_assign(prefix + ".weight_scale", std::move(scale_1d));
    weights.tensors.insert_or_assign(prefix + ".comfy_quant", cq);
    weights.validated_convrot_prefixes.insert_or_assign(prefix, cq.id());
}

void validate_online_convrot_block_shapes(const Weights& weights, const DitConfig& cfg) {
    if (cfg.num_layers <= 0 || cfg.hidden <= 0 || (cfg.hidden % 256) != 0
        || cfg.ffn <= 0 || (cfg.ffn % 256) != 0
        || cfg.hidden > std::numeric_limits<int>::max() / 3
        || cfg.ffn > std::numeric_limits<int>::max() / 2) {
        throw std::runtime_error(
            "Online int8_convrot requires positive num_layers and 256-aligned hidden and ffn");
    }
    const std::pair<const char*, mx::Shape> expected_specs[] = {
        {".proj.qkv", mx::Shape{3 * cfg.hidden, cfg.hidden}},
        {".proj.o", mx::Shape{cfg.hidden, cfg.hidden}},
        {".proj.ffn_up_gate", mx::Shape{2 * cfg.ffn, cfg.hidden}},
        {".proj.ffn_down", mx::Shape{cfg.hidden, cfg.ffn}},
    };
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const std::string layer_prefix = "layers." + std::to_string(layer);
        for (const auto& [suffix, expected_shape] : expected_specs) {
            const std::string weight_key = layer_prefix + suffix + ".weight";
            auto it = weights.tensors.find(weight_key);
            if (it == weights.tensors.end()) {
                throw std::runtime_error("Missing canonical MOSS block weight " + weight_key);
            }
            if (it->second.shape() != expected_shape) {
                throw std::runtime_error(
                    "Unexpected MOSS block weight shape for " + weight_key);
            }
        }
    }
    size_t block_count = 0;
    for (const auto& [name, unused] : weights.tensors) {
        (void)unused;
        if (is_block_weight_name(name)) {
            ++block_count;
        }
    }
    if (block_count != static_cast<size_t>(cfg.num_layers) * 4) {
        throw std::runtime_error("Unexpected extra MOSS block weight outside 0..num_layers");
    }
}

} // namespace

void quantize_dit_blocks_to_convrot_in_place(Weights& weights, const DitConfig& cfg) {
    validate_online_convrot_block_shapes(weights, cfg);
    const Array comfy_quant = make_online_convrot_comfy_quant();

    static constexpr const char* kBlockSuffixes[] = {
        ".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down",
    };
    std::vector<Array> batch;
    std::vector<Array> scale_checks;
    batch.reserve(4 * 4 * 2);
    scale_checks.reserve(4 * 4);
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        const std::string layer_prefix = "layers." + std::to_string(layer);
        for (const char* suffix : kBlockSuffixes) {
            const std::string prefix = layer_prefix + suffix;
            const std::string weight_key = prefix + ".weight";
            if (weights.has(prefix + ".scales")
                || weights.has(prefix + ".comfy_quant")
                || weights.has(prefix + ".weight_scale")) {
                throw std::runtime_error(
                    "Online int8_convrot quantization rejects existing quantization metadata on " + prefix);
            }
            auto it = weights.tensors.find(weight_key);
            if (it == weights.tensors.end()) {
                throw std::runtime_error("Missing MOSS block weight " + weight_key);
            }
            const Array w_bf16 = it->second;
            if (w_bf16.dtype() != mx::bfloat16 || w_bf16.ndim() != 2
                || w_bf16.shape(1) <= 0 || (w_bf16.shape(1) % 256) != 0) {
                throw std::runtime_error(
                    "Online int8_convrot quantization expects 2D BF16 block weight with K % 256 == 0: "
                    + weight_key);
            }
            auto q = vf::image_proj::rotate_quantize_h256(w_bf16);
            Array scale_1d = mx::contiguous(mx::reshape(q.x_scale, {w_bf16.shape(0)}));
            batch.push_back(q.x_q);
            batch.push_back(scale_1d);
            scale_checks.push_back(mx::all(mx::isfinite(scale_1d)));
            it->second = std::move(q.x_q);
            weights.tensors.insert_or_assign(prefix + ".weight_scale", std::move(scale_1d));
            weights.tensors.insert_or_assign(prefix + ".comfy_quant", comfy_quant);
        }
        if (((layer + 1) % 4) == 0 || layer + 1 == cfg.num_layers) {
            for (const auto& ok : scale_checks) {
                batch.push_back(ok);
            }
            mx::eval(batch);
            for (const auto& ok : scale_checks) {
                if (!ok.item<bool>()) {
                    throw std::runtime_error(
                        "Non-finite scale during online int8_convrot quantization");
                }
            }
            batch.clear();
            scale_checks.clear();
            mx::synchronize();
            mx::clear_cache();
        }
    }
    vf::image_proj::prepare_convrot_weights(weights);
}

void materialize_dit_weights_for_config(
    Weights& weights, const DitConfig& cfg, bool timing, int resident_layers) {
    const int limit = resident_layers < 0 ? cfg.num_layers : resident_layers;
    if (limit < 0 || limit > cfg.num_layers) {
        throw std::runtime_error("FP32 residency layer limit out of range");
    }
    size_t resident_count = 0;
    size_t converted_blocks = 0;
    size_t original_bytes = 0;
    size_t resident_bytes = 0;
    const size_t expected = static_cast<size_t>(limit) * 4;
    for (auto& [name, weight] : weights.tensors) {
        if (!is_block_weight_name(name)) {
            continue;
        }
        const int layer = parse_moss_layer_index(name, cfg.num_layers);
        if (layer < 0) {
            throw std::runtime_error("Unexpected MOSS block weight outside model layers: " + name);
        }
        if (layer >= limit) {
            if (is_unevaluated_load(weight)) {
                throw std::runtime_error(
                    "Unexpected unevaluated MOSS block weight outside resident FP32 range: " + name);
            }
            if (weight.dtype() == mx::bfloat16 && weight.ndim() == 2) {
                auto converted = mx::astype(weight, mx::float32);
                mx::eval(converted);
                weight = std::move(converted);
                ++converted_blocks;
                if ((converted_blocks % 16) == 0) {
                    mx::synchronize();
                    mx::clear_cache();
                }
            }
            continue;
        }
        if (weight.ndim() != 2) {
            throw std::runtime_error("FP32 residency expects dense BF16 MOSS block weights");
        }
        if (weight.dtype() == mx::float32) {
            if (!weight.is_available() || !weight.inputs().empty()) {
                mx::eval(weight);
            }
            original_bytes += weight.size() * weight.itemsize();
            resident_bytes += weight.size() * weight.itemsize();
            ++resident_count;
            continue;
        }
        if (weight.dtype() != mx::bfloat16) {
            throw std::runtime_error("FP32 residency expects dense BF16 MOSS block weights");
        }
        original_bytes += weight.size() * weight.itemsize();
        auto converted = mx::astype(weight, mx::float32);
        mx::eval(converted);
        if (converted.buffer().raw_ptr() == weight.buffer().raw_ptr() || !converted.inputs().empty()) {
            throw std::runtime_error("FP32 MOSS weight did not acquire independent storage");
        }
        resident_bytes += converted.size() * converted.itemsize();
        weight = std::move(converted);
        ++resident_count;
        ++converted_blocks;
        if ((converted_blocks % 16) == 0) {
            mx::synchronize();
            mx::clear_cache();
        }
    }
    if (converted_blocks > 0 && (converted_blocks % 16) != 0) {
        mx::synchronize();
        mx::clear_cache();
    }
    if (resident_count != expected) {
        throw std::runtime_error("FP32 residency expects 4 * resident_layers MOSS block weights");
    }
    if (timing && limit > 0) {
        std::fprintf(stderr, "moss_fp32_weights count=%zu source_bytes=%zu resident_bytes=%zu\n",
                     resident_count, original_bytes, resident_bytes);
    }
}

DenoiserContext build_denoiser_context(
    const Weights& w,
    const DitConfig& cfg,
    const Array& encoded,
    int height,
    int width) {
    const int pixels = height * width;
    const int count = pixels + encoded.shape(0);
    const int half = cfg.head_dim / 2;
    auto [cos, sin] = rope(height, width, encoded.shape(0), cfg);
    auto text = text_projection(
        w,
        encoded,
        mx::slice(cos, {pixels, 0, 0}, {count, 1, half}),
        mx::slice(sin, {pixels, 0, 0}, {count, 1, half}),
        cfg);
    mx::eval(cos, sin, text);
    DenoiserContext ctx;
    ctx.cos = std::move(cos);
    ctx.sin = std::move(sin);
    ctx.text = std::move(text);
    return ctx;
}

DitStepCursor begin_dit_step(
    const Weights& w,
    const DitConfig& cfg,
    const Array& text_pos,
    const Array* text_neg,
    int pixels,
    const Array& latent,
    float sigma,
    float next_sigma,
    float guidance,
    int skip_layer,
    ProjectionMode proj_mode,
    bool paired,
    bool dump_step0) {
    auto m = compute_modulation(w, sigma, text_pos.dtype(), cfg);
    auto image = image_projection(w, latent, pixels, text_pos.dtype(), cfg);
    DitStepCursor cursor;
    cursor.active = true;
    cursor.paired = paired;
    cursor.next_block = 0;
    cursor.num_layers = cfg.num_layers;
    cursor.skip_layer = skip_layer;
    cursor.pending_async = 0;
    cursor.projection_mode = proj_mode;
    cursor.latent = latent;
    cursor.mod.emplace(std::move(m));
    cursor.dump_step0 = dump_step0;
    cursor.sigma = sigma;
    cursor.next_sigma = next_sigma;
    cursor.guidance = guidance;
    if (paired) {
        if (!text_neg) {
            throw std::runtime_error("paired CFG step missing negative text conditioning");
        }
        cursor.split = pixels + text_pos.shape(0);
        cursor.x = mx::concatenate({image, text_pos, image, *text_neg}, 0);
        cursor.total = cursor.x.shape(0);
    } else {
        cursor.split = pixels + text_pos.shape(0);
        cursor.x = mx::concatenate({image, text_pos}, 0);
        cursor.total = cursor.x.shape(0);
    }
    return cursor;
}

std::pair<Array, Array> qk_norm_rope_fused(
    const Array& qkv,
    const Array& q_norm_weight,
    const Array& k_norm_weight,
    const Array& cosine,
    const Array& sine,
    const DitConfig& cfg,
    mx::StreamOrDevice stream,
    bool round_norm,
    bool out_bhld) {
    if (!qk_norm_rope_supported(qkv, q_norm_weight, k_norm_weight, cfg, round_norm)) {
        throw std::invalid_argument(
            "qk_norm_rope_fused requires head_dim == 128 and FP32 or BF16 inputs");
    }
    if (cfg.heads <= 0 || cfg.hidden != cfg.heads * cfg.head_dim) {
        throw std::invalid_argument("qk_norm_rope_fused requires positive heads with hidden == heads * head_dim");
    }
    if (qkv.ndim() != 2 || qkv.shape(1) != 3 * cfg.hidden) {
        throw std::invalid_argument("qk_norm_rope_fused expects 2D [N, 3*hidden] qkv");
    }
    if (q_norm_weight.ndim() != 1 || q_norm_weight.shape(0) != cfg.head_dim
        || k_norm_weight.ndim() != 1 || k_norm_weight.shape(0) != cfg.head_dim) {
        throw std::invalid_argument("qk_norm_rope_fused expects 1D [head_dim] Q/K norm weights");
    }
    const int n = qkv.shape(0);
    const int half = cfg.head_dim / 2;
    if (cosine.ndim() != 3 || sine.ndim() != 3
        || cosine.shape(0) != n || cosine.shape(1) != 1 || cosine.shape(2) != half
        || sine.shape() != cosine.shape()) {
        throw std::invalid_argument("qk_norm_rope_fused expects [N, 1, head_dim/2] cos and sin");
    }
    if (n == 0) {
        const mx::Shape out_shape = out_bhld ? mx::Shape{1, cfg.heads, 0, cfg.head_dim}
                                             : mx::Shape{0, cfg.heads, cfg.head_dim};
        return {mx::zeros(out_shape, qkv.dtype(), stream), mx::zeros(out_shape, qkv.dtype(), stream)};
    }
    const int q_round_t = round_norm && qkv.dtype() == mx::bfloat16 && q_norm_weight.dtype() == mx::bfloat16;
    const int k_round_t = round_norm && qkv.dtype() == mx::bfloat16 && k_norm_weight.dtype() == mx::bfloat16;
    const mx::Shape out_shape{n, cfg.heads, cfg.head_dim};
    if (mx::to_stream(stream).device != mx::Device::gpu) {
        const auto q = mx::reshape(interval(qkv, 0, cfg.hidden), out_shape, stream);
        const auto k = mx::reshape(interval(qkv, cfg.hidden, 2 * cfg.hidden), out_shape, stream);
        const auto run_branch = [&](const Array& x, const Array& w, bool round_t) {
            const auto normed = round_t
                ? mx::fast::rms_norm(x, w, 1e-6f, stream)
                : mx::fast::rms_norm(mx::astype(x, mx::float32, stream),
                                     mx::astype(w, mx::float32, stream), 1e-6f, stream);
            const auto re = mx::astype(mx::slice(normed, {0, 0, 0}, {n, cfg.heads, half}, stream), mx::float32, stream);
            const auto im = mx::astype(mx::slice(normed, {0, 0, half}, {n, cfg.heads, cfg.head_dim}, stream), mx::float32, stream);
            return mx::astype(
                mx::concatenate({re * cosine - im * sine, im * cosine + re * sine}, -1, stream),
                qkv.dtype(),
                stream);
        };
        auto q_out = run_branch(q, q_norm_weight, q_round_t != 0);
        auto k_out = run_branch(k, k_norm_weight, k_round_t != 0);
        if (out_bhld) return {pack_attention_heads(q_out, stream), pack_attention_heads(k_out, stream)};
        return {std::move(q_out), std::move(k_out)};
    }
    if (moss_qk_rope_vec4_enabled()
        && cosine.dtype() == mx::float32
        && sine.dtype() == mx::float32
        && qkv.size() >= 8 && q_norm_weight.size() >= 8 && k_norm_weight.size() >= 8
        && cosine.size() >= 8 && sine.size() >= 8
        && static_cast<size_t>(2) * static_cast<size_t>(cfg.heads) <= static_cast<size_t>(std::numeric_limits<int>::max())
        && is_known_row_contiguous(qkv)
        && is_known_row_contiguous(q_norm_weight)
        && is_known_row_contiguous(k_norm_weight)
        && is_known_row_contiguous(cosine)
        && is_known_row_contiguous(sine)) {
        static const auto k_d128_vec4 = vf::metal_kernel(
            "vf_moss_qk_norm_rope_d128_vec4",
            {"qkv", "q_w", "k_w", "cosine", "sine", "params"},
            {"q_out", "k_out"},
            qk_norm_rope_d128_vec4_source,
            qk_norm_rope_header,
            true);
        moss_qk_norm_rope_vec4_counter().fetch_add(1, std::memory_order_relaxed);
        const mx::Shape packed_shape = out_bhld ? mx::Shape{1, cfg.heads, n, cfg.head_dim} : out_shape;
        const Array params({n, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
        auto outs = k_d128_vec4(
            {qkv, q_norm_weight, k_norm_weight, cosine, sine, params},
            {packed_shape, packed_shape},
            {qkv.dtype(), qkv.dtype()},
            {32, 2 * cfg.heads, n},
            {32, 1, 1},
            {{"T", qkv.dtype()},
             {"H", cfg.heads},
             {"QW_T", q_norm_weight.dtype()},
             {"KW_T", k_norm_weight.dtype()},
             {"OUT_BHLD", int(out_bhld)},
             {"Q_ROUND_T", q_round_t},
             {"K_ROUND_T", k_round_t}},
            std::nullopt,
            false,
            stream);
        return {std::move(outs[0]), std::move(outs[1])};
    }
    static const auto k_d128 = vf::metal_kernel(
        "vf_moss_qk_norm_rope_d128",
        {"qkv", "q_w", "k_w", "cosine", "sine"},
        {"q_out", "k_out"},
        qk_norm_rope_d128_source,
        qk_norm_rope_header,
        false);
    auto outs = k_d128(
        {qkv, q_norm_weight, k_norm_weight, cosine, sine},
        {out_shape, out_shape},
        {qkv.dtype(), qkv.dtype()},
        {32, 2 * cfg.heads, n},
        {32, 1, 1},
        {{"T", qkv.dtype()},
         {"H", cfg.heads},
         {"Q_ROUND_T", q_round_t},
         {"K_ROUND_T", k_round_t}},
        std::nullopt,
        false,
        stream);
    if (out_bhld) {
        return {pack_attention_heads(outs[0], stream), pack_attention_heads(outs[1], stream)};
    }
    return {std::move(outs[0]), std::move(outs[1])};
}

std::pair<Array, Array> qk_norm_rope_fused(
    const Array& qkv, const Array& q_norm_weight, const Array& k_norm_weight,
    const Array& cosine, const Array& sine, const DitConfig& cfg,
    mx::StreamOrDevice stream, bool round_norm) {
    return qk_norm_rope_fused(qkv, q_norm_weight, k_norm_weight, cosine, sine, cfg, stream, round_norm, false);
}

std::pair<Array, std::optional<Array>> paired_self_attention(
    const Weights& w, const Array& qkv, const std::string& name,
    const Array& cos_pos, const Array& sin_pos, const Array& cos_neg, const Array& sin_neg,
    const DitConfig& cfg, bool bf16_fused) {
    const int split = cos_pos.shape(0);
    const int total = qkv.shape(0);
    const int neg_len = total - split;
    const auto baseline = [&] {
        return std::pair<Array, std::optional<Array>>{
            self_attention(w, rows(qkv, 0, split), name, cos_pos, sin_pos, cfg, bf16_fused),
            self_attention(w, rows(qkv, split, total), name, cos_neg, sin_neg, cfg, bf16_fused)};
    };
    if (!bf16_fused || qkv.dtype() != mx::bfloat16 ||
        cfg.heads != stock_heads || cfg.head_dim != stock_dim || cfg.hidden != stock_hidden ||
        split != neg_len || (split != 1 && split <= 8) || mx::default_device() != mx::Device::gpu) {
        return baseline();
    }
    // Select split Q/K preparation and split SDPA with VESPERFORGE_MOSS_PAIRED_ATTENTION=0.
    const char* control = std::getenv("VESPERFORGE_MOSS_PAIRED_ATTENTION");
    if ((control && std::string_view(control) == "0") ||
        !fused_qk_rope_enabled() || !moss_qk_rope_vec4_enabled()) {
        return baseline();
    }
    const auto& q_w = w.get(name + ".q_norm.weight");
    const auto& k_w = w.get(name + ".k_norm.weight");
    const auto packed_rope = [](const Array& a, int length) {
        return a.shape() == mx::Shape{length, 1, 64} && a.dtype() == mx::float32 &&
            is_known_row_contiguous(a);
    };
    if (!qk_norm_rope_supported(qkv, q_w, k_w, cfg, false) ||
        qkv.shape() != mx::Shape{total, 3 * cfg.hidden} || q_w.shape() != mx::Shape{cfg.head_dim} ||
        k_w.shape() != q_w.shape() || !is_known_row_contiguous(qkv) ||
        !is_known_row_contiguous(q_w) || !is_known_row_contiguous(k_w) ||
        !packed_rope(cos_pos, split) || !packed_rope(sin_pos, split) ||
        !packed_rope(cos_neg, neg_len) || !packed_rope(sin_neg, neg_len) ||
        !batched_sdpa_qualified()) {
        return baseline();
    }
    const auto [q, k] = qk_norm_rope_d128_pair_vec4(
        qkv, q_w, k_w, cos_pos, sin_pos, cos_neg, sin_neg, cfg);
    const auto values = interval(qkv, 2 * cfg.hidden, 3 * cfg.hidden);
    const auto v = mx::transpose(mx::reshape(values, {2, split, cfg.heads, cfg.head_dim}), {0, 2, 1, 3});
    const auto y = packed_sdpa(q, k, v, 1.f / std::sqrt(float(cfg.head_dim)));
    return {mx::contiguous(flatten_sdpa(y)), std::nullopt};
}

bool advance_dit_blocks(
    const Weights& w,
    const DitConfig& cfg,
    const Array& cos_pos,
    const Array& sin_pos,
    const Array* cos_neg,
    const Array* sin_neg,
    int pixels,
    const DenoiseOptions& options,
    DenoiseStats* stats,
    DitStepCursor& cursor,
    int max_blocks,
    int& executed_blocks,
    const MossDitLayerStream* stream) {
    const bool bounded = options.bound_high_resolution(pixels);
    const bool async_blocks = options.async_blocks && !bounded;
    const bool pipe_stage = dit_pipe_stage_enabled(async_blocks);
    const bool stream_active = stream != nullptr && stream->active();
    executed_blocks = 0;
    if (!cursor.active || !cursor.mod) {
        throw std::runtime_error("MOSS DiT step cursor is inactive or invalidated");
    }
    std::vector<Array> prev_async_roots;
    std::vector<Array>* pipe_prev = pipe_stage ? &prev_async_roots : nullptr;
    std::optional<Weights> cur_block;
    std::optional<Weights> next_block;
    int cur_layer = -1;
    int next_layer = -1;
    struct ScopedPrefetchDrain {
        bool pending = false;
        ~ScopedPrefetchDrain() {
            if (pending) {
                try {
                    vf::sync_current_thread_streams();
                } catch (...) {
                }
            }
        }
    } prefetch_drain;
    ScopedCursorInvalidateOnThrow cursor_guard{cursor};
    const int budget = std::max(0, max_blocks);
    const bool bf16_fused = cursor.projection_mode == ProjectionMode::bf16_fused;
    const auto collect_eval = [&]() {
        std::vector<Array> roots{cursor.x};
        if (cursor.pre_norm1) {
            append_norm_roots(roots, *cursor.pre_norm1);
        }
        return roots;
    };
    while (cursor.next_block < cursor.num_layers && executed_blocks < budget) {
        const int i = cursor.next_block;
        ++cursor.next_block;
        if (!cursor.paired && i == cursor.skip_layer) {
            cursor.pre_norm1.reset();
            continue;
        }
        const bool is_streamed = stream_active && stream->is_streamed(i);
        if (is_streamed) {
            if (!prev_async_roots.empty()) {
                mx::eval(prev_async_roots);
                prev_async_roots.clear();
            }
            if (cur_layer != i || !cur_block) {
                if (next_layer == i && next_block) {
                    cur_block = std::move(next_block);
                    cur_layer = next_layer;
                    next_block.reset();
                    next_layer = -1;
                } else {
                    cur_block.emplace(materialize_moss_streamed_block(w, *stream, i));
                    cur_layer = i;
                }
            }
            int nxt = i + 1;
            if (!cursor.paired && nxt == cursor.skip_layer) {
                ++nxt;
            }
            if (nxt < cursor.num_layers && executed_blocks + 1 < budget && stream->is_streamed(nxt)) {
                if (next_layer != nxt || !next_block) {
                    next_block.emplace(materialize_moss_streamed_block(w, *stream, nxt));
                    next_layer = nxt;
                    prefetch_drain.pending = true;
                    async_eval_streamed_weights(*next_block, *stream, nxt);
                }
            }
        }
        const Weights& block_w = is_streamed ? *cur_block : w;
        std::vector<Array>* active_pipe = is_streamed ? nullptr : pipe_prev;
        const bool next_streamed = stream_active
            && (i + 1 < cursor.num_layers)
            && stream->is_streamed(i + 1);
        const bool use_next_qkv_override =
            (is_streamed || next_streamed) && (i + 1 < cursor.num_layers);
        const bool next_qkv_convrot = use_next_qkv_override
            && w.validated_convrot_prefixes.contains("layers." + std::to_string(i + 1) + ".proj.qkv");
        const bool* next_qkv_override = use_next_qkv_override ? &next_qkv_convrot : nullptr;
        if (!cursor.paired) {
            const std::string next_norm1_name = (i + 1 < cursor.num_layers && i + 1 != cursor.skip_layer)
                ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
                : std::string{};
            auto [x_next, next_a] = block(
                block_w, cfg, std::move(cursor.x), i, *cursor.mod, options, stats, cursor.projection_mode,
                [&](const Array& qkv, const std::string& name) {
                    return self_attention(block_w, qkv, name, cos_pos, sin_pos, cfg, bf16_fused);
                },
                std::move(cursor.pre_norm1),
                next_norm1_name.empty() ? nullptr : &next_norm1_name,
                active_pipe,
                next_qkv_override);
            cursor.x = std::move(x_next);
            cursor.pre_norm1 = std::move(next_a);
            ++executed_blocks;
        } else {
            if (i == cursor.skip_layer) {
                cursor.pre_norm1.reset();
                auto [positive, unused] = block(
                    block_w, cfg, rows(cursor.x, 0, cursor.split), i, *cursor.mod, options, stats,
                    cursor.projection_mode,
                    [&](const Array& qkv, const std::string& name) {
                        return self_attention(block_w, qkv, name, cos_pos, sin_pos, cfg, bf16_fused);
                    },
                    std::nullopt,
                    nullptr,
                    active_pipe,
                    nullptr);
                (void)unused;
                cursor.x = mx::concatenate({positive, rows(cursor.x, cursor.split, cursor.total)}, 0);
                if (stats) {
                    ++stats->isolated_attentions;
                }
            } else {
                const std::string next_norm1_name = (i + 1 < cursor.num_layers && i + 1 != cursor.skip_layer)
                    ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
                    : std::string{};
                auto [x_next, next_a] = block(
                    block_w, cfg, std::move(cursor.x), i, *cursor.mod, options, stats, cursor.projection_mode,
                    [&](const Array& qkv, const std::string& name) {
                        return paired_self_attention(
                            block_w, qkv, name, cos_pos, sin_pos, *cos_neg, *sin_neg, cfg, bf16_fused);
                    },
                    std::move(cursor.pre_norm1),
                    next_norm1_name.empty() ? nullptr : &next_norm1_name,
                    active_pipe,
                    next_qkv_override);
                cursor.x = std::move(x_next);
                cursor.pre_norm1 = std::move(next_a);
                if (stats) {
                    ++stats->shared_blocks;
                    stats->isolated_attentions += 2;
                }
            }
            ++executed_blocks;
        }

        if (is_streamed) {
            mx::eval(collect_eval());
            cursor.pending_async = 0;
            if (stats) {
                ++stats->block_syncs;
            }
            cur_block = std::move(next_block);
            cur_layer = next_layer;
            next_block.reset();
            next_layer = -1;
        } else if (!pipe_stage && cursor.next_block < cursor.num_layers && executed_blocks < budget) {
            if (!async_blocks) {
                mx::eval(collect_eval());
                if (stats) {
                    ++stats->block_syncs;
                }
            } else if (++cursor.pending_async == 7) {
                vf::async_eval(collect_eval());
                cursor.pending_async = 0;
                if (stats) {
                    ++stats->async_evals;
                }
            }
        }
    }
    prefetch_drain.pending = false;
    cur_block.reset();
    next_block.reset();

    if (cursor.next_block < cursor.num_layers) {
        // Yield boundary at the end of a block group: force one GPU eval sync and return control.
        std::vector<Array> roots{cursor.x};
        if (cursor.pre_norm1) {
            append_norm_roots(roots, *cursor.pre_norm1);
        }
        mx::eval(std::move(roots));
        cursor.pending_async = 0;
        if (stats) {
            ++stats->block_syncs;
        }
        cursor_guard.committed = true;
        return false;
    }
    if (bounded && executed_blocks > 0) {
        mx::eval(cursor.x);
        if (stats) {
            ++stats->block_syncs;
        }
    }
    cursor_guard.committed = true;
    return true;
}

DitStepOutput finish_dit_step(
    const Weights& w,
    const DitConfig& cfg,
    int pixels,
    const DenoiseOptions& options,
    DenoiseStats* stats,
    DitStepCursor& cursor) {
    if (!cursor.active || !cursor.mod) {
        throw std::runtime_error("MOSS DiT step cursor is inactive or invalidated");
    }
    DitStepOutput out;
    if (!cursor.paired) {
        const auto output = rows(cursor.x, 0, pixels);
        const auto flow_raw = mx::reshape(
            output_projection(w, cfg, output, *cursor.mod, options),
            cursor.latent.shape());
        const auto flow_f32 = mx::astype(flow_raw, mx::float32);
        if (!options.async_blocks) {
            mx::eval(flow_f32);
            if (stats) {
                ++stats->flow_syncs;
            }
        }
        if (cursor.dump_step0) {
            out.flow_cond_0.emplace(mx::transpose(flow_f32, {0, 3, 1, 2}));
        }
        out.next_latent = cursor.latent + (cursor.next_sigma - cursor.sigma) * flow_f32;
        return out;
    }

    if (stats) {
        ++stats->shared_steps;
    }
    const auto images = mx::concatenate(
        {rows(cursor.x, 0, pixels), rows(cursor.x, cursor.split, cursor.split + pixels)},
        0);
    const auto flow_both = output_projection(w, cfg, images, *cursor.mod, options);
    const auto flow_cond = mx::astype(
        mx::reshape(rows(flow_both, 0, pixels), cursor.latent.shape()),
        mx::float32);
    const auto flow_uncond = mx::astype(
        mx::reshape(rows(flow_both, pixels, 2 * pixels), cursor.latent.shape()),
        mx::float32);
    const auto flow = flow_uncond + cursor.guidance * (flow_cond - flow_uncond);
    if (cursor.dump_step0) {
        out.flow_cond_0.emplace(mx::transpose(flow_cond, {0, 3, 1, 2}));
        out.flow_uncond_0.emplace(mx::transpose(flow_uncond, {0, 3, 1, 2}));
    }
    out.next_latent = cursor.latent + (cursor.next_sigma - cursor.sigma) * flow;
    return out;
}

Denoiser::Denoiser(const Weights& weights, const Array& encoded, int height, int width, DenoiseOptions options)
    : w_(weights), pixels_(height * width), options_(options), cos_(0.0f), sin_(0.0f), text_(0.0f) {
    const auto cfg = DitConfig::from_weights(w_);
    auto ctx = build_denoiser_context(w_, cfg, mx::astype(encoded, mx::float32), height, width);
    cos_ = std::move(ctx.cos);
    sin_ = std::move(ctx.sin);
    text_ = std::move(ctx.text);
}

Array Denoiser::forward(const Array& latent, float sigma, int skip_layer, DenoiseStats* stats,
                        ProjectionMode projection_mode, StackResidual residual) const {
    const auto cfg = DitConfig::from_weights(w_);
    const auto m = compute_modulation(w_, sigma, text_.dtype(), cfg);
    const auto image = image_projection(w_, latent, pixels_, text_.dtype(), cfg);
    if (residual.predicted) {
        return mx::reshape(output_projection(w_, cfg, image + *residual.predicted, m, options_),
                           latent.shape());
    }
    auto x = mx::concatenate({image, text_}, 0);
    std::optional<DitNormInput> pre_norm1;
    const bool pipe_stage = dit_pipe_stage_enabled(options_.async_blocks);
    std::vector<Array> prev_async_roots;
    std::vector<Array>* pipe_prev = pipe_stage ? &prev_async_roots : nullptr;
    int pending = 0;
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (i == skip_layer) {
            pre_norm1.reset();
            continue;
        }
        const std::string next_norm1_name = (i + 1 < cfg.num_layers && i + 1 != skip_layer)
            ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
            : std::string{};
        auto [x_next, next_a] = block(
            w_, cfg, std::move(x), i, m, options_, stats, projection_mode,
            [&](const Array& qkv, const std::string& name) {
                return self_attention(w_, qkv, name, cos_, sin_, cfg,
                                      projection_mode == ProjectionMode::bf16_fused);
            },
            std::move(pre_norm1),
            next_norm1_name.empty() ? nullptr : &next_norm1_name,
            pipe_prev);
        x = std::move(x_next);
        pre_norm1 = std::move(next_a);
        if (!pipe_stage) {
            if (!options_.async_blocks) {
                mx::eval(x);
                if (stats) {
                    ++stats->block_syncs;
                }
            } else if (++pending == 7) {
                std::vector<Array> roots{x};
                if (pre_norm1) {
                    append_norm_roots(roots, *pre_norm1);
                }
                vf::async_eval(std::move(roots));
                pending = 0;
                if (stats) {
                    ++stats->async_evals;
                }
            }
        }
    }
    const auto output = rows(x, 0, pixels_);
    if (residual.measured) {
        residual.measured->emplace(output - image);
    }
    return mx::reshape(output_projection(w_, cfg, output, m, options_), latent.shape());
}

std::pair<Array, Array> Denoiser::forward_pair(const Denoiser& negative, const Array& latent,
                                              float sigma, int skip_negative, DenoiseStats* stats,
                                              ProjectionMode projection_mode, StackResidual residual) const {
    const auto cfg = DitConfig::from_weights(w_);
    const auto m = compute_modulation(w_, sigma, text_.dtype(), cfg);
    const auto image = image_projection(w_, latent, pixels_, text_.dtype(), cfg);
    const auto finish = [&](const Array& images) {
        const auto flow = output_projection(w_, cfg, images, m, options_);
        return std::pair{mx::reshape(rows(flow, 0, pixels_), latent.shape()),
                         mx::reshape(rows(flow, pixels_, 2 * pixels_), latent.shape())};
    };
    if (residual.predicted) {
        return finish(mx::concatenate({image, image}, 0) + *residual.predicted);
    }
    const int split = pixels_ + text_.shape(0);
    auto x = mx::concatenate({image, text_, image, negative.text_}, 0);
    const int total = x.shape(0);
    std::optional<DitNormInput> pre_norm1;
    const bool pipe_stage = dit_pipe_stage_enabled(options_.async_blocks);
    std::vector<Array> prev_async_roots;
    std::vector<Array>* pipe_prev = pipe_stage ? &prev_async_roots : nullptr;
    int pending = 0;
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (i == skip_negative) {
            pre_norm1.reset();
            auto [positive, unused] = block(
                w_, cfg, rows(x, 0, split), i, m, options_, stats, projection_mode,
                [&](const Array& qkv, const std::string& name) {
                    return self_attention(w_, qkv, name, cos_, sin_, cfg,
                                          projection_mode == ProjectionMode::bf16_fused);
                },
                std::nullopt,
                nullptr,
                pipe_prev);
            (void)unused;
            x = mx::concatenate({positive, rows(x, split, total)}, 0);
            if (stats) {
                ++stats->isolated_attentions;
            }
        } else {
            const std::string next_norm1_name = (i + 1 < cfg.num_layers && i + 1 != skip_negative)
                ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
                : std::string{};
            auto [x_next, next_a] = block(
                w_, cfg, std::move(x), i, m, options_, stats, projection_mode,
                [&](const Array& qkv, const std::string& name) {
                    return paired_self_attention(
                        w_, qkv, name, cos_, sin_, negative.cos_, negative.sin_, cfg,
                        projection_mode == ProjectionMode::bf16_fused);
                },
                std::move(pre_norm1),
                next_norm1_name.empty() ? nullptr : &next_norm1_name,
                pipe_prev);
            x = std::move(x_next);
            pre_norm1 = std::move(next_a);
            if (stats) {
                ++stats->shared_blocks;
                stats->isolated_attentions += 2;
            }
        }
        if (!pipe_stage) {
            if (!options_.async_blocks) {
                mx::eval(x);
                if (stats) {
                    ++stats->block_syncs;
                }
            } else if (++pending == 7) {
                std::vector<Array> roots{x};
                if (pre_norm1) {
                    append_norm_roots(roots, *pre_norm1);
                }
                vf::async_eval(std::move(roots));
                pending = 0;
                if (stats) {
                    ++stats->async_evals;
                }
            }
        }
    }
    if (stats) {
        ++stats->shared_steps;
    }
    const auto images = mx::concatenate({rows(x, 0, pixels_), rows(x, split, split + pixels_)}, 0);
    if (residual.measured) {
        residual.measured->emplace(images - mx::concatenate({image, image}, 0));
    }
    return finish(images);
}

Array array_from_bytes_on_gpu(const NativeTensorBytes& bytes) {
    static_assert(sizeof(mx::bfloat16_t) == 2);
    static_assert(sizeof(mx::float16_t) == 2);
    if (!bytes.ptr || (bytes.ndim > 0 && !bytes.shape)) {
        throw std::invalid_argument("invalid tensor bytes descriptor");
    }
    mx::Shape shape = bytes.ndim > 0
        ? mx::Shape(bytes.shape, bytes.shape + bytes.ndim)
        : mx::Shape{};
    size_t elems = 1;
    for (int dim : shape) {
        if (dim <= 0) {
            throw std::invalid_argument("tensor dimension must be positive");
        }
        const size_t dim_sz = static_cast<size_t>(dim);
        if (dim_sz > std::numeric_limits<size_t>::max() / elems) {
            throw std::invalid_argument("tensor element count overflow");
        }
        elems *= dim_sz;
    }
    size_t elem_size = 0;
    switch (bytes.dtype) {
    case NativeDType::f32:
        elem_size = 4;
        break;
    case NativeDType::bf16:
    case NativeDType::f16:
        elem_size = 2;
        break;
    case NativeDType::i8:
    case NativeDType::u8:
        elem_size = 1;
        break;
    default:
        throw std::invalid_argument("unsupported NativeDType");
    }
    if (elems > std::numeric_limits<size_t>::max() / elem_size || bytes.byte_len != elems * elem_size) {
        throw std::invalid_argument("tensor byte_len mismatch");
    }
    switch (bytes.dtype) {
    case NativeDType::f32:
        return Array(reinterpret_cast<const float*>(bytes.ptr), std::move(shape), mx::float32);
    case NativeDType::bf16:
        return Array(reinterpret_cast<const mx::bfloat16_t*>(bytes.ptr), std::move(shape), mx::bfloat16);
    case NativeDType::f16:
        return Array(reinterpret_cast<const mx::float16_t*>(bytes.ptr), std::move(shape), mx::float16);
    case NativeDType::i8:
        return Array(reinterpret_cast<const int8_t*>(bytes.ptr), std::move(shape), mx::int8);
    case NativeDType::u8:
        return Array(reinterpret_cast<const uint8_t*>(bytes.ptr), std::move(shape), mx::uint8);
    }
    throw std::invalid_argument("unsupported NativeDType");
}

Array fuse_tensor_fp32_on_gpu(
    const Array& pristine_base,
    const NativeLoraTensorOp* ops,
    size_t op_count,
    std::optional<mx::Dtype> output_dtype) {
    Array w32 = pristine_base.dtype() == mx::float32
        ? mx::contiguous(pristine_base)
        : mx::astype(pristine_base, mx::float32);
    for (size_t i = 0; i < op_count; ++i) {
        const auto& op = ops[i];
        const int r0 = static_cast<int>(op.target_row_begin);
        const int r1 = static_cast<int>(op.target_row_end);
        const int target_rows = r1 - r0;
        if (target_rows <= 0 || r1 > w32.shape(0)) {
            throw std::invalid_argument("LoRA op target_rows out of bounds");
        }
        Array delta(0.0f);
        if (op.kind == NativeLoraOpKind::low_rank) {
            if (w32.ndim() != 2) {
                throw std::invalid_argument("low-rank LoRA requires 2D target tensor");
            }
            const Array a32 = mx::astype(array_from_bytes_on_gpu(op.down), mx::float32);
            Array b32 = mx::astype(array_from_bytes_on_gpu(op.up), mx::float32);
            const int off = static_cast<int>(op.lora_row_offset);
            if (off > 0 || target_rows < b32.shape(0)) {
                b32 = mx::slice(b32, {off, 0}, {off + target_rows, b32.shape(1)});
            }
            delta = mx::matmul(b32, a32);
        } else {
            Array d32 = mx::astype(array_from_bytes_on_gpu(op.diff), mx::float32);
            const int off = static_cast<int>(op.lora_row_offset);
            if (w32.ndim() == 1) {
                if (off > 0 || target_rows < d32.shape(0)) {
                    d32 = mx::slice(d32, {off}, {off + target_rows});
                }
            } else {
                if (off > 0 || target_rows < d32.shape(0)) {
                    d32 = mx::slice(d32, {off, 0}, {off + target_rows, d32.shape(1)});
                }
            }
            delta = std::move(d32);
        }
        const Array scaled = Array(op.effective_scale, mx::float32) * delta;
        if (r0 == 0 && r1 == w32.shape(0)) {
            w32 = w32 + scaled;
        } else if (w32.ndim() == 1) {
            w32 = mx::slice_update(w32, mx::slice(w32, {r0}, {r1}) + scaled, {r0}, {r1});
        } else {
            const int cols = w32.shape(1);
            w32 = mx::slice_update(
                w32,
                mx::slice(w32, {r0, 0}, {r1, cols}) + scaled,
                {r0, 0},
                {r1, cols});
        }
    }
    if (output_dtype && w32.dtype() != *output_dtype) {
        w32 = mx::astype(w32, *output_dtype);
    }
    mx::eval(w32);
    if (!w32.inputs().empty()) {
        throw std::runtime_error("fused MOSS weight did not materialize independently");
    }
    return w32;
}

namespace {

std::shared_ptr<Weights> clone_dit_weights(const Weights& src) {
    auto dst = std::make_shared<Weights>();
    dst->tensors = src.tensors;
    dst->overrides = src.overrides;
    dst->defaults = src.defaults;
    dst->modes = src.modes;
    dst->validated_convrot_prefixes = src.validated_convrot_prefixes;
    return dst;
}

bool is_dit_loadable_dtype(mx::Dtype dtype) {
    return dtype == mx::float32 || dtype == mx::bfloat16 || dtype == mx::float16
        || dtype == mx::int8 || dtype == mx::uint8;
}

void eval_unevaluated_weights(const Weights& weights) {
    std::vector<Array> batch;
    batch.reserve(32);
    for (const auto& [name, tensor] : weights.tensors) {
        (void)name;
        if (!tensor.is_available()) {
            batch.push_back(tensor);
            if (batch.size() == 32) {
                mx::eval(batch);
                batch.clear();
            }
        }
    }
    if (!batch.empty()) {
        mx::eval(batch);
    }
}

Weights load_lazy_dit_weights_from_fd(int fd, const std::string& label) {
    if (fd < 0) {
        throw std::invalid_argument("Invalid MOSS DiT file descriptor for " + label);
    }
    auto reader = std::make_shared<vf::PinnedFdReader>(fd, label, /*force_nocache=*/true);
    auto [tensors, metadata] = mx::load_safetensors(std::move(reader), mx::Device::cpu);
    (void)metadata;
    Weights weights;
    for (auto& [name, tensor] : tensors) {
        if (tensor.dtype() == mx::uint8 && !is_moss_u8_metadata_key(name)) {
            throw std::runtime_error(
                "MOSS DiT rejects unsupported U8 tensor " + name
                + " (only .comfy_quant or .comfy_attention.config metadata may use U8)");
        }
        if (is_dit_loadable_dtype(tensor.dtype())) {
            weights.tensors.emplace(name, std::move(tensor));
        }
    }
    return weights;
}

} // namespace

MossModel::MossModel(
    Weights dit_weights,
    std::optional<Weights> vae_weights,
    std::string vae_path,
    DenoiseOptions options,
    bool precast_f32,
    bool supports_bf16,
    bool online_convrot)
    : dit_weights_(std::make_shared<Weights>(std::move(dit_weights))),
      vae_weights_(std::move(vae_weights)),
      vae_path_(std::move(vae_path)),
      cfg_(DitConfig::from_weights(*dit_weights_)),
      options_(options),
      precast_f32_(precast_f32),
      exact_block_fp32_(precast_f32 && !options.bf16_fused && supports_bf16),
      resident_block_fp32_(exact_block_fp32_),
      supports_bf16_(supports_bf16),
      online_convrot_capable_(online_convrot),
      online_convrot_active_(online_convrot) {
    validate_and_prepare_dit_weights(*dit_weights_);
}

MossModel::MossModel(
    Weights dit_weights,
    DitConfig cfg,
    std::shared_ptr<const MossDitLayerStream> dit_stream,
    std::optional<Weights> vae_weights,
    std::string vae_path,
    DenoiseOptions options,
    bool precast_f32,
    bool supports_bf16,
    bool online_convrot,
    size_t stream_activation_bytes)
    : dit_weights_(std::make_shared<Weights>(std::move(dit_weights))),
      dit_stream_(std::move(dit_stream)),
      stream_activation_bytes_(stream_activation_bytes),
      vae_weights_(std::move(vae_weights)),
      vae_path_(std::move(vae_path)),
      cfg_(cfg),
      options_(options),
      precast_f32_(precast_f32),
      exact_block_fp32_(precast_f32 && !options.bf16_fused && supports_bf16),
      resident_block_fp32_(exact_block_fp32_),
      supports_bf16_(supports_bf16),
      online_convrot_capable_(online_convrot),
      online_convrot_active_(online_convrot) {
    if (!dit_stream_ || !dit_stream_->active()) {
        validate_and_prepare_dit_weights(*dit_weights_);
    } else {
        for (const auto& [name, tensor] : dit_weights_->tensors) {
            if (tensor.dtype() == mx::uint8 && !is_moss_u8_metadata_key(name)) {
                throw std::runtime_error(
                    "Unsupported uint8 MOSS DiT tensor " + name
                    + " (only .comfy_quant or .comfy_attention.config metadata may be uint8)");
            }
        }
    }
}

MossModel::MossModel(
    std::optional<Weights> vae_weights,
    std::string vae_path,
    DenoiseOptions options,
    bool precast_f32)
    : dit_weights_(std::make_shared<Weights>()),
      vae_weights_(std::move(vae_weights)),
      vae_path_(std::move(vae_path)),
      cfg_(),
      options_(options),
      precast_f32_(precast_f32),
      exact_block_fp32_(false),
      resident_block_fp32_(false),
      supports_bf16_(false) {}

Weights& MossModel::ensure_unique_dit_weights() {
    if (!dit_weights_) {
        dit_weights_ = std::make_shared<Weights>();
    } else if (dit_weights_.use_count() > 1) {
        dit_weights_ = clone_dit_weights(*dit_weights_);
    }
    return *dit_weights_;
}

Weights& MossModel::ensure_staged_weights_for_exact_replay() {
    if (!staged_weights_) {
        staged_weights_ = clone_dit_weights(*dit_weights_);
        if (dit_stream_ && dit_stream_->active()) {
            reattach_stream_sources(*staged_weights_, *dit_stream_);
        }
    }
    return *staged_weights_;
}

bool MossModel::enable_streaming_online_convrot() {
    const auto* env = std::getenv("VESPERFORGE_MOSS_W8A8");
    const bool env_on = !env || std::string_view(env) != "0";
    streaming_online_convrot_ = env_on
        && options_.bf16_fused
        && vf::image_proj::w8a8_nax_available(mx::Device::gpu);
    streaming_convrot_blocks_ = 0;
    streaming_convrot_seconds_ = 0.0;
    return streaming_online_convrot_;
}

void MossModel::load_lazy_dit_fd(int fd, const std::string& label) {
    if (streaming_online_convrot_) {
        throw std::runtime_error(
            "Cannot load lazy MOSS DiT fd while streaming online convrot is enabled");
    }
    auto loaded = load_lazy_dit_weights_from_fd(fd, label);
    dit_weights_ = std::make_shared<Weights>(std::move(loaded));
    dit_stream_.reset();
    staged_weights_.reset();
}

void MossModel::restore_exact_lazy_fd(int fd, const std::string& label) {
    restore_exact_weights(load_lazy_dit_weights_from_fd(fd, label));
}

mx::Dtype MossModel::query_dit_weight_dtype(const std::string& name) const {
    if (dit_weights_ && dit_weights_->has(name)) {
        return dit_weights_->get(name).dtype();
    }
    if (dit_stream_ && dit_stream_->active()) {
        for (const auto& layer_sources : dit_stream_->sources) {
            for (const auto& [key, src] : layer_sources) {
                if (key == name) {
                    if (dit_stream_->cast_fp32 && src.dtype() != mx::float32) {
                        return mx::float32;
                    }
                    return src.dtype();
                }
            }
        }
    }
    throw std::out_of_range("Missing MOSS DiT weight: " + name);
}

Array MossModel::read_dit_weight_f32(const std::string& name) const {
    if (dit_weights_ && dit_weights_->has(name)) {
        const auto& w = dit_weights_->get(name);
        auto f32 = mx::contiguous(mx::astype(w, mx::float32));
        mx::eval(f32);
        return f32;
    }
    if (dit_stream_ && dit_stream_->active()) {
        for (const auto& layer_sources : dit_stream_->sources) {
            for (const auto& [key, src] : layer_sources) {
                if (key == name) {
                    auto loaded = fresh_load(src);
                    auto f32 = mx::contiguous(mx::astype(loaded, mx::float32));
                    mx::eval(f32);
                    return f32;
                }
            }
        }
    }
    throw std::out_of_range("Missing MOSS DiT weight: " + name);
}

void MossModel::insert_pristine_tensor(const std::string& name, const NativeTensorBytes& bytes) {
    if (streaming_online_convrot_ && is_block_weight_name(name)) {
        const auto quant_start = std::chrono::steady_clock::now();
        {
            Array arr = array_from_bytes_on_gpu(bytes);
            quantize_single_block_weight_to_convrot(ensure_unique_dit_weights(), name, arr);
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - quant_start;
        streaming_convrot_seconds_ += elapsed.count();
        ++streaming_convrot_blocks_;
        if ((streaming_convrot_blocks_ % 16) == 0) {
            mx::synchronize();
            mx::clear_cache();
        }
        return;
    }
    Array arr = array_from_bytes_on_gpu(bytes);
    mx::eval(arr);
    ensure_unique_dit_weights().tensors.insert_or_assign(name, std::move(arr));
}

void MossModel::compute_config() {
    cfg_ = DitConfig::from_weights(*dit_weights_);
    supports_bf16_ = supports_bf16_projections_for_config(*dit_weights_, cfg_);
}

struct MossModel::FinalizeState {
    enum class Phase {
        OnlineConvrot,
        ExactFp32,
        EvalRemaining,
    };

    std::shared_ptr<Weights> next;
    std::shared_ptr<const MossDitLayerStream> next_stream;
    DitConfig cfg{};
    bool supports_bf16 = false;
    bool online_convrot = false;
    bool bf16_fused = false;
    bool exact_fp32 = false;
    int resident_limit = 0;
    int next_layer = 0;
    size_t resident_count = 0;
    size_t original_bytes = 0;
    size_t resident_bytes = 0;
    double convrot_seconds = 0.0;
    std::optional<Array> comfy_quant;
    Phase phase = Phase::EvalRemaining;
};

MossModel::~MossModel() = default;
MossModel::MossModel(MossModel&&) noexcept = default;
MossModel& MossModel::operator=(MossModel&&) noexcept = default;

bool MossModel::finalize_dit_weights_step(size_t max_layers, bool timing) {
    try {
        if (!finalize_state_) {
            // Validate read-only invariants before taking ownership of dit_weights_ so env or
            // metadata errors leave dit_weights_ untouched. When block weights will be rewritten
            // in place (online convrot or exact FP32) and dit_weights_ has a single owner, move it
            // directly so replaced BF16 handles drop to refcount zero immediately.
            for (const auto& [name, tensor] : dit_weights_->tensors) {
                if (tensor.dtype() == mx::uint8 && !is_moss_u8_metadata_key(name)) {
                    throw std::runtime_error(
                        "Unsupported uint8 MOSS DiT tensor " + name
                        + " (only .comfy_quant or .comfy_attention.config metadata may be uint8)");
                }
            }
            const auto pre_cfg = DitConfig::from_weights(*dit_weights_);
            const bool pre_bf16 = supports_bf16_projections_for_config(*dit_weights_, pre_cfg);
            const bool will_streaming_convrot = streaming_online_convrot_ && streaming_convrot_blocks_ > 0;
            const bool will_online_convrot = !will_streaming_convrot
                && online_convrot_enabled_for_config(*dit_weights_, pre_cfg, options_);
            const bool will_bf16_fused = !will_streaming_convrot && !will_online_convrot
                && options_.bf16_fused && supports_bf16_fused_for_config(*dit_weights_, pre_cfg);
            const bool will_exact_fp32 = !will_streaming_convrot && !will_online_convrot
                && precast_f32_ && !will_bf16_fused && pre_bf16;
            if (will_online_convrot) {
                validate_online_convrot_block_shapes(*dit_weights_, pre_cfg);
            }
            if (will_exact_fp32 && has_streamable_moss_blocks(*dit_weights_, pre_cfg)) {
                const size_t act_bytes = stream_activation_bytes_ > 0
                    ? stream_activation_bytes_
                    : moss_dit_activation_bytes(4096 + 512, pre_cfg);
                (void)resolve_moss_resident_layers(*dit_weights_, pre_cfg, true, act_bytes);
            }

            auto state = std::make_unique<FinalizeState>();
            if ((will_online_convrot || will_exact_fp32) && dit_weights_.use_count() == 1) {
                state->next = std::move(dit_weights_);
                dit_weights_ = std::make_shared<Weights>();
            } else {
                state->next = clone_dit_weights(*dit_weights_);
            }
            validate_and_prepare_dit_weights(*state->next);
            state->cfg = DitConfig::from_weights(*state->next);
            state->supports_bf16 = supports_bf16_projections_for_config(*state->next, state->cfg);

            if (streaming_online_convrot_ && streaming_convrot_blocks_ > 0) {
                validate_online_convrot_block_shapes(*state->next, state->cfg);
                const size_t expected_blocks = static_cast<size_t>(state->cfg.num_layers) * 4;
                if (streaming_convrot_blocks_ != expected_blocks) {
                    throw std::runtime_error(
                        "Streaming online int8_convrot quantization mismatch with finalized DiT config");
                }
                for (int layer = 0; layer < state->cfg.num_layers; ++layer) {
                    const std::string layer_prefix = "layers." + std::to_string(layer);
                    for (const char* suffix : {".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"}) {
                        if (!vf::image_proj::is_int8_convrot_layer(*state->next, layer_prefix + suffix)) {
                            throw std::runtime_error(
                                "Streaming online int8_convrot missing quantized block " + layer_prefix + suffix);
                        }
                    }
                }
                if (timing) {
                    std::fprintf(stderr, "moss_timing dit_convrot_quantize %.9f\n", streaming_convrot_seconds_);
                }
                mx::synchronize();
                mx::clear_cache();
                state->online_convrot = true;
                state->supports_bf16 = false;
                state->bf16_fused = options_.bf16_fused
                    && supports_bf16_fused_for_config(*state->next, state->cfg);
                state->phase = FinalizeState::Phase::EvalRemaining;
            } else if (online_convrot_enabled_for_config(*state->next, state->cfg, options_)) {
                validate_online_convrot_block_shapes(*state->next, state->cfg);
                state->comfy_quant = make_online_convrot_comfy_quant();
                state->online_convrot = true;
                state->supports_bf16 = false;
                state->phase = FinalizeState::Phase::OnlineConvrot;
                state->next_layer = 0;
            } else {
                state->bf16_fused = options_.bf16_fused
                    && supports_bf16_fused_for_config(*state->next, state->cfg);
                state->exact_fp32 = precast_f32_ && !state->bf16_fused && state->supports_bf16;
                if (has_streamable_moss_blocks(*state->next, state->cfg)) {
                    const size_t act_bytes = stream_activation_bytes_ > 0
                        ? stream_activation_bytes_
                        : moss_dit_activation_bytes(4096 + 512, state->cfg);
                    const int resident = resolve_moss_resident_layers(
                        *state->next, state->cfg, state->exact_fp32, act_bytes);
                    if (resident < state->cfg.num_layers) {
                        auto split = split_moss_streamed_layers(
                            *state->next, state->cfg, resident, state->exact_fp32);
                        if (split.active()) {
                            state->next_stream = std::make_shared<MossDitLayerStream>(std::move(split));
                        }
                    }
                }
                if (state->exact_fp32) {
                    state->resident_limit = state->next_stream
                        ? state->next_stream->resident_layers
                        : state->cfg.num_layers;
                    if (state->resident_limit < 0 || state->resident_limit > state->cfg.num_layers) {
                        throw std::runtime_error("FP32 residency layer limit out of range");
                    }
                    for (const auto& [name, _] : state->next->tensors) {
                        if (is_block_weight_name(name)
                            && parse_moss_layer_index(name, state->cfg.num_layers) < 0) {
                            throw std::runtime_error(
                                "Unexpected MOSS block weight outside model layers: " + name);
                        }
                    }
                    state->phase = FinalizeState::Phase::ExactFp32;
                    state->next_layer = 0;
                } else {
                    state->phase = FinalizeState::Phase::EvalRemaining;
                }
            }
            finalize_state_ = std::move(state);
        }

        auto& st = *finalize_state_;
        const size_t clamped_layers = std::max<size_t>(1, max_layers);
        const int step_layers = clamped_layers > static_cast<size_t>(st.cfg.num_layers)
            ? st.cfg.num_layers
            : static_cast<int>(clamped_layers);
        static constexpr const char* kBlockSuffixes[] = {
            ".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down",
        };

        if (st.phase == FinalizeState::Phase::OnlineConvrot) {
            const auto quant_start = std::chrono::steady_clock::now();
            const int end_layer = std::min(st.cfg.num_layers, st.next_layer + step_layers);
            std::vector<Array> batch;
            std::vector<Array> scale_checks;
            batch.reserve(4 * 4 * 2);
            scale_checks.reserve(4 * 4);
            for (int layer = st.next_layer; layer < end_layer; ++layer) {
                const std::string layer_prefix = "layers." + std::to_string(layer);
                for (const char* suffix : kBlockSuffixes) {
                    const std::string prefix = layer_prefix + suffix;
                    const std::string weight_key = prefix + ".weight";
                    if (st.next->has(prefix + ".scales")
                        || st.next->has(prefix + ".comfy_quant")
                        || st.next->has(prefix + ".weight_scale")) {
                        throw std::runtime_error(
                            "Online int8_convrot quantization rejects existing quantization metadata on " + prefix);
                    }
                    auto it = st.next->tensors.find(weight_key);
                    if (it == st.next->tensors.end()) {
                        throw std::runtime_error("Missing MOSS block weight " + weight_key);
                    }
                    const Array w_bf16 = it->second;
                    if (w_bf16.dtype() != mx::bfloat16 || w_bf16.ndim() != 2
                        || w_bf16.shape(1) <= 0 || (w_bf16.shape(1) % 256) != 0) {
                        throw std::runtime_error(
                            "Online int8_convrot quantization expects 2D BF16 block weight with K % 256 == 0: "
                            + weight_key);
                    }
                    auto q = vf::image_proj::rotate_quantize_h256(w_bf16);
                    Array scale_1d = mx::contiguous(mx::reshape(q.x_scale, {w_bf16.shape(0)}));
                    batch.push_back(q.x_q);
                    batch.push_back(scale_1d);
                    scale_checks.push_back(mx::all(mx::isfinite(scale_1d)));
                    it->second = std::move(q.x_q);
                    st.next->tensors.insert_or_assign(prefix + ".weight_scale", std::move(scale_1d));
                    st.next->tensors.insert_or_assign(prefix + ".comfy_quant", *st.comfy_quant);
                }
                if (((layer + 1) % 4) == 0 || layer + 1 == end_layer) {
                    for (const auto& ok : scale_checks) {
                        batch.push_back(ok);
                    }
                    mx::eval(batch);
                    for (const auto& ok : scale_checks) {
                        if (!ok.item<bool>()) {
                            throw std::runtime_error(
                                "Non-finite scale during online int8_convrot quantization");
                        }
                    }
                    batch.clear();
                    scale_checks.clear();
                    mx::synchronize();
                    mx::clear_cache();
                }
            }
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - quant_start;
            st.convrot_seconds += elapsed.count();
            st.next_layer = end_layer;
            if (st.next_layer >= st.cfg.num_layers) {
                vf::image_proj::prepare_convrot_weights(*st.next);
                if (timing) {
                    std::fprintf(stderr, "moss_timing dit_convrot_quantize %.9f\n", st.convrot_seconds);
                }
                st.bf16_fused = options_.bf16_fused
                    && supports_bf16_fused_for_config(*st.next, st.cfg);
                st.phase = FinalizeState::Phase::EvalRemaining;
            }
            return false;
        }

        if (st.phase == FinalizeState::Phase::ExactFp32) {
            const int end_layer = std::min(st.cfg.num_layers, st.next_layer + step_layers);
            size_t converted_in_step = 0;
            for (int layer = st.next_layer; layer < end_layer; ++layer) {
                const std::string layer_prefix = "layers." + std::to_string(layer);
                for (const char* suffix : kBlockSuffixes) {
                    const std::string weight_key = layer_prefix + suffix + ".weight";
                    auto it = st.next->tensors.find(weight_key);
                    if (it == st.next->tensors.end()) {
                        continue;
                    }
                    Array& weight = it->second;
                    if (layer >= st.resident_limit) {
                        if (is_unevaluated_load(weight)) {
                            throw std::runtime_error(
                                "Unexpected unevaluated MOSS block weight outside resident FP32 range: "
                                + weight_key);
                        }
                        if (weight.dtype() == mx::bfloat16 && weight.ndim() == 2) {
                            auto converted = mx::astype(weight, mx::float32);
                            mx::eval(converted);
                            weight = std::move(converted);
                            ++converted_in_step;
                            if ((converted_in_step % 16) == 0) {
                                mx::synchronize();
                                mx::clear_cache();
                            }
                        }
                        continue;
                    }
                    if (weight.ndim() != 2) {
                        throw std::runtime_error("FP32 residency expects dense BF16 MOSS block weights");
                    }
                    if (weight.dtype() == mx::float32) {
                        if (!weight.is_available() || !weight.inputs().empty()) {
                            mx::eval(weight);
                        }
                        st.original_bytes += weight.size() * weight.itemsize();
                        st.resident_bytes += weight.size() * weight.itemsize();
                        ++st.resident_count;
                        continue;
                    }
                    if (weight.dtype() != mx::bfloat16) {
                        throw std::runtime_error("FP32 residency expects dense BF16 MOSS block weights");
                    }
                    st.original_bytes += weight.size() * weight.itemsize();
                    auto converted = mx::astype(weight, mx::float32);
                    mx::eval(converted);
                    if (converted.buffer().raw_ptr() == weight.buffer().raw_ptr() || !converted.inputs().empty()) {
                        throw std::runtime_error("FP32 MOSS weight did not acquire independent storage");
                    }
                    st.resident_bytes += converted.size() * converted.itemsize();
                    weight = std::move(converted);
                    ++st.resident_count;
                    ++converted_in_step;
                    if ((converted_in_step % 16) == 0) {
                        mx::synchronize();
                        mx::clear_cache();
                    }
                }
            }
            if (converted_in_step > 0 && (converted_in_step % 16) != 0) {
                mx::synchronize();
                mx::clear_cache();
            }
            st.next_layer = end_layer;
            if (st.next_layer >= st.cfg.num_layers) {
                const size_t expected = static_cast<size_t>(st.resident_limit) * 4;
                if (st.resident_count != expected) {
                    throw std::runtime_error("FP32 residency expects 4 * resident_layers MOSS block weights");
                }
                if (timing && st.resident_limit > 0) {
                    std::fprintf(stderr, "moss_fp32_weights count=%zu source_bytes=%zu resident_bytes=%zu\n",
                                 st.resident_count, st.original_bytes, st.resident_bytes);
                }
                st.phase = FinalizeState::Phase::EvalRemaining;
            }
            return false;
        }

        // Phase::EvalRemaining: evaluate remaining lazy tensors in bounded batches.
        const size_t eval_budget = max_layers == std::numeric_limits<size_t>::max()
            ? std::numeric_limits<size_t>::max()
            : std::max<size_t>(16, clamped_layers * 16);
        size_t evaluated = 0;
        bool has_more = false;
        std::vector<Array> batch;
        batch.reserve(32);
        for (const auto& [name, tensor] : st.next->tensors) {
            (void)name;
            if (!tensor.is_available()) {
                if (evaluated >= eval_budget) {
                    has_more = true;
                    break;
                }
                batch.push_back(tensor);
                ++evaluated;
                if (batch.size() == 32) {
                    mx::eval(batch);
                    batch.clear();
                }
            }
        }
        if (!batch.empty()) {
            mx::eval(batch);
        }
        if (has_more) {
            mx::synchronize();
            mx::clear_cache();
            return false;
        }
        if (st.online_convrot || st.exact_fp32 || evaluated > 0) {
            mx::synchronize();
            mx::clear_cache();
        }
        // Commit finalized state after all fallible steps succeed.
        streaming_online_convrot_ = false;
        streaming_convrot_blocks_ = 0;
        streaming_convrot_seconds_ = 0.0;
        dit_weights_ = std::move(st.next);
        dit_stream_ = std::move(st.next_stream);
        staged_weights_.reset();
        cfg_ = st.cfg;
        supports_bf16_ = st.supports_bf16;
        online_convrot_capable_ = st.online_convrot;
        online_convrot_active_ = st.online_convrot;
        options_.bf16_fused = st.bf16_fused;
        exact_block_fp32_ = st.exact_fp32;
        resident_block_fp32_ = st.exact_fp32;
        finalize_state_.reset();
        return true;
    } catch (...) {
        finalize_state_.reset();
        throw;
    }
}

void MossModel::finalize_dit_weights(bool timing) {
    while (!finalize_dit_weights_step(std::numeric_limits<size_t>::max(), timing)) {
    }
}

void MossModel::clear_online_convrot_metadata(Weights& target) const {
    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer);
        for (const char* suffix : {".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"}) {
            const auto layer_prefix = prefix + suffix;
            target.tensors.erase(layer_prefix + ".comfy_quant");
            target.tensors.erase(layer_prefix + ".weight_scale");
            target.validated_convrot_prefixes.erase(layer_prefix);
        }
    }
}

void MossModel::ensure_online_convrot_weights(bool timing) {
    if (!needs_online_convrot_requant()) {
        return;
    }
    std::shared_ptr<Weights> next;
    if (dit_weights_.use_count() == 1) {
        if (dit_stream_ && dit_stream_->active()) {
            auto check = clone_dit_weights(*dit_weights_);
            reattach_stream_sources(*check, *dit_stream_);
            validate_online_convrot_block_shapes(*check, cfg_);
        } else {
            validate_online_convrot_block_shapes(*dit_weights_, cfg_);
        }
        next = std::move(dit_weights_);
        dit_weights_ = std::make_shared<Weights>();
        if (dit_stream_ && dit_stream_->active()) {
            reattach_stream_sources(*next, *dit_stream_);
            dit_stream_.reset();
        }
    } else {
        next = clone_dit_weights(*dit_weights_);
        if (dit_stream_ && dit_stream_->active()) {
            reattach_stream_sources(*next, *dit_stream_);
        }
    }
    const auto quant_start = std::chrono::steady_clock::now();
    try {
        quantize_dit_blocks_to_convrot_in_place(*next, cfg_);
    } catch (...) {
        next.reset();
        mx::synchronize();
        mx::clear_cache();
        throw;
    }
    if (timing) {
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - quant_start;
        std::fprintf(stderr, "moss_timing dit_convrot_quantize %.9f\n", elapsed.count());
    }
    mx::synchronize();
    mx::clear_cache();
    dit_weights_ = std::move(next);
    dit_stream_.reset();
    online_convrot_active_ = true;
}

std::shared_ptr<const Weights> MossModel::make_online_convrot_snapshot(bool timing) const {
    auto next = clone_dit_weights(*dit_weights_);
    if (dit_stream_ && dit_stream_->active()) {
        reattach_stream_sources(*next, *dit_stream_);
    }
    const auto quant_start = std::chrono::steady_clock::now();
    quantize_dit_blocks_to_convrot_in_place(*next, cfg_);
    if (timing) {
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - quant_start;
        std::fprintf(stderr, "moss_timing dit_convrot_quantize %.9f\n", elapsed.count());
    }
    return next;
}

bool MossModel::has_exact_dit_weights() const {
    if (!dit_weights_) {
        return false;
    }
    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer);
        for (const char* suffix : {".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"}) {
            const auto layer_prefix = prefix + suffix;
            const auto weight_key = layer_prefix + ".weight";
            const Array* weight_ptr = nullptr;
            if (dit_weights_->has(weight_key)) {
                weight_ptr = &dit_weights_->get(weight_key);
            } else if (dit_stream_ && dit_stream_->is_streamed(layer)) {
                for (const auto& [k, v] : dit_stream_->sources[static_cast<size_t>(layer)]) {
                    if (k == weight_key) {
                        weight_ptr = &v;
                        break;
                    }
                }
            }
            if (!weight_ptr) {
                return false;
            }
            if (online_convrot_capable_) {
                const auto dt = weight_ptr->dtype();
                if ((dt != mx::bfloat16 && dt != mx::float32)
                    || dit_weights_->has(layer_prefix + ".comfy_quant")
                    || dit_weights_->has(layer_prefix + ".weight_scale")) {
                    return false;
                }
            }
        }
    }
    return true;
}

void MossModel::begin_exact_restore_lazy_fd(int fd, const std::string& label) {
    Weights loaded = load_lazy_dit_weights_from_fd(fd, label);
    auto staged = clone_dit_weights(*dit_weights_);
    if (dit_stream_ && dit_stream_->active()) {
        reattach_stream_sources(*staged, *dit_stream_);
    }
    if (online_convrot_capable_) {
        clear_online_convrot_metadata(*staged);
    }
    for (auto& [name, tensor] : loaded.tensors) {
        staged->tensors.insert_or_assign(name, std::move(tensor));
    }
    staged_weights_ = std::move(staged);
    exact_restore_tx_active_ = true;
}

void MossModel::commit_exact_restore() {
    std::shared_ptr<Weights> next;
    if (staged_weights_) {
        next = std::move(staged_weights_);
        exact_restore_tx_active_ = false;
    } else {
        next = clone_dit_weights(*dit_weights_);
    }
    if (online_convrot_capable_) {
        clear_online_convrot_metadata(*next);
    }
    validate_and_prepare_dit_weights(*next);
    std::shared_ptr<const MossDitLayerStream> next_stream;
    if (has_streamable_moss_blocks(*next, cfg_)) {
        const size_t act_bytes = stream_activation_bytes_ > 0
            ? stream_activation_bytes_
            : moss_dit_activation_bytes(4096 + 512, cfg_);
        const int resident = resolve_moss_resident_layers(*next, cfg_, resident_block_fp32_, act_bytes);
        if (resident < cfg_.num_layers) {
            auto split = split_moss_streamed_layers(*next, cfg_, resident, resident_block_fp32_);
            if (split.active()) {
                next_stream = std::make_shared<MossDitLayerStream>(std::move(split));
            }
        }
    }
    if (resident_block_fp32_) {
        const int limit = next_stream ? next_stream->resident_layers : cfg_.num_layers;
        materialize_dit_weights_for_config(*next, cfg_, false, limit);
    }
    eval_unevaluated_weights(*next);
    if (resident_block_fp32_) {
        mx::synchronize();
        mx::clear_cache();
    }
    // Atomic noexcept publish after all fallible steps succeed.
    dit_weights_ = std::move(next);
    dit_stream_ = std::move(next_stream);
    staged_weights_.reset();
    exact_restore_tx_active_ = false;
    if (online_convrot_capable_) {
        online_convrot_active_ = false;
    }
}

void MossModel::abort_exact_restore() noexcept {
    if (exact_restore_tx_active_) {
        staged_weights_.reset();
        exact_restore_tx_active_ = false;
    }
}

void MossModel::finish_exact_restore() {
    commit_exact_restore();
}

void MossModel::restore_exact_weights(Weights loaded) {
    auto next = clone_dit_weights(*dit_weights_);
    if (dit_stream_ && dit_stream_->active()) {
        reattach_stream_sources(*next, *dit_stream_);
    }
    if (online_convrot_capable_) {
        clear_online_convrot_metadata(*next);
    }
    for (auto& [name, tensor] : loaded.tensors) {
        next->tensors.insert_or_assign(name, std::move(tensor));
    }
    validate_and_prepare_dit_weights(*next);
    std::shared_ptr<const MossDitLayerStream> next_stream;
    if (has_streamable_moss_blocks(*next, cfg_)) {
        const size_t act_bytes = stream_activation_bytes_ > 0
            ? stream_activation_bytes_
            : moss_dit_activation_bytes(4096 + 512, cfg_);
        const int resident = resolve_moss_resident_layers(*next, cfg_, resident_block_fp32_, act_bytes);
        if (resident < cfg_.num_layers) {
            auto split = split_moss_streamed_layers(*next, cfg_, resident, resident_block_fp32_);
            if (split.active()) {
                next_stream = std::make_shared<MossDitLayerStream>(std::move(split));
            }
        }
    }
    if (resident_block_fp32_) {
        const int limit = next_stream ? next_stream->resident_layers : cfg_.num_layers;
        materialize_dit_weights_for_config(*next, cfg_, false, limit);
    }
    eval_unevaluated_weights(*next);
    if (resident_block_fp32_) {
        mx::synchronize();
        mx::clear_cache();
    }
    dit_weights_ = std::move(next);
    dit_stream_ = std::move(next_stream);
    staged_weights_.reset();
    if (online_convrot_capable_) {
        online_convrot_active_ = false;
    }
}

const Weights& MossModel::vae_weights() const {
    if (!vae_weights_) {
        if (vae_path_.empty()) {
            throw std::runtime_error("VAE weights not loaded and no path configured");
        }
        vae_weights_.emplace(load_safetensors_filtered(vae_path_.c_str()));
    }
    return *vae_weights_;
}

void MossModel::set_vae_weights(Weights vae_weights) {
    vae_weights_.emplace(std::move(vae_weights));
}

void MossModel::release_dit_weights() {
    staged_weights_.reset();
    dit_stream_.reset();
    dit_weights_ = std::make_shared<Weights>();
    // Drain in-flight GPU work and completion handlers before clearing the cache so freed DiT
    // buffers return to the allocator before the VAE loads.
    if (mx::default_device() == mx::Device::gpu) {
        gpu_fence();
    }
    mx::clear_cache();
}

void MossModel::gpu_fence() const {
    mx::synchronize(mx::default_stream(mx::Device::gpu));
}

void MossModel::begin_lora_transaction() {
    staged_weights_ = clone_dit_weights(*dit_weights_);
    if (dit_stream_ && dit_stream_->active()) {
        reattach_stream_sources(*staged_weights_, *dit_stream_);
    }
    lora_tx_active_ = true;
}

void MossModel::commit_lora_transaction() {
    if (!lora_tx_active_) {
        return;
    }
    if (staged_weights_) {
        const bool had_stream = dit_stream_ && dit_stream_->active();
        const bool cast_fp32 = had_stream ? dit_stream_->cast_fp32 : resident_block_fp32_;
        auto candidate = clone_dit_weights(*staged_weights_);
        std::shared_ptr<const MossDitLayerStream> next_stream;
        if (had_stream && has_streamable_moss_blocks(*candidate, cfg_)) {
            const size_t act_bytes = stream_activation_bytes_ > 0
                ? stream_activation_bytes_
                : moss_dit_activation_bytes(4096 + 512, cfg_);
            const int resident = resolve_moss_resident_layers(
                *candidate, cfg_, cast_fp32, act_bytes);
            if (resident < cfg_.num_layers) {
                auto split = split_moss_streamed_layers(
                    *candidate, cfg_, resident, cast_fp32);
                if (split.active()) {
                    next_stream = std::make_shared<MossDitLayerStream>(std::move(split));
                }
            }
        }
        eval_unevaluated_weights(*candidate);
        // Atomic noexcept publish; any throw above leaves dit_weights_/dit_stream_ unchanged.
        dit_weights_ = std::move(candidate);
        dit_stream_ = std::move(next_stream);
        staged_weights_.reset();
    }
    lora_tx_active_ = false;
}

void MossModel::abort_lora_transaction() {
    if (lora_tx_active_) {
        staged_weights_.reset();
        lora_tx_active_ = false;
    }
}

void MossModel::restore_pristine_tensor(
    const std::string& name,
    const NativeTensorBytes& bytes,
    bool is_block) {
    Array base = array_from_bytes_on_gpu(bytes);
    if (active_exact_replays_ > 0) {
        Weights& staged = ensure_staged_weights_for_exact_replay();
        if (is_block && online_convrot_capable_) {
            mx::eval(base);
            staged.tensors.insert_or_assign(name, std::move(base));
            const std::string prefix = name.substr(0, name.size() - 7);
            staged.tensors.erase(prefix + ".comfy_quant");
            staged.tensors.erase(prefix + ".weight_scale");
            staged.validated_convrot_prefixes.erase(prefix);
        } else if (is_block && resident_block_fp32_) {
            Array w32 = mx::astype(base, mx::float32);
            mx::eval(w32);
            staged.tensors.insert_or_assign(name, std::move(w32));
        } else {
            mx::eval(base);
            staged.tensors.insert_or_assign(name, std::move(base));
        }
        return;
    }
    Weights& target = (lora_tx_active_ && staged_weights_) ? *staged_weights_ : ensure_unique_dit_weights();
    if (is_block && online_convrot_capable_) {
        if (!online_convrot_active_) {
            mx::eval(base);
            target.tensors.insert_or_assign(name, std::move(base));
            const std::string prefix = name.substr(0, name.size() - 7);
            target.tensors.erase(prefix + ".comfy_quant");
            target.tensors.erase(prefix + ".weight_scale");
            target.validated_convrot_prefixes.erase(prefix);
        } else {
            quantize_single_block_weight_to_convrot(target, name, base);
        }
    } else if (is_block && resident_block_fp32_) {
        Array w32 = mx::astype(base, mx::float32);
        mx::eval(w32);
        target.tensors.insert_or_assign(name, std::move(w32));
    } else {
        mx::eval(base);
        target.tensors.insert_or_assign(name, std::move(base));
    }
}

void MossModel::apply_lora_to_tensor(
    const std::string& name,
    const NativeTensorBytes& pristine_bytes,
    const NativeLoraTensorOp* ops,
    size_t op_count,
    bool is_block) {
    if (pristine_bytes.dtype == NativeDType::i8 || pristine_bytes.dtype == NativeDType::u8) {
        throw std::runtime_error("LoRA fusion on quantized MOSS weight " + name + " is not supported");
    }
    Array base = array_from_bytes_on_gpu(pristine_bytes);
    // The BF16 path replays with the resident checkpoint dtype.
    const mx::Dtype target_dtype = (is_block && resident_block_fp32_)
        ? mx::float32
        : base.dtype();
    Array fused = fuse_tensor_fp32_on_gpu(base, ops, op_count, target_dtype);
    if (exact_restore_tx_active_ && staged_weights_) {
        staged_weights_->tensors.insert_or_assign(name, std::move(fused));
        if (is_block && online_convrot_capable_) {
            const std::string prefix = name.substr(0, name.size() - 7);
            staged_weights_->tensors.erase(prefix + ".comfy_quant");
            staged_weights_->tensors.erase(prefix + ".weight_scale");
            staged_weights_->validated_convrot_prefixes.erase(prefix);
        }
        return;
    }
    if (active_exact_replays_ > 0) {
        Weights& staged = ensure_staged_weights_for_exact_replay();
        staged.tensors.insert_or_assign(name, std::move(fused));
        if (is_block && online_convrot_capable_) {
            const std::string prefix = name.substr(0, name.size() - 7);
            staged.tensors.erase(prefix + ".comfy_quant");
            staged.tensors.erase(prefix + ".weight_scale");
            staged.validated_convrot_prefixes.erase(prefix);
        }
        return;
    }
    Weights& target = (lora_tx_active_ && staged_weights_) ? *staged_weights_ : ensure_unique_dit_weights();
    if (is_block && online_convrot_capable_) {
        if (!online_convrot_active_) {
            target.tensors.insert_or_assign(name, std::move(fused));
            const std::string prefix = name.substr(0, name.size() - 7);
            target.tensors.erase(prefix + ".comfy_quant");
            target.tensors.erase(prefix + ".weight_scale");
            target.validated_convrot_prefixes.erase(prefix);
        } else {
            quantize_single_block_weight_to_convrot(target, name, fused);
        }
    } else {
        target.tensors.insert_or_assign(name, std::move(fused));
    }
}

MossRun::MossRun(
    MossModel& model,
    const Array& positive_encoded,
    const Array* negative_encoded,
    const Array& initial_noise_nchw,
    std::vector<float> sigmas,
    int height_lat,
    int width_lat,
    float guidance,
    bool paired,
    bool record_dump,
    bool release_dit_on_finish,
    bool timing,
    Sampler sampler,
    bool exact)
    : model_(model),
      run_weights_(model.dit_weights_snapshot()),
      run_stream_(model.dit_stream_snapshot()),
      pixels_(height_lat * width_lat),
      sigmas_(std::move(sigmas)),
      total_steps_(sigmas_.size() >= 2 ? sigmas_.size() - 1 : 0),
      guidance_(guidance),
      paired_cfg_(paired && negative_encoded != nullptr && !model.options().bound_high_resolution(pixels_)),
      use_bf16_fused_(model.options().bf16_fused && !exact),
      record_dump_(record_dump),
      release_dit_on_finish_(release_dit_on_finish),
      timing_(timing),
      pos_ctx_(build_denoiser_context(
          model.dit_weights(), model.config(),
          mx::astype(positive_encoded, mx::float32),
          height_lat, width_lat)),
      initial_noise_nchw_(initial_noise_nchw),
      latent_(mx::transpose(initial_noise_nchw, {0, 2, 3, 1})),
      sampler_(sampler) {
    if (total_steps_ == 0) {
        throw std::invalid_argument("MossRun requires at least 2 sigmas");
    }
    if (negative_encoded != nullptr) {
        neg_ctx_.emplace(build_denoiser_context(
            model.dit_weights(), model.config(),
            mx::astype(*negative_encoded, mx::float32),
            height_lat, width_lat));
    }
    step_seconds_.reserve(total_steps_);
    if (exact) {
        // Like a stock replay, an exact run reads the exact block weights. When the model released the DiT
        // before a previous decode or converted block weights online, the owner restores them before `advance`.
        model_.acquire_exact_replay();
        holding_exact_replay_ = true;
        awaiting_exact_weights_ = !model_.has_exact_dit_weights();
    } else if (use_bf16_fused_ && model_.online_convrot_capable() && !model_.online_convrot_active()) {
        if (model_.active_exact_replays() == 0) {
            run_weights_.reset();
            run_stream_.reset();
            model_.ensure_online_convrot_weights(timing_);
            run_weights_ = model_.dit_weights_snapshot();
            run_stream_ = model_.dit_stream_snapshot();
        } else {
            run_weights_ = model_.make_online_convrot_snapshot(timing_);
            run_stream_.reset();
        }
    }
}

MossRun::~MossRun() {
    if (holding_exact_replay_) {
        model_.release_exact_replay();
        holding_exact_replay_ = false;
    }
}

MossRunStepProgress MossRun::progress() const {
    return MossRunStepProgress{
        done_,
        image_.has_value(),
        step_index_,
        total_steps_,
        cursor_.active ? static_cast<size_t>(cursor_.next_block) : 0,
        static_cast<size_t>(model_.config().num_layers),
        0,
    };
}

size_t MossRun::paused_bytes(bool record_dump) const {
    size_t bytes = initial_noise_nchw_.nbytes() + latent_.nbytes();
    for (const auto* ctx : {&pos_ctx_, neg_ctx_ ? &*neg_ctx_ : nullptr}) {
        if (ctx) {
            bytes += ctx->cos.nbytes() + ctx->sin.nbytes() + ctx->text.nbytes();
            bytes += record_dump ? latent_.nbytes() : 0;
        }
    }
    return bytes;
}

const Array& MossRun::image() const {
    if (!image_) {
        throw std::runtime_error("MossRun image requested before VAE decode finished");
    }
    return *image_;
}

double MossRun::first_step_seconds() const {
    return step_seconds_.empty() ? 0.0 : step_seconds_.front();
}

double MossRun::steady_percentile(double fraction) const {
    if (step_seconds_.size() <= 1) {
        return 0.0;
    }
    std::vector<double> sorted(step_seconds_.begin() + 1, step_seconds_.end());
    std::ranges::sort(sorted);
    return percentile_sorted(sorted, fraction);
}

MossRunStepProgress MossRun::advance(size_t max_blocks) {
    using Clock = std::chrono::steady_clock;
    if (done_) {
        return progress();
    }
    if (max_blocks == 0) {
        throw std::invalid_argument("MossRun::advance requires max_blocks >= 1");
    }
    if (awaiting_exact_weights_ && !model_.has_exact_dit_weights()) {
        throw std::runtime_error("MOSS exact run or stock replay needs the exact DiT weights restored first");
    }

    size_t budget = max_blocks;
    size_t total_executed = 0;

    while (!done_ && budget > 0) {
        if (awaiting_exact_weights_) {
            if (!model_.has_exact_dit_weights()) {
                break;
            }
            awaiting_exact_weights_ = false;
            run_weights_ = model_.dit_weights_snapshot();
            run_stream_ = model_.dit_stream_snapshot();
        }
        const size_t i = step_index_;
        const bool bf16_fused_step = use_bf16_fused_;
        const auto proj_mode = bf16_fused_step ? ProjectionMode::bf16_fused : ProjectionMode::fp32;

        auto trigger_stock_replay = [&]() {
            stock_replayed_ = true;
            use_bf16_fused_ = false;
            step_index_ = 0;
            full_steps_ = 0;
            bf16_steps_ = 0;
            ++nonfinite_fallbacks_;
            step_seconds_.clear();
            current_step_accum_seconds_ = 0.0;
            sampler_.reset();
            flow_cond_0_.reset();
            flow_uncond_0_.reset();
            cursor_ = DitStepCursor{};
            neg_cursor_.reset();
            image_.reset();
            latent_ = mx::transpose(initial_noise_nchw_, {0, 2, 3, 1});
            // The replay reads the exact block weights. When the model released the DiT before
            // the VAE decode, `advance` returns until the owner restores them from disk.
            if (!holding_exact_replay_) {
                model_.acquire_exact_replay();
                holding_exact_replay_ = true;
            }
            awaiting_exact_weights_ = !model_.has_exact_dit_weights();
            run_weights_ = awaiting_exact_weights_ ? nullptr : model_.dit_weights_snapshot();
            run_stream_ = awaiting_exact_weights_ ? nullptr : model_.dit_stream_snapshot();
        };
        auto release_exact_replay_hold = [&]() {
            if (holding_exact_replay_) {
                model_.release_exact_replay();
                holding_exact_replay_ = false;
            }
        };
        auto finalize_step_image = [&]() -> bool {
            if (pause_before_decode_) {
                // Keep only the latent and what a stock replay reads while other images denoise.
                mx::eval(latent_);
                run_weights_.reset();
                run_stream_.reset();
                sampler_.reset();
                release_exact_replay_hold();
                pause_before_decode_ = false;
                awaiting_decode_ = true;
                return true;
            }
            const bool may_replay = mixed_ever_used_ && !stock_replayed_;
            if (release_dit_on_finish_) {
                run_weights_.reset();
                run_stream_.reset();
                model_.release_dit_weights();
            }
            auto decoded = decode_image(model_.vae_weights(), latent_);
            if (may_replay) {
                mx::eval(decoded.image, decoded.finite);
            } else {
                mx::eval(decoded.image);
            }
            awaiting_decode_ = false;
            image_.emplace(std::move(decoded.image));
            if (may_replay && !decoded.finite.item<bool>()) {
                trigger_stock_replay();
                return false;
            }
            release_exact_replay_hold();
            done_ = true;
            return true;
        };

        if (awaiting_decode_) {
            if (!finalize_step_image()) {
                continue;
            }
            break;
        }
        const Weights& active_weights = *run_weights_;

        if (!cursor_.active) {
            const auto step_start = Clock::now();
            const float sigma = sigmas_[i];
            const float next_sigma = sigmas_[i + 1];
            if (paired_cfg_) {
                cursor_ = begin_dit_step(
                    active_weights,
                    model_.config(),
                    pos_ctx_.text,
                    &neg_ctx_->text,
                    pixels_,
                    latent_,
                    sigma,
                    next_sigma,
                    guidance_,
                    -1,
                    proj_mode,
                    true,
                    record_dump_ && i == 0);
            } else {
                cursor_ = begin_dit_step(
                    active_weights,
                    model_.config(),
                    pos_ctx_.text,
                    nullptr,
                    pixels_,
                    latent_,
                    sigma,
                    next_sigma,
                    guidance_,
                    -1,
                    proj_mode,
                    false,
                    record_dump_ && i == 0);
            }
            current_step_accum_seconds_ = std::chrono::duration<double>(Clock::now() - step_start).count();
        }

        const auto chunk_start = Clock::now();
        int executed = 0;
        const int step_budget = budget > static_cast<size_t>(std::numeric_limits<int>::max())
            ? std::numeric_limits<int>::max()
            : static_cast<int>(budget);
        if (!neg_cursor_) {
            const bool pos_blocks_done = advance_dit_blocks(
                active_weights,
                model_.config(),
                pos_ctx_.cos,
                pos_ctx_.sin,
                neg_ctx_ ? &neg_ctx_->cos : nullptr,
                neg_ctx_ ? &neg_ctx_->sin : nullptr,
                pixels_,
                model_.options(),
                timing_ ? &stats_ : nullptr,
                cursor_,
                step_budget,
                executed,
                run_stream_.get());
            budget -= static_cast<size_t>(executed);
            total_executed += static_cast<size_t>(executed);
            current_step_accum_seconds_ += std::chrono::duration<double>(Clock::now() - chunk_start).count();

            if (!pos_blocks_done) {
                break;
            }
            if (!paired_cfg_ && neg_ctx_) {
                neg_cursor_.emplace(begin_dit_step(
                    active_weights,
                    model_.config(),
                    neg_ctx_->text,
                    nullptr,
                    pixels_,
                    latent_,
                    sigmas_[i],
                    sigmas_[i + 1],
                    guidance_,
                    -1,
                    proj_mode,
                    false,
                    false));
                if (budget == 0) {
                    break;
                }
                continue;
            }
        } else {
            const bool neg_blocks_done = advance_dit_blocks(
                active_weights,
                model_.config(),
                neg_ctx_->cos,
                neg_ctx_->sin,
                nullptr,
                nullptr,
                pixels_,
                model_.options(),
                timing_ ? &stats_ : nullptr,
                *neg_cursor_,
                step_budget,
                executed,
                run_stream_.get());
            budget -= static_cast<size_t>(executed);
            total_executed += static_cast<size_t>(executed);
            current_step_accum_seconds_ += std::chrono::duration<double>(Clock::now() - chunk_start).count();

            if (!neg_blocks_done) {
                break;
            }
        }

        const auto finish_start = Clock::now();
        Array candidate_latent(0.0f);
        if (!paired_cfg_ && neg_cursor_) {
            const auto pos_output_rows = rows(cursor_.x, 0, pixels_);
            const auto neg_output_rows = rows(neg_cursor_->x, 0, pixels_);
            const auto flow_cond_raw = mx::reshape(
                output_projection(
                    active_weights,
                    model_.config(),
                    pos_output_rows,
                    *cursor_.mod,
                    model_.options()),
                latent_.shape());
            const auto flow_cond = mx::astype(flow_cond_raw, mx::float32);
            const auto flow_uncond_raw = mx::reshape(
                output_projection(
                    active_weights,
                    model_.config(),
                    neg_output_rows,
                    *neg_cursor_->mod,
                    model_.options()),
                latent_.shape());
            const auto flow_uncond = mx::astype(flow_uncond_raw, mx::float32);
            if (record_dump_ && i == 0) {
                flow_cond_0_.emplace(mx::transpose(flow_cond, {0, 3, 1, 2}));
                flow_uncond_0_.emplace(mx::transpose(flow_uncond, {0, 3, 1, 2}));
            }
            const auto flow = flow_uncond + guidance_ * (flow_cond - flow_uncond);
            if (sampler_.kind() == Sampler::euler) {
                candidate_latent = latent_ + (sigmas_[i + 1] - sigmas_[i]) * flow;
            } else {
                sampler_.begin_step(i);
                candidate_latent = sampler_.step(i, latent_, flow, sigmas_[i], sigmas_[i + 1]);
            }
            neg_cursor_.reset();
        } else if (sampler_.kind() == Sampler::euler) {
            DitStepOutput out = finish_dit_step(
                active_weights,
                model_.config(),
                pixels_,
                model_.options(),
                timing_ ? &stats_ : nullptr,
                cursor_);
            if (out.flow_cond_0) {
                flow_cond_0_ = std::move(out.flow_cond_0);
            }
            if (out.flow_uncond_0) {
                flow_uncond_0_ = std::move(out.flow_uncond_0);
            }
            candidate_latent = std::move(out.next_latent);
        } else {
            Array flow(0.0f);
            if (!cursor_.paired) {
                const auto output = rows(cursor_.x, 0, pixels_);
                const auto flow_raw = mx::reshape(
                    output_projection(
                        active_weights, model_.config(), output, *cursor_.mod,
                        model_.options()),
                    cursor_.latent.shape());
                flow = mx::astype(flow_raw, mx::float32);
                if (!model_.options().async_blocks || model_.options().bound_high_resolution(pixels_)) {
                    mx::eval(flow);
                    if (timing_) {
                        ++stats_.flow_syncs;
                    }
                }
                if (cursor_.dump_step0) {
                    flow_cond_0_.emplace(mx::transpose(flow, {0, 3, 1, 2}));
                }
            } else {
                if (timing_) {
                    ++stats_.shared_steps;
                }
                const auto images = mx::concatenate(
                    {rows(cursor_.x, 0, pixels_), rows(cursor_.x, cursor_.split, cursor_.split + pixels_)},
                    0);
                const auto flow_both = output_projection(
                    active_weights, model_.config(), images, *cursor_.mod, model_.options());
                const auto flow_cond = mx::astype(
                    mx::reshape(rows(flow_both, 0, pixels_), cursor_.latent.shape()), mx::float32);
                const auto flow_uncond = mx::astype(
                    mx::reshape(rows(flow_both, pixels_, 2 * pixels_), cursor_.latent.shape()),
                    mx::float32);
                flow = flow_uncond + cursor_.guidance * (flow_cond - flow_uncond);
                if (cursor_.dump_step0) {
                    flow_cond_0_.emplace(mx::transpose(flow_cond, {0, 3, 1, 2}));
                    flow_uncond_0_.emplace(mx::transpose(flow_uncond, {0, 3, 1, 2}));
                }
            }
            sampler_.begin_step(i);
            candidate_latent = sampler_.step(i, latent_, flow, sigmas_[i], sigmas_[i + 1]);
        }

        if (bf16_fused_step && !stock_replayed_) {
            const Array finite_flag = mx::all(mx::isfinite(candidate_latent));
            mx::eval(candidate_latent, finite_flag);
            if (!finite_flag.item<bool>()) {
                trigger_stock_replay();
                continue;
            }
        }

        mixed_ever_used_ = mixed_ever_used_ || bf16_fused_step;
        latent_ = std::move(candidate_latent);
        sampler_.commit_step();
        if (sampler_.kind() == Sampler::unipc) {
            eval_moss_sampler_state(sampler_, latent_);
        } else if (!bf16_fused_step) {
            mx::eval(latent_);
        }

        ++full_steps_;
        bf16_steps_ += bf16_fused_step;
        current_step_accum_seconds_ += std::chrono::duration<double>(Clock::now() - finish_start).count();
        step_seconds_.push_back(current_step_accum_seconds_);
        if (timing_) {
            std::fprintf(stderr, "moss_timing denoise_step %.9f\n", current_step_accum_seconds_);
        }
        std::fprintf(stderr, "MOSS step %zu/%zu\n", i + 1, total_steps_);
        current_step_accum_seconds_ = 0.0;
        cursor_ = DitStepCursor{};
        ++step_index_;

        if (step_index_ == total_steps_) {
            if (!finalize_step_image()) {
                continue;
            }
            break;
        }
    }

    auto out = progress();
    out.blocks_executed_in_call = total_executed;
    return out;
}

} // namespace vf::moss
