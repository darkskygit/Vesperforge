#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "moss_fp16.hpp"
#include "image_projection.hpp"
#include "row_contiguous.hpp"
#include "text_weights.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::moss::norm_residual {

inline constexpr int hidden = 3072;
inline constexpr int threads = hidden / 4; // 768 threads = 24 simdgroups, 4 floats/thread.
inline constexpr float rms_eps = 1e-6f;

struct ProbeReport {
    bool checked = false;
    bool has_bitwise_exact = false;
    int selected_fma = 1; // 0 = non-FMA, 1 = FMA
    bool default_enabled = false;
    float fma_y_max_abs = 0.0f;
    float fma_b_max_abs = 0.0f;
    uint32_t fma_y_max_ulp = 0;
    uint32_t fma_b_max_ulp = 0;
    float non_fma_y_max_abs = 0.0f;
    float non_fma_b_max_abs = 0.0f;
    uint32_t non_fma_y_max_ulp = 0;
    uint32_t non_fma_b_max_ulp = 0;
};

struct Pair {
    Array y;
    Array b;
};

inline constexpr auto kernel_header_fma = R"metal(
#include <metal_stdlib>
using namespace metal;
#define VF_MOSS_FMA 1
)metal";

inline constexpr auto kernel_header_non_fma = R"metal(
#include <metal_stdlib>
using namespace metal;
#define VF_MOSS_FMA 0
)metal";

// Clean-room single-threadgroup kernel per row (width = 3072):
//   y = x + gate * proj
//   b = rms_norm(y, norm_weight * (1.0f + scale), 1e-6f) + shift
// Emits both `y` (retained for the following FFN residual) and `b` (modulated norm output).
inline constexpr auto kernel_source = R"metal(
#if !VF_MOSS_FMA
#pragma clang fp contract(off)
#endif
#pragma clang fp reassociate(off)
constexpr uint D = 3072;
constexpr uint NUM_SG = 24; // 768 / 32
const uint row = threadgroup_position_in_grid.y;
const uint lid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint col = lid * 4;
const size_t row_off = size_t(row) * D + col;

const float4 xv = *(const device float4*)(x + row_off);
const float4 pv = float4(*(const device vec<P, 4>*)(proj + row_off));
const float4 gv = *(const device float4*)(gate + col);
const float4 shv = *(const device float4*)(shift + col);
const float4 scv = *(const device float4*)(scale + col);
const vec<W, 4> nwv = *(const device vec<W, 4>*)(norm_weight + col);

float4 yv;
#if VF_MOSS_FMA
yv = metal::fma(gv, pv, xv);
#else
yv = xv + (gv * pv);
#endif
*(device float4*)(y + row_off) = yv;

float acc = 0.0f;
acc = metal::fma(yv.x, yv.x, acc);
acc = metal::fma(yv.y, yv.y, acc);
acc = metal::fma(yv.z, yv.z, acc);
acc = metal::fma(yv.w, yv.w, acc);

acc = simd_sum(acc);
threadgroup float sg_sums[NUM_SG];
if (lane == 0) {
    sg_sums[sg] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = simd_sum(lane < NUM_SG ? sg_sums[lane] : 0.0f);
threadgroup float inv_rms_shared[1];
if (sg == 0 && lane == 0) {
    const float mean = total / float(D);
    inv_rms_shared[0] = metal::precise::rsqrt(mean + 1e-6f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = inv_rms_shared[0];

float4 bv;
const float4 gain = float4(nwv) * (float4(1.0f) + scv);
#if VF_MOSS_FMA
bv = metal::fma(yv * inv, gain, shv);
#else
bv = (yv * inv) * gain + shv;
#endif
*(device vec<B, 4>*)(b + row_off) = vec<B, 4>(bv);
#ifdef VF_MOSS_PRESCALE_STATS
float amax = 0.0f;
uint nf = 0u;
int64_t exponent_sum = 0;
int64_t count = 0;
vf_moss_accum_val(bv.x, amax, nf, exponent_sum, count);
vf_moss_accum_val(bv.y, amax, nf, exponent_sum, count);
vf_moss_accum_val(bv.z, amax, nf, exponent_sum, count);
vf_moss_accum_val(bv.w, amax, nf, exponent_sum, count);
const float sg_max = simd_max(amax);
const uint sg_nf = simd_max(nf);
const int sg_exponents = simd_sum(int(exponent_sum));
const int sg_count = simd_sum(int(count));
threadgroup float maxima[NUM_SG];
threadgroup uint invalid[NUM_SG];
threadgroup int exponents[NUM_SG];
threadgroup int counts[NUM_SG];
if (lane == 0) {
    maxima[sg] = sg_max;
    invalid[sg] = sg_nf;
    exponents[sg] = sg_exponents;
    counts[sg] = sg_count;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const uint row_max = as_type<uint>(simd_max(lane < NUM_SG ? maxima[lane] : 0.0f));
    const uint row_nf = simd_max(lane < NUM_SG ? invalid[lane] : 0u);
    const int row_exponents = simd_sum(lane < NUM_SG ? exponents[lane] : 0);
    const int row_count = simd_sum(lane < NUM_SG ? counts[lane] : 0);
    if (lane == 0) {
        partial_scalars[row * 3 + 0] = row_max;
        partial_scalars[row * 3 + 1] = row_max;
        partial_scalars[row * 3 + 2] = row_nf;
        partial_i64[row * 2 + 0] = int64_t(row_exponents);
        partial_i64[row * 2 + 1] = int64_t(row_count);
    }
}
#endif
)metal";

inline constexpr auto moss_h256_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline void vf_moss_h4_reg(thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
    #pragma clang fp reassociate(off) contract(off)
    const float s01 = a0 + a1;
    const float s23 = a2 + a3;
    const float sum4 = s01 + s23;
    const float r0 = sum4 - 2.0f * a3;
    const float r1 = sum4 - 2.0f * a2;
    const float r2 = sum4 - 2.0f * a1;
    const float r3 = sum4 - 2.0f * a0;
    a0 = r0;
    a1 = r1;
    a2 = r2;
    a3 = r3;
}

inline void vf_moss_h256_sg_nr8(thread float h[8], thread bool& local_nonfinite, thread float& local_amax) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(h[i])) {
            local_nonfinite = true;
        }
    }
    // Pass 0 (stride 1): within each 4-element register group.
    vf_moss_h4_reg(h[0], h[1], h[2], h[3]);
    vf_moss_h4_reg(h[4], h[5], h[6], h[7]);

    // Pass 1 (stride 4): pair h[k], h[k+4] with lane^1.
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const float s01 = h[k] + h[k + 4];
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(1u));
        const float mate_lo = simd_shuffle_xor(h[k], ushort(1u));
        const float mate_hi = simd_shuffle_xor(h[k + 4], ushort(1u));
        h[k] = sum4 - 2.0f * mate_hi;
        h[k + 4] = sum4 - 2.0f * mate_lo;
    }

    // Pass 2 (stride 16 = lane xor 2, 4, 6) and Pass 3 (stride 64 = lane xor 8, 16, 24).
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        float v = h[i];
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(2u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(4u));
            const float opp = simd_shuffle_xor(v, ushort(6u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(8u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(16u));
            const float opp = simd_shuffle_xor(v, ushort(24u));
            v = (sum4 - 2.0f * opp) * 0.0625f;
        }
        h[i] = v;
        if (!isfinite(v)) {
            local_nonfinite = true;
        } else {
            local_amax = fmax(local_amax, fabs(v));
        }
    }
}
)metal";

inline Array ensure_row_contiguous(const Array& arr, mx::StreamOrDevice stream) {
    return arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
}

inline int validate_inputs(const Array& x, const Array& gate, const Array& proj,
                           const Array& norm_weight, const Array& shift, const Array& scale,
                           mx::Dtype b_dtype) {
    if (x.ndim() != 2 || x.shape(1) != hidden || proj.shape() != x.shape()) {
        throw std::invalid_argument("moss_norm_residual expects [rows, 3072] x and proj");
    }
    if (x.dtype() != mx::float32 || (proj.dtype() != mx::float32 && proj.dtype() != mx::bfloat16)
        || gate.dtype() != mx::float32 || shift.dtype() != mx::float32 || scale.dtype() != mx::float32) {
        throw std::invalid_argument("moss_norm_residual expects float32 activations and modulation");
    }
    if (norm_weight.ndim() != 1 || norm_weight.shape(0) != hidden
        || (norm_weight.dtype() != mx::float32 && norm_weight.dtype() != mx::bfloat16)) {
        throw std::invalid_argument("moss_norm_residual expects [3072] float32 or bfloat16 norm_weight");
    }
    if (gate.size() != hidden || shift.size() != hidden || scale.size() != hidden) {
        throw std::invalid_argument("moss_norm_residual expects 3072-element gate, shift, scale");
    }
    if (b_dtype != mx::float32 && b_dtype != mx::bfloat16) {
        throw std::invalid_argument("moss_norm_residual expects float32 or bfloat16 norm output");
    }
    return x.shape(0);
}

inline Pair dispatch_variant(const Array& x, const Array& gate, const Array& proj,
                             const Array& norm_weight, const Array& shift, const Array& scale,
                             int use_fma, mx::StreamOrDevice stream = {},
                             std::optional<fp16_nax::PrescaledTensor>* prescaled = nullptr,
                             mx::Dtype b_dtype = mx::float32) {
    const int rows = validate_inputs(x, gate, proj, norm_weight, shift, scale, b_dtype);
    if (prescaled && b_dtype != mx::float32) {
        throw std::invalid_argument("moss_norm_residual requires FP32 output for prescaling");
    }
    if (rows == 0) {
        return {x, mx::astype(x, b_dtype, stream)};
    }

    const auto x_rc = ensure_row_contiguous(x, stream);
    const auto g_rc = ensure_row_contiguous(mx::reshape(gate, {hidden}, stream), stream);
    const auto p_rc = ensure_row_contiguous(proj, stream);
    const auto nw_rc = ensure_row_contiguous(norm_weight, stream);
    const auto sh_rc = ensure_row_contiguous(mx::reshape(shift, {hidden}, stream), stream);
    const auto sc_rc = ensure_row_contiguous(mx::reshape(scale, {hidden}, stream), stream);

    if (prescaled) {
        static const auto kernels = [] {
            const auto make = [](const char* name, const char* fma) {
                return vf::metal_kernel(
                    name,
                    {"x", "gate", "proj", "norm_weight", "shift", "scale"},
                    {"y", "b", "partial_scalars", "partial_i64"},
                    kernel_source,
                    std::string(fp16_nax::scalar_kernel_header) + fma + "\n#define VF_MOSS_PRESCALE_STATS 1\n",
                    true);
            };
            return std::array{
                make("vf_moss_gated_residual_norm_stats_nofma", "\n#define VF_MOSS_FMA 0"),
                make("vf_moss_gated_residual_norm_stats_fma", "\n#define VF_MOSS_FMA 1")};
        }();
        auto out = kernels[use_fma != 0](
            {x_rc, g_rc, p_rc, nw_rc, sh_rc, sc_rc},
            {{rows, hidden}, {rows, hidden}, {rows, 3}, {rows, 2}},
            {mx::float32, mx::float32, mx::uint32, mx::int64},
            {threads, rows, 1},
            {threads, 1, 1},
            {{"W", nw_rc.dtype()}, {"P", p_rc.dtype()}, {"B", b_dtype}},
            std::nullopt,
            false,
            stream);
        auto meta = fp16_nax::finalize_prescale_meta(out[2], out[3], rows, stream);
        auto scaled = fp16_nax::apply_prescale_with_meta(out[1], meta, stream);
        prescaled->emplace(fp16_nax::PrescaledTensor{std::move(scaled), std::move(meta)});
        return {std::move(out[0]), std::move(out[1])};
    }

    const auto& kernel = use_fma
        ? []() -> const auto& {
              static const auto k = vf::metal_kernel(
                  "vf_moss_gated_residual_norm_fma",
                  {"x", "gate", "proj", "norm_weight", "shift", "scale"},
                  {"y", "b"},
                  kernel_source,
                  kernel_header_fma,
                  true);
              return k;
          }()
        : []() -> const auto& {
              static const auto k = vf::metal_kernel(
                  "vf_moss_gated_residual_norm_nofma",
                  {"x", "gate", "proj", "norm_weight", "shift", "scale"},
                  {"y", "b"},
                  kernel_source,
                  kernel_header_non_fma,
                  true);
              return k;
          }();

    auto out = kernel(
        {x_rc, g_rc, p_rc, nw_rc, sh_rc, sc_rc},
        {{rows, hidden}, {rows, hidden}},
        {mx::float32, b_dtype},
        {threads, rows, 1},
        {threads, 1, 1},
        {{"W", nw_rc.dtype()}, {"P", p_rc.dtype()}, {"B", b_dtype}},
        std::nullopt,
        false,
        stream);
    return {std::move(out[0]), std::move(out[1])};
}

inline constexpr auto w8a8_source = R"metal(
#if !VF_MOSS_FMA
#pragma clang fp contract(off)
#endif
#pragma clang fp reassociate(off)
constexpr uint D = 3072;
constexpr uint groups = D / 256;
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint first_col = sg * 256u + lane * 4u;
threadgroup float sums[2 * groups];
float4 residual[2];

#pragma clang loop unroll(full)
for (uint part = 0; part < 2; ++part) {
    const uint col = first_col + part * 128u;
    const size_t offset = size_t(row) * D + col;
    const float4 xv = float4(*(const device packed_float4*)(x + offset));
    const float4 pv = float4(*(const device packed_vec<P, 4>*)(proj + offset));
    const float4 gv = float4(*(const device packed_float4*)(gate + col));
#if VF_MOSS_FMA
    const float4 yv = metal::fma(gv, pv, xv);
#else
    const float4 yv = xv + gv * pv;
#endif
    residual[part] = yv;
    *(device packed_float4*)(y + offset) = packed_float4(yv);
    float acc = 0.0f;
    acc = metal::fma(yv.x, yv.x, acc);
    acc = metal::fma(yv.y, yv.y, acc);
    acc = metal::fma(yv.z, yv.z, acc);
    acc = metal::fma(yv.w, yv.w, acc);
    const float partial = simd_sum(acc);
    if (lane == 0) sums[2 * sg + part] = partial;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(lane < 2 * groups ? sums[lane] : 0.0f);
const float inv = metal::precise::rsqrt(total / float(D) + 1e-6f);

float4 modulated[2];
#pragma clang loop unroll(full)
for (uint part = 0; part < 2; ++part) {
    const uint col = first_col + part * 128u;
    const float4 shv = float4(*(const device packed_float4*)(shift + col));
    const float4 scv = float4(*(const device packed_float4*)(scale + col));
    const float4 nwv = float4(*(const device packed_vec<W, 4>*)(norm_weight + col));
    const float4 gain = nwv * (float4(1.0f) + scv);
#if VF_MOSS_FMA
    modulated[part] = float4(vec<B, 4>(metal::fma(residual[part] * inv, gain, shv)));
#else
    modulated[part] = float4(vec<B, 4>((residual[part] * inv) * gain + shv));
#endif
}

// Preserve the two original 32-lane RMS sums, then collect eight adjacent values per lane.
float h[8];
#pragma clang loop unroll(full)
for (uint i = 0; i < 4; ++i) {
    const ushort even = ushort((2 * lane) & 31u);
    const float lo0 = simd_shuffle(modulated[0][i], even);
    const float lo1 = simd_shuffle(modulated[1][i], even);
    const float hi0 = simd_shuffle(modulated[0][i], ushort(even + 1));
    const float hi1 = simd_shuffle(modulated[1][i], ushort(even + 1));
    h[i] = lane < 16 ? lo0 : lo1;
    h[i + 4] = lane < 16 ? hi0 : hi1;
}
float local_amax = 0.0f;
bool nonfinite = false;
vf_moss_h256_sg_nr8(h, nonfinite, local_amax);
const float group_max = simd_max(local_amax);
const bool group_invalid = simd_any(nonfinite);
threadgroup float maxima[groups];
if (lane == 0) maxima[sg] = group_invalid ? INFINITY : group_max;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float amax = simd_max(lane < groups ? maxima[lane] : 0.0f);
const bool invalid = !isfinite(amax);
const float q_scale = invalid ? NAN : fmax(amax / 127.0f, 1e-12f);
const float inv_scale = invalid ? 0.0f : 1.0f / q_scale;
const size_t offset = size_t(row) * D + sg * 256u + lane * 8u;
#pragma clang loop unroll(full)
for (uint i = 0; i < 8; ++i) {
    out_q[offset + i] = invalid ? int8_t(0) : int8_t(int(clamp(rint(h[i] * inv_scale), -127.0f, 127.0f)));
}
if (sg == 0 && lane == 0) out_scale[row] = q_scale;
)metal";

inline std::optional<Array> paired_attention_rows(const Array& x) {
    if (x.ndim() != 2 || x.shape(0) <= 0 || x.shape(1) != hidden) {
        return std::nullopt;
    }
    if (vf::is_known_row_contiguous(x)) {
        return x;
    }
    const auto input_of = [](const Array& a, std::string_view name) -> const Array* {
        return a.status() == Array::Status::unscheduled && a.has_primitive() &&
            a.primitive().name() == name && a.inputs().size() == 1 ? &a.inputs()[0] : nullptr;
    };
    const auto* transposed = input_of(x, "Reshape");
    const auto* attention = transposed ? input_of(*transposed, "Transpose") : nullptr;
    const int rows = x.shape(0);
    if (!attention || !attention->has_primitive() ||
        attention->primitive().name() != std::string_view("ScaledDotProductAttention") ||
        attention->shape() != mx::Shape{1, 24, rows, 128} ||
        static_cast<const mx::Transpose&>(transposed->primitive()).state() != std::vector<int>{0, 2, 1, 3} ||
        (rows != 1 && rows <= 8)) {
        return std::nullopt;
    }
    // These SDPA lengths produce packed rows after the transpose. Contiguous declares
    // that layout to the kernel and shares the buffer when MLX evaluates the view.
    return mx::contiguous(x);
}

inline std::optional<image_proj::RotatedQuantActivation> rotate_quantize_h256_pair(
    const Array& pos, const Array& neg) {
    const auto dtype = pos.dtype();
    if (mx::default_device() != mx::Device::gpu ||
        (dtype != mx::float32 && dtype != mx::bfloat16) || neg.dtype() != dtype) {
        return std::nullopt;
    }
    const auto pos_rows = paired_attention_rows(pos);
    const auto neg_rows = paired_attention_rows(neg);
    if (!pos_rows || !neg_rows || pos.shape(0) > std::numeric_limits<int>::max() - neg.shape(0)) {
        return std::nullopt;
    }

    static const auto kernel = vf::metal_kernel(
        "vf_moss_rotate_quantize_h256_pair", {"pos", "neg", "params"}, {"out_q", "out_scale"},
        R"metal(
    #pragma clang fp reassociate(off) contract(off)
    constexpr uint width = 3072;
    constexpr uint groups = width / 256;
    constexpr uint simdgroups = 8;
    const device int* dimensions = params;
    const size_t split = size_t(dimensions[0]);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const device T* input = row < split ? pos + row * width : neg + (row - split) * width;

    float saved[2][8];
    bool nonfinite = false;
    float local_amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint it = 0; it < 2; ++it) {
        const uint group = sg + it * simdgroups;
        if (group < groups) {
            const size_t col = size_t(group) * 256u + lane * 8u;
            const float4 lo = float4(*(const device packed_vec<T, 4>*)(input + col));
            const float4 hi = float4(*(const device packed_vec<T, 4>*)(input + col + 4u));
            float h[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            vf_moss_h256_sg_nr8(h, nonfinite, local_amax);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) saved[it][i] = h[i];
        }
    }
    const float group_max = simd_max(local_amax);
    const bool group_invalid = simd_any(nonfinite);
    threadgroup float maxima[simdgroups];
    if (lane == 0) maxima[sg] = group_invalid ? INFINITY : group_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = simd_max(lane < simdgroups ? maxima[lane] : 0.0f);
    const bool invalid = !isfinite(amax);
    const float scale = invalid ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = invalid ? 0.0f : 1.0f / scale;
    const auto quant = [&](float v) -> int8_t {
        return invalid ? int8_t(0) : int8_t(int(clamp(rint(v * inv_scale), -127.0f, 127.0f)));
    };
    #pragma clang loop unroll(full)
    for (uint it = 0; it < 2; ++it) {
        const uint group = sg + it * simdgroups;
        if (group < groups) {
            const size_t off = row * width + size_t(group) * 256u + lane * 8u;
            const auto& h = saved[it];
            *(device packed_char4*)(out_q + off) =
                packed_char4(quant(h[0]), quant(h[1]), quant(h[2]), quant(h[3]));
            *(device packed_char4*)(out_q + off + 4u) =
                packed_char4(quant(h[4]), quant(h[5]), quant(h[6]), quant(h[7]));
        }
    }
    if (sg == 0 && lane == 0) out_scale[row] = scale;
)metal", moss_h256_header, false);
    // MLX binds fewer than eight elements to constant memory.
    const Array params({pos.shape(0), 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    const int rows = pos.shape(0) + neg.shape(0);
    auto out = kernel({*pos_rows, *neg_rows, params}, {{rows, hidden}, {rows, 1}},
        {mx::int8, mx::float32}, {256, rows, 1}, {256, 1, 1},
        {{"T", dtype}}, std::nullopt, false, {});
    image_proj::RotatedQuantActivation q;
    q.x_q = std::move(out[0]);
    q.x_scale = std::move(out[1]);
    return q;
}

inline std::pair<Array, image_proj::RotatedQuantActivation> apply_w8a8(
    const Array& x, const Array& gate, const Array& proj, const Array& weight,
    const Array& shift, const Array& scale, int use_fma, mx::Dtype b_dtype) {
    const int rows = validate_inputs(x, gate, proj, weight, shift, scale, b_dtype);
    image_proj::RotatedQuantActivation qx;
    if (rows == 0) {
        qx.x_q = mx::zeros({0, hidden}, mx::int8);
        qx.x_scale = mx::zeros({0, 1}, mx::float32);
        return {x, std::move(qx)};
    }
    static const auto kernels = [] {
        const auto make = [](const char* name, const char* fma) {
            return vf::metal_kernel(name, {"x", "gate", "proj", "norm_weight", "shift", "scale"},
                {"y", "out_q", "out_scale"}, w8a8_source, std::string(moss_h256_header) + fma, true);
        };
        return std::array{
            make("vf_moss_gated_residual_norm_w8a8_nofma", "\n#define VF_MOSS_FMA 0\n"),
            make("vf_moss_gated_residual_norm_w8a8_fma", "\n#define VF_MOSS_FMA 1\n")};
    }();
    const auto flat = [](const Array& mod) { return mx::reshape(mod, {hidden}); };
    constexpr int group_threads = hidden / 8;
    auto out = kernels[use_fma != 0]({x, flat(gate), proj, weight, flat(shift), flat(scale)},
        {{rows, hidden}, {rows, hidden}, {rows, 1}}, {mx::float32, mx::int8, mx::float32},
        {group_threads, rows, 1}, {group_threads, 1, 1},
        {{"W", weight.dtype()}, {"P", proj.dtype()}, {"B", b_dtype}}, std::nullopt, false, {});
    qx.x_q = std::move(out[1]);
    qx.x_scale = std::move(out[2]);
    return {std::move(out[0]), std::move(qx)};
}

inline Pair reference_pair(const Array& x, const Array& gate, const Array& proj,
                           const Array& norm_weight, const Array& shift, const Array& scale) {
    static const auto compiled_res = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{inputs[0] + inputs[1] * inputs[2]};
    });
    static const auto compiled_norm = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto gain = inputs[1] * (1.0f + mx::squeeze(inputs[3], 0));
        return std::vector<Array>{mx::fast::rms_norm(inputs[0], gain, rms_eps) + inputs[2]};
    });
    auto y = compiled_res({x, gate, proj})[0];
    auto b = compiled_norm({y, norm_weight, shift, scale})[0];
    return {std::move(y), std::move(b)};
}

inline std::pair<float, uint32_t> diff_metrics(const Array& cand, const Array& ref) {
    if (cand.shape() != ref.shape() || cand.dtype() != mx::float32 || ref.dtype() != mx::float32) {
        throw std::invalid_argument("moss_norm_residual diff expects matching FP32 arrays");
    }
    const auto cand_c = mx::contiguous(cand);
    const auto ref_c = mx::contiguous(ref);
    mx::eval(cand_c, ref_c);
    const float* cp = cand_c.data<float>();
    const float* rp = ref_c.data<float>();
    const uint32_t* cu = reinterpret_cast<const uint32_t*>(cp);
    const uint32_t* ru = reinterpret_cast<const uint32_t*>(rp);
    const size_t n = cand_c.size();
    float max_abs = 0.0f;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::abs(cp[i] - rp[i]);
        if (d > max_abs || !std::isfinite(d)) {
            max_abs = d;
        }
        const uint32_t a = cu[i];
        const uint32_t b = ru[i];
        if (a != b) {
            // Ordered signed-magnitude to linear int32 conversion for ULP distance.
            const auto to_ordered = [](uint32_t bits) -> int64_t {
                return (bits & 0x80000000u)
                    ? (0x80000000LL - static_cast<int64_t>(bits & 0x7fffffffu))
                    : (static_cast<int64_t>(bits) + 0x80000000LL);
            };
            const int64_t diff = std::abs(to_ordered(a) - to_ordered(b));
            const uint32_t ulp = diff > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(diff);
            if (ulp > max_ulp) {
                max_ulp = ulp;
            }
        }
    }
    return {max_abs, max_ulp};
}

inline ProbeReport run_live_probe() {
    ProbeReport report{};
    if (mx::default_device() != mx::Device::gpu) {
        return report;
    }
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        const auto x = mx::random::normal({16, hidden}, mx::float32, mx::random::key(20261204), stream);
        const auto proj = mx::random::normal({16, hidden}, mx::float32, mx::random::key(20261205), stream);
        const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(20261206), stream);
        const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(20261207), stream);
        const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(20261208), stream) * 0.25f;
        const auto norm_w_f32 = mx::ones({hidden}, mx::float32, stream)
            + mx::random::normal({hidden}, mx::float32, mx::random::key(20261209), stream) * 0.2f;
        const auto norm_w_bf16 = mx::astype(norm_w_f32, mx::bfloat16, stream);
        mx::eval(x, proj, gate, shift, scale, norm_w_f32, norm_w_bf16);

        const auto ref_bf16 = reference_pair(x, gate, proj, norm_w_bf16, shift, scale);
        const auto ref_f32 = reference_pair(x, gate, proj, norm_w_f32, shift, scale);
        mx::eval(ref_bf16.y, ref_bf16.b, ref_f32.y, ref_f32.b);

        auto eval_variant = [&](int use_fma, float& max_y, uint32_t& ulp_y,
                                float& max_b, uint32_t& ulp_b) {
            const auto c_bf16 = dispatch_variant(x, gate, proj, norm_w_bf16, shift, scale, use_fma, stream);
            const auto c_f32 = dispatch_variant(x, gate, proj, norm_w_f32, shift, scale, use_fma, stream);
            mx::eval(c_bf16.y, c_bf16.b, c_f32.y, c_f32.b);
            const auto [dy1, uy1] = diff_metrics(c_bf16.y, ref_bf16.y);
            const auto [db1, ub1] = diff_metrics(c_bf16.b, ref_bf16.b);
            const auto [dy2, uy2] = diff_metrics(c_f32.y, ref_f32.y);
            const auto [db2, ub2] = diff_metrics(c_f32.b, ref_f32.b);
            max_y = std::max(dy1, dy2);
            ulp_y = std::max(uy1, uy2);
            max_b = std::max(db1, db2);
            ulp_b = std::max(ub1, ub2);
            return max_y == 0.0f && max_b == 0.0f && ulp_y == 0 && ulp_b == 0;
        };

        const bool fma_exact = eval_variant(
            1, report.fma_y_max_abs, report.fma_y_max_ulp, report.fma_b_max_abs, report.fma_b_max_ulp);
        const bool non_fma_exact = eval_variant(
            0, report.non_fma_y_max_abs, report.non_fma_y_max_ulp,
            report.non_fma_b_max_abs, report.non_fma_b_max_ulp);

        report.checked = true;
        if (fma_exact) {
            report.has_bitwise_exact = true;
            report.selected_fma = 1;
            report.default_enabled = true;
        } else if (non_fma_exact) {
            report.has_bitwise_exact = true;
            report.selected_fma = 0;
            report.default_enabled = true;
        } else {
            report.has_bitwise_exact = false;
            report.default_enabled = false;
            const bool prefer_non_fma = (report.non_fma_b_max_ulp < report.fma_b_max_ulp)
                || (report.non_fma_b_max_ulp == report.fma_b_max_ulp
                    && report.non_fma_b_max_abs < report.fma_b_max_abs);
            report.selected_fma = prefer_non_fma ? 0 : 1;
        }
        if (const auto* timing = std::getenv("VESPERFORGE_MOSS_TIMING");
            timing && std::string_view(timing) == "1") {
            std::fprintf(
                stderr,
                "moss_norm_residual_probe bitwise=%d selected_fma=%d default=%d "
                "fma_ulp=(%u,%u) nofma_ulp=(%u,%u) fma_abs=(%.3e,%.3e) nofma_abs=(%.3e,%.3e)\n",
                report.has_bitwise_exact ? 1 : 0,
                report.selected_fma,
                report.default_enabled ? 1 : 0,
                report.fma_y_max_ulp, report.fma_b_max_ulp,
                report.non_fma_y_max_ulp, report.non_fma_b_max_ulp,
                report.fma_y_max_abs, report.fma_b_max_abs,
                report.non_fma_y_max_abs, report.non_fma_b_max_abs);
        }
    } catch (const std::exception& err) {
        if (const auto* timing = std::getenv("VESPERFORGE_MOSS_TIMING");
            timing && std::string_view(timing) == "1") {
            std::fprintf(stderr, "moss_norm_residual_probe error=%s\n", err.what());
        }
        report = ProbeReport{};
    }
    return report;
}

inline const ProbeReport& probe_result() {
    static const ProbeReport cached = run_live_probe();
    return cached;
}

inline bool enabled(bool compiled_residual, bool bf16_trunk,
                    const Array& x, const Array& gate, const Array& proj,
                    const Array& norm_weight, const Array& shift, const Array& scale) {
    if (!compiled_residual || bf16_trunk || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (x.ndim() != 2 || x.shape(1) != hidden || x.shape(0) == 0 || proj.shape() != x.shape()) {
        return false;
    }
    if (x.dtype() != mx::float32 || (proj.dtype() != mx::float32 && proj.dtype() != mx::bfloat16)
        || gate.dtype() != mx::float32 || shift.dtype() != mx::float32 || scale.dtype() != mx::float32) {
        return false;
    }
    if (norm_weight.ndim() != 1 || norm_weight.shape(0) != hidden
        || (norm_weight.dtype() != mx::float32 && norm_weight.dtype() != mx::bfloat16)) {
        return false;
    }
    const char* env = std::getenv("VESPERFORGE_MOSS_FUSED_RESIDUAL_NORM");
    if (env && std::string_view(env) == "0") {
        return false;
    }
    const auto& probe = probe_result();
    if (!probe.checked) {
        return false;
    }
    if (env && std::string_view(env) == "1") {
        return true;
    }
    return probe.default_enabled;
}

inline Pair apply(const Array& x, const Array& gate, const Array& proj,
                  const Array& norm_weight, const Array& shift, const Array& scale,
                  std::optional<fp16_nax::PrescaledTensor>* prescaled = nullptr,
                  mx::Dtype b_dtype = mx::float32) {
    return dispatch_variant(
        x, gate, proj, norm_weight, shift, scale, probe_result().selected_fma, {}, prescaled, b_dtype);
}

} // namespace vf::moss::norm_residual
