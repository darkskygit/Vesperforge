#pragma once

#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
const float4 pv = *(const device float4*)(proj + row_off);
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
*(device float4*)(b + row_off) = bv;
)metal";

inline Array ensure_row_contiguous(const Array& arr, mx::StreamOrDevice stream) {
    return arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
}

inline Pair dispatch_variant(const Array& x, const Array& gate, const Array& proj,
                             const Array& norm_weight, const Array& shift, const Array& scale,
                             int use_fma, mx::StreamOrDevice stream = {}) {
    if (x.ndim() != 2 || x.shape(1) != hidden || proj.shape() != x.shape()) {
        throw std::invalid_argument("moss_norm_residual expects [rows, 3072] x and proj");
    }
    if (x.dtype() != mx::float32 || proj.dtype() != mx::float32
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
    const int rows = x.shape(0);
    if (rows == 0) {
        return {x, x};
    }

    const auto x_rc = ensure_row_contiguous(x, stream);
    const auto g_rc = ensure_row_contiguous(mx::reshape(gate, {hidden}, stream), stream);
    const auto p_rc = ensure_row_contiguous(proj, stream);
    const auto nw_rc = ensure_row_contiguous(norm_weight, stream);
    const auto sh_rc = ensure_row_contiguous(mx::reshape(shift, {hidden}, stream), stream);
    const auto sc_rc = ensure_row_contiguous(mx::reshape(scale, {hidden}, stream), stream);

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
        {mx::float32, mx::float32},
        {threads, rows, 1},
        {threads, 1, 1},
        {{"W", nw_rc.dtype()}},
        std::nullopt,
        false,
        stream);
    return {std::move(out[0]), std::move(out[1])};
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
        const auto stream = mx::new_stream(mx::Device::gpu);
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
    if (x.dtype() != mx::float32 || proj.dtype() != mx::float32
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
                  const Array& norm_weight, const Array& shift, const Array& scale) {
    return dispatch_variant(x, gate, proj, norm_weight, shift, scale, probe_result().selected_fma);
}

} // namespace vf::moss::norm_residual
