// Batched GPTQ for DeepSeek-V4.1 routed experts. See deepseek41_gptq.hpp.

#include "deepseek41_gptq.hpp"

#include "metal_kernel.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vf::dsv41_gptq {
namespace {

double since_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// BF16 rounding and the group rule shared by every kernel. A group of 64 columns tries the
// range [min, max] shrunk by 1.0, 0.95, 0.90 and 0.85, rounds each candidate scale and bias
// to BF16 first, and keeps the one with the smallest squared error.
const char* kHeader = R"metal(
#include <metal_stdlib>
using namespace metal;

inline float vf_bf16_round(float x) {
    uint b = as_type<uint>(x);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

inline ushort vf_bf16_bits(float rounded) { return ushort(as_type<uint>(rounded) >> 16); }

inline float vf_bf16_value(ushort bits) { return as_type<float>(uint(bits) << 16); }

inline float vf_code(float v, float scale, float bias, float qmax) {
    return clamp(rint(precise::divide(v - bias, scale)), 0.0f, qmax);
}

// The value `mx::dequantize` returns for a code with BF16 scale and bias: it computes in
// BF16, so the FP32 result is rounded to BF16.
inline float vf_value(float q, float scale, float bias) { return vf_bf16_round(q * scale + bias); }

template <typename P>
inline void vf_group_params(P values, float qmax, thread float& scale, thread float& bias) {
    float lo = values[0];
    float hi = values[0];
    for (uint i = 1; i < 64u; ++i) {
        lo = min(lo, values[i]);
        hi = max(hi, values[i]);
    }
    const float shrink[4] = {1.0f, 0.95f, 0.90f, 0.85f};
    float best = INFINITY;
    for (uint s = 0; s < 4u; ++s) {
        float b = vf_bf16_round(lo * shrink[s]);
        float a = vf_bf16_round((hi * shrink[s] - lo * shrink[s]) / qmax);
        if (!(a > 0.0f) || !isfinite(a)) {
            a = 1.0f;
        }
        float error = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            const float d = vf_value(vf_code(values[i], a, b, qmax), a, b) - values[i];
            error += d * d;
        }
        if (error < best) {
            best = error;
            scale = a;
            bias = b;
        }
    }
}
)metal";

// One panel of P (128, or 64 for widths that are not a multiple of 128) columns. A threadgroup of 32 threads holds 32 rows in threadgroup
// memory and each thread sweeps its row. Template MODE 0 binds a group's scale and bias at
// its first column from the current values, MODE 1 reads them through `gidx`. The error of
// column j, scaled by 1 / U[j, j], updates columns k > j of the panel with U[j, k].
mx::array panel_meta(int start, int d, int split, int lo_bits, int hi_bits) {
    return mx::array({uint32_t(start), uint32_t(d), uint32_t(split), uint32_t(lo_bits), uint32_t(hi_bits)},
                     {5}, mx::uint32);
}

const mx::fast::CustomKernelFunction& panel_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_gptq_panel", {"w", "u", "gidx", "pscale", "pbias", "meta"},
        {"codes", "errors", "gscale", "gbias", "deq"},
        R"metal(
        #pragma clang fp contract(off)
        const uint e = threadgroup_position_in_grid.y;
        const uint lane = thread_position_in_threadgroup.x;
        const uint row0 = threadgroup_position_in_grid.x * 32u;
        const uint R = uint(w_shape[1]);
        const uint width = uint(w_shape[2]);
        const uint start = meta[0];
        const uint D = meta[1];
        const uint split = meta[2];
        const uint G = uint(pscale_shape[2]);
        threadgroup float tile[32][P + 1];
        for (uint i = lane; i < 32u * uint(P); i += 32u) {
            const uint rr = i / uint(P);
            const uint kk = i % uint(P);
            const uint row = row0 + rr;
            tile[rr][kk] = row < R ? w[(size_t(e) * R + row) * width + kk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r = row0 + lane;
        if (r >= R) {
            return;
        }
        const float qmax = float((1u << (r < split ? meta[3] : meta[4])) - 1u);
        const size_t ubase = size_t(e) * D * D;
        const size_t out = (size_t(e) * R + r) * uint(P);
        float scale = 1.0f;
        float bias = 0.0f;
        for (uint j = 0; j < uint(P); ++j) {
            if (MODE == 0) {
                if ((j & 63u) == 0u) {
                    vf_group_params(&tile[lane][j], qmax, scale, bias);
                    const size_t g = (size_t(e) * R + r) * uint(P / 64) + (j >> 6);
                    gscale[g] = vf_bf16_bits(scale);
                    gbias[g] = vf_bf16_bits(bias);
                }
            } else {
                const uint g = uint(gidx[size_t(e) * D + start + j]);
                scale = vf_bf16_value(pscale[(size_t(e) * R + r) * G + g]);
                bias = vf_bf16_value(pbias[(size_t(e) * R + r) * G + g]);
            }
            const float v = tile[lane][j];
            const float q = vf_code(v, scale, bias, qmax);
            const float value = vf_value(q, scale, bias);
            const size_t ujj = ubase + size_t(start + j) * D + start + j;
            const float error = (v - value) / u[ujj];
            codes[out + j] = uchar(q);
            errors[out + j] = error;
            if (RECORD) {
                deq[out + j] = value;
            }
            for (uint k = j + 1u; k < uint(P); ++k) {
                tile[lane][k] -= error * u[ujj + (k - j)];
            }
        }
        )metal",
        kHeader);
    return kernel;
}

// Scale and bias of every natural group from the unquantized weights, for act order.
const mx::fast::CustomKernelFunction& groups_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_gptq_groups", {"w", "meta"}, {"scale", "bias"},
        R"metal(
        const uint index = thread_position_in_grid.x;
        const uint D = uint(w_shape[2]);
        const uint G = D / 64u;
        const uint total = uint(w_shape[0]) * uint(w_shape[1]) * G;
        if (index >= total) {
            return;
        }
        const uint row = index / G;
        const uint g = index % G;
        float a = 1.0f;
        float b = 0.0f;
        vf_group_params(w + size_t(row) * D + g * 64u, float((1u << meta[0]) - 1u), a, b);
        scale[index] = vf_bf16_bits(a);
        bias[index] = vf_bf16_bits(b);
        )metal",
        kHeader);
    return kernel;
}

// MLX affine packing: code i of a 64-column group sits at bit i * BITS of the group's
// words, spilling into the next word.
const mx::fast::CustomKernelFunction& pack_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_gptq_pack", {"codes"}, {"words"},
        R"metal(
        const uint index = thread_position_in_grid.x;
        const uint D = uint(codes_shape[1]);
        const uint G = D / 64u;
        if (index >= uint(codes_shape[0]) * G) {
            return;
        }
        constexpr uint WORDS = 64u * BITS / 32u;
        uint acc[WORDS];
        for (uint i = 0; i < WORDS; ++i) {
            acc[i] = 0u;
        }
        const size_t base = size_t(index / G) * D + (index % G) * 64u;
        for (uint i = 0; i < 64u; ++i) {
            const uint q = uint(codes[base + i]);
            const uint bit = i * BITS;
            acc[bit / 32u] |= q << (bit % 32u);
            if (bit % 32u + BITS > 32u) {
                acc[bit / 32u + 1u] |= q >> (32u - bit % 32u);
            }
        }
        for (uint i = 0; i < WORDS; ++i) {
            words[size_t(index) * WORDS + i] = acc[i];
        }
        )metal");
    return kernel;
}

mx::array pack(const mx::array& codes, int bits) {
    const int batch = codes.shape(0);
    const int rows = codes.shape(1);
    const int d = codes.shape(2);
    auto flat = mx::reshape(codes, {batch * rows, d});
    const int threads = batch * rows * (d / group_size);
    auto words = pack_kernel()({flat}, {{batch * rows, d * bits / 32}}, {mx::uint32},
                               {(threads + 255) / 256 * 256, 1, 1}, {256, 1, 1}, {{"BITS", bits}}, std::nullopt,
                               false, {})[0];
    return mx::reshape(words, {batch, rows, d * bits / 32});
}

std::vector<int> descending_diagonal(const float* h, int d) {
    std::vector<int> order(d);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return h[size_t(a) * d + a] > h[size_t(b) * d + b];
    });
    return order;
}

}  // namespace

namespace {

// Factor one expert into `ue` with the [d, d] work buffer `work`, so experts factor in
// parallel. Nothing here allocates or throws: it runs inside a C callback.
void factor_expert(const float* he, float* ue, float* work, int d, int64_t samples, Path& path, float& damped) {
    double trace = 0;
    for (int i = 0; i < d; ++i) {
        trace += he[size_t(i) * d + i];
    }
    const double mean = trace / d;
    if (samples > 0 && mean > 1e-30 && std::isfinite(mean)) {
        float* a = work;
        for (size_t step = 0; step < std::size(damping); ++step) {
            const float lambda = float(damping[step] * mean);
            // Column-major A = J H J + lambda I. A is symmetric, so only the order of
            // rows and columns matters.
            for (int j = 0; j < d; ++j) {
                const float* src = he + size_t(d - 1 - j) * d;
                float* col = a + size_t(j) * d;
                for (int i = 0; i < d; ++i) {
                    col[i] = src[d - 1 - i];
                }
                col[j] += lambda;
            }
            const __LAPACK_int n = d;
            __LAPACK_int info = 0;
            spotrf_("L", &n, a, &n, &info);
            if (info != 0) {
                continue;
            }
            strtri_("L", "N", &n, a, &n, &info);
            if (info != 0) {
                continue;
            }
            // A factor that overflowed takes the next damping step.
            bool finite = true;
            for (int j = 0; j < d && finite; ++j) {
                const float* col = a + size_t(j) * d;
                for (int i = j; i < d; ++i) {
                    finite = finite && std::isfinite(col[i]);
                }
            }
            if (!finite) {
                continue;
            }
            // U(i, j) = M(d-1-i, d-1-j) for j >= i, with M = L^-1 in the lower triangle
            // of the column-major buffer. Tiles of 64 keep both sides in cache.
            constexpr int tile = 64;
            for (int i0 = 0; i0 < d; i0 += tile) {
                for (int j0 = i0 - i0 % tile; j0 < d; j0 += tile) {
                    for (int j = j0; j < std::min(d, j0 + tile); ++j) {
                        const float* col = a + size_t(d - 1 - j) * d;
                        for (int i = i0; i < std::min({d, i0 + tile, j + 1}); ++i) {
                            ue[size_t(i) * d + j] = col[d - 1 - i];
                        }
                    }
                }
            }
            path = step == 0 ? Path::gptq : Path::damped;
            damped = damping[step];
            return;
        }
    }
    std::fill(ue, ue + size_t(d) * d, 0.0f);
    for (int i = 0; i < d; ++i) {
        ue[size_t(i) * d + i] = 1.0f;
    }
    path = Path::rtn;
    damped = 0.0f;
}

}  // namespace

Factor inverse_factor(const std::vector<float>& h, int batch, int d, const std::vector<int64_t>& samples) {
    if (h.size() != size_t(batch) * d * d || samples.size() != size_t(batch)) {
        throw std::invalid_argument("Hessian batch does not match its shape");
    }
    Factor factor;
    factor.u.assign(size_t(batch) * d * d, 0.0f);
    factor.paths.assign(batch, Path::rtn);
    factor.damping.assign(batch, 0.0f);
    // Each expert factors on its own thread. LAPACK calls on disjoint buffers are thread safe.
    // The work buffers exist before the callbacks run, so no allocation fails inside them.
    std::vector<float> scratch(size_t(batch) * d * d);
    struct Work {
        const float* h;
        float* u;
        float* scratch;
        const int64_t* samples;
        Path* paths;
        float* damping;
        int d;
    } work{h.data(), factor.u.data(), scratch.data(), samples.data(), factor.paths.data(), factor.damping.data(), d};
    dispatch_apply_f(size_t(batch), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &work,
                     [](void* context, size_t e) {
                         auto& w = *static_cast<Work*>(context);
                         const size_t offset = e * size_t(w.d) * w.d;
                         factor_expert(w.h + offset, w.u + offset, w.scratch + offset, w.d, w.samples[e], w.paths[e],
                                       w.damping[e]);
                     });
    return factor;
}

Prepared prepare(const std::vector<float>& h, int batch, int d, const std::vector<int64_t>& samples,
                 bool act_order) {
    Prepared prepared;
    prepared.batch = batch;
    prepared.d = d;
    prepared.act_order = act_order;
    prepared.perm.resize(size_t(batch) * d);
    if (!act_order) {
        for (int e = 0; e < batch; ++e) {
            std::iota(prepared.perm.begin() + size_t(e) * d, prepared.perm.begin() + size_t(e + 1) * d, 0);
        }
        prepared.factor = inverse_factor(h, batch, d, samples);
        return prepared;
    }
    std::vector<float> permuted(h.size());
    for (int e = 0; e < batch; ++e) {
        const float* he = h.data() + size_t(e) * d * d;
        const auto order = descending_diagonal(he, d);
        float* pe = permuted.data() + size_t(e) * d * d;
        for (int i = 0; i < d; ++i) {
            prepared.perm[size_t(e) * d + i] = order[i];
            for (int j = 0; j < d; ++j) {
                pe[size_t(i) * d + j] = he[size_t(order[i]) * d + order[j]];
            }
        }
    }
    prepared.factor = inverse_factor(permuted, batch, d, samples);
    return prepared;
}

Result solve(const mx::array& w_in, const std::vector<float>& h, const std::vector<int64_t>& samples,
             const Options& options, Timings* timings) {
    if (w_in.ndim() != 3) {
        throw std::invalid_argument("GPTQ weights must be [batch, rows, d]");
    }
    const auto start = std::chrono::steady_clock::now();
    Prepared prepared;
    if (options.feedback) {
        prepared = prepare(h, w_in.shape(0), w_in.shape(2), samples, options.act_order);
    } else {
        prepared = identity(w_in.shape(0), w_in.shape(2), options.act_order ? &h : nullptr);
    }
    if (timings) {
        timings->factor_ms += since_ms(start);
    }
    return solve(w_in, prepared, options, timings);
}

Prepared identity(int batch, int d, const std::vector<float>* act_order_h) {
    Prepared prepared;
    prepared.batch = batch;
    prepared.d = d;
    prepared.act_order = act_order_h != nullptr;
    prepared.feedback = false;
    prepared.perm.resize(size_t(batch) * d);
    for (int e = 0; e < batch; ++e) {
        if (act_order_h) {
            const auto order = descending_diagonal(act_order_h->data() + size_t(e) * d * d, d);
            std::copy(order.begin(), order.end(), prepared.perm.begin() + size_t(e) * d);
        } else {
            std::iota(prepared.perm.begin() + size_t(e) * d, prepared.perm.begin() + size_t(e + 1) * d, 0);
        }
    }
    prepared.factor.u.assign(size_t(batch) * d * d, 0.0f);
    for (int e = 0; e < batch; ++e) {
        for (int i = 0; i < d; ++i) {
            prepared.factor.u[(size_t(e) * d + i) * d + i] = 1.0f;
        }
    }
    prepared.factor.paths.assign(batch, Path::rtn);
    prepared.factor.damping.assign(batch, 0.0f);
    return prepared;
}

Result solve(const mx::array& w_raw, const Prepared& prepared, const Options& options, Timings* timings) {
    if (w_raw.ndim() != 3) {
        throw std::invalid_argument("GPTQ weights must be [batch, rows, d]");
    }
    const auto w_in = w_raw.dtype() == mx::float32 ? w_raw : mx::astype(w_raw, mx::float32);
    const int batch = w_in.shape(0);
    const int rows = w_in.shape(1);
    const int d = w_in.shape(2);
    if (d % group_size != 0) {
        throw std::invalid_argument("GPTQ input width must be a multiple of 64");
    }
    if (prepared.batch != batch || prepared.d != d || prepared.act_order != options.act_order) {
        throw std::invalid_argument("GPTQ factors do not match the weights");
    }
    if (options.split < 0 || options.split > rows || (options.act_order && options.split != 0)) {
        throw std::invalid_argument("act order takes one bit width for every row");
    }
    const int panel = d % panel_cols == 0 ? panel_cols : group_size;
    Timings local;
    Timings& time = timings ? *timings : local;
    const int groups = d / group_size;
    auto w = w_in;
    const auto& perm = prepared.perm;

    Result result;
    auto start = std::chrono::steady_clock::now();
    result.paths = prepared.factor.paths;
    auto u = mx::array(prepared.factor.u.data(), {batch, d, d}, mx::float32);
    mx::eval(u);
    time.factor_ms += since_ms(start);

    auto perm_array = mx::array(perm.data(), {batch, d}, mx::int32);
    mx::array pscale = mx::zeros({1, 1, 1}, mx::uint16);
    mx::array pbias = mx::zeros({1, 1, 1}, mx::uint16);
    mx::array gidx = mx::zeros({1, 1}, mx::int32);
    if (options.act_order) {
        start = std::chrono::steady_clock::now();
        const int threads = batch * rows * groups;
        auto bound = groups_kernel()({w, mx::array({uint32_t(options.hi_bits)}, {1}, mx::uint32)},
                                     {{batch, rows, groups}, {batch, rows, groups}}, {mx::uint16, mx::uint16},
                                     {(threads + 255) / 256 * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
        pscale = bound[0];
        pbias = bound[1];
        gidx = mx::floor_divide(perm_array, mx::array(group_size, mx::int32));
        w = mx::take_along_axis(w, mx::expand_dims(perm_array, 1), 2);
        mx::eval(pscale, pbias, gidx, w);
        time.panel_ms += since_ms(start);
    }

    std::vector<mx::array> codes, gscale, gbias, deq;
    const int panels = d / panel;
    for (int p = 0; p < panels; ++p) {
        const int col = p * panel;
        start = std::chrono::steady_clock::now();
        auto out = panel_kernel()(
            {w, u, gidx, pscale, pbias, panel_meta(col, d, options.split, options.lo_bits, options.hi_bits)},
            {{batch, rows, panel}, {batch, rows, panel}, {batch, rows, panel / group_size},
             {batch, rows, panel / group_size}, options.record ? mx::Shape{batch, rows, panel} : mx::Shape{1}},
            {mx::uint8, mx::float32, mx::uint16, mx::uint16, mx::float32},
            {(rows + 31) / 32 * 32, batch, 1}, {32, 1, 1},
            {{"MODE", options.act_order ? 1 : 0}, {"RECORD", options.record}, {"P", panel}}, std::nullopt, false, {});
        mx::eval(out);
        time.panel_ms += since_ms(start);
        codes.push_back(out[0]);
        gscale.push_back(out[2]);
        gbias.push_back(out[3]);
        if (options.record) {
            deq.push_back(out[4]);
        }
        start = std::chrono::steady_clock::now();
        const int rest = d - col - panel;
        if (rest > 0) {
            auto remaining = mx::slice(w, {0, 0, panel}, {batch, rows, d - col});
            if (prepared.feedback) {
                auto u_rest = mx::slice(u, {0, col, col + panel}, {batch, col + panel, d});
                w = mx::addmm(remaining, out[1], u_rest, -1.0f, 1.0f);
            } else {
                w = mx::contiguous(remaining);
            }
            mx::eval(w);
        }
        time.trail_ms += since_ms(start);
    }

    start = std::chrono::steady_clock::now();
    auto all_codes = mx::concatenate(codes, 2);
    std::vector<mx::array> recorded;
    if (options.record) {
        recorded.push_back(mx::concatenate(deq, 2));
    }
    mx::array scales = mx::concatenate(gscale, 2);
    mx::array biases = mx::concatenate(gbias, 2);
    if (options.act_order) {
        // Back to natural column order.
        std::vector<int32_t> inverse(perm.size());
        for (int e = 0; e < batch; ++e) {
            for (int i = 0; i < d; ++i) {
                inverse[size_t(e) * d + perm[size_t(e) * d + i]] = i;
            }
        }
        auto inv = mx::expand_dims(mx::array(inverse.data(), {batch, d}, mx::int32), 1);
        all_codes = mx::take_along_axis(all_codes, inv, 2);
        if (options.record) {
            recorded[0] = mx::take_along_axis(recorded[0], inv, 2);
        }
        scales = pscale;
        biases = pbias;
    }
    scales = mx::view(scales, mx::bfloat16);
    biases = mx::view(biases, mx::bfloat16);
    auto add_part = [&](int first, int count, int bits) {
        if (count == 0) {
            return;
        }
        auto part_codes = mx::slice(all_codes, {0, first, 0}, {batch, first + count, d});
        result.parts.push_back(Part{bits, first, count, pack(part_codes, bits),
                                    mx::slice(scales, {0, first, 0}, {batch, first + count, groups}),
                                    mx::slice(biases, {0, first, 0}, {batch, first + count, groups})});
    };
    add_part(0, options.split, options.lo_bits);
    add_part(options.split, rows - options.split, options.hi_bits);
    for (auto& part : result.parts) {
        part.scales = mx::contiguous(part.scales);
        part.biases = mx::contiguous(part.biases);
        mx::eval(part.packed, part.scales, part.biases);
    }
    if (options.record) {
        mx::eval(recorded);
        result.recorded = std::move(recorded);
    }
    time.pack_ms += since_ms(start);
    return result;
}

mx::array dequantize(const Part& part) {
    return mx::dequantize(part.packed, part.scales, part.biases, group_size, part.bits, "affine", std::nullopt,
                          mx::float32);
}

std::vector<double> output_error(const mx::array& w, const mx::array& q, const std::vector<float>& h) {
    const int batch = w.shape(0);
    const int rows = w.shape(1);
    const int d = w.shape(2);
    std::vector<double> out(batch);
    for (int e = 0; e < batch; ++e) {
        auto delta = mx::squeeze(mx::slice(w, {e, 0, 0}, {e + 1, rows, d}) - mx::slice(q, {e, 0, 0}, {e + 1, rows, d}),
                                 0);
        auto he = mx::array(h.data() + size_t(e) * d * d, {d, d}, mx::float32);
        auto value = mx::sum(mx::matmul(delta, he) * delta);
        out[e] = double(value.item<float>());
    }
    return out;
}

}  // namespace vf::dsv41_gptq
