#pragma once

#include "glm_mtp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::glm_mtp {

struct BatchVerifyLane {
    std::span<glm53::Cache> cache;
    State* state;
    uint32_t tok0;
    uint32_t draft1;
    int position;
    int context;
    std::span<const uint32_t> eos;
};

namespace detail {

inline Array hc_mix_rows(const Array& residual, const Array& weight, float eps) {
    const int rows = residual.shape(0);
    if (rows <= 4) {
        return glm_hc_mix::project(residual, weight, eps);
    }
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm53_hc_mix_rms_gemv", {"x", "fn", "eps"}, {"mixes"},
        omlx_glm::hc_mix_source);
    constexpr int input = glm_hc_mix::streams * glm_hc_mix::hidden;
    glm_hc_mix::calls += rows;
    return kernel({residual, weight, mx::reshape(Array(eps), {1})},
                  {{rows, glm_hc_mix::outputs}}, {mx::float32},
                  {256 * glm_hc_mix::outputs, rows, 1}, {256, 1, 1},
                  {{"T", residual.dtype()}, {"HCD", input}, {"MIX", glm_hc_mix::outputs}},
                  std::nullopt, false, {})[0];
}

inline const glm_hc_decode::Status* batch_hc_v2_status(
    const Weights& w, const std::string& prefix, const glm53::Hidden& carry,
    const Array& norm_weight, const glm_schedule::Decode& decode) {
    const auto& residual = carry.pending ? carry.pending->residual : carry.x;
    const int rows = residual.ndim() == 3 ? residual.shape(0) : 0;
    if (rows <= 4) {
        return glm53::hc_decode_v2(w, prefix, carry, norm_weight, &decode);
    }
    if (!decode.fused_hc() || decode.verify_g6() ||
        mx::default_device() != mx::Device::gpu || glm_decode_profile::hc_v2_widths() == 0) {
        return nullptr;
    }
    const auto& fn = w.get(prefix + "fn");
    const auto& scale = w.get(prefix + "scale");
    const auto& base = w.get(prefix + "base");
    if (!glm_hc_mix::supports_residual(residual) || !glm_hc_mix::supports_weight(fn) ||
        scale.size() != 3 || base.size() != glm_hc_decode::mixes ||
        norm_weight.dtype() != residual.dtype() ||
        norm_weight.shape() != mx::Shape{glm53::hidden}) {
        return nullptr;
    }
    const glm_hc_decode::Weights4 weights{
        fn, glm53::fp32_weight(scale), glm53::fp32_weight(base), norm_weight};
    const auto& on = glm_hc_decode::status(
        weights, glm53::eps,
        [&](const Array& row) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return glm53::prepare_hyper(w, prefix, row, norm_weight, &stock);
        },
        [&](const glm53::HyperInput& input, const Array& out) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return glm53::finish_hyper(input, out, norm_weight, &stock);
        });
    return on.enabled ? &on : nullptr;
}

template<class Branch>
inline void batch_hc_site(const Weights& w, const std::string& prefix, glm53::Hidden& carry,
                          const Array& norm_weight, const glm_schedule::Decode& schedule,
                          Branch&& branch) {
    const auto& residual = carry.pending ? carry.pending->residual : carry.x;
    const int rows = residual.shape(0);
    if (rows <= 4) {
        if (glm53::hc_decode_v2(w, prefix, carry, norm_weight, &schedule)) {
            glm53::hyper_decode(w, prefix, carry, norm_weight, &schedule, branch);
        } else {
            carry.x = glm53::batch_hyper(w, prefix, carry.value(), norm_weight, schedule, branch);
        }
        return;
    }
    if (const auto* on = batch_hc_v2_status(w, prefix, carry, norm_weight, schedule)) {
        const auto& fn = w.get(prefix + "fn");
        const auto scale = glm53::fp32_weight(w.get(prefix + "scale"));
        const auto base = glm53::fp32_weight(w.get(prefix + "base"));
        std::optional<Array> scores;
        std::optional<Array> h;
        if (carry.pending) {
            Array next = carry.pending->residual;
            scores = glm_hc_decode::fold_mix(
                *carry.pending, fn, glm53::eps, on->expand_mode, on->expand_fused,
                glm_hc_decode::default_columns, &next);
            h = std::move(next);
            ++glm_hc_decode::counts.deferred;
            glm_hc_mix::calls += rows;
        } else {
            h = mx::contiguous(carry.x);
            scores = hc_mix_rows(*h, fn, glm53::eps);
        }
        auto collapsed = glm_hc_prefill::collapse(
            *scores, *h, scale, base, norm_weight, glm53::eps, on->collapse_order);
        --glm_hc_prefill::counts.collapse;
        ++glm_hc_decode::counts.sites;
        glm_hc_decode::counts.rows += rows;
        auto out = branch(collapsed.branch);
        if (out.dtype() != h->dtype() || out.shape() != mx::Shape{rows, glm53::hidden}) {
            throw std::logic_error("GLM batch MTP branch returned an unexpected shape");
        }
        carry.pending = glm_hc_decode::Pending{
            std::move(out), std::move(*h), std::move(collapsed.post), std::move(collapsed.comb)};
        carry.status = on;
        return;
    }
    carry.x = glm53::batch_hyper(w, prefix, carry.value(), norm_weight, schedule, branch);
}

inline std::string batch_kda_step_pair_source(int sequences) {
    std::string select;
    for (int s = 0; s < sequences; ++s) {
        const auto idx = std::to_string(s);
        select += (s == 0 ? "        if" : "        else if");
        select += " (sequence == " + idx + ") { conv = conv" + idx + "; state = state" + idx +
            "; conv_next = conv_first" + idx + "; state_next = state_first" + idx +
            "; conv_second = conv_second" + idx + "; state_second = state_second" + idx + "; }\n";
    }
    return R"metal(
        constexpr uint width = 8192, channels = 24576;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint head = threadgroup_position_in_grid.x;
        const uint sequence = threadgroup_position_in_grid.y;
        const device T* conv = conv0;
        const device float* state = state0;
        device T* conv_next = conv_first0;
        device float* state_next = state_first0;
        device T* conv_second = conv_second0;
        device float* state_second = state_second0;
)metal" + select + R"metal(
        threadgroup T forget[128];
        threadgroup T gate[128];
        threadgroup T signal[3][128];
        threadgroup T output[128];
        threadgroup float decay[128];

        float previous[8][4];
        for (uint token = 0; token < 2; ++token) {
            const uint row = sequence * 2 + token;
            const device T* qkv = qkv_all + row * channels;
            const device T* fa_row = fa + row * 128;
            const device T* ga_row = ga + row * 128;
            if constexpr (FB == 0 && BITS != 6) {
              const uint quad = tid / 4;
              const uint quad_lid = tid % 4;
              const T f = vf_kda_gate_qmv<T, BITS, true>(fbw, fbs, fbb, fa_row, head * 128 + quad, quad_lid);
              const T g = vf_kda_gate_qmv<T, BITS, true>(gbw, gbs, gbb, ga_row, head * 128 + quad, quad_lid);
              if (quad_lid == 0) {
                forget[quad] = f;
                gate[quad] = g;
              }
            } else {
              for (uint r = sg; r < 128; r += 16) {
                const T f = vf_kda_gate_qmv<T, BITS, false>(fbw, fbs, fbb, fa_row, head * 128 + r, lane);
                const T g = vf_kda_gate_qmv<T, BITS, false>(gbw, gbs, gbb, ga_row, head * 128 + r, lane);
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
                        previous[c / 16][t] = memory[t];
                    } else {
                        state_second[base + t] = memory[t];
                    }
                }
                value = simd_sum(value);
                if (lane == 0) {
                    output[c] = static_cast<T>(value);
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
            if (token == 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
)metal";
}

inline const glm_kda_decode::KernelFunction& batch_kda_project_kernel() {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm_kda_decode_project_tiled",
        {"x", "qw", "qs", "qb", "kw", "ks", "kb", "vw", "vs", "vb",
         "aw", "as", "ab", "gw", "gs", "gb", "bw", "bs", "bb"},
        {"combined", "fa", "ga", "beta"},
        R"metal(
        const int row_tile = int(threadgroup_position_in_grid.y);
        const int z = int(threadgroup_position_in_grid.z);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device T* xr = x + size_t(row_tile) * ROWS * 4096;
        const size_t y_row = size_t(row_tile) * ROWS;
        if (z < 1024) {
          vf_kda_tile<B0, T, ROWS>(xr, qw, qs, qb, combined + y_row * 24576, 24576, z, sg, lane);
        } else if (z < 2048) {
          vf_kda_tile<B1, T, ROWS>(xr, kw, ks, kb, combined + y_row * 24576 + 8192, 24576, z - 1024, sg, lane);
        } else if (z < 3072) {
          vf_kda_tile<B2, T, ROWS>(xr, vw, vs, vb, combined + y_row * 24576 + 16384, 24576, z - 2048, sg, lane);
        } else if (z < 3088) {
          vf_kda_tile<B3, T, ROWS>(xr, aw, as, ab, fa + y_row * 128, 128, z - 3072, sg, lane);
        } else if (z < 3104) {
          vf_kda_tile<B4, T, ROWS>(xr, gw, gs, gb, ga + y_row * 128, 128, z - 3088, sg, lane);
        } else {
          vf_kda_tile<B5, T, ROWS>(xr, bw, bs, bb, beta + y_row * 64, 64, z - 3104, sg, lane);
        }
        )metal",
        std::string("#define ROW_EXACT_UNROLL\n") +
            glm_kda_decode::row_exact_header(4) +
            glm_kda_decode::row_exact_header(6) +
            glm_kda_decode::row_exact_header(8) + R"metal(
        template<int Bits, typename T, int Rows>
        METAL_FUNC void vf_kda_tile(
            const device T* x, const device uint32_t* w, const device T* scales,
            const device T* biases, device T* y, int stride, int tile, uint sg, uint lane) {
          if constexpr (Bits == 4) {
            q4::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, sg, lane);
          } else if constexpr (Bits == 6) {
            q6::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, sg, lane);
          } else {
            q8::tile<T, Rows, 4>(x, w, scales, biases, y, stride, tile, sg, lane);
          }
        }
        )metal",
        true);
    return kernel;
}

inline glm_kda_decode::Inputs batch_kda_project(
    const Array& x, const std::array<glm_kda_decode::Projection, 6>& p) {
    namespace kda = glm_kda_decode;
    const int rows = x.shape(0);
    if (rows <= 4) {
        return kda::project(x, p);
    }
    const int rows_per_tile = (rows == 6) ? 2 : 4;
    const int row_tiles = rows / rows_per_tile;
    std::vector<Array> inputs{mx::contiguous(x)};
    inputs.reserve(19);
    for (const auto& proj : p) {
        inputs.insert(inputs.end(), {proj.weight, proj.scales, proj.biases});
    }
    auto out = batch_kda_project_kernel()(
        inputs,
        {{rows, kda::channels}, {rows, kda::dim}, {rows, kda::dim}, {rows, kda::heads}},
        {x.dtype(), x.dtype(), x.dtype(), x.dtype()},
        {32, 2 * row_tiles, 3112}, {32, 2, 1},
        {{"T", x.dtype()}, {"ROWS", rows_per_tile},
         {"B0", p[0].quant.bits}, {"B1", p[1].quant.bits},
         {"B2", p[2].quant.bits}, {"B3", p[3].quant.bits},
         {"B4", p[4].quant.bits}, {"B5", p[5].quant.bits}},
        std::nullopt, false, {});
    return {out[0], out[1], out[2], out[3]};
}

inline const glm_kda_decode::KernelFunction& batch_kda_step_pair_kernel() {
    static const auto kernel = [] {
        const auto header = std::string("#define ROW_EXACT_UNROLL\n") +
            glm_kda_decode::row_exact_header(4, false) +
            glm_kda_decode::row_exact_header(6, false) +
            glm_kda_decode::row_exact_header(8, false) +
            glm_kda_decode::step_header;
        constexpr int s = 2;
        std::vector<std::string> inputs{"qkv_all", "fa", "ga", "beta", "fbw", "fbs", "fbb",
                                        "gbw", "gbs", "gbb", "conv_weight", "a_log",
                                        "dt_bias", "norm"};
        std::vector<std::string> outputs{"mixed"};
        for (int l = 0; l < s; ++l) inputs.push_back("conv" + std::to_string(l));
        for (int l = 0; l < s; ++l) inputs.push_back("state" + std::to_string(l));
        for (int l = 0; l < s; ++l) outputs.push_back("conv_first" + std::to_string(l));
        for (int l = 0; l < s; ++l) outputs.push_back("conv_second" + std::to_string(l));
        for (int l = 0; l < s; ++l) outputs.push_back("state_first" + std::to_string(l));
        for (int l = 0; l < s; ++l) outputs.push_back("state_second" + std::to_string(l));
        return mx::fast::metal_kernel(
            "vf_glm_kda_decode_step_batch_pair_2",
            inputs, outputs, batch_kda_step_pair_source(s), header);
    }();
    return kernel;
}

inline Array batch_kda_pairs(Weights& w, glm53::Parameters& params, int layer,
                             const std::string& p, const Array& input,
                             std::span<const BatchVerifyLane> lanes,
                             std::span<TrunkMark> first, const glm_schedule::Decode& schedule) {
    namespace kda = glm_kda_decode;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    auto linear = [&](const Array& value, const std::string& name) {
        return glm53::batch_linear(w, name, value, glm53::ProjectionFamily::kda);
    };
    const bool kda_v2_ok = schedule.fused_kda() && !schedule.verify_g6() &&
        mx::default_device() == mx::Device::gpu && input.dtype() == mx::bfloat16 &&
        glm_decode_profile::kda_v2_widths() != 0 && input.shape(1) == glm53::hidden;
    if (kda_v2_ok) {
        bool lanes_ok = true;
        for (int n = 0; n < width; ++n) {
            const auto& cache = lanes[n].cache[layer];
            if (!cache.conv || !cache.recurrent ||
                !kda::lane_supported({*cache.conv, *cache.recurrent}, input.dtype())) {
                lanes_ok = false;
                break;
            }
        }
        if (lanes_ok) {
            if (const auto bound = glm53::bind_kda_decode(w, params, layer, p)) {
                if (kda::pair_ready(bound->inputs, bound->layer, bound->fb_mode)) {
                    const auto projected = batch_kda_project(input, bound->inputs);
                    const auto& desc = bound->layer;
                    std::vector<Array> mixed_parts;
                    mixed_parts.reserve((width + 1) / 2);
                    for (int base = 0; base < width; base += 2) {
                        const int chunk = std::min(2, width - base);
                        const int r0 = 2 * base;
                        const int r1 = 2 * (base + chunk);
                        auto slice_in = [&](const Array& arr) {
                            return base == 0 && chunk == width
                                ? arr
                                : glm53::row_slice(arr, r0, r1);
                        };
                        if (chunk == 2) {
                            std::vector<Array> inputs{
                                slice_in(projected.combined), slice_in(projected.fa),
                                slice_in(projected.ga), slice_in(projected.beta),
                                desc.fb.weight, desc.fb.scales, desc.fb.biases,
                                desc.gb.weight, desc.gb.scales, desc.gb.biases,
                                desc.conv_weight, desc.a_log, desc.dt_bias, desc.norm,
                                *lanes[base].cache[layer].conv, *lanes[base + 1].cache[layer].conv,
                                *lanes[base].cache[layer].recurrent,
                                *lanes[base + 1].cache[layer].recurrent};
                            const auto& c_shape = lanes[base].cache[layer].conv->shape();
                            const auto c_dtype = lanes[base].cache[layer].conv->dtype();
                            const auto& s_shape = lanes[base].cache[layer].recurrent->shape();
                            std::vector<mx::Shape> shapes{
                                {4, kda::width}, c_shape, c_shape, c_shape, c_shape,
                                s_shape, s_shape, s_shape, s_shape};
                            std::vector<mx::Dtype> dtypes{
                                projected.combined.dtype(), c_dtype, c_dtype, c_dtype, c_dtype,
                                mx::float32, mx::float32, mx::float32, mx::float32};
                            auto out = batch_kda_step_pair_kernel()(
                                inputs, shapes, dtypes,
                                {512 * kda::heads, 2, 1}, {512, 1, 1},
                                {{"T", projected.combined.dtype()},
                                 {"FB", bound->fb_mode},
                                 {"BITS", desc.fb.quant.bits}},
                                std::nullopt, false, {});
                            for (int c = 0; c < 2; ++c) {
                                auto& state = lanes[base + c].cache[layer];
                                first[base + c][layer] = transaction::capture(state);
                                first[base + c][layer].conv = std::move(out[1 + c]);
                                first[base + c][layer].recurrent = std::move(out[5 + c]);
                                state.conv = std::move(out[3 + c]);
                                state.recurrent = std::move(out[7 + c]);
                            }
                            mixed_parts.push_back(std::move(out[0]));
                        } else {
                            const kda::Inputs single_in{
                                slice_in(projected.combined), slice_in(projected.fa),
                                slice_in(projected.ga), slice_in(projected.beta)};
                            auto& state = lanes[base].cache[layer];
                            const kda::Lane lane{*state.conv, *state.recurrent};
                            auto out = kda::step(single_in, {&lane, 1}, desc, bound->fb_mode, true);
                            first[base][layer] = transaction::capture(state);
                            first[base][layer].conv = std::move(out.conv[0]);
                            first[base][layer].recurrent = std::move(out.state[0]);
                            state.conv = std::move(out.conv[1]);
                            state.recurrent = std::move(out.state[1]);
                            mixed_parts.push_back(std::move(out.mixed));
                        }
                    }
                    auto mixed = mixed_parts.size() == 1
                        ? std::move(mixed_parts[0])
                        : mx::concatenate(std::move(mixed_parts), 0);
                    ++kda::counts.layers;
                    kda::counts.temporal_pairs += width;
                    glm_g6::counts[glm_g6::kda_calls] += rows;
                    return linear(mixed, p + "o_proj");
                }
            }
        }
    }

    const auto flat = glm53::project_kda(p, input, linear);
    std::vector<Array> parts;
    parts.reserve(rows);
    for (int n = 0; n < width; ++n) {
        auto& state = lanes[n].cache[layer];
        const auto advance = [&](int row) {
            const glm53::KdaInput step{
                glm53::row_slice(flat.combined, row, row + 1),
                glm53::row_slice(flat.forget, row, row + 1),
                glm53::row_slice(flat.beta, row, row + 1),
                glm53::row_slice(flat.gate, row, row + 1)};
            return glm53::advance_kda(w, params, layer, p, step, input.dtype(), state, &schedule);
        };
        parts.push_back(advance(2 * n));
        first[n][layer] = transaction::capture(state);
        parts.push_back(advance(2 * n + 1));
    }
    return linear(mx::concatenate(std::move(parts), 0), p + "o_proj");
}

inline Array batch_mla_pairs(Weights& w, glm53::Parameters& params, int layer,
                             const std::string& p, const Array& input,
                             std::span<const BatchVerifyLane> lanes,
                             std::span<TrunkMark> first, const glm_schedule::Decode& schedule) {
    using namespace glm53;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    auto linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::mla);
    };
    const auto indexer = p + "indexer";
    const auto packed = packed_kv_b(w, p);
    auto& key = params.absorb_key[layer];
    auto& value = params.absorb_value[layer];
    if (!packed) {
        prepare_mla_weights(w, key, value, p);
    }
    const bool hoist = !packed && glm_decode_profile::exact_fp32() &&
        mla_hoist_status(w, p, *key, *value).enabled;
    const auto norm_rows = [&](const Array& x, const Array& weight) {
        const auto norm = [&](const Array& row) { return mx::fast::rms_norm(row, weight, eps); };
        return hoist ? norm(x) : map_rows(x, [&](int, const Array& row) { return norm(row); });
    };
    bool any_sparse = false;
    for (int n = 0; n < width; ++n) {
        if (lanes[n].cache[layer].latent.size() + 2 > 2048) {
            any_sparse = true;
            break;
        }
    }
    const std::array input_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                 indexer + ".wk", indexer + ".weights_proj"};
    const auto projected = rows <= 4
        ? mla_pair_projections(w, input, std::span(input_names).first(any_sparse ? 4 : 3))
        : std::array<std::optional<Array>, 4>{};
    const auto projection = [&](size_t idx) {
        return projected[idx] ? *projected[idx] : linear(input, input_names[idx]);
    };
    const auto q_norm = norm_rows(projection(0), w.get(p + "q_a_layernorm.weight"));
    const std::array query_names{p + "q_b_proj", indexer + ".wq_b"};
    const auto views = (any_sparse && rows <= 4)
        ? mla_pair_projections(w, q_norm, query_names)
        : std::array<std::optional<Array>, 4>{};
    const auto query = [&](size_t idx) {
        return views[idx] ? *views[idx] : linear(q_norm, query_names[idx]);
    };
    const auto q = query(0);
    const auto kv_all = norm_rows(projection(1), w.get(p + "kv_a_layernorm.weight"));
    const auto pool_keys = projection(2);
    const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
    const auto gate_all = hoist
        ? lane_matmul(input, gate_weight)
        : map_rows(input, [&](int, const Array& row) { return mx::matmul(row, gate_weight); });

    const auto queries_all = [&] {
        if (hoist) {
            return mx::reshape(
                mx::matmul(mx::reshape(q, {rows, heads, 1, q_dim}), *key),
                {rows, heads, rank});
        }
        std::vector<Array> parts;
        parts.reserve(rows);
        const auto q_heads = mx::reshape(q, {rows, heads, q_dim});
        for (int r = 0; r < rows; ++r) {
            auto part = mx::reshape(
                mx::slice(q_heads, {r, 0, 0}, {r + 1, heads, q_dim}), {heads, 1, q_dim});
            parts.push_back(mx::transpose(
                mla_head_projection(packed, key, value, part, false), {1, 0, 2}));
        }
        return mx::concatenate(std::move(parts), 0);
    }();

    std::optional<Array> index_q_all, idx_w_all;
    if (any_sparse) {
        index_q_all = mx::reshape(query(1), {rows, index_heads, index_dim});
        idx_w_all = mla_index_weights(projection(3));
    }

    std::vector<Array> attended_lanes;
    attended_lanes.reserve(width);
    for (int n = 0; n < width; ++n) {
        auto& state = lanes[n].cache[layer];
        const int past = state.latent.size();
        const int r0 = 2 * n;
        state.latent.append(row_slice(kv_all, r0, r0 + 2));
        auto latent_all = state.latent.active();
        append_pools(w, indexer, row_slice(pool_keys, r0, r0 + 1),
                     row_slice(gate_all, r0, r0 + 1), state);
        first[n][layer] = transaction::capture(state);
        first[n][layer].latent.length = past + 1;
        append_pools(w, indexer, row_slice(pool_keys, r0 + 1, r0 + 2),
                     row_slice(gate_all, r0 + 1, r0 + 2), state);

        const auto query_row = [&](int row) {
            return mx::slice(queries_all, {r0 + row, 0, 0}, {r0 + row + 1, heads, rank});
        };
        const auto dense_row = [&](int row) {
            const int end = past + row + 1;
            auto emb = mx::expand_dims(query_row(row), 2);
            auto kv = mx::reshape(row_slice(latent_all, 0, end), {1, 1, end, rank});
            return mx::squeeze(mx::fast::scaled_dot_product_attention(
                emb, kv, kv, 0.0625f, -1, ""), 2);
        };

        auto lane_attended = [&] {
            if (past + 2 <= 2048) {
                return mx::concatenate({dense_row(0), dense_row(1)}, 0);
            }
            auto index_q = mx::slice(*index_q_all, {r0, 0, 0}, {r0 + 2, index_heads, index_dim});
            auto idx_w = row_slice(*idx_w_all, r0, r0 + 2);
            if (past >= 2048) {
                auto queries_lane = mx::slice(queries_all, {r0, 0, 0}, {r0 + 2, heads, rank});
                return attend_sparse(queries_lane, latent_all, index_q, idx_w, state.pools, past,
                                     schedule.defer_sparse(), 1, true);
            }
            auto out1 = attend_sparse(
                query_row(1), latent_all,
                mx::slice(index_q, {1, 0, 0}, {2, index_heads, index_dim}),
                row_slice(idx_w, 1, 2), state.pools, past + 1,
                schedule.defer_sparse(), 1, true);
            return mx::concatenate({dense_row(0), out1}, 0);
        }();
        attended_lanes.push_back(std::move(lane_attended));
    }

    auto attended_all = mx::concatenate(std::move(attended_lanes), 0);
    auto values = [&] {
        if (hoist) {
            auto projected = mx::matmul(mx::expand_dims(attended_all, 2),
                                        mx::swapaxes(*value, -1, -2));
            return mx::reshape(projected, {rows, heads * q_dim});
        }
        std::vector<Array> parts;
        parts.reserve(rows);
        for (int r = 0; r < rows; ++r) {
            auto part = mx::reshape(
                mx::slice(attended_all, {r, 0, 0}, {r + 1, heads, rank}), {heads, 1, rank});
            parts.push_back(mx::transpose(
                mla_head_projection(packed, key, value, part, true), {1, 0, 2}));
        }
        return mx::reshape(mx::concatenate(std::move(parts), 0), {rows, heads * q_dim});
    }();
    return linear(values, p + "o_proj");
}

inline std::optional<glm_router::Selection> batch_router_rows(
    const Weights& w, const std::string& name, const Array& x, int layer, int profile_width) {
    if (!glm_router::enabled(profile_width)) {
        return std::nullopt;
    }
    const auto& weight = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    const int rows = x.shape(0);
    if (x.ndim() != 2 || rows < 1 || rows > 8 || x.shape(1) != glm_router::hidden ||
        weight.shape() != mx::Shape{glm_router::experts, glm_router::hidden} ||
        bias.shape() != mx::Shape{glm_router::experts} ||
        x.dtype() != mx::bfloat16 || weight.dtype() != x.dtype() || bias.dtype() != x.dtype() ||
        mx::default_device() != mx::Device::gpu || !glm_decode_profile::exact_fp32()) {
        return std::nullopt;
    }
    const bool witness = glm_router::verify_enabled();
    auto scores = glm_router::score(x, weight, bias, witness);
    auto selected = glm_router::select(scores[0], scores[1]);
    if (rows <= 4) {
        auto& row = glm_router::counters[rows];
        ++row[glm_router::calls];
        row[glm_router::layer_mask] |= uint64_t{1} << layer;
        if (witness) {
            const auto diffs = glm_router::compare(x, weight, bias, scores, selected);
            ++row[glm_router::checks];
            for (size_t i = 0; i < diffs.size(); ++i) {
                row[glm_router::raw_diff + i] += diffs[i];
            }
        }
    }
    return selected;
}

inline Array batch_moe_rows(const Weights& w, const std::string& name, const Array& x,
                            glm_decode_moe::State& plan_state,
                            std::span<glm_decode_moe::State* const> fallback_states,
                            int layer, const glm_schedule::Decode& decode) {
    using namespace glm53;
    const int rows = x.shape(0);
    const int profile_width = (rows == 2 || rows == 4) ? rows : (rows == 3 ? 2 : 4);
    const bool batched = glm_decode_moe::batched_enabled(profile_width) &&
        decode.fused_moe() && x.dtype() == mx::bfloat16;
    const bool fuse_shared = batched && !w.has_fast_mlp(name + ".shared_experts") &&
        ((rows == 2 && glm_decode_moe::batch_shared_enabled(2)) ||
         (rows == 4 && glm_decode_moe::batch_shared_enabled(4)));
    std::optional<Array> shared;
    if (!fuse_shared) {
        shared = batch_shared_expert(w, name, x);
    }
    auto separate = [&](const Array& routed) {
        if (!shared) {
            shared = batch_shared_expert(w, name, x);
        }
        return routed + *shared;
    };

    const glm_decode_moe::Plan* v2_plan = nullptr;
    const glm_decode_moe::V2Status* v2 = nullptr;
    if (batched) {
        const auto& bound = plan_state.plans.get(
            precision::current().effective(), [&] { return glm_decode_moe::make_plan(w, name); });
        if (bound) {
            v2_plan = &*bound;
            v2 = moe_decode_v2(w, name, *bound, profile_width, decode);
        }
    }

    auto selection = batch_router_rows(w, name, x, layer, profile_width);
    const auto ensure_selection = [&] {
        if (!selection) {
            const auto& gate = w.get(name + ".gate.weight");
            const auto& bias = w.get(name + ".gate.e_score_correction_bias");
            const auto inputs = mx::split(x, rows, 0);
            std::vector<Array> ids, weights;
            ids.reserve(rows);
            weights.reserve(rows);
            for (const auto& row : inputs) {
                auto selected = glm_router::stock(row, gate, bias).selected;
                ids.push_back(std::move(selected.ids));
                weights.push_back(std::move(selected.weights));
            }
            selection.emplace(glm_router::Selection{
                mx::concatenate(std::move(ids), 0), mx::concatenate(std::move(weights), 0)});
        }
    };

    auto singleton = [&] {
        return map_rows(x, [&](int r, const Array& row) {
            std::optional<glm_router::Selection> selected;
            if (selection) {
                selected.emplace(glm_router::Selection{
                    row_slice(selection->ids, r, r + 1),
                    row_slice(selection->weights, r, r + 1)});
            }
            auto& st = r < static_cast<int>(fallback_states.size()) ? *fallback_states[r] : plan_state;
            return moe(w, name, row, layer, false, st, &decode, true, std::move(selected));
        });
    };

    if (v2) {
        ensure_selection();
        auto active = glm_decode_moe::activate_rows(
            *v2_plan, x, &selection->ids, fuse_shared, v2->gate_rows);
        auto result = glm_decode_moe::combine_rows(
            *v2_plan, active.out, selection->ids, selection->weights, fuse_shared, v2->down_rows);
        if (rows <= 4) {
            ++glm_decode_moe::v2_counts.layers[rows];
            ++glm_decode_moe::counts.batched_layers[rows];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_layers[rows];
            }
        }
        return fuse_shared ? result : separate(result);
    }

    if (!batched) {
        return separate(singleton());
    }
    const auto& bound = plan_state.plans.get(
        precision::current().effective(), [&] { return glm_decode_moe::make_plan(w, name); });
    if (!bound) {
        return separate(singleton());
    }
    ensure_selection();
    auto activated = glm_decode_moe::activate(*bound, x, selection->ids, fuse_shared);
    auto result = glm_decode_moe::combine(*bound, activated, selection->ids,
                                          selection->weights, fuse_shared);
    if (rows <= 4) {
        ++glm_decode_moe::counts.batched_layers[rows];
        if (fuse_shared) {
            ++glm_decode_moe::counts.shared_layers[rows];
        }
    }
    if (decode.verify_moe()) {
        const auto routed = singleton();
        const auto reference = fuse_shared ? separate(routed) : routed;
        if (!glm_g6::same_bits(result, reference)) {
            throw std::runtime_error("GLM batched MTP experts differ from the separate expert path");
        }
        if (rows <= 4) {
            ++glm_decode_moe::counts.batched_verified[rows];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_verified[rows];
            }
        }
    }
    return fuse_shared ? result : separate(result);
}

inline TrunkRows trunk_pairs_batch(Weights& w, glm53::Parameters& params,
                                   std::span<const BatchVerifyLane> lanes,
                                   const Array& embedded, glm_schedule::Decode& schedule,
                                   std::span<TrunkMark> first) {
    using namespace glm53;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    Hidden hidden_state{mx::broadcast_to(mx::expand_dims(embedded, 1), {rows, streams, hidden})};
    auto& roots = schedule.roots();
    roots.reserve(width * layers * 6 + 2);

    std::vector<glm_decode_moe::State*> moe_states;
    moe_states.reserve(rows);
    for (int n = 0; n < width; ++n) {
        moe_states.push_back(nullptr);
        moe_states.push_back(nullptr);
    }

    for (int i = 0; i < layers; ++i) {
        const auto name = layer_name(i);
        const auto p = name + ".self_attn.";
        batch_hc_site(w, name + ".hc_attn_", hidden_state, w.get(name + ".input_layernorm.weight"),
            schedule, [&](const Array& input) {
                return sparse(i)
                    ? batch_mla_pairs(w, params, i, p, input, lanes, first, schedule)
                    : batch_kda_pairs(w, params, i, p, input, lanes, first, schedule);
            });
        for (int n = 0; n < width; ++n) {
            moe_states[2 * n] = &lanes[n].cache[i].decode_moe;
            moe_states[2 * n + 1] = &lanes[n].cache[i].decode_moe;
        }
        batch_hc_site(w, name + ".hc_ffn_", hidden_state,
            w.get(name + ".post_attention_layernorm.weight"), schedule,
            [&](const Array& input) {
                if (i < 3) {
                    const auto linear = [&](const Array& a, const char* proj) {
                        return batch_linear(w, name + ".mlp." + proj, a, ProjectionFamily::dense);
                    };
                    return linear(swiglu(linear(input, "gate_proj"), linear(input, "up_proj")),
                                  "down_proj");
                }
                return batch_moe_rows(w, name + ".mlp", input, lanes[0].cache[i].decode_moe,
                                      moe_states, i, schedule);
            });

        schedule.start_layer(i, layers);
        const auto before = roots.size();
        for (int n = 0; n < width; ++n) {
            retain_cache(lanes[n].cache[i], roots, &schedule);
        }
        glm_schedule::counts.cache_roots += roots.size() - before;
        if (schedule.grouped()) {
            schedule.submit(i + 1, layers, hidden_state.handle());
        } else {
            roots.push_back(hidden_state.handle());
            mx::eval(roots);
            schedule.check_cache(roots, before, roots.size() - 1);
            roots.clear();
            ++glm_schedule::counts.layer_sync;
        }
    }
    auto raw = map_rows(hidden_state.value(), [](int, const Array& row) { return mx::mean(row, 1); });
    auto normed = map_rows(raw, [&](int, const Array& row) {
        return mx::fast::rms_norm(row, w.get(std::string(trunk) + "norm.weight"), eps);
    });
    return {raw, batch_linear(w, "lm_head", normed, ProjectionFamily::head)};
}

inline void prime_batch(const Weights& w, std::span<const BatchVerifyLane> lanes,
                        std::span<const size_t> accepted_indices,
                        const Array& raw_all, const Array& input_all) {
    if (accepted_indices.empty()) {
        return;
    }
    if (accepted_indices.size() == 1) {
        const size_t n = accepted_indices[0];
        const int r = static_cast<int>(2 * n);
        prime(w, *lanes[n].state,
              glm53::row_slice(raw_all, r, r + 1),
              glm53::row_slice(input_all, r + 1, r + 2));
        return;
    }
    std::vector<Array> hidden_rows, embed_rows;
    hidden_rows.reserve(accepted_indices.size());
    embed_rows.reserve(accepted_indices.size());
    for (const size_t n : accepted_indices) {
        const int r = static_cast<int>(2 * n);
        hidden_rows.push_back(glm53::row_slice(raw_all, r, r + 1));
        embed_rows.push_back(glm53::row_slice(input_all, r + 1, r + 2));
    }
    const auto fused = fuse_norms(w, mx::concatenate(std::move(hidden_rows), 0),
                                  mx::concatenate(std::move(embed_rows), 0));
    const auto projected = glm53::batch_linear(
        w, prefix + "eh_proj", fused, glm53::ProjectionFamily::dense);
    const auto local = norm(w, projected, "input_layernorm");
    const auto indexer = attention + "indexer";
    const auto latent_all = mx::fast::rms_norm(
        glm53::batch_linear(w, attention + "kv_a_proj_with_mqa", local, glm53::ProjectionFamily::mla),
        w.get(attention + "kv_a_layernorm.weight"), glm53::eps);
    const auto keys_all = glm53::batch_linear(
        w, indexer + ".wk", local, glm53::ProjectionFamily::mla);
    const auto gate_all = glm53::lane_matmul(
        local, mx::transpose(w.get(indexer + ".index_kpool_compress_gate")));
    for (size_t k = 0; k < accepted_indices.size(); ++k) {
        const int row = static_cast<int>(k);
        auto& st = *lanes[accepted_indices[k]].state;
        st.cache.latent.append(glm53::row_slice(latent_all, row, row + 1));
        glm53::append_pools(w, indexer, glm53::row_slice(keys_all, row, row + 1),
                            glm53::row_slice(gate_all, row, row + 1), st.cache);
        ++st.stats.folded_rows;
    }
}

template<class Embed>
inline void draft_batch(const Weights& w, Parameters& params,
                        std::span<const BatchVerifyLane> lanes,
                        std::span<const bool> eval_state,
                        std::span<const size_t> draft_indices,
                        std::span<const uint32_t> draft_tokens,
                        const glm_schedule::Decode& schedule, Embed&& embed,
                        std::span<uint32_t> proposals) {
    using namespace glm53;
    const size_t count = draft_indices.size();
    if (count == 0) {
        std::vector<Array> roots;
        for (size_t n = 0; n < lanes.size(); ++n) {
            if (eval_state[n]) {
                retain_cache(lanes[n].state->cache, roots, nullptr);
            }
        }
        if (!roots.empty()) {
            mx::eval(std::move(roots));
        }
        return;
    }

    auto embeddings = embed(draft_tokens);
    const int d_rows = static_cast<int>(count);
    if (embeddings.shape() != mx::Shape{d_rows, hidden} || embeddings.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch draft requires BF16 embedding rows");
    }

    if (count == 1) {
        const size_t n = draft_indices[0];
        const uint32_t tok = draft_tokens[0];
        auto& st = *lanes[n].state;
        auto x = fuse(w, *st.pending, embeddings);
        auto branch = norm(w, x, "input_layernorm");
        x = x + mla_with_weights(w, params.absorb_key, params.absorb_value, false,
            attention, branch, st.cache, schedule.defer_sparse(), 1, false, true);
        x = x + moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                    layer, false, st.cache.decode_moe, &schedule);
        auto pick = mx::argmax(w.linear(norm(w, x, "shared_head.norm"), "lm_head"), 1);
        std::vector<Array> roots{pick};
        for (size_t m = 0; m < lanes.size(); ++m) {
            if (m == n || eval_state[m]) {
                retain_cache(lanes[m].state->cache, roots, nullptr);
            }
        }
        mx::eval(std::move(roots));
        proposals[n] = pick.template item<uint32_t>();
        st.drafted_input = tok;
        ++st.stats.drafts;
        ++st.stats.draft_rows;
        return;
    }

    std::vector<Array> pending_rows;
    pending_rows.reserve(count);
    bool any_sparse = false;
    for (const size_t n : draft_indices) {
        auto& st = *lanes[n].state;
        pending_rows.push_back(*st.pending);
        if (st.cache.latent.size() + 1 > 2048) {
            any_sparse = true;
        }
    }
    auto x = batch_linear(w, prefix + "eh_proj",
                          fuse_norms(w, mx::concatenate(std::move(pending_rows), 0), embeddings),
                          ProjectionFamily::dense);
    auto branch = norm(w, x, "input_layernorm");

    // Layers.45 MLA across D drafting lanes (one row per drafting lane).
    auto mla_linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::mla);
    };
    const auto indexer = attention + "indexer";
    const auto packed = packed_kv_b(w, attention);
    if (!packed) {
        prepare_mla_weights(w, params.absorb_key, params.absorb_value, attention);
    }
    const bool hoist = !packed && glm_decode_profile::exact_fp32() &&
        mla_hoist_status(w, attention, *params.absorb_key, *params.absorb_value).enabled;
    const auto norm_rows = [&](const Array& val, const Array& weight) {
        const auto apply = [&](const Array& row) { return mx::fast::rms_norm(row, weight, eps); };
        return hoist ? apply(val) : map_rows(val, [&](int, const Array& row) { return apply(row); });
    };
    const std::array input_names{attention + "q_a_proj", attention + "kv_a_proj_with_mqa",
                                 indexer + ".wk", indexer + ".weights_proj"};
    const auto projected = mla_pair_projections(
        w, branch, std::span(input_names).first(any_sparse ? 4 : 3));
    const auto projection = [&](size_t idx) {
        return projected[idx] ? *projected[idx] : mla_linear(branch, input_names[idx]);
    };
    const auto q_resid = norm_rows(projection(0), w.get(attention + "q_a_layernorm.weight"));
    const std::array query_names{attention + "q_b_proj", indexer + ".wq_b"};
    const auto views = any_sparse ? mla_pair_projections(w, q_resid, query_names)
                                  : std::array<std::optional<Array>, 4>{};
    const auto query = [&](size_t idx) {
        return views[idx] ? *views[idx] : mla_linear(q_resid, query_names[idx]);
    };
    const auto q = query(0);
    const auto kv_all = norm_rows(projection(1), w.get(attention + "kv_a_layernorm.weight"));
    const auto keys_all = projection(2);
    const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
    const auto gate_all = hoist
        ? lane_matmul(branch, gate_weight)
        : map_rows(branch, [&](int, const Array& row) { return mx::matmul(row, gate_weight); });

    const auto embedded_all = [&] {
        if (hoist) {
            return mx::matmul(mx::reshape(q, {d_rows, heads, 1, q_dim}), *params.absorb_key);
        }
        std::vector<Array> parts;
        parts.reserve(count);
        const auto q_heads = mx::reshape(q, {d_rows, heads, q_dim});
        for (int r = 0; r < d_rows; ++r) {
            auto part = mx::reshape(
                mx::slice(q_heads, {r, 0, 0}, {r + 1, heads, q_dim}), {heads, 1, q_dim});
            parts.push_back(mla_head_projection(
                packed, params.absorb_key, params.absorb_value, part, false));
        }
        return mx::stack(std::move(parts), 0);
    }();

    std::optional<Array> index_q_all, idx_w_all;
    if (any_sparse) {
        index_q_all = mx::reshape(query(1), {d_rows, index_heads, index_dim});
        idx_w_all = mla_index_weights(projection(3));
    }

    std::vector<Array> attended_rows;
    attended_rows.reserve(count);
    std::vector<glm_decode_moe::State*> moe_states;
    moe_states.reserve(count);
    for (size_t d = 0; d < count; ++d) {
        const int r = static_cast<int>(d);
        auto& st = *lanes[draft_indices[d]].state;
        moe_states.push_back(&st.cache.decode_moe);
        auto emb = mx::reshape(
            mx::slice(embedded_all, {r, 0, 0, 0}, {r + 1, heads, 1, rank}), {heads, 1, rank});
        auto out = mla_attention(
            w, false, attention, emb,
            row_slice(kv_all, r, r + 1), row_slice(keys_all, r, r + 1),
            row_slice(gate_all, r, r + 1), st.cache, schedule.defer_sparse(), 1, false, true,
            [&] {
                return std::pair{
                    mx::slice(*index_q_all, {r, 0, 0}, {r + 1, index_heads, index_dim}),
                    row_slice(*idx_w_all, r, r + 1)};
            });
        attended_rows.push_back(std::move(out));
    }

    auto mla_values = [&] {
        if (hoist) {
            auto projected = mx::matmul(
                mx::stack(std::move(attended_rows), 0),
                mx::swapaxes(*params.absorb_value, -1, -2));
            return mx::reshape(projected, {d_rows, heads * q_dim});
        }
        std::vector<Array> parts;
        parts.reserve(count);
        for (int r = 0; r < d_rows; ++r) {
            parts.push_back(mx::transpose(
                mla_head_projection(packed, params.absorb_key, params.absorb_value,
                                    attended_rows[r], true),
                {1, 0, 2}));
        }
        return mx::reshape(mx::concatenate(std::move(parts), 0), {d_rows, heads * q_dim});
    }();
    x = x + mla_linear(mla_values, attention + "o_proj");

    auto ffn_in = norm(w, x, "post_attention_layernorm");
    x = x + batch_moe_rows(w, prefix + "mlp", ffn_in, *moe_states[0], moe_states, layer, schedule);
    auto logits = batch_linear(
        w, "lm_head", norm(w, x, "shared_head.norm"), ProjectionFamily::head);
    auto picks = mx::argmax(logits, 1);

    std::vector<Array> roots{picks};
    for (size_t n = 0; n < lanes.size(); ++n) {
        if (eval_state[n] ||
            std::find(draft_indices.begin(), draft_indices.end(), n) != draft_indices.end()) {
            retain_cache(lanes[n].state->cache, roots, nullptr);
        }
    }
    mx::eval(std::move(roots));
    const auto* picked = picks.template data<uint32_t>();
    for (size_t d = 0; d < count; ++d) {
        const size_t n = draft_indices[d];
        auto& st = *lanes[n].state;
        proposals[n] = picked[d];
        st.drafted_input = draft_tokens[d];
        ++st.stats.drafts;
        ++st.stats.draft_rows;
    }
}

inline void prewarm_batch_shapes(Weights& w) {
    using namespace glm53;
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    // Prewarm HC mix kernel for >4 rows (6, 8 share the same pipeline).
    if (w.has(layer_name(0) + ".hc_attn_fn")) {
        const auto& fn = w.get(layer_name(0) + ".hc_attn_fn");
        if (glm_hc_mix::supports_weight(fn)) {
            const auto res8 = glm_proj::random_rows({8, streams, hidden}, 0x6d747040u);
            mx::eval(res8);
            mx::eval(hc_mix_rows(res8, fn, eps));
        }
    }

    // Deduplicate (K, N, bits, group) linear shapes across layers 0, 3, 45, and lm_head,
    // prewarming rows = 3 and 4 (rows = 2 covers rows = 6 and N >= 65536 rows = 8;
    // rows = 4 covers rows = 8 for N < 65536).
    struct LinearShape {
        std::string name;
        int k;
        int n;
        int bits;
        int group;
    };
    std::vector<LinearShape> shapes;
    auto consider = [&](const std::string& name, int k) {
        if (w.has_fast(name) || !w.has(name + ".weight") || !w.has(name + ".scales") ||
            !w.has(name + ".biases")) {
            return;
        }
        const auto quant = w.quant(name);
        const int n = w.get(name + ".weight").shape(0);
        for (const auto& s : shapes) {
            if (s.k == k && s.n == n && s.bits == quant.bits && s.group == quant.group_size) {
                return;
            }
        }
        shapes.push_back({name, k, n, quant.bits, quant.group_size});
    };
    const auto p0 = layer_name(0);
    for (const auto* sfx : {".self_attn.q_proj", ".self_attn.f_a_proj", ".self_attn.b_proj",
                            ".self_attn.o_proj", ".mlp.gate_proj", ".mlp.down_proj"}) {
        consider(p0 + sfx, std::string_view(sfx).find("o_proj") != std::string_view::npos
                     ? heads * kda_dim
                     : std::string_view(sfx).find("down_proj") != std::string_view::npos
                         ? glm_decode_moe::intermediate
                         : hidden);
    }
    const auto p3 = layer_name(3);
    consider(p3 + ".self_attn.q_a_proj", hidden);
    consider(p3 + ".self_attn.kv_a_proj_with_mqa", hidden);
    consider(p3 + ".self_attn.indexer.wk", hidden);
    consider(p3 + ".self_attn.indexer.weights_proj", hidden);
    if (w.has(p3 + ".self_attn.q_a_layernorm.weight")) {
        const int qa_k = w.get(p3 + ".self_attn.q_a_layernorm.weight").shape(0);
        consider(p3 + ".self_attn.q_b_proj", qa_k);
        consider(p3 + ".self_attn.indexer.wq_b", qa_k);
    }
    consider(p3 + ".self_attn.o_proj", heads * q_dim);
    consider(p3 + ".mlp.shared_experts.gate_proj", hidden);
    consider(p3 + ".mlp.shared_experts.down_proj", glm_decode_moe::intermediate);
    consider(prefix + "eh_proj", 2 * hidden);
    consider("lm_head", hidden);

    if (!shapes.empty()) {
        std::vector<Array> out;
        for (int r : {2, 3, 4}) {
            for (const auto& s : shapes) {
                const auto x = glm_proj::random_rows({r, s.k}, 0x6d747041u + r);
                mx::eval(x);
                if (auto y = row_exact_qmv::project(
                        x, w.get(s.name + ".weight"), w.get(s.name + ".scales"),
                        w.get(s.name + ".biases"), s.group, s.bits)) {
                    out.push_back(*y);
                }
            }
        }
        if (!out.empty()) {
            mx::eval(std::move(out));
        }
    }

    // Prewarm KDA project for rows = 3, 4, 6, 8 and batch_kda_step_pair for 2..4 lanes
    // across every unique KDA bit-width signature.
    glm53::Parameters scratch;
    std::vector<int> seen_kda_bits;
    for (int i = 0; i < layers; ++i) {
        if (sparse(i)) {
            continue;
        }
        const auto p = layer_name(i) + ".self_attn.";
        if (const auto bound = bind_kda_decode(w, scratch, i, p)) {
            glm_kda_decode::pair_ready(bound->inputs, bound->layer, bound->fb_mode);
            const int sig = (bound->layer.fb.quant.bits << 12) | (bound->fb_mode << 8) |
                bound->inputs[0].quant.bits;
            if (std::find(seen_kda_bits.begin(), seen_kda_bits.end(), sig) != seen_kda_bits.end()) {
                continue;
            }
            seen_kda_bits.push_back(sig);
            for (int r : {3, 4}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747050u + r);
                mx::eval(x);
                auto proj = glm_kda_decode::project(x, bound->inputs);
                mx::eval(proj.combined, proj.fa, proj.ga, proj.beta);
            }
            for (int r : {6, 8}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747050u + r);
                mx::eval(x);
                auto proj = batch_kda_project(x, bound->inputs);
                mx::eval(proj.combined, proj.fa, proj.ga, proj.beta);
            }
            const auto conv = glm_proj::random_rows({3, glm_kda_decode::channels}, 0x6d747059u);
            const auto state = mx::astype(
                mx::random::normal({glm_kda_decode::heads, glm_kda_decode::dim, glm_kda_decode::dim},
                                   mx::float32, 0.f, 0.05f, mx::random::key(0x6d74705au)),
                mx::float32);
            const auto& desc = bound->layer;
            {
                constexpr int seqs = 2;
                const auto x = glm_proj::random_rows({2 * seqs, hidden}, 0x6d74705bu + seqs);
                mx::eval(x, conv, state);
                auto proj = glm_kda_decode::project(x, bound->inputs);
                std::vector<Array> inputs{
                    proj.combined, proj.fa, proj.ga, proj.beta,
                    desc.fb.weight, desc.fb.scales, desc.fb.biases,
                    desc.gb.weight, desc.gb.scales, desc.gb.biases,
                    desc.conv_weight, desc.a_log, desc.dt_bias, desc.norm,
                    conv, conv, state, state};
                std::vector<mx::Shape> out_shapes{
                    {2 * seqs, glm_kda_decode::width},
                    conv.shape(), conv.shape(), conv.shape(), conv.shape(),
                    state.shape(), state.shape(), state.shape(), state.shape()};
                std::vector<mx::Dtype> out_dtypes{
                    proj.combined.dtype(),
                    conv.dtype(), conv.dtype(), conv.dtype(), conv.dtype(),
                    mx::float32, mx::float32, mx::float32, mx::float32};
                auto out = batch_kda_step_pair_kernel()(
                    inputs, out_shapes, out_dtypes,
                    {512 * glm_kda_decode::heads, seqs, 1}, {512, 1, 1},
                    {{"T", proj.combined.dtype()},
                     {"FB", bound->fb_mode},
                     {"BITS", desc.fb.quant.bits}},
                    std::nullopt, false, {});
                mx::eval(std::move(out));
            }
        }
    }

    // Prewarm router and MoE kernels for rows = 2, 3, 4, 6, 8 using layer 45 (already stacked).
    const auto moe_name = prefix + "mlp";
    if (w.has(moe_name + ".switch_mlp.gate_proj.weight") &&
        w.has(moe_name + ".gate.weight") &&
        w.has(moe_name + ".gate.e_score_correction_bias")) {
        if (const auto plan = glm_decode_moe::make_plan(w, moe_name)) {
            const auto& gate_w = w.get(moe_name + ".gate.weight");
            const auto& bias_w = w.get(moe_name + ".gate.e_score_correction_bias");
            const auto& v2 = glm_decode_moe::v2_status(
                *plan,
                [&](const Array& x) {
                    auto scores = glm_router::score(x, gate_w, bias_w, false);
                    return std::pair{scores[0], scores[1]};
                },
                [&](const Array& sigmoid, const Array& biased) {
                    auto sel = glm_router::select(sigmoid, biased);
                    return std::pair{sel.ids, sel.weights};
                });
            std::vector<Array> out;
            for (int r : {2, 3, 4, 6, 8}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747060u + r);
                mx::eval(x);
                auto scores = glm_router::score(x, gate_w, bias_w, false);
                auto sel = glm_router::select(scores[0], scores[1]);
                const bool fuse_shared = (r == 2 && glm_decode_moe::batch_shared_enabled(2)) ||
                    (r == 4 && glm_decode_moe::batch_shared_enabled(4));
                auto act = glm_decode_moe::activate_rows(
                    *plan, x, &sel.ids, fuse_shared, v2.gate_rows);
                out.push_back(glm_decode_moe::combine_rows(
                    *plan, act.out, sel.ids, sel.weights, fuse_shared, v2.down_rows));
            }
            if (!out.empty()) {
                mx::eval(std::move(out));
            }
        }
    }
}

struct PrewarmBatchRegistrar {
    PrewarmBatchRegistrar() noexcept {
        batch_prewarm_hook() = &prewarm_batch_shapes;
    }
};

inline const PrewarmBatchRegistrar prewarm_batch_registrar{};

}  // namespace detail

template<class Embed>
std::vector<Step> verify_mtp2_batch(
    Weights& w, glm53::Parameters& trunk, Parameters& params,
    std::span<const BatchVerifyLane> lanes,
    glm_schedule::Decode& schedule, Embed&& embed) {
    using namespace glm53;
    const size_t width = lanes.size();
    if (width == 0 || width > 4) {
        throw std::invalid_argument("GLM NextN batch verification needs 1 to 4 lanes");
    }
    if (width == 1) {
        if (!lanes[0].state) {
            throw std::invalid_argument("invalid GLM NextN batch lane state");
        }
        return {verify_mtp2(w, trunk, params, lanes[0].cache, *lanes[0].state,
                            lanes[0].tok0, lanes[0].draft1, lanes[0].position,
                            lanes[0].context, lanes[0].eos, schedule,
                            std::forward<Embed>(embed))};
    }

    if (mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("GLM NextN batch verification requires GPU");
    }
    if (std::any_of(trunk.experts_ready.begin() + 3, trunk.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::logic_error("GLM NextN verification requires a prefilled trunk");
    }
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.state || lane.cache.size() != layers ||
            std::any_of(lanes.begin(), lanes.begin() + n, [&](const auto& earlier) {
                return earlier.cache.data() == lane.cache.data() || earlier.state == lane.state;
            })) {
            throw std::invalid_argument("invalid or duplicate GLM NextN batch lane");
        }
        const auto& st = *lane.state;
        if (!st.valid || !st.pending || st.drafted_input != lane.tok0 ||
            st.cache.latent.size() != lane.position ||
            lane.position < 1 || (lane.context > 0 && lane.position >= lane.context - 1) ||
            lane.tok0 >= vocabulary || lane.draft1 >= vocabulary) {
            throw std::invalid_argument("invalid GLM NextN batch verification frontier");
        }
        for (int i = 0; i < layers; ++i) {
            if (sparse(i) && (lane.cache[i].latent.size() != lane.position ||
                              lane.cache[i].pools.size() != lane.position / pool_width)) {
                throw std::logic_error("GLM NextN and trunk MLA positions disagree");
            }
        }
    }

    std::vector<uint32_t> ids;
    ids.reserve(2 * width);
    for (const auto& lane : lanes) {
        ids.push_back(lane.tok0);
        ids.push_back(lane.draft1);
    }
    auto input = embed(std::span<const uint32_t>(ids));
    const int total_rows = static_cast<int>(2 * width);
    if (input.shape() != mx::Shape{total_rows, hidden} || input.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch verification requires 2W BF16 embedding rows");
    }

    const bool verify_donation =
        glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_MTP_VERIFY_DONATION", false);
    struct BankProbe {
        const void* latent_ptr = nullptr;
        int latent_cap = 0;
        const void* pools_ptr = nullptr;
        int pools_cap = 0;
        mx::Dtype pools_dtype = mx::bfloat16;
    };
    std::vector<std::array<BankProbe, layers>> probes(verify_donation ? width : 0);
    std::vector<TrunkMark> before(width), first(width);
    std::vector<Mark> head_before;
    head_before.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        for (int i = 0; i < layers; ++i) {
            before[n][i] = transaction::capture(lanes[n].cache[i]);
            if (verify_donation && sparse(i)) {
                if (const auto& lb = lanes[n].cache[i].latent.storage()) {
                    probes[n][i].latent_ptr = lb->buffer().raw_ptr();
                    probes[n][i].latent_cap = lb->shape(0);
                }
                if (const auto& pb = lanes[n].cache[i].pools.storage()) {
                    probes[n][i].pools_ptr = pb->buffer().raw_ptr();
                    probes[n][i].pools_cap = pb->shape(0);
                    probes[n][i].pools_dtype = pb->dtype();
                }
            }
        }
        head_before.push_back(capture(*lanes[n].state));
    }

    try {
        auto rows = detail::trunk_pairs_batch(w, trunk, lanes, input, schedule, first);
        if (rows.scores.shape() != mx::Shape{total_rows, vocabulary}) {
            throw std::runtime_error("invalid GLM NextN batch verification logits shape");
        }
        const bool use_device_readout = !host_verify_readout();
        std::optional<Array> host_scores;
        Array readout = use_device_readout
            ? verify_readout(rows.scores)
            : [&] {
                  host_scores = fp32(rows.scores);
                  return *host_scores;
              }();
        if (schedule.grouped()) {
            schedule.readout(readout, rows.raw);
        } else {
            mx::eval(readout, rows.raw);
        }
        if (verify_donation) {
            for (size_t n = 0; n < width; ++n) {
                for (int i = 0; i < layers; ++i) {
                    if (!sparse(i)) {
                        continue;
                    }
                    const auto& lb = lanes[n].cache[i].latent.storage();
                    if (probes[n][i].latent_ptr &&
                        probes[n][i].latent_cap >= lanes[n].position + 2 &&
                        (!lb || lb->buffer().raw_ptr() != probes[n][i].latent_ptr)) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA latent bank");
                    }
                    const auto& pb = lanes[n].cache[i].pools.storage();
                    if (probes[n][i].pools_ptr && pb && pb->dtype() == probes[n][i].pools_dtype &&
                        probes[n][i].pools_cap >= lanes[n].cache[i].pools.size() &&
                        pb->buffer().raw_ptr() != probes[n][i].pools_ptr) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA pool bank");
                    }
                }
            }
        }

        std::array<uint32_t, 4> next_tok{};
        std::array<uint32_t, 4> row1_tok{};
        if (use_device_readout) {
            const auto* words = readout.data<uint32_t>();
            for (size_t n = 0; n < width; ++n) {
                const auto* lw = words + 4 * n;
                if (!lw[0] || !lw[2]) {
                    throw std::runtime_error("non-finite GLM NextN verification logits");
                }
                next_tok[n] = lw[1];
                row1_tok[n] = lw[3];
            }
        } else {
            const auto* values = host_scores->data<float>();
            if (!std::all_of(values, values + total_rows * vocabulary,
                             [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("non-finite GLM NextN verification logits");
            }
            const auto pick = [&](int row) {
                const auto* start = values + row * vocabulary;
                return static_cast<uint32_t>(std::max_element(start, start + vocabulary) - start);
            };
            for (size_t n = 0; n < width; ++n) {
                next_tok[n] = pick(static_cast<int>(2 * n));
                row1_tok[n] = pick(static_cast<int>(2 * n + 1));
            }
        }

        std::vector<size_t> accepted_indices;
        std::vector<size_t> draft_indices;
        std::vector<uint32_t> draft_tokens;
        std::array<bool, 4> eval_state{};
        std::array<bool, 4> lane_accepted{};
        std::array<uint32_t, 4> lane_committed{};
        std::array<uint32_t, 4> lane_current{};
        std::array<uint32_t, 4> proposals{no_draft, no_draft, no_draft, no_draft};

        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            const auto terminal = [&](uint32_t token) {
                return std::find(lane.eos.begin(), lane.eos.end(), token) != lane.eos.end();
            };
            const uint32_t next = next_tok[n];
            const uint32_t row1_pick = row1_tok[n];
            const bool accepted = next == lane.draft1 && !terminal(next);
            const uint32_t committed = accepted ? 2u : 1u;
            const uint32_t current = accepted ? row1_pick : next;
            const bool draft_next = !terminal(current) &&
                (lane.context <= 0 || lane.position + static_cast<int>(committed) < lane.context);

            lane_accepted[n] = accepted;
            lane_committed[n] = committed;
            lane_current[n] = current;

            if (accepted) {
                accepted_indices.push_back(n);
                if (!draft_next) {
                    eval_state[n] = true;
                }
            } else {
                for (int i = 0; i < layers; ++i) {
                    transaction::restore(lane.cache[i], first[n][i]);
                }
            }

            const int last_row = static_cast<int>(2 * n + committed - 1);
            lane.state->pending = glm53::row_slice(rows.raw, last_row, last_row + 1);
            lane.state->drafted_input.reset();
            if (draft_next) {
                draft_indices.push_back(n);
                draft_tokens.push_back(current);
            }
        }

        detail::prime_batch(w, lanes, accepted_indices, rows.raw, input);
        detail::draft_batch(
            w, params, lanes, std::span<const bool>(eval_state.data(), width),
            draft_indices, draft_tokens, schedule, std::forward<Embed>(embed),
            std::span<uint32_t>(proposals.data(), width));

        std::vector<Step> steps;
        steps.reserve(width);
        for (size_t n = 0; n < width; ++n) {
            auto& st = *lanes[n].state;
            ++st.stats.verify_steps;
            st.stats.accepted += lane_accepted[n];
            st.stats.committed += lane_committed[n];
            steps.push_back({{next_tok[n], lane_current[n]}, lane_committed[n], proposals[n]});
        }
        return steps;
    } catch (...) {
        schedule.roots().clear();
        for (size_t n = 0; n < width; ++n) {
            for (int i = 0; i < layers; ++i) {
                transaction::restore(lanes[n].cache[i], before[n][i]);
            }
            restore(*lanes[n].state, head_before[n]);
        }
        throw;
    }
}

}  // namespace vf::glm_mtp
