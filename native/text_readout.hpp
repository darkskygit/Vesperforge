#pragma once

#include "metal_kernel.hpp"
#include "precision.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

namespace vf {

struct NonFiniteMtpLogits : std::runtime_error {
    NonFiniteMtpLogits() : std::runtime_error("non-finite MTP verification logits") {}
};

struct NonFiniteTextLogits : std::runtime_error {
    NonFiniteTextLogits() : std::runtime_error("non-finite text logits") {}
};

inline float top_two_margin(std::span<const float> scores) {
    float first = -std::numeric_limits<float>::infinity();
    float second = first;
    for (const float score : scores) {
        if (score > first) {
            second = first;
            first = score;
        } else if (score > second) {
            second = score;
        }
    }
    return first - second;
}

// One reduction per lane on the device: top-1 logit, top-1 minus top-2, FP32 log-sum-exp,
// a per-lane finite flag and the lowest-index argmax. Only `5 * lanes` scalars return.
struct HealthArrays {
    mlx::core::array top1;
    mlx::core::array margin;
    mlx::core::array lse;
    mlx::core::array finite;
    mlx::core::array argmax;
};

inline HealthArrays health_arrays(const mlx::core::array& scores) {
    namespace mx = mlx::core;
    const int vocab = scores.shape(-1);
    const int lanes = vocab > 0 ? static_cast<int>(scores.size()) / vocab : 0;
    if (mx::default_device() == mx::Device::gpu && lanes >= 1 && vocab >= 2 &&
        (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 || scores.dtype() == mx::float16)) {
        constexpr int chunks = 32;
        static const auto part_kernel = vf::metal_kernel(
            "vf_health_readout_part", {"inp"},
            {"p_m1", "p_m2", "p_lmax", "p_lsum", "p_ok", "p_idx"},
            R"metal(
            const uint chunk = threadgroup_position_in_grid.x;
            const uint lane = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const size_t base = size_t(lane) * size_t(V);

            float m1 = -3.402823466e+38f;
            float m2 = -3.402823466e+38f;
            float lmax = -3.402823466e+38f;
            float lsum = 0.0f;
            uchar ok = 1;
            uint best = 0xffffffffu;

            for (uint col = chunk * 256u + tid; col < uint(V); col += uint(CHUNKS * 256u)) {
                const float v = float(inp[base + col]);
                const bool v_ok = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                ok = ok & uchar(v_ok);
                if (v_ok) {
                    if (best == 0xffffffffu || v > m1) {
                        m2 = m1;
                        m1 = v;
                        best = col;
                    } else if (v > m2) {
                        m2 = v;
                    }
                    if (lsum == 0.0f) {
                        lmax = v;
                        lsum = 1.0f;
                    } else if (v > lmax) {
                        lsum = lsum * metal::exp(lmax - v) + 1.0f;
                        lmax = v;
                    } else {
                        lsum += metal::exp(v - lmax);
                    }
                }
            }

            threadgroup float sm1[256];
            threadgroup float sm2[256];
            threadgroup float slmax[256];
            threadgroup float slsum[256];
            threadgroup uchar sok[256];
            threadgroup uint sidx[256];
            sm1[tid] = m1;
            sm2[tid] = m2;
            slmax[tid] = lmax;
            slsum[tid] = lsum;
            sok[tid] = ok;
            sidx[tid] = best;

            for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < stride) {
                    sok[tid] = sok[tid] & sok[tid + stride];
                    float a1 = sm1[tid], a2 = sm2[tid];
                    uint a_idx = sidx[tid];
                    const float b1 = sm1[tid + stride], b2 = sm2[tid + stride];
                    const uint b_idx = sidx[tid + stride];
                    if (b_idx != 0xffffffffu) {
                        if (a_idx == 0xffffffffu || b1 > a1 || (b1 == a1 && b_idx < a_idx)) {
                            a2 = (a_idx == 0xffffffffu) ? b2 : metal::max(a1, b2);
                            a1 = b1;
                            a_idx = b_idx;
                        } else {
                            a2 = metal::max(a2, b1);
                        }
                    }
                    sm1[tid] = a1;
                    sm2[tid] = a2;
                    sidx[tid] = a_idx;

                    float am = slmax[tid], as = slsum[tid];
                    const float bm = slmax[tid + stride], bs = slsum[tid + stride];
                    if (bs > 0.0f) {
                        if (as == 0.0f) {
                            am = bm;
                            as = bs;
                        } else if (bm > am) {
                            as = as * metal::exp(am - bm) + bs;
                            am = bm;
                        } else {
                            as += bs * metal::exp(bm - am);
                        }
                    }
                    slmax[tid] = am;
                    slsum[tid] = as;
                }
            }
            if (tid == 0u) {
                const uint dst = lane * uint(CHUNKS) + chunk;
                p_m1[dst] = sm1[0];
                p_m2[dst] = sm2[0];
                p_lmax[dst] = slmax[0];
                p_lsum[dst] = slsum[0];
                p_ok[dst] = sok[0];
                p_idx[dst] = sidx[0];
            }
            )metal");

        static const auto final_kernel = vf::metal_kernel(
            "vf_health_readout_final",
            {"p_m1", "p_m2", "p_lmax", "p_lsum", "p_ok", "p_idx"},
            {"out_top1", "out_margin", "out_lse", "out_finite", "out_argmax"},
            R"metal(
            const uint lane = threadgroup_position_in_grid.y;
            const uint tid = thread_position_in_threadgroup.x;
            const uint src = lane * uint(CHUNKS) + tid;

            threadgroup float sm1[CHUNKS];
            threadgroup float sm2[CHUNKS];
            threadgroup float slmax[CHUNKS];
            threadgroup float slsum[CHUNKS];
            threadgroup uchar sok[CHUNKS];
            threadgroup uint sidx[CHUNKS];
            sm1[tid] = p_m1[src];
            sm2[tid] = p_m2[src];
            slmax[tid] = p_lmax[src];
            slsum[tid] = p_lsum[src];
            sok[tid] = p_ok[src];
            sidx[tid] = p_idx[src];

            for (uint stride = uint(CHUNKS) / 2u; stride > 0u; stride >>= 1u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < stride) {
                    sok[tid] = sok[tid] & sok[tid + stride];
                    float a1 = sm1[tid], a2 = sm2[tid];
                    uint a_idx = sidx[tid];
                    const float b1 = sm1[tid + stride], b2 = sm2[tid + stride];
                    const uint b_idx = sidx[tid + stride];
                    if (b_idx != 0xffffffffu) {
                        if (a_idx == 0xffffffffu || b1 > a1 || (b1 == a1 && b_idx < a_idx)) {
                            a2 = (a_idx == 0xffffffffu) ? b2 : metal::max(a1, b2);
                            a1 = b1;
                            a_idx = b_idx;
                        } else {
                            a2 = metal::max(a2, b1);
                        }
                    }
                    sm1[tid] = a1;
                    sm2[tid] = a2;
                    sidx[tid] = a_idx;

                    float am = slmax[tid], as = slsum[tid];
                    const float bm = slmax[tid + stride], bs = slsum[tid + stride];
                    if (bs > 0.0f) {
                        if (as == 0.0f) {
                            am = bm;
                            as = bs;
                        } else if (bm > am) {
                            as = as * metal::exp(am - bm) + bs;
                            am = bm;
                        } else {
                            as += bs * metal::exp(bm - am);
                        }
                    }
                    slmax[tid] = am;
                    slsum[tid] = as;
                }
            }
            if (tid == 0u) {
                out_top1[lane] = sm1[0];
                out_margin[lane] = sm1[0] - sm2[0];
                out_lse[lane] = slsum[0] > 0.0f ? (slmax[0] + metal::log(slsum[0])) : -INFINITY;
                out_finite[lane] = sok[0] != 0;
                out_argmax[lane] = sidx[0] == 0xffffffffu ? 0u : sidx[0];
            }
            )metal");

        auto reshaped = mx::reshape(scores, {lanes, vocab});
        auto flat = reshaped.flags().row_contiguous ? reshaped : mx::contiguous(reshaped);
        auto parts = part_kernel(
            {flat},
            {{lanes, chunks}, {lanes, chunks}, {lanes, chunks},
             {lanes, chunks}, {lanes, chunks}, {lanes, chunks}},
            {mx::float32, mx::float32, mx::float32, mx::float32, mx::uint8, mx::uint32},
            {chunks * 256, lanes, 1},
            {256, 1, 1},
            {{"V", vocab}, {"CHUNKS", chunks}},
            std::nullopt,
            false,
            {});
        auto outs = final_kernel(
            parts,
            {{lanes}, {lanes}, {lanes}, {lanes}, {lanes}},
            {mx::float32, mx::float32, mx::float32, mx::bool_, mx::uint32},
            {chunks, lanes, 1},
            {chunks, 1, 1},
            {{"CHUNKS", chunks}},
            std::nullopt,
            false,
            {});
        if (scores.ndim() == 1) {
            return {mx::squeeze(outs[0]), mx::squeeze(outs[1]), mx::squeeze(outs[2]),
                    mx::squeeze(outs[3]), mx::squeeze(outs[4])};
        }
        return {outs[0], outs[1], outs[2], outs[3], outs[4]};
    }
    auto values = mx::astype(scores, mx::float32);
    auto top = mx::topk(values, 2, -1);
    auto first = mx::max(top, -1);
    auto second = mx::min(top, -1);
    return {first, first - second, mx::logsumexp(values, -1), mx::all(mx::isfinite(scores), -1),
            mx::argmax(scores, -1)};
}

// Single-pass 1024-thread verify readout is enabled by default and disabled when
// VESPERFORGE_VERIFY_READOUT_V2=0 requests the two-pass 256-thread fallback.
inline bool verify_readout_v2_enabled() {
    const auto* value = std::getenv("VESPERFORGE_VERIFY_READOUT_V2");
    return !value || std::string_view(value) != "0";
}

inline std::atomic<uint64_t> verify_readout_v2_calls{0};

inline const auto& verify_readout_v2_kernel() {
    static const auto kernel = vf::metal_kernel(
        "vf_verify_readout_v2", {"inp"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint sl = thread_index_in_simdgroup;
        const size_t base = size_t(lane) * size_t(V);

        float m = 0.0f;
        uint best = 0xffffffffu;
        uint ok = 1u;

        if constexpr (V >= 8) {
            using Packed4 = typename vf_vr2_packed4<T>::type;
            const device Packed4* inp4 = reinterpret_cast<const device Packed4*>(inp + base);
            const uint n4 = uint(V) / 4u;
            for (uint c4 = tid; c4 < n4; c4 += 1024u) {
                const Packed4 rv = inp4[c4];
                const uint col0 = c4 * 4u;
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const float v = float(rv[j]);
                    const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                    ok &= uint(finite);
                    if (finite && (best == 0xffffffffu || v > m)) {
                        m = v;
                        best = col0 + j;
                    }
                }
            }
            const uint tail = n4 * 4u + tid;
            if (tail < uint(V)) {
                const float v = float(inp[base + tail]);
                const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                ok &= uint(finite);
                if (finite && (best == 0xffffffffu || v > m)) {
                    m = v;
                    best = tail;
                }
            }
        } else {
            for (uint col = tid; col < uint(V); col += 1024u) {
                const float v = float(inp[base + col]);
                const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                ok &= uint(finite);
                if (finite && (best == 0xffffffffu || v > m)) {
                    m = v;
                    best = col;
                }
            }
        }

        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            const float om = simd_shuffle_down(m, offset);
            const uint ob = simd_shuffle_down(best, offset);
            if (ob != 0xffffffffu && (best == 0xffffffffu || om > m || (om == m && ob < best))) {
                m = om;
                best = ob;
            }
        }
        ok = simd_min(ok);

        threadgroup float sm[32];
        threadgroup uint sb[32];
        threadgroup uint so[32];
        if (sl == 0u) {
            sm[sg] = m;
            sb[sg] = best;
            so[sg] = ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float fm = sm[sl];
            uint fb = sb[sl];
            uint fok = so[sl];
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                const float om = simd_shuffle_down(fm, offset);
                const uint ob = simd_shuffle_down(fb, offset);
                if (ob != 0xffffffffu && (fb == 0xffffffffu || om > fm || (om == fm && ob < fb))) {
                    fm = om;
                    fb = ob;
                }
            }
            fok = simd_min(fok);
            if (sl == 0u) {
                const size_t dst = size_t(lane) * 2ul;
                out[dst] = fok;
                out[dst + 1ul] = fb == 0xffffffffu ? 0u : fb;
            }
        }
        )metal",
        R"metal(
        template <typename T> struct vf_vr2_packed4 { using type = packed_float4; };
        template <> struct vf_vr2_packed4<half> { using type = packed_half4; };
        template <> struct vf_vr2_packed4<bfloat> { using type = packed_bfloat4; };
        )metal");
    return kernel;
}

inline bool verify_readout_v2_launchable() {
    namespace mx = mlx::core;
    static const bool ok = vf::launches("verify_readout_v2", [&] {
        auto probe = mx::zeros({1, 8}, mx::float32);
        auto out = verify_readout_v2_kernel()(
            {probe}, {{1, 2}}, {mx::uint32}, {1024, 1, 1}, {1024, 1, 1},
            {{"V", 8}, {"T", mx::float32}}, std::nullopt, false, {})[0];
        mx::eval(out);
    });
    return ok;
}

// Verify readout without a host copy of the logits: per lane an all-finite flag and the
// lowest-index maximum, the same token std::max_element picks over the FP32 copy of a
// finite row (+0 and -0 compare equal, any NaN or Inf clears the flag). The result is
// [lanes, 2] uint32 {finite, argmax}: 8 bytes per lane.
inline mlx::core::array verify_readout(const mlx::core::array& scores) {
    namespace mx = mlx::core;
    if (scores.ndim() == 0) {
        return mx::zeros({0, 2}, mx::uint32);
    }
    const int vocab = scores.shape(-1);
    if (vocab == 0) {
        int64_t leading = 1;
        for (size_t d = 0; d + 1 < scores.ndim(); ++d) {
            leading *= scores.shape(static_cast<int>(d));
        }
        if (leading == 0) {
            return mx::zeros({0, 2}, mx::uint32);
        }
        throw std::invalid_argument("verify_readout requires non-empty vocabulary");
    }
    const int64_t lanes64 = static_cast<int64_t>(scores.size()) / vocab;
    const int lanes = static_cast<int>(lanes64);
    if (lanes64 == 0) {
        return mx::zeros({0, 2}, mx::uint32);
    }
    if (mx::default_device() != mx::Device::gpu || lanes64 < 1 ||
        lanes64 > std::numeric_limits<int>::max() || vocab < 1 ||
        !(scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 ||
          scores.dtype() == mx::float16)) {
        auto finite = mx::astype(mx::all(mx::isfinite(mx::reshape(scores, {lanes, vocab})), -1), mx::uint32);
        auto best = mx::astype(mx::argmax(mx::reshape(scores, {lanes, vocab}), -1), mx::uint32);
        return mx::stack({finite, best}, 1);
    }

    auto reshaped = mx::reshape(scores, {lanes, vocab});
    auto flat = reshaped.flags().row_contiguous ? reshaped : mx::contiguous(reshaped);
    if (verify_readout_v2_enabled() && verify_readout_v2_launchable()) {
        verify_readout_v2_calls.fetch_add(1, std::memory_order_relaxed);
        return verify_readout_v2_kernel()(
            {flat}, {{lanes, 2}}, {mx::uint32}, {1024, lanes, 1}, {1024, 1, 1},
            {{"V", vocab}, {"T", flat.dtype()}}, std::nullopt, false, {})[0];
    }

    constexpr int chunks = 64;
    constexpr int threads = 256;
    static const auto part_kernel = vf::metal_kernel(
        "vf_verify_readout_part", {"inp"}, {"p_max", "p_idx", "p_ok"},
        R"metal(
        const uint chunk = threadgroup_position_in_grid.x;
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint sl = thread_index_in_simdgroup;
        const size_t base = size_t(lane) * size_t(V);
        // Chunk c holds a contiguous column range, scanned in ascending order per thread.
        const uint span = (uint(V) + CHUNKS - 1) / CHUNKS;
        const uint begin = chunk * span;
        const uint end = metal::min(uint(V), begin + span);
        float m = 0.0f;
        uint best = 0xffffffffu;
        uint ok = 1;
        for (uint col = begin + tid; col < end; col += TPG) {
            const float v = float(inp[base + col]);
            const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
            ok &= uint(finite);
            if (finite && (best == 0xffffffffu || v > m)) {
                m = v;
                best = col;
            }
        }
        // Combine: larger value wins, equal values keep the lower column.
        for (uint offset = 16; offset > 0; offset >>= 1) {
            const float om = simd_shuffle_down(m, offset);
            const uint ob = simd_shuffle_down(best, offset);
            if (ob != 0xffffffffu && (best == 0xffffffffu || om > m || (om == m && ob < best))) {
                m = om;
                best = ob;
            }
        }
        ok = simd_min(ok);
        threadgroup float sm[TPG / 32];
        threadgroup uint sb[TPG / 32];
        threadgroup uint so[TPG / 32];
        if (sl == 0) {
            sm[sg] = m;
            sb[sg] = best;
            so[sg] = ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float am = sm[0];
            uint ab = sb[0];
            uint aok = so[0];
            for (uint i = 1; i < TPG / 32; ++i) {
                aok &= so[i];
                if (sb[i] != 0xffffffffu && (ab == 0xffffffffu || sm[i] > am || (sm[i] == am && sb[i] < ab))) {
                    am = sm[i];
                    ab = sb[i];
                }
            }
            const uint dst = lane * CHUNKS + chunk;
            p_max[dst] = am;
            p_idx[dst] = ab;
            p_ok[dst] = aok;
        }
        )metal");
    static const auto final_kernel = vf::metal_kernel(
        "vf_verify_readout_final", {"p_max", "p_idx", "p_ok"}, {"out"},
        R"metal(
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        float m = 0.0f;
        uint best = 0xffffffffu;
        uint ok = 1;
        for (uint i = tid; i < CHUNKS; i += 32) {
            const uint src = lane * CHUNKS + i;
            ok &= p_ok[src];
            const float v = p_max[src];
            const uint b = p_idx[src];
            if (b != 0xffffffffu && (best == 0xffffffffu || v > m || (v == m && b < best))) {
                m = v;
                best = b;
            }
        }
        for (uint offset = 16; offset > 0; offset >>= 1) {
            const float om = simd_shuffle_down(m, offset);
            const uint ob = simd_shuffle_down(best, offset);
            if (ob != 0xffffffffu && (best == 0xffffffffu || om > m || (om == m && ob < best))) {
                m = om;
                best = ob;
            }
        }
        ok = simd_min(ok);
        if (tid == 0) {
            out[2 * lane] = ok;
            out[2 * lane + 1] = best == 0xffffffffu ? 0u : best;
        }
        )metal");
    auto parts = part_kernel({flat}, {{lanes, chunks}, {lanes, chunks}, {lanes, chunks}},
                             {mx::float32, mx::uint32, mx::uint32}, {chunks * threads, lanes, 1},
                             {threads, 1, 1}, {{"V", vocab}, {"CHUNKS", chunks}, {"TPG", threads}},
                             std::nullopt, false, {});
    return final_kernel(parts, {{lanes, 2}}, {mx::uint32}, {32, lanes, 1}, {32, 1, 1},
                        {{"CHUNKS", chunks}}, std::nullopt, false, {})[0];
}

// Host verify readout unless VESPERFORGE_HOST_VERIFY_READOUT=1 asks for the FP32 copy.
inline bool host_verify_readout() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_HOST_VERIFY_READOUT");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}

inline void store_health(const HealthArrays& arrays, precision::Health* out, size_t lanes) {
    if (static_cast<size_t>(arrays.top1.size()) != lanes) {
        throw std::runtime_error("readout health lane count mismatch");
    }
    const auto* top1 = arrays.top1.data<float>();
    const auto* margin = arrays.margin.data<float>();
    const auto* lse = arrays.lse.data<float>();
    const auto* finite = arrays.finite.data<bool>();
    for (size_t lane = 0; lane < lanes; ++lane) {
        out[lane] = {top1[lane], margin[lane], lse[lane], static_cast<uint8_t>(finite[lane] ? 1 : 0), {}};
    }
}

template<class Eval>
inline uint32_t read_text_scores(const mlx::core::array& scores, std::span<float> logits,
                                 Eval&& eval) {
    namespace mx = mlx::core;
    const auto& context = precision::current();
    if (context.scores) {
        *context.scores = scores;
    }
    // With a health buffer, a non-finite lane reports finite = 0 instead of failing the call.
    const bool observe = context.health != nullptr;
    if (logits.empty()) {
        if (observe) {
            auto health = health_arrays(scores);
            eval(health.argmax, health.top1, health.margin, health.lse, health.finite);
            store_health(health, context.health, context.health_lanes);
            return health.argmax.item<uint32_t>();
        }
        if (mx::default_device() == mx::Device::gpu && scores.ndim() >= 1 &&
            scores.size() == static_cast<size_t>(scores.shape(-1)) && scores.shape(-1) >= 1 &&
            (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 ||
             scores.dtype() == mx::float16)) {
            auto readout = verify_readout(scores);
            eval(readout);
            const auto* out = readout.data<uint32_t>();
            if (out[0] == 0u) {
                throw NonFiniteTextLogits();
            }
            return out[1];
        }
        auto best = mx::argmax(scores);
        auto finite = mx::all(mx::isfinite(scores));
        eval(best, finite);
        if (!finite.item<bool>()) {
            throw NonFiniteTextLogits();
        }
        return best.item<uint32_t>();
    }

    auto host_scores = mx::astype(scores, mx::float32);
    if (observe) {
        auto health = health_arrays(scores);
        eval(host_scores, health.top1, health.margin, health.lse, health.finite);
        store_health(health, context.health, context.health_lanes);
    } else {
        eval(host_scores);
    }
    std::copy_n(host_scores.data<float>(), logits.size(), logits.data());
    if (!observe &&
        !std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); })) {
        throw NonFiniteTextLogits();
    }
    return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}
inline uint32_t read_text_scores(const mlx::core::array& scores, std::span<float> logits) {
    return read_text_scores(scores, logits, [](const auto&... outputs) {
        mlx::core::eval(outputs...);
    });
}

// VESPERFORGE_BATCH_VERIFY_READOUT=0 falls back to mx::argmax and mx::all(mx::isfinite).
inline bool batch_verify_readout_enabled() {
    const auto* value = std::getenv("VESPERFORGE_BATCH_VERIFY_READOUT");
    return !(value && std::string_view(value) == "0");
}

template <class Eval>
inline void read_batch_text_scores(const mlx::core::array& scores, std::span<uint32_t> next,
                                   std::span<float> margins, Eval&& eval, int vocab,
                                   const char* family = "batch") {
    namespace mx = mlx::core;
    if (scores.shape() != mx::Shape{static_cast<int>(next.size()), vocab}) {
        throw std::runtime_error(std::string("invalid ") + family + " logits shape");
    }
    const auto& context = precision::current();
    if (context.scores) {
        *context.scores = scores;
    }
    // A health buffer reports each lane's finite flag and argmax in one reduction pass.
    const bool observe = context.health != nullptr;
    if (observe) {
        auto health = health_arrays(scores);
        if (margins.empty()) {
            eval(health.argmax, health.top1, health.margin, health.lse, health.finite);
        } else {
            auto host_scores = mx::astype(scores, mx::float32);
            eval(host_scores, health.argmax, health.top1, health.margin, health.lse, health.finite);
            const auto* scores_at = host_scores.data<float>();
            for (size_t lane = 0; lane < margins.size(); ++lane) {
                margins[lane] = top_two_margin({scores_at + lane * vocab, static_cast<size_t>(vocab)});
            }
        }
        store_health(health, context.health, context.health_lanes);
        std::copy_n(health.argmax.data<uint32_t>(), next.size(), next.data());
        return;
    }
    if (batch_verify_readout_enabled() && !next.empty() &&
        mx::default_device() == mx::Device::gpu && vocab >= 1 &&
        (scores.dtype() == mx::float32 || scores.dtype() == mx::bfloat16 ||
         scores.dtype() == mx::float16)) {
        auto readout = verify_readout(scores);
        if (margins.empty()) {
            eval(readout);
        } else {
            auto host_scores = mx::astype(scores, mx::float32);
            eval(host_scores, readout);
            const auto* scores_at = host_scores.data<float>();
            for (size_t lane = 0; lane < margins.size(); ++lane) {
                margins[lane] = top_two_margin({scores_at + lane * vocab, static_cast<size_t>(vocab)});
            }
        }
        const auto* rows = readout.data<uint32_t>();
        for (size_t i = 0; i < next.size(); ++i) {
            if (rows[2 * i] == 0u) {
                throw std::runtime_error(std::string("non-finite ") + family + " logits");
            }
        }
        for (size_t i = 0; i < next.size(); ++i) {
            next[i] = rows[2 * i + 1];
        }
        return;
    }
    auto selected = mx::argmax(scores, -1);
    auto finite = mx::all(mx::isfinite(scores));
    if (margins.empty()) {
        eval(selected, finite);
    } else {
        auto host_scores = mx::astype(scores, mx::float32);
        eval(host_scores, selected, finite);
        const auto* scores_at = host_scores.data<float>();
        for (size_t lane = 0; lane < margins.size(); ++lane) {
            margins[lane] = top_two_margin({scores_at + lane * vocab, static_cast<size_t>(vocab)});
        }
    }
    if (!finite.item<bool>()) {
        throw std::runtime_error(std::string("non-finite ") + family + " logits");
    }
    std::copy_n(selected.data<uint32_t>(), next.size(), next.data());
}

// Grammar oracle for lazy greedy speculative verification.
// - check_and_advance: returns true and advances the grammar state when `token` is allowed
//   at `row`, avoiding any bitmap mask upload on the fast path.
// - fill_mask: populates the ceil(vocab / 32) word TokenMask bitmap for `row`, called only
//   when `row_finite` is false (any NaN or +/-Inf in the row) or `check_and_advance` failed.
// - advance_token: advances the grammar state by the masked argmax token on the slow path.
struct GreedyGrammarOracle {
    void* ctx = nullptr;
    bool (*check_and_advance)(void* ctx, int row, uint32_t token) = nullptr;
    bool (*fill_mask)(void* ctx, int row, uint32_t* out_words, size_t word_count) = nullptr;
    bool (*advance_token)(void* ctx, int row, uint32_t token) = nullptr;

    explicit operator bool() const noexcept {
        return check_and_advance != nullptr && fill_mask != nullptr && advance_token != nullptr;
    }
};

struct ConstrainedRowResult {
    bool ok = false;
    uint32_t token = 0;
    bool used_mask = false;
};

inline std::atomic<uint64_t> lazy_mask_fast_hits{0};
inline std::atomic<uint64_t> lazy_mask_fallback_calls{0};

// Resolve one greedy row with strict 0-ULP parity against plain masked greedy readout.
// Fast path: only when `row_finite` is true (no NaN or +/-Inf anywhere in the row) AND the
// unconstrained argmax is allowed by the grammar. Slow path: slice only `row` from `scores`,
// fetch its single-row TokenMask bitmap, and run `masked_argmax(row_scores, mask_words)`.
template <class MaskedArgmaxFn>
inline ConstrainedRowResult resolve_greedy_constrained_row(
    const mlx::core::array& scores, int row_offset, int row, bool row_finite,
    uint32_t unconstrained_argmax, const GreedyGrammarOracle& oracle,
    std::vector<uint32_t>& mask_scratch, MaskedArgmaxFn&& masked_argmax) {
    const int vocab = scores.ndim() == 2 ? scores.shape(-1) : 0;
    if (scores.ndim() != 2 || vocab <= 0 || row_offset < 0 || row < 0 ||
        row_offset + row >= scores.shape(0)) {
        return {false, 0u, true};
    }
    if (row_finite && oracle.check_and_advance(oracle.ctx, row, unconstrained_argmax)) {
        lazy_mask_fast_hits.fetch_add(1, std::memory_order_relaxed);
        return {true, unconstrained_argmax, false};
    }
    lazy_mask_fallback_calls.fetch_add(1, std::memory_order_relaxed);
    const size_t words = (static_cast<size_t>(vocab) + 31u) / 32u;
    mask_scratch.resize(words);
    if (!oracle.fill_mask(oracle.ctx, row, mask_scratch.data(), words)) {
        return {false, 0u, true};
    }
    auto row_scores = mlx::core::slice(
        scores, {row_offset + row, 0}, {row_offset + row + 1, vocab});
    const auto [ok, token] = masked_argmax(row_scores, std::span<const uint32_t>(mask_scratch));
    if (!ok) {
        return {false, 0u, true};
    }
    if (!oracle.advance_token(oracle.ctx, row, token)) {
        return {false, 0u, true};
    }
    return {true, token, true};
}
} // namespace vf
