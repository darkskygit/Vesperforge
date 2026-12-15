#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>

namespace vf::moss::nax_proj {

inline constexpr auto kernel_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

// BF16 activation [M, K] x BF16 weight [N, K]^T -> FP32 output [M, N].
// Single input rounding (FP32 -> BF16 happens once on caller side); NAX accumulates
// in FP32 and writes FP32 directly without a second BF16 output truncation.
inline constexpr auto kernel_source = R"metal(
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using bf_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int SM = 2;
    constexpr int SN = 2;
    constexpr int BK = 64;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];
    const int swizzle_log = params[5];

    const int tile_m = (int(threadgroup_position_in_grid.y) << swizzle_log)
        + (int(threadgroup_position_in_grid.x) & ((1 << swizzle_log) - 1));
    const int tile_n = int(threadgroup_position_in_grid.x) >> swizzle_log;
    if (tile_m >= tiles_m || tile_n >= tiles_n) {
        return;
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    int m_off = (tile_m * SM + (sg % SM)) * TSM;
    int n_off = (tile_n * SN + (sg / SM)) * TSN;

    const bool active = (m_off < M) && (n_off < N);
    if (active && m_off + TSM > M && M >= TSM) {
        m_off = M - TSM;
    }
    if (active && n_off + TSN > N && N >= TSN) {
        n_off = N - TSN;
    }
    const bool inside = active && (m_off + TSM <= M) && (n_off + TSN <= N);
    const int rows = active ? (M - m_off) : 0;
    const int cols = active ? (N - n_off) : 0;

    const device bfloat* A = a + (active ? int64_t(m_off) * K : 0);
    const device bfloat* B = b + (active ? int64_t(n_off) * K : 0);
    device float* D = out + (active ? int64_t(m_off) * N + n_off : 0);

    bf_tensor_t tA((device bfloat*)A, extents_t(K, rows), strides_t{1, K});
    bf_tensor_t tB((device bfloat*)B, extents_t(K, cols), strides_t{1, K});

    auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
    auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
    using a_chunk_t = decltype(a_chunk(0));
    using b_chunk_t = decltype(b_chunk(0));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM,
        TSN,
        BK,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        Dacc[i] = 0.0f;
    }
    auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

    const int k_iters = (K + BK - 1) / BK;
    for (int it = 0; it < k_iters; ++it) {
        // Keep all simdgroups in the threadgroup synchronized on K cadence for L2 reuse.
        if ((it & 3) == 0) {
            threadgroup_barrier(mem_flags::mem_none);
        }
        if (!active) {
            continue;
        }
        const int k = it * BK;
        if (inside && k + BK <= K) {
            auto a_tile = a_chunk(k);
            Areg.load(a_tile);
            auto b_tile = b_chunk(k);
            op.run(Areg, b_tile, Dacc);
        } else if (inside) {
            auto a_tile = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
            auto b_tile = tB.template slice<metal::dynamic_extent, TSN>(k, 0);
            op.run(a_tile, b_tile, Dacc);
        } else {
            const int kk = min(BK, K - k);
            bf_tensor_t vA((device bfloat*)A + k, extents_t(kk, rows), strides_t{1, K});
            bf_tensor_t vB((device bfloat*)B + k, extents_t(kk, cols), strides_t{1, K});
            op.run(vA, vB, Dacc);
        }
    }

    if (!active) {
        return;
    }

    f32_tensor_t tD(D, extents_t(cols, rows), strides_t{1, N});
    if (inside) {
        auto d_tile = tD.template slice<TSN, TSM>(0, 0);
        Dacc.store(d_tile);
    } else {
        Dacc.store(tD);
    }
)metal";

inline Array matmul_bf16_to_f32(const Array& a_bf16, const Array& b_bf16,
                                mx::StreamOrDevice stream = {}) {
    if (a_bf16.ndim() != 2 || b_bf16.ndim() != 2 || a_bf16.shape(1) != b_bf16.shape(1)
        || a_bf16.dtype() != mx::bfloat16 || b_bf16.dtype() != mx::bfloat16) {
        throw std::invalid_argument("NAX BF16->FP32 projection expects 2D BF16 [M, K] and [N, K]");
    }
    const int M = a_bf16.shape(0);
    const int K = a_bf16.shape(1);
    const int N = b_bf16.shape(0);
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int threads = 128;
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int swizzle_log = tiles_m >= 4 ? 2 : 0;
    const int grid_y = (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
    const int grid_x = (tiles_n << swizzle_log) * threads;

    static const auto kernel = vf::metal_kernel(
        "vf_moss_nax_proj_bf16_to_f32",
        {"a", "b", "params"},
        {"out"},
        kernel_source,
        kernel_header,
        true);

    const Array params({M, N, K, tiles_m, tiles_n, swizzle_log}, mx::int32);
    return kernel(
        {a_bf16, b_bf16, params},
        {{M, N}},
        {mx::float32},
        {grid_x, grid_y, 1},
        {threads, 1, 1},
        {},
        std::nullopt,
        false,
        stream)[0];
}

inline bool probe(mx::Device device) {
    try {
        // Compile and run a small synthetic check on a separate stream so any Metal
        // compiler failure never poisons the active request command encoder.
        // M=35, N=32 exercises both shifted edge tiles and an inactive simdgroup.
        const auto stream = vf::new_stream(device);
        const auto a = mx::ones({35, 64}, mx::bfloat16, stream);
        const auto b = mx::ones({32, 64}, mx::bfloat16, stream);
        const auto out = matmul_bf16_to_f32(a, b, stream);
        mx::eval(out);
        if (out.dtype() != mx::float32 || out.shape() != mx::Shape{35, 32}) {
            return false;
        }
        const auto err = mx::max(mx::abs(out - Array(64.0f, mx::float32)), stream);
        mx::eval(err);
        return err.item<float>() < 1e-3f;
    } catch (const std::runtime_error&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

inline bool available(mx::Device device) {
    if (device != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return false;
    }
    static std::mutex mutex;
    static std::map<mx::Device, bool> cache;
    std::lock_guard lock(mutex);
    auto [it, inserted] = cache.try_emplace(device, false);
    if (inserted) {
        it->second = probe(device);
    }
    return it->second;
}

inline Array project(const Array& x, const Array& weight) {
    if (x.dtype() != mx::float32) {
        throw std::runtime_error("NAX BF16->FP32 MOSS projection expects FP32 activations");
    }
    const auto x_bf16 = mx::astype(x, mx::bfloat16);
    return matmul_bf16_to_f32(x_bf16, weight);
}

} // namespace vf::moss::nax_proj
