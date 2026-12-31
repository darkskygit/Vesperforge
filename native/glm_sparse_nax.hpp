#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include <algorithm>
#include <limits>

#include "glm_prefill_phases.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_glm/indexer_nax.hpp"
#include "vendor/omlx_glm/sparse_mla_nax.hpp"

namespace vf::glm_sparse_nax {

inline constexpr int latent_width = 512;
inline constexpr int q_heads = 64;
// The NAX kernels take at least nine query rows. Shorter segments keep the SIMD route.
inline constexpr int min_queries = 9;
inline constexpr int max_queries = 2048;
// Banks of up to 512 pools select every visible pool, so a context of 2,049 to 2,051 tokens
// takes the short selector. Every larger bank scores in one NAX launch that writes FP32
// scores directly, instead of a [32, rows, pools] FP32 intermediate.
inline constexpr int max_pools = 512;
// Bound of the long (compact) prefill selector: the radix pool selector's
// 1,048,576 pools (4M tokens), past the model's 1M-token context. Larger
// banks take the stock selector.
inline constexpr int max_long_pools = 1 << 20;
inline constexpr int index_heads = 32;
inline constexpr int index_dim = 128;

inline bool supports_long_selector(const Array& query, const Array& weights, const Array& bank) {
    return query.ndim() == 3 && query.shape(0) >= min_queries && query.shape(0) <= max_queries &&
        query.shape(1) == index_heads && query.shape(2) == index_dim &&
        weights.shape() == mx::Shape{query.shape(0), index_heads} &&
        bank.ndim() == 2 && bank.shape(0) > max_pools && bank.shape(0) <= max_long_pools &&
        bank.shape(1) == index_dim && query.dtype() == mx::bfloat16 &&
        weights.dtype() == query.dtype() && bank.dtype() == query.dtype() &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

// Set VESPERFORGE_GLM_INDEXER_STAGED_K=0 to select the unstaged long indexer kernel.
inline bool staged_k_requested() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_INDEXER_STAGED_K");
    return !flag || std::string_view(flag) != "0";
}

template <class Kernel>
inline Array launch_long_scores(Kernel& kernel, const Array& query, const Array& weights,
                                const Array& bank, int past, int pool_width, int bucket_pools,
                                mx::StreamOrDevice stream) {
    constexpr int row_tile = 64, pool_tile = 64, threads = 128;
    const int rows = query.shape(0), pools = bank.shape(0);
    int cap_pools = std::max(pools, bucket_pools);
    if (static_cast<int64_t>(rows) * cap_pools > std::numeric_limits<int>::max()) {
        cap_pools = pools;
    }
    const Array params({rows, pools, past, pools, pool_width, index_heads});
    auto out = kernel({query, bank, weights, params}, {{rows, cap_pools}}, {mx::float32},
                      {((pools + pool_tile - 1) / pool_tile) * threads,
                       (rows + row_tile - 1) / row_tile, 1},
                      {threads, 1, 1}, {{"T", mx::bfloat16}, {"WM", 2}, {"WN", 2}},
                      std::nullopt, false, stream)[0];
    if (cap_pools == pools) {
        return out;
    }
    return mx::reshape(
        mx::slice(mx::reshape(out, {rows * cap_pools}), {0}, {rows * pools}),
        {rows, pools});
}

inline Array long_negative_scores_staged(const Array& query, const Array& weights,
                                         const Array& bank, int past, int pool_width,
                                         int bucket_pools, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_indexer_nax_staged", {"q", "k", "w", "params"}, {"out"},
        omlx_glm::indexer_nax_score_staged, omlx_glm::indexer_nax_header);
    return launch_long_scores(kernel, query, weights, bank, past, pool_width, bucket_pools, stream);
}

inline Array long_negative_scores_stock(const Array& query, const Array& weights,
                                        const Array& bank, int past, int pool_width,
                                        int bucket_pools, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_indexer_nax", {"q", "k", "w", "params"}, {"out"},
        omlx_glm::indexer_nax_score, omlx_glm::indexer_nax_header);
    return launch_long_scores(kernel, query, weights, bank, past, pool_width, bucket_pools, stream);
}

inline bool staged_k_probe() {
    if (!mx::metal::is_nax_available()) {
        return false;
    }
    try {
        glm_prefill_phases::ScopedPause pause;
        const auto stream = vf::new_stream(mx::default_device());
        for (const auto [rows, pools, past] :
             {std::tuple{71, 131, 450}, std::tuple{64, 256, 960}}) {
            auto q = mx::astype(
                mx::random::normal({rows, index_heads, index_dim}, mx::float32, 0.f, 1.f,
                                   mx::random::key(0x69647800 + pools), stream),
                mx::bfloat16, stream);
            auto w = mx::astype(
                mx::random::normal({rows, index_heads}, mx::float32, 0.f, 0.5f,
                                   mx::random::key(0x69647810 + pools), stream),
                mx::bfloat16, stream);
            auto bank = mx::astype(
                mx::random::normal({pools, index_dim}, mx::float32, 0.f, 1.f,
                                   mx::random::key(0x69647820 + pools), stream),
                mx::bfloat16, stream);
            auto ref = long_negative_scores_stock(q, w, bank, past, 4, 0, stream);
            auto got = long_negative_scores_staged(q, w, bank, past, 4, 0, stream);
            if (!mx::array_equal(mx::view(got, mx::uint32, stream),
                                 mx::view(ref, mx::uint32, stream), false, stream)
                     .item<bool>()) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

inline bool staged_k_available() {
    static const bool qualified = staged_k_probe();
    return qualified;
}

// Write one FP32 negative score per query and pool. The selector owns top-k ordering.
// When bucket_pools > pools, allocate [rows, cap_pools] to reuse Metal buffers across
// growing contexts while returning a zero-copy contiguous [rows, pools] prefix view.
inline Array long_negative_scores(const Array& query, const Array& weights, const Array& bank,
                                  int past, int pool_width, int bucket_pools = 0) {
    if (staged_k_requested() && query.shape(0) > 0 && bank.shape(0) > 0 && staged_k_available()) {
        return long_negative_scores_staged(query, weights, bank, past, pool_width, bucket_pools);
    }
    return long_negative_scores_stock(query, weights, bank, past, pool_width, bucket_pools);
}

inline bool supported(const Array& queries, const Array& latent) {
    return queries.ndim() == 3 && queries.shape(0) == q_heads &&
        queries.shape(1) >= min_queries && queries.shape(1) <= max_queries &&
        queries.shape(2) == latent_width && queries.dtype() == mx::bfloat16 &&
        latent.ndim() == 2 && latent.shape(1) == latent_width &&
        latent.dtype() == queries.dtype() && mx::default_device() == mx::Device::gpu &&
        mx::metal::is_nax_available();
}

inline Array attention(const Array& queries, const Array& latent, const Array& indices,
                       int first_query, float scale) {
    const int rows = queries.shape(1);
    if (indices.ndim() != 2 || indices.dtype() != mx::int32 || indices.shape(0) != rows ||
        indices.shape(1) < 1 || first_query < 0 || first_query > latent.shape(0) - rows) {
        throw std::runtime_error("invalid GLM indexed MLA bounds");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_sparse_mla_indexed_nax", {"q","kv","idx","params","scale"}, {"out"},
        omlx_glm::sparse_mla_nope, omlx_glm::sparse_mla_header, true);
    const Array params({rows, latent.shape(0), indices.shape(1), first_query});
    return kernel({queries,latent,indices,params,Array({scale},mx::float32)},
                  {{q_heads,rows,latent_width}}, {queries.dtype()}, {rows*256,2,1},
                  {256,1,1}, {{"T",queries.dtype()}}, std::nullopt, false, {})[0];
}

} // namespace vf::glm_sparse_nax
