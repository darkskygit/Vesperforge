#pragma once

#include <algorithm>
#include <limits>

#include "text_weights.hpp"
#include "vendor/omlx_glm/indexer_nax.hpp"
#include "vendor/omlx_glm/sparse_mla_nax.hpp"

namespace vf::glm_sparse_nax {

inline constexpr int latent_width = 512;
inline constexpr int q_heads = 64;
inline constexpr int max_queries = 2048;
inline constexpr int max_pools = 2048;
// Bound of the long (compact) prefill selector: the radix pool selector's
// 1,048,576 pools (4M tokens), past the model's 1M-token context. Larger
// banks take the stock selector.
inline constexpr int max_long_pools = 1 << 20;
inline constexpr int index_heads = 32;
inline constexpr int index_dim = 128;

inline bool supports_long_selector(const Array& query, const Array& weights, const Array& bank) {
    return query.ndim() == 3 && query.shape(0) > 8 && query.shape(0) <= max_queries &&
        query.shape(1) == index_heads && query.shape(2) == index_dim &&
        weights.shape() == mx::Shape{query.shape(0), index_heads} &&
        bank.ndim() == 2 && bank.shape(0) > max_pools && bank.shape(0) <= max_long_pools &&
        bank.shape(1) == index_dim && query.dtype() == mx::bfloat16 &&
        weights.dtype() == query.dtype() && bank.dtype() == query.dtype() &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

// Write one BF16 score per query and pool. MLX owns the subsequent top-k ordering.
// When bucket_pools > pools, allocate [rows, cap_pools] to reuse Metal buffers across
// growing contexts while returning a zero-copy contiguous [rows, pools] prefix view.
inline Array long_negative_scores(const Array& query, const Array& weights, const Array& bank,
                                  int past, int pool_width, int bucket_pools = 0) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm53_indexer_nax", {"q", "k", "w", "params"}, {"out"},
        omlx_glm::indexer_nax_score, omlx_glm::indexer_nax_header);
    constexpr int row_tile = 64, pool_tile = 64, threads = 128;
    const int rows = query.shape(0), pools = bank.shape(0);
    int cap_pools = std::max(pools, bucket_pools);
    if (static_cast<int64_t>(rows) * cap_pools > std::numeric_limits<int>::max()) {
        cap_pools = pools;
    }
    const Array params({rows, pools, past, pools, pool_width, index_heads});
    auto out = kernel({query, bank, weights, params}, {{rows, cap_pools}}, {mx::bfloat16},
                      {((pools + pool_tile - 1) / pool_tile) * threads,
                       (rows + row_tile - 1) / row_tile, 1},
                      {threads, 1, 1}, {{"T", mx::bfloat16}, {"WM", 2}, {"WN", 2}},
                      std::nullopt, false, {})[0];
    if (cap_pools == pools) {
        return out;
    }
    return mx::reshape(
        mx::slice(mx::reshape(out, {rows * cap_pools}), {0}, {rows * pools}),
        {rows, pools});
}

inline bool supported(const Array& queries, const Array& latent) {
    return queries.ndim() == 3 && queries.shape(0) == q_heads &&
        queries.shape(1) > 8 && queries.shape(1) <= max_queries &&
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
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm_sparse_mla_indexed_nax", {"q","kv","idx","params","scale"}, {"out"},
        omlx_glm::sparse_mla_nope, omlx_glm::sparse_mla_header, true);
    const Array params({rows, latent.shape(0), indices.shape(1), first_query});
    return kernel({queries,latent,indices,params,Array({scale},mx::float32)},
                  {{q_heads,rows,latent_width}}, {queries.dtype()}, {rows*256,2,1},
                  {256,1,1}, {{"T",queries.dtype()}}, std::nullopt, false, {})[0];
}

} // namespace vf::glm_sparse_nax
