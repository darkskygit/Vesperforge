#pragma once

#include "stream_sync.hpp"
#include "glm53.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace vf::glm53 {

inline constexpr std::size_t max_batch_lanes = 8;
inline constexpr std::size_t sparse_batch_max_lanes = 4;
inline constexpr std::size_t count_widths = 5;

enum class ProjectionFamily : std::size_t { kda, mla, dense, head, shared_expert, count };

struct BatchCounts {
    using ByWidth = std::array<uint64_t, count_widths>;
    std::array<ByWidth, static_cast<std::size_t>(ProjectionFamily::count)> shared{};
    std::array<ByWidth, static_cast<std::size_t>(ProjectionFamily::count)> fallback{};
    ByWidth kda_lanes{};
    ByWidth mla_lanes{};
    ByWidth routed_singleton_layers{};
};

inline thread_local BatchCounts batch_counts;

template<class Apply>
Array map_rows(const Array& rows, Apply&& apply) {
    const auto slices = mx::split(rows, rows.shape(0), 0);
    std::vector<Array> results;
    results.reserve(slices.size());
    for (int lane = 0; lane < rows.shape(0); ++lane) {
        results.push_back(apply(lane, slices[lane]));
    }
    return mx::concatenate(std::move(results), 0);
}

// VESPERFORGE_GLM_BATCH_READOUT=0 keeps per-lane mean and norm for comparisons.
inline Array batch_readout(const Array& residual, const Array& weight, std::optional<Array>* raw_out = nullptr) {
    const char* flag = std::getenv("VESPERFORGE_GLM_BATCH_READOUT");
    if (residual.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu &&
        !(flag && std::string_view(flag) == "0")) {
        auto raw = mx::mean(residual, 1);
        auto normed = mx::fast::rms_norm(raw, weight, eps);
        if (raw_out) *raw_out = std::move(raw);
        return normed;
    }
    if (raw_out) *raw_out = mx::mean(residual, 1);
    return map_rows(residual, [&](int, const Array& lane) {
        return mx::fast::rms_norm(mx::mean(lane, 1), weight, eps);
    });
}

inline Array batch_linear(const Weights& w, const std::string& name, const Array& x,
                          ProjectionFamily family) {
    const int width = x.shape(0);
    const auto index = static_cast<std::size_t>(family);
    const bool track_width = width >= 0 && width < static_cast<int>(count_widths);
    if (w.packed_projection(name) || (track_width && w.has_fast(name))) {
        return w.linear(x, name, true);
    }
    if (width >= 2 && w.affine(name) && w.has(name + ".scales")) {
        const auto quant = w.quant(name);
        if (auto out = row_exact_qmv::project(
                mx::contiguous(x), w.get(name + ".weight"), w.get(name + ".scales"),
                w.get(name + ".biases"), quant.group_size, quant.bits)) {
            if (track_width) {
                ++batch_counts.shared[index][width];
            }
            return *out;
        }
    }

    if (track_width) {
        batch_counts.fallback[index][width] += width;
    }
    return map_rows(x, [&](int, const Array& row) { return w.linear(row, name); });
}

template<class Branch>
Array batch_hyper(const Weights& w, const std::string& prefix, const Array& residual,
                  const Array& norm_weight, const glm_schedule::Decode& decode, Branch&& branch) {
    std::vector<Array> shared_scores;
    const int rows = residual.shape(0);
    if (glm_decode_profile::allows(glm_decode_profile::hc_mix_batch_widths(), rows) &&
        glm_hc_mix::supports_residual(residual)) {
        const auto& weight = w.get(prefix + "fn");
        if (glm_hc_mix::supports_weight(weight)) {
            const Array residual_contig =
                is_known_row_contiguous(residual) ? residual : mx::contiguous(residual);
            shared_scores = mx::split(glm_hc_mix::project(residual_contig, weight, eps), rows, 0);
        }
    }
    std::vector<HyperInput> inputs;
    auto normalized = map_rows(residual, [&](int lane, const Array& row) {
        const auto* scores = shared_scores.empty() ? nullptr : &shared_scores[lane];
        inputs.push_back(prepare_hyper(w, prefix, row, norm_weight, &decode, scores));
        return inputs.back().branch;
    });
    auto outputs = branch(normalized);
    return map_rows(outputs, [&](int lane, const Array& out) {
        return finish_hyper(inputs[lane], out, norm_weight, &decode);
    });
}

using BatchCaches = std::span<const std::span<Cache>>;

inline Array batch_kda(const Weights& w, Parameters& params, int layer, const Array& x,
                       BatchCaches caches, const glm_schedule::Decode& decode) {
    const auto prefix = layer_name(layer) + ".self_attn.";
    auto linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::kda);
    };
    std::vector<Cache*> lanes;
    for (const auto& cache : caches) {
        lanes.push_back(&cache[layer]);
    }
    if (auto mixed = kda_decode_v2(w, params, layer, prefix, x, lanes, &decode)) {
        if (caches.size() < count_widths) {
            batch_counts.kda_lanes[caches.size()] += caches.size();
        }
        return linear(*mixed, prefix + "o_proj");
    }
    const auto input = project_kda(prefix, x, linear);
    auto out = map_rows(input.combined, [&](int lane, const Array& combined) {
        const KdaInput row{
            combined, row_slice(input.forget, lane, lane + 1),
            row_slice(input.beta, lane, lane + 1), row_slice(input.gate, lane, lane + 1),
        };
        return advance_kda(w, params, layer, prefix, row, x.dtype(), caches[lane][layer], &decode);
    });
    if (caches.size() < count_widths) {
        batch_counts.kda_lanes[caches.size()] += caches.size();
    }
    return linear(out, prefix + "o_proj");
}

// Lane-independent [W, K] x [K, N] products with the single-row GEMV of each lane.
inline Array lane_matmul(const Array& x, const Array& transposed) {
    return mx::squeeze(mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(transposed, 0)), 1);
}

struct MlaHoistStatus {
    bool probed = false;
    bool enabled = false;
    bool absorb_bf16_rows = false;
};

inline thread_local std::array<uint64_t, count_widths> mla_hoisted_layers{};
inline thread_local uint64_t mla_mixed_sparse_batch_calls = 0;

struct MlaHoistKey {
    uint64_t generation = 0;
    int q_norm_dtype = 0;
    int kv_norm_dtype = 0;
    int gate_dtype = 0;
    int key_dtype = 0;
    int value_dtype = 0;
    int q_norm_dim = 0;
    int kv_norm_dim = 0;

    bool operator==(const MlaHoistKey&) const = default;
};

struct MlaHoistKeyHash {
    size_t operator()(const MlaHoistKey& key) const noexcept {
        size_t h = std::hash<uint64_t>{}(key.generation);
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(static_cast<uint64_t>(key.q_norm_dtype));
        mix(static_cast<uint64_t>(key.kv_norm_dtype));
        mix(static_cast<uint64_t>(key.gate_dtype));
        mix(static_cast<uint64_t>(key.key_dtype));
        mix(static_cast<uint64_t>(key.value_dtype));
        mix(static_cast<uint64_t>(key.q_norm_dim));
        mix(static_cast<uint64_t>(key.kv_norm_dim));
        return h;
    }
};

inline std::unordered_map<MlaHoistKey, std::unique_ptr<MlaHoistStatus>, MlaHoistKeyHash>&
mla_hoist_cache() {
    static std::unordered_map<MlaHoistKey, std::unique_ptr<MlaHoistStatus>, MlaHoistKeyHash> cache;
    return cache;
}

inline std::mutex& mla_hoist_mutex() {
    static std::mutex mutex;
    return mutex;
}

inline void erase_mla_hoist_generation(uint64_t generation) {
    if (generation == 0) {
        return;
    }
    std::lock_guard lock(mla_hoist_mutex());
    std::erase_if(mla_hoist_cache(), [generation](const auto& entry) {
        return entry.first.generation == generation;
    });
}

// Per-model/dtype bitwise probe: the hoisted (all lanes in one dispatch) norms, gate GEMV
// and head contractions against the per-lane operators of the batch path.
inline const MlaHoistStatus& mla_hoist_status(const Weights& w, const std::string& prefix,
                                              const Array& key_weight, const Array& value_weight) {
    static const MlaHoistStatus ineligible{};
    if (mx::default_device() != mx::Device::gpu ||
        !w.has(prefix + "q_a_layernorm.weight") ||
        !w.has(prefix + "kv_a_layernorm.weight") ||
        !w.has(prefix + "indexer.index_kpool_compress_gate")) {
        return ineligible;
    }
    const auto& q_norm_probe = w.get(prefix + "q_a_layernorm.weight");
    const auto& kv_norm_probe = w.get(prefix + "kv_a_layernorm.weight");
    const auto& gate_probe = w.get(prefix + "indexer.index_kpool_compress_gate");
    if (q_norm_probe.ndim() != 1 || kv_norm_probe.ndim() != 1 ||
        q_norm_probe.dtype() != mx::bfloat16 || kv_norm_probe.dtype() != mx::bfloat16 ||
        gate_probe.dtype() != mx::bfloat16 ||
        gate_probe.shape() != mx::Shape{index_dim, hidden} ||
        key_weight.dtype() != mx::bfloat16 || value_weight.dtype() != mx::bfloat16 ||
        key_weight.shape() != mx::Shape{heads, q_dim, rank} ||
        value_weight.shape() != mx::Shape{heads, q_dim, rank}) {
        return ineligible;
    }
    const uint64_t generation = precision::current().model_generation
        ? precision::current().model_generation
        : w.generation;
    const MlaHoistKey cache_key{
        generation,
        static_cast<int>(q_norm_probe.dtype().val()),
        static_cast<int>(kv_norm_probe.dtype().val()),
        static_cast<int>(gate_probe.dtype().val()),
        static_cast<int>(key_weight.dtype().val()),
        static_cast<int>(value_weight.dtype().val()),
        q_norm_probe.shape(0),
        kv_norm_probe.shape(0),
    };
    std::lock_guard lock(mla_hoist_mutex());
    auto& slot = mla_hoist_cache()[cache_key];
    if (!slot) {
        slot = std::make_unique<MlaHoistStatus>();
    }
    auto& status = *slot;
    if (status.probed) {
        return status;
    }
    status.probed = true;
    const auto probe_stream = vf::new_stream(mx::Device::gpu);
    mx::StreamContext context(probe_stream);
    std::string failed;
    try {
        constexpr int lanes = 4;
        const auto& q_norm = w.get(prefix + "q_a_layernorm.weight");
        const auto& kv_norm = w.get(prefix + "kv_a_layernorm.weight");
        const auto& gate = w.get(prefix + "indexer.index_kpool_compress_gate");
        auto normal = [](mx::Shape shape, uint64_t seed, mx::Dtype dtype) {
            return mx::astype(mx::random::normal(shape, mx::float32, 0.f, 1.f, mx::random::key(seed)),
                              dtype);
        };
        const auto x = normal({lanes, hidden}, 0x6d6c6100u, mx::bfloat16);
        const auto qa = normal({lanes, q_norm.shape(0)}, 0x6d6c6101u, mx::bfloat16);
        const auto kva = normal({lanes, kv_norm.shape(0)}, 0x6d6c6102u, mx::bfloat16);
        const auto q = normal({lanes, heads * q_dim}, 0x6d6c6103u, mx::bfloat16);
        const auto attended = normal({lanes, heads, 1, rank}, 0x6d6c6104u, mx::bfloat16);
        mx::eval(x, qa, kva, q, attended);
        const auto gate_t = mx::transpose(gate);
        const auto batched = std::vector<Array>{
            mx::fast::rms_norm(qa, q_norm, eps), mx::fast::rms_norm(kva, kv_norm, eps),
            lane_matmul(x, gate_t),
            mx::matmul(mx::reshape(q, {lanes, heads, 1, q_dim}), key_weight),
            mx::reshape(mx::matmul(attended, mx::swapaxes(value_weight, -1, -2)),
                        {lanes, heads * q_dim}),
        };
        std::vector<std::vector<Array>> parts(batched.size());
        for (int lane = 0; lane < lanes; ++lane) {
            auto row = [lane](const Array& a) { return row_slice(a, lane, lane + 1); };
            parts[0].push_back(mx::fast::rms_norm(row(qa), q_norm, eps));
            parts[1].push_back(mx::fast::rms_norm(row(kva), kv_norm, eps));
            parts[2].push_back(mx::matmul(row(x), gate_t));
            auto head_query = mx::transpose(mx::reshape(row(q), {1, heads, q_dim}), {1, 0, 2});
            parts[3].push_back(mx::expand_dims(mx::matmul(head_query, key_weight), 0));
            auto out = mx::reshape(mx::slice(attended, {lane, 0, 0, 0}, {lane + 1, heads, 1, rank}),
                                   {heads, 1, rank});
            auto projected = mx::matmul(out, mx::swapaxes(value_weight, -1, -2));
            parts[4].push_back(mx::reshape(mx::transpose(projected, {1, 0, 2}), {1, heads * q_dim}));
        }
        for (size_t i = 0; i < batched.size(); ++i) {
            if (!glm_g6::same_bits(batched[i], mx::concatenate(parts[i], 0))) {
                failed += " part" + std::to_string(i);
            }
        }
        if (failed.empty()) {
            const auto key_fast = mla_absorb_bf16_rows_dispatch(q, key_weight, false, false);
            const auto val_fast = mla_absorb_bf16_rows_dispatch(attended, value_weight, true, false);
            const bool key_ok = key_fast.has_value() &&
                glm_g6::same_bits(*key_fast, mx::reshape(batched[3], {lanes, heads, rank}));
            const bool val_ok = val_fast.has_value() &&
                glm_g6::same_bits(*val_fast, batched[4]);
            absorb_bf16_rows_qualified_cache()[0] = key_ok;
            absorb_bf16_rows_qualified_cache()[1] = val_ok;
            status.absorb_bf16_rows = key_ok && val_ok;
        }
    } catch (const std::exception& error) {
        failed += std::string(" error: ") + error.what();
    }
    status.enabled = failed.empty();
    if (!status.enabled) {
        std::fprintf(stderr, "vesperforge: GLM batch MLA hoist probe failed (%s); lanes keep "
                     "their own MLA projections.\n", failed.c_str());
    }
    return status;
}

inline Array batch_mla(const Weights& w, Parameters& params, int layer, const Array& x,
                       BatchCaches caches, const glm_schedule::Decode& decode) {
    const auto prefix = layer_name(layer) + ".self_attn.";
    const auto indexer = prefix + "indexer";
    const int width = static_cast<int>(caches.size());
    auto linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::mla);
    };

    // Lane-independent work runs once over all lanes: both norms, the pool gate GEMV
    // and, with the BF16 absorb weights, embed_q and unembed_out.
    // Lanes that keep their own head contractions count native kv_b_proj use themselves.
    const auto packed = packed_kv_b(w, prefix);
    if (!packed) {
        prepare_mla_weights(w, params.absorb_key[layer], params.absorb_value[layer], prefix);
    }
    const MlaHoistStatus hoist_status = !packed
        ? mla_hoist_status(w, prefix, *params.absorb_key[layer], *params.absorb_value[layer])
        : MlaHoistStatus{};
    const bool hoist = !packed && glm_decode_profile::exact_fp32() && hoist_status.enabled;
    const bool absorb_rows = hoist && hoist_status.absorb_bf16_rows;
    const auto q_a = linear(x, prefix + "q_a_proj");
    const auto& q_norm = w.get(prefix + "q_a_layernorm.weight");
    const auto& kv_norm = w.get(prefix + "kv_a_layernorm.weight");
    const auto lane = [](const Array& a, int r) { return row_slice(a, r, r + 1); };
    const auto q_resid = hoist ? mx::fast::rms_norm(q_a, q_norm, eps)
        : map_rows(q_a, [&](int, const Array& row) { return mx::fast::rms_norm(row, q_norm, eps); });
    const auto q = linear(q_resid, prefix + "q_b_proj");
    const auto kv_a = linear(x, prefix + "kv_a_proj_with_mqa");
    const auto pool_keys = linear(x, indexer + ".wk");
    const auto gate_t = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
    std::optional<Array> kv_all, gate_all, embedded_all;
    if (hoist) {
        kv_all = mx::fast::rms_norm(kv_a, kv_norm, eps);
        gate_all = lane_matmul(x, gate_t);
        if (absorb_rows) {
            if (auto fast = mla_absorb_bf16_rows(q, *params.absorb_key[layer], false)) {
                embedded_all = mx::expand_dims(std::move(*fast), 2);
            }
        }
        if (!embedded_all) {
            embedded_all = mx::matmul(mx::reshape(q, {width, heads, 1, q_dim}), *params.absorb_key[layer]);
        }
    }

    // Only sparse lanes consume these projections. Build them once on first use.
    std::optional<Array> index_q, index_weights;
    auto indices = [&](int r) {
        return [&, r] {
            if (!index_q) {
                index_q = linear(q_resid, indexer + ".wq_b");
                index_weights = linear(x, indexer + ".weights_proj");
            }
            return std::pair{
                mx::reshape(lane(*index_q, r), {1,index_heads,index_dim}),
                mla_index_weights(lane(*index_weights, r)),
            };
        };
    };
    if (caches.size() < count_widths) {
        batch_counts.mla_lanes[caches.size()] += caches.size();
    }
    if (!hoist) {
        auto out = map_rows(q, [&](int r, const Array& query) {
            auto kv = mx::fast::rms_norm(lane(kv_a, r), kv_norm, eps);
            auto head_query = mx::transpose(mx::reshape(query, {1,heads,q_dim}), {1,0,2});
            auto gate = mx::matmul(lane(x, r), gate_t);
            return advance_mla(w, params, layer, prefix, head_query, kv, lane(pool_keys, r), gate,
                               caches[r][layer], decode.defer_sparse(), 1, true, indices(r));
        });
        return linear(out, prefix + "o_proj");
    }
    std::vector<Array> latents_storage;
    latents_storage.reserve(width);
    std::vector<Cache*> pool_targets(width);
    std::vector<int> pasts(width);
    std::vector<int> sparse_lanes;
    sparse_lanes.reserve(width);
    for (int r = 0; r < width; ++r) {
        auto& cache = caches[r][layer];
        pasts[r] = cache.latent.size();
        cache.latent.append(lane(*kv_all, r));
        latents_storage.push_back(cache.latent.active());
        pool_targets[r] = &cache;
        if (pasts[r] >= pool_budget * pool_width) {
            sparse_lanes.push_back(r);
        }
    }
    const int sparse_count = static_cast<int>(sparse_lanes.size());
    append_pools_lanes(w, indexer, pool_keys, *gate_all, pool_targets, 1);

    Array attended_all = [&] {
        if (sparse_count == width && width >= 2 && width <= static_cast<int>(sparse_batch_max_lanes)) {
            std::array<const Array*, sparse_batch_max_lanes> latents{};
            std::array<Rows*, sparse_batch_max_lanes> pool_caches{};
            for (int r = 0; r < width; ++r) {
                latents[r] = &latents_storage[r];
                pool_caches[r] = &caches[r][layer].pools;
            }
            auto iq = mx::reshape(linear(q_resid, indexer + ".wq_b"),
                                  {width, index_heads, index_dim});
            auto iw = mla_index_weights(linear(x, indexer + ".weights_proj"));
            return attend_sparse_batch(
                mx::reshape(*embedded_all, {width, heads, rank}),
                std::span<const Array* const>(latents.data(), width),
                iq, iw,
                std::span<Rows* const>(pool_caches.data(), width),
                std::span<const int>(pasts.data(), width),
                1, decode.defer_sparse());
        }
        std::optional<Array> sparse_out;
        std::vector<int> sparse_slot(width, -1);
        if (sparse_subset_batch_enabled() && sparse_count >= 2 &&
            sparse_count <= static_cast<int>(sparse_batch_max_lanes)) {
            if (!index_q) {
                index_q = linear(q_resid, indexer + ".wq_b");
                index_weights = linear(x, indexer + ".weights_proj");
            }
            auto iq_all = mx::reshape(*index_q, {width, index_heads, index_dim});
            auto iw_all = mla_index_weights(*index_weights);
            auto q_all = mx::reshape(*embedded_all, {width, heads, rank});
            const bool contiguous = sparse_lanes.back() - sparse_lanes.front() + 1 == sparse_count;
            std::array<const Array*, sparse_batch_max_lanes> s_latents{};
            std::array<Rows*, sparse_batch_max_lanes> s_pools{};
            std::array<int, sparse_batch_max_lanes> s_pasts{};
            for (int si = 0; si < sparse_count; ++si) {
                const int r = sparse_lanes[si];
                sparse_slot[r] = si;
                s_latents[si] = &latents_storage[r];
                s_pools[si] = &caches[r][layer].pools;
                s_pasts[si] = pasts[r];
            }
            if (contiguous) {
                const int r0 = sparse_lanes.front();
                const int r1 = r0 + sparse_count;
                sparse_out = attend_sparse_batch(
                    mx::slice(q_all, {r0, 0, 0}, {r1, heads, rank}),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::slice(iq_all, {r0, 0, 0}, {r1, index_heads, index_dim}),
                    row_slice(iw_all, r0, r1),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    1, decode.defer_sparse());
            } else {
                std::vector<Array> sq_parts, siq_parts, siw_parts;
                sq_parts.reserve(sparse_count);
                siq_parts.reserve(sparse_count);
                siw_parts.reserve(sparse_count);
                for (int si = 0; si < sparse_count; ++si) {
                    const int r = sparse_lanes[si];
                    sq_parts.push_back(mx::slice(q_all, {r, 0, 0}, {r + 1, heads, rank}));
                    siq_parts.push_back(
                        mx::slice(iq_all, {r, 0, 0}, {r + 1, index_heads, index_dim}));
                    siw_parts.push_back(row_slice(iw_all, r, r + 1));
                }
                sparse_out = attend_sparse_batch(
                    mx::concatenate(std::move(sq_parts), 0),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::concatenate(std::move(siq_parts), 0),
                    mx::concatenate(std::move(siw_parts), 0),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    1, decode.defer_sparse());
            }
            ++mla_mixed_sparse_batch_calls;
        }
        std::vector<Array> attended;
        attended.reserve(width);
        for (int r = 0; r < width; ++r) {
            if (sparse_slot[r] >= 0) {
                const int si = sparse_slot[r];
                attended.push_back(mx::slice(*sparse_out, {si, 0, 0}, {si + 1, heads, rank}));
                continue;
            }
            const int past = pasts[r];
            if (past + 1 <= 2048) {
                auto emb = mx::slice(*embedded_all, {r, 0, 0, 0}, {r + 1, heads, 1, rank});
                auto kv = mx::reshape(latents_storage[r], {1, 1, past + 1, rank});
                attended.push_back(mx::squeeze(mx::fast::scaled_dot_product_attention(
                    emb, kv, kv, 0.0625f, -1, ""), 2));
                continue;
            }
            auto [iq_lane, iw_lane] = indices(r)();
            auto q_lane = mx::reshape(
                mx::slice(*embedded_all, {r, 0, 0, 0}, {r + 1, heads, 1, rank}),
                {1, heads, rank});
            attended.push_back(attend_sparse(
                q_lane, latents_storage[r], iq_lane, iw_lane, caches[r][layer].pools, past,
                decode.defer_sparse(), 1, true));
        }
        return mx::concatenate(std::move(attended), 0);
    }();
    auto projected = [&] {
        if (absorb_rows) {
            if (auto fast = mla_absorb_bf16_rows(attended_all, *params.absorb_value[layer], true)) {
                return std::move(*fast);
            }
        }
        return mx::reshape(
            mx::matmul(mx::expand_dims(attended_all, 2),
                       mx::swapaxes(*params.absorb_value[layer], -1, -2)),
            {width, heads * q_dim});
    }();
    if (width >= 0 && width < static_cast<int>(count_widths)) {
        ++mla_hoisted_layers[width];
    }
    return linear(projected, prefix + "o_proj");
}

inline Array batch_shared_expert(const Weights& w, const std::string& name, const Array& x) {
    const auto prefix = name + ".shared_experts.";
    auto linear = [&](const Array& value, const char* suffix) {
        return batch_linear(w, prefix + suffix, value, ProjectionFamily::shared_expert);
    };
    auto gate = linear(x, "gate_proj");
    auto up = linear(x, "up_proj");
    return linear(swiglu(gate, up), "down_proj");
}

inline Array batch_moe(const Weights& w, const std::string& name, const Array& x,
                       BatchCaches caches, int layer, const glm_schedule::Decode& decode) {
    const int width = static_cast<int>(caches.size());
    const bool batched = mx::default_device() == mx::Device::gpu &&
        glm_decode_moe::batched_enabled(width) &&
        decode.fused_moe() && x.dtype() == mx::bfloat16;
    auto& state = caches.front()[layer].decode_moe;
    const glm_decode_moe::Plan* bound = nullptr;
    if (batched) {
        if (const auto& plan = state.plans.get(precision::current().effective(),
                                               [&] { return glm_decode_moe::make_plan(w, name); })) {
            bound = &*plan;
        }
    }
    const bool fuse_shared = bound && bound->fuses_shared(
        glm_decode_moe::batch_shared_enabled(width) && !w.has_fast_mlp(name + ".shared_experts"));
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
    // The kernels select routes inside the gate/up grid when they can.
    const glm_decode_moe::V2Status* v2 = bound ? moe_decode_v2(w, name, *bound, width, decode) : nullptr;
    const bool track_moe_width =
        width >= 0 && width < static_cast<int>(glm_decode_moe::counts.batched_layers.size());
    if (v2) {
        auto result = moe_decode_v2_apply(w, name, x, layer, *bound, *v2, fuse_shared, std::nullopt);
        if (track_moe_width) {
            ++glm_decode_moe::counts.batched_layers[width];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_layers[width];
            }
        }
        return fuse_shared ? result : separate(result);
    }
    auto selection = decode_router(w, name, x, layer);
    auto singleton = [&](bool count = true) {
        if (count && width >= 0 && width < static_cast<int>(count_widths)) {
            batch_counts.routed_singleton_layers[width] += width;
        }
        return map_rows(x, [&](int lane, const Array& row) {
            std::optional<glm_router::Selection> selected;
            if (selection) {
                selected.emplace(glm_router::Selection{
                    row_slice(selection->ids, lane, lane + 1),
                    row_slice(selection->weights, lane, lane + 1),
                });
            }
            return moe(w, name, row, layer, false, caches[lane][layer].decode_moe,
                       &decode, true, std::move(selected));
        });
    };
    if (!bound) {
        return separate(singleton());
    }
    if (!selection) {
        const auto& gate = w.get(name + ".gate.weight");
        const auto& bias = w.get(name + ".gate.e_score_correction_bias");
        const auto inputs = mx::split(x, x.shape(0), 0);
        std::vector<Array> ids, weights;
        ids.reserve(width);
        weights.reserve(width);
        for (const auto& row : inputs) {
            auto selected = glm_router::stock(row, gate, bias).selected;
            ids.push_back(std::move(selected.ids));
            weights.push_back(std::move(selected.weights));
        }
        selection.emplace(glm_router::Selection{
            mx::concatenate(std::move(ids), 0), mx::concatenate(std::move(weights), 0),
        });
    }
    auto activated = glm_decode_moe::activate(*bound, x, selection->ids, fuse_shared);
    auto result = glm_decode_moe::combine(*bound, activated, selection->ids,
                                           selection->weights, fuse_shared);
    if (track_moe_width) {
        ++glm_decode_moe::counts.batched_layers[width];
        if (fuse_shared) {
            ++glm_decode_moe::counts.shared_layers[width];
        }
    }
    if (decode.verify_moe()) {
        const auto routed = singleton(false);
        const auto reference = fuse_shared ? separate(routed) : routed;
        if (!glm_g6::same_bits(result, reference)) {
            throw std::runtime_error("GLM batched experts differ from the separate expert path");
        }
        if (track_moe_width) {
            ++glm_decode_moe::counts.batched_verified[width];
            if (fuse_shared) {
                ++glm_decode_moe::counts.shared_verified[width];
            }
        }
    }
    return fuse_shared ? result : separate(result);
}

inline Array batch_decode(Weights& w, Parameters& params, BatchCaches caches,
                          const Array& embedded, glm_schedule::Decode& decode,
                          std::optional<Array>* raw_out = nullptr) {
    const auto width = caches.size();
    if (width < 2 || width > max_batch_lanes || embedded.ndim() != 2 ||
        embedded.shape(0) != static_cast<int>(width) || embedded.shape(1) != hidden ||
        embedded.dtype() != mx::bfloat16 || mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("GLM batch decode needs 2 to 8 BF16 lanes on GPU");
    }
    for (std::size_t lane = 0; lane < width; ++lane) {
        if (caches[lane].size() != layers ||
            std::any_of(caches.begin(), caches.begin() + lane, [&](auto previous) {
                return previous.data() == caches[lane].data();
            })) {
            throw std::invalid_argument("GLM batch decode needs distinct lane caches");
        }
    }
    if (std::any_of(params.experts_ready.begin() + 3, params.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::invalid_argument("GLM batch decode requires prefilled lanes");
    }

    Hidden state{mx::broadcast_to(mx::expand_dims(embedded, 1), {static_cast<int>(width),streams,hidden})};
    const auto site = [&](const std::string& prefix, const Array& norm_weight, auto&& branch) {
        if (hc_decode_v2(w, prefix, state, norm_weight, &decode)) {
            hyper_decode(w, prefix, state, norm_weight, &decode, branch);
        } else {
            state.x = batch_hyper(w, prefix, state.value(), norm_weight, decode, branch);
        }
    };
    auto& roots = decode.roots();
    roots.reserve(width * layers * 4 + 2);
    for (int layer = 0; layer < layers; ++layer) {
        const auto prefix = layer_name(layer);
        site(prefix + ".hc_attn_", w.get(prefix + ".input_layernorm.weight"),
            [&](const Array& input) {
                return sparse(layer)
                    ? batch_mla(w, params, layer, input, caches, decode)
                    : batch_kda(w, params, layer, input, caches, decode);
            });
        site(prefix + ".hc_ffn_", w.get(prefix + ".post_attention_layernorm.weight"),
            [&](const Array& input) {
                if (layer < 3) {
                    const auto name = prefix + ".mlp.";
                    auto linear = [&](const Array& value, const std::string& suffix) {
                        return batch_linear(w, name + suffix, value, ProjectionFamily::dense);
                    };
                    auto gate = linear(input, "gate_proj");
                    auto up = linear(input, "up_proj");
                    return linear(swiglu(gate, up), "down_proj");
                }
                return batch_moe(w, prefix + ".mlp", input, caches, layer, decode);
            });

        decode.start_layer(layer, layers);
        if (!decode.grouped()) {
            roots.push_back(state.handle());
        }
        const auto before = roots.size();
        for (const auto& cache : caches) {
            retain_cache(cache[layer], roots, &decode);
        }
        glm_schedule::counts.cache_roots += roots.size() - before;
        if (decode.grouped()) {
            decode.submit(layer + 1, layers, state.handle());
        } else {
            mx::eval(roots);
            decode.check_cache(roots, before, roots.size());
            roots.clear();
            ++glm_schedule::counts.layer_sync;
        }
    }
    auto normalized = batch_readout(state.value(), w.get(std::string(trunk) + "norm.weight"), raw_out);
    return batch_linear(w, "lm_head", normalized, ProjectionFamily::head);
}

} // namespace vf::glm53
