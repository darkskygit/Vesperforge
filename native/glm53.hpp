#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "glm_decode_moe.hpp"
#include "glm_prefill_moe.hpp"
#include "glm_prefill_phases.hpp"
#include "glm_g6.hpp"
#include "glm_hc_decode.hpp"
#include "glm_hc_mix.hpp"
#include "glm_kda_decode.hpp"
#include "glm_hc_prefill.hpp"
#include "glm_kda_prefill.hpp"
#include "glm_mla_decode_sdpa.hpp"
#include "glm_mla_prefill.hpp"
#include "glm_schedule.hpp"
#include "glm_mla_proj.hpp"
#include "glm_router.hpp"
#include "kv_capacity.hpp"
#include "precision.hpp"
#include "row_contiguous.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <set>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::glm53 {

inline constexpr int hidden = 4096;
inline constexpr int streams = 4;
inline constexpr int vocabulary = 154880;
inline constexpr int layers = 45;
inline constexpr int routed = 288;
inline constexpr int active_experts = 8;
inline constexpr int heads = 64;
inline constexpr int kda_dim = 128;
inline constexpr int q_dim = 256;
inline constexpr int rank = 512;
inline constexpr int index_heads = 32;
inline constexpr int index_dim = 128;
inline constexpr int pool_width = 4;
inline constexpr int pool_budget = 512;
inline constexpr float eps = 1e-5f;

inline constexpr auto trunk = "model.language_model.";
inline std::string layer_name(int layer) {
    return std::string(trunk) + "layers." + std::to_string(layer);
}
inline bool sparse(int layer) { return layer % 4 == 3; }

// Set VESPERFORGE_GLM_FUSED_KV_GROW=0 to disable fusion and per-layer release.
// Mode 1 forces fused append where supported and evaluates each replacement.
// Auto (-1) evaluates the copied prefix on each replacement, then appends new rows lazily.
inline std::atomic<uint64_t> rows_grow_fused_hits{0};
inline std::atomic<uint64_t> rows_slab_retire_flushes{0};

inline void flush_retired_rows_slabs() {
    mx::synchronize();
    mx::clear_cache();
    rows_slab_retire_flushes.fetch_add(1, std::memory_order_relaxed);
}

inline void retire_grown_rows_slabs(std::vector<Array>& release_slabs, bool retired_slab) {
    bool flush = retired_slab;
    if (!release_slabs.empty()) {
        mx::eval(release_slabs);
        release_slabs.clear();
        flush = true;
    }
    if (flush) {
        flush_retired_rows_slabs();
    }
}

inline int fused_kv_grow_mode() {
    const char* flag = std::getenv("VESPERFORGE_GLM_FUSED_KV_GROW");
    if (!flag || flag[0] == '\0') {
        return -1;
    }
    if (flag[0] == '0' && flag[1] == '\0') {
        return 0;
    }
    if (flag[0] == '1' && flag[1] == '\0') {
        return 1;
    }
    return -1;
}

inline bool fused_kv_grow_active(int capacity) {
    const int mode = fused_kv_grow_mode();
    if (mode == 0) {
        return false;
    }
    if (mode == 1) {
        return true;
    }
    return capacity >= 262144;
}

inline const auto& rows_grow_append_kernel() {
    // Keep the grid axes separate and use 64-bit offsets for the output address.
    // Use integer loads and stores to preserve NaN payloads and signed zero.
    static const auto kernel = vf::metal_kernel(
            "vf_glm_rows_grow_append", {"old_rows", "rows", "params"}, {"out"}, R"(
            const uint2 p = thread_position_in_grid.xy;
            const uint col = p.x * (Wide ? 4 : 1), row = p.y;
            const uint past = params[0], end = params[1];
            const uint capacity = params[2], dim = params[3];
            if (row >= capacity || col >= dim) return;
            const device Bits* src = nullptr;
            long stride = 1;
            if (row < past && params[4]) {
                stride = old_rows_strides[1];
                const long i = long(row) * old_rows_strides[0] + long(col) * stride;
                src = reinterpret_cast<device const Bits*>(old_rows) + i;
            } else if (row >= past && row < end) {
                stride = rows_strides[1];
                const long i = long(row - past) * rows_strides[0] + long(col) * stride;
                src = reinterpret_cast<device const Bits*>(rows) + i;
            }
            const size_t i = size_t(row) * size_t(dim) + col;
            device Bits* dst = reinterpret_cast<device Bits*>(out) + i;
            if constexpr (Wide) {
                using Pack = packed_vec<Bits, 4>;
                Pack bits = Pack(vec<Bits, 4>(0));
                if (src) {
                    if (stride == 1) bits = *reinterpret_cast<device const Pack*>(src);
                    else for (int j = 0; j < 4; ++j) bits[j] = src[j * stride];
                }
                *reinterpret_cast<device Pack*>(dst) = bits;
            } else {
                *dst = src ? *src : Bits(0);
            }
        )", "", false);
    return kernel;
}

// Copy the active prefix and new rows, and zero the unused tail in one pass.
inline Array rows_grow_append(const std::optional<Array>& old, const Array& rows, int past,
                              int capacity) {
    const int add = rows.shape(0), dim = rows.shape(1);
    const mx::Shape shape{capacity, dim};
    const auto dtype = rows.dtype();
    if (fused_kv_grow_active(capacity) && mx::default_device() == mx::Device::gpu &&
        rows.size() >= 8 && (!old || (old->size() >= 8 && old->dtype() == dtype)) &&
        (rows.itemsize() == 2 || rows.itemsize() == 4)) {
        rows_grow_fused_hits.fetch_add(1, std::memory_order_relaxed);
        const bool wide = dim % 4 == 0;
        const int columns = wide ? dim / 4 : dim;
        const std::array<int32_t, 8> meta{past, past + add, capacity, dim, old.has_value() ? 1 : 0,
                                          0, 0, 0};
        const auto params = Array(meta.data(), {8}, mx::int32);
        return rows_grow_append_kernel()({old ? *old : rows, rows, params}, {shape}, {dtype}, {columns, capacity, 1},
                      {std::min(columns, 128), std::min(capacity, 2), 1},
                      {{"Bits", rows.itemsize() == 2 ? mx::uint16 : mx::uint32}, {"Wide", wide}},
                      std::nullopt, false, {})[0];
    }

    auto next = mx::zeros(shape, dtype);
    if (old && past > 0) {
        auto prefix = mx::slice(*old, {0, 0}, {past, dim});
        next = mx::slice_update(next, prefix, {0, 0}, prefix.shape());
    }
    return mx::slice_update(next, rows, {past, 0}, {past + add, dim});
}

// Copy only live rows so evaluating the replacement does not evaluate the incoming rows.
inline Array rows_grow_prefix(const Array& old, int past, int capacity, int mode_override = -2) {
    const int mode = mode_override == -2 ? fused_kv_grow_mode() : mode_override;
    const int dim = old.shape(1);
    const mx::Shape shape{capacity, dim};
    const auto dtype = old.dtype();
    if (mode != 0 && mx::default_device() == mx::Device::gpu && old.size() >= 8 &&
        (old.itemsize() == 2 || old.itemsize() == 4)) {
        rows_grow_fused_hits.fetch_add(1, std::memory_order_relaxed);
        const bool wide = dim % 4 == 0;
        const int columns = wide ? dim / 4 : dim;
        const std::array<int32_t, 8> meta{past, past, capacity, dim, 1, 0, 0, 0};
        const auto params = Array(meta.data(), {8}, mx::int32);
        return rows_grow_append_kernel()({old, old, params}, {shape}, {dtype}, {columns, capacity, 1},
                      {std::min(columns, 128), std::min(capacity, 2), 1},
                      {{"Bits", old.itemsize() == 2 ? mx::uint16 : mx::uint32}, {"Wide", wide}},
                      std::nullopt, false, {})[0];
    }

    auto next = mx::zeros(shape, dtype);
    if (past > 0) {
        auto prefix = mx::slice(old, {0, 0}, {past, dim});
        next = mx::slice_update(next, prefix, {0, 0}, prefix.shape());
    }
    return next;
}

class Rows {
public:
    explicit Rows(int max_capacity = 0) : max_capacity(max_capacity) {}

    int size() const { return length; }

    void set_max_capacity(int capacity) { max_capacity = capacity; }

    void append(const Array& input, std::vector<Array>* release_slabs = nullptr,
                bool* retired_slab = nullptr) {
        const auto rows = promoted ? mx::astype(input, mx::float32) : input;
        const int end = length + rows.shape(0);
        const int old_cap = data ? static_cast<int>(data->shape(0)) : 0;
        if (!data || old_cap < end) {
            const int cap = kv_capacity(end, max_capacity);
            const bool replacing = old_cap > 0 && cap > old_cap;
            const int mode = fused_kv_grow_mode();
            const bool eager = replacing && mode != 0;
            if (eager && mode == -1 && length == 0) {
                data.reset();
                if (retired_slab != nullptr) {
                    *retired_slab = true;
                } else {
                    flush_retired_rows_slabs();
                }
                data = rows_grow_append(std::nullopt, rows, 0, cap);
            } else if (eager && mode == -1 && data->dtype() == rows.dtype()) {
                Array grown = rows_grow_prefix(*data, length, cap, mode);
                data.reset();
                if (release_slabs != nullptr) {
                    release_slabs->push_back(grown);
                } else {
                    mx::eval(grown);
                    flush_retired_rows_slabs();
                }
                data = mx::slice_update(std::move(grown), rows, {length, 0}, {end, rows.shape(1)});
            } else {
                Array next = rows_grow_append(data, rows, length, cap);
                data = std::move(next);
                if (eager) {
                    if (release_slabs != nullptr) {
                        release_slabs->push_back(*data);
                    } else {
                        mx::eval(*data);
                        flush_retired_rows_slabs();
                    }
                }
            }
        } else {
            data = mx::slice_update(*data, rows, {length, 0}, {end, rows.shape(1)});
        }
        length = end;
    }

    Array active() const {
        return promoted ? mx::astype(stored(), mx::bfloat16) : stored();
    }

    Array float32_active(bool persist) {
        if (persist && data && data->dtype() == mx::bfloat16) {
            // Change the backing type once, without keeping a BF16 mirror.
            // Future writes convert only newly completed BF16 pool rows.
            const bool replacing = data->shape(0) > 0;
            Array promoted_buf = mx::astype(*data, mx::float32);
            data = std::move(promoted_buf);
            if (replacing && fused_kv_grow_mode() != 0) {
                mx::eval(*data);
                flush_retired_rows_slabs();
            }
            promoted = true;
        }
        return mx::astype(stored(), mx::float32);
    }

    bool retain(std::vector<Array>& values) const {
        if (!data) {
            return false;
        }
        values.push_back(*data);
        return true;
    }

    // Session rollback: lower the logical length only. Rows past it stay in the buffer and
    // are overwritten by the next append. The buffer object is never replaced or copied.
    void truncate(int rows) {
        if (rows < 0 || rows > length) {
            throw std::logic_error("GLM rows rollback beyond the current length");
        }
        length = rows;
    }

    const std::optional<Array>& storage() const { return data; }

    // Snapshot import: adopt a rebuilt buffer whose first `rows` rows are the logical rows.
    void assign(std::optional<Array> buffer, int rows, bool float32) {
        data = std::move(buffer);
        length = rows;
        promoted = float32;
    }

    int capacity() const {
        return data ? static_cast<int>(data->shape(0)) : 0;
    }

    bool float32_backing() const { return promoted; }

private:
    Array stored() const {
        return mx::slice(*data, {0, 0}, {length, data->shape(1)});
    }

    std::optional<Array> data;
    int length = 0;
    int max_capacity;
    bool promoted = false;
};

struct Cache {
    explicit Cache(int context = 0)
        : latent(context), pools(context / pool_width + (context % pool_width != 0)) {}

    void set_context_limit(int context) {
        latent.set_max_capacity(context);
        pools.set_max_capacity(context / pool_width + (context % pool_width != 0));
    }

    std::optional<Array> conv, recurrent;
    Rows latent, pools;
    std::optional<Array> keys_tail, gate_tail;
    glm_decode_moe::State decode_moe;
};

struct Parameters {
    uint64_t generation = next_weights_generation();
    std::array<std::optional<Array>, layers> conv, absorb_key, absorb_value;
    std::array<std::optional<Array>, layers> kda_pair_constants;
    std::array<bool, layers> experts_ready{};
    bool sort_prefill = false;
    bool own_conv_tail = false;
    bool verify_conv_tail = false;
    int sparse_prefill_tiles = 1;
    bool kda_prefill_prework = false;
    bool pair_prefill_layers = false;
};

struct ConvTailCounts {
    uint64_t copies = 0;
    uint64_t checked = 0;
    uint64_t copied_bytes = 0;
    uint64_t verified_backing_bytes = 0;
};

inline thread_local ConvTailCounts conv_tail_counts;

struct MoeCounts {
    uint64_t sorted_layers = 0;
    uint64_t sorted_routes = 0;
};

inline thread_local MoeCounts moe_counts;

struct SparsePrefillCounts {
    uint64_t groups = 0;
    uint64_t tiles = 0;
    uint64_t max_pending = 0;
};
inline thread_local SparsePrefillCounts sparse_prefill_counts;
inline thread_local std::array<uint64_t,2> kda_prefill_counts{};

inline Array row_slice(const Array& x, int start, int end) {
    return mx::slice(x, {start, 0}, {end, x.shape(1)});
}
inline Array columns(const Array& x, int start, int end) {
    return mx::slice(x, {0, start}, {x.shape(0), end});
}
inline Array fp32(const Array& x) { return mx::astype(x, mx::float32); }

// Named TLS cache of FP32 copies of small decode weights (hyper-connection scale/base),
// converted once per tensor instead of adding an astype node at every site of every token.
// The entry holds the source array so its id stays unique while cached, and
// purge_tls_caches() clears it when unloading a model.
inline std::unordered_map<std::uintptr_t, std::pair<Array, Array>>& fp32_weight_cache() {
    static thread_local std::unordered_map<std::uintptr_t, std::pair<Array, Array>> cache;
    return cache;
}

inline std::array<std::optional<bool>, 32>& select_decode_qualified_cache() {
    static thread_local std::array<std::optional<bool>, 32> qualified;
    return qualified;
}

inline std::array<std::optional<bool>, 8>& select_decode_batch_qualified_cache() {
    static thread_local std::array<std::optional<bool>, 8> qualified;
    return qualified;
}

inline std::array<std::optional<bool>, 2>& absorb_bf16_rows_qualified_cache() {
    static thread_local std::array<std::optional<bool>, 2> qualified;
    return qualified;
}

inline bool& prewarm_decode_done() {
    static thread_local bool done = false;
    return done;
}

inline void purge_tls_caches() {
    fp32_weight_cache().clear();
    select_decode_qualified_cache().fill(std::nullopt);
    select_decode_batch_qualified_cache().fill(std::nullopt);
    absorb_bf16_rows_qualified_cache().fill(std::nullopt);
    prewarm_decode_done() = false;
}

inline const Array& fp32_weight(const Array& x) {
    if (x.dtype() == mx::float32) {
        return x;
    }
    auto& cache = fp32_weight_cache();
    auto it = cache.find(x.id());
    if (it == cache.end()) {
        it = cache.emplace(x.id(), std::pair{x, fp32(x)}).first;
    }
    return it->second.second;
}

inline std::array<Array, 3> mixing(const Array& mixes, const Array& scale, const Array& base) {
    // One thread handles the 4 by 4 Sinkhorn matrix of one token.
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_sinkhorn", {"mixes", "scale", "base"}, {"pre", "post", "comb"},
        R"metal(
        const uint row = thread_position_in_grid.x;
        if (row >= mixes_shape[0]) return;
        const uint offset = row * 24;
        float values[4][4];
        for (uint i = 0; i < 4; ++i) {
            pre[row * 4 + i] = 1.f / (1.f + exp(-(mixes[offset + i] * scale[0] + base[i]))) + 1e-6f;
            post[row * 4 + i] = 2.f / (1.f + exp(-(mixes[offset + 4 + i] * scale[1] + base[4 + i])));
            float maximum = -1.0e30f;
            for (uint j = 0; j < 4; ++j) {
                const uint at = 8 + i * 4 + j;
                values[i][j] = mixes[offset + at] * scale[2] + base[at];
                maximum = max(maximum, values[i][j]);
            }
            float sum = 0.f;
            for (uint j = 0; j < 4; ++j) {
                values[i][j] = exp(values[i][j] - maximum);
                sum += values[i][j];
            }
            for (uint j = 0; j < 4; ++j) {
                values[i][j] = values[i][j] / sum + 1e-6f;
            }
        }
        for (uint step = 0; step < 20; ++step) {
            for (uint j = 0; j < 4; ++j) {
                float sum = 1e-6f;
                for (uint i = 0; i < 4; ++i) sum += values[i][j];
                for (uint i = 0; i < 4; ++i) values[i][j] /= sum;
            }
            if (step + 1 == 20) break;
            for (uint i = 0; i < 4; ++i) {
                float sum = 1e-6f;
                for (uint j = 0; j < 4; ++j) sum += values[i][j];
                for (uint j = 0; j < 4; ++j) values[i][j] /= sum;
            }
        }
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j)
                comb[row * 16 + i * 4 + j] = values[i][j];
        )metal");
    const int rows = mixes.shape(0);
    auto out = kernel({mixes, scale, base}, {{rows,4},{rows,4},{rows,4,4}},
                      {mx::float32,mx::float32,mx::float32}, {rows,1,1},
                      {std::min(rows, 64),1,1}, {}, std::nullopt, false, {});
    return {out[0], out[1], out[2]};
}

struct HyperInput {
    Array residual;
    Array pre;
    Array post;
    Array comb;
    Array branch;
    mx::Dtype dtype;
    bool fused;
};

inline Array collapse(const Array& pre, const Array& residual, mx::Dtype dtype) {
    return mx::astype(mx::sum(mx::expand_dims(pre, -1) * residual, 1), dtype);
}

inline HyperInput prepare_hyper(const Weights& w, const std::string& prefix,
                                 const Array& residual, const Array& norm_weight,
                                 const glm_schedule::Decode* decode,
                                 const Array* shared_scores = nullptr) {
    const int rows = residual.shape(0);
    const bool fused = decode && decode->fused_hc() && rows == 1 &&
        residual.dtype() == mx::bfloat16 && norm_weight.dtype() == residual.dtype();
    auto fp = fp32(residual);
    const auto scores = [&] {
        if (shared_scores) {
            return *shared_scores;
        }
        const auto& fn = w.get(prefix + "fn");
        if (decode && rows == 1 && glm_hc_mix::enabled() &&
            glm_hc_mix::supports_residual(residual) && glm_hc_mix::supports_weight(fn)) {
            return glm_hc_mix::project(residual, fn, eps);
        }
        auto flat = mx::reshape(fp, {rows, streams * hidden});
        auto normalized = mx::fast::rms_norm(flat, std::nullopt, eps);
        return mx::matmul(normalized, mx::transpose(fp32(fn)));
    }();
    auto [pre, post, comb] = mixing(scores, fp32_weight(w.get(prefix + "scale")),
                                    fp32_weight(w.get(prefix + "base")));
    auto mixed = fused ? glm_g6::hc_collapse(pre, fp, residual.dtype())
                       : collapse(pre, fp, residual.dtype());
    return {fp, pre, post, comb, mx::fast::rms_norm(mixed, norm_weight, eps), residual.dtype(), fused};
}

inline Array finish_hyper(const HyperInput& input, const Array& out, const Array& norm_weight,
                          const glm_schedule::Decode* decode) {
    auto carried = mx::matmul(mx::swapaxes(input.comb, -1, -2), input.residual);
    auto stock_write = [&] {
        auto injected = mx::expand_dims(input.post, -1) * mx::expand_dims(fp32(out), 1);
        return mx::astype(carried + injected, out.dtype());
    };
    if (!input.fused || out.dtype() != input.dtype) {
        return stock_write();
    }
    auto result = glm_g6::hc_write(carried, out, input.post);
    ++glm_g6::counts[glm_g6::hc_calls];
    if (decode->verify_g6()) {
        ++glm_g6::counts[glm_g6::hc_checks];
        auto stock_input = mx::fast::rms_norm(collapse(input.pre, input.residual, input.dtype),
                                             norm_weight, eps);
        glm_g6::counts[glm_g6::hc_pre_diff] += !glm_g6::same_bits(input.branch, stock_input);
        glm_g6::counts[glm_g6::hc_post_diff] += !glm_g6::same_bits(result, stock_write());
    }
    return result;
}

// Prefill rows >= 64: every component that passed glm_hc_prefill's bit-exact
// probe runs fused; the others keep the stock operators above.
inline HyperInput hyper_prefill_input(const Weights& w, const std::string& prefix,
                                      const Array& residual, const Array& norm_weight,
                                      const glm_hc_prefill::Status& on) {
    const int rows = residual.shape(0);
    const auto& fn = w.get(prefix + "fn");
    ++glm_hc_prefill::counts.calls;
    glm_hc_prefill::counts.rows += rows;
    std::optional<Array> scores;
    if (on.stock_tree) {
        scores = glm_hc_prefill::prefill_scores(residual, fn, eps);
    } else if (on.normalize) {
        scores = mx::matmul(glm_hc_prefill::normalize(residual, eps), mx::transpose(fp32(fn)));
    } else if (on.collapse) {
        auto flat = mx::reshape(fp32(residual), {rows, streams * hidden});
        scores = mx::matmul(mx::fast::rms_norm(flat, std::nullopt, eps), mx::transpose(fp32(fn)));
    }
    if (on.collapse) {
        auto pre = glm_hc_prefill::collapse(*scores, residual, fp32(w.get(prefix + "scale")),
                                            fp32(w.get(prefix + "base")), norm_weight, eps,
                                            on.collapse_order);
        // The FP32 residual stays an unevaluated node unless the stock write needs it.
        return HyperInput{fp32(residual), pre.pre, pre.post, pre.comb, pre.branch,
                          residual.dtype(), false};
    }
    return prepare_hyper(w, prefix, residual, norm_weight, nullptr, scores ? &*scores : nullptr);
}

inline bool hyper_prefill_expands(const glm_hc_prefill::Status& on, const Array& residual,
                                  const Array& out) {
    return on.expand && out.dtype() == residual.dtype() &&
        out.shape() == mx::Shape{residual.shape(0), hidden};
}

template<class Branch>
Array hyper_prefill(const Weights& w, const std::string& prefix, const Array& residual,
                    const Array& norm_weight, const glm_hc_prefill::Status& on, Branch&& branch) {
    auto input = hyper_prefill_input(w, prefix, residual, norm_weight, on);
    auto out = branch(input.branch);
    if (hyper_prefill_expands(on, residual, out)) {
        return glm_hc_prefill::expand(residual, out, input.post, input.comb, on.expand_mode);
    }
    return finish_hyper(input, out, norm_weight, nullptr);
}

// nullptr unless the prefill HC kernels serve this residual.
inline const glm_hc_prefill::Status* hyper_prefill_status(const Weights& w, const std::string& prefix,
                                                          const Array& residual,
                                                          const Array& norm_weight) {
    if (!glm_hc_prefill::eligible(residual, norm_weight)) {
        return nullptr;
    }
    const uint64_t gen = precision::current().model_generation
        ? precision::current().model_generation
        : w.generation;
    const auto& on = glm_hc_prefill::status(
        w.get(prefix + "fn"), w.get(prefix + "scale"), w.get(prefix + "base"), norm_weight, eps,
        [&](const Array& x) { return prepare_hyper(w, prefix, x, norm_weight, nullptr); },
        [&](const HyperInput& input, const Array& out) {
            return finish_hyper(input, out, norm_weight, nullptr);
        },
        gen);
    return on.any() ? &on : nullptr;
}

template<class Branch>
Array hyper(const Weights& w, const std::string& prefix, const Array& residual,
            const Array& norm_weight, const glm_schedule::Decode* decode, Branch&& branch) {
    if (!decode) {
        if (const auto* on = hyper_prefill_status(w, prefix, residual, norm_weight)) {
            return hyper_prefill(w, prefix, residual, norm_weight, *on, branch);
        }
    }
    auto input = prepare_hyper(w, prefix, residual, norm_weight, decode);
    return finish_hyper(input, branch(input.branch), norm_weight, decode);
}

// Prefill hidden state between HC sites. When the chained HC kernel serves
// the next site, a site's write (expand) stays pending and that kernel
// performs it together with the next site's scores and collapse, so the
// [rows, 4, 4096] residual streams through DRAM once per site instead of
// three times. value() writes it out with the plain expand kernel.
struct PrefillHidden {
    struct Pending {
        Array residual;
        Array out;
        Array post;
        Array comb;
    };
    Array x;
    std::optional<Pending> pending{};

    const Array& value() {
        if (pending) {
            x = glm_hc_prefill::expand(pending->residual, pending->out, pending->post,
                                       pending->comb, glm_hc_prefill::status_slot().expand_mode);
            pending.reset();
        }
        return x;
    }

    void roots(std::vector<Array>& out) const {
        if (pending) {
            out.insert(out.end(), {pending->residual, pending->out, pending->post, pending->comb});
        } else {
            out.push_back(x);
        }
    }

    Array last_row() const {
        const auto slice_last = [](const Array& a) {
            mx::Shape start(a.ndim(), 0);
            start[0] = a.shape(0) - 1;
            return mx::slice(a, start, a.shape());
        };
        if (!pending) return slice_last(x);
        const auto& p = *pending;
        // Keep the post input in device storage. The expansion reads one row.
        auto post = mx::concatenate({slice_last(p.post), mx::zeros({1, streams}, p.post.dtype())}, 0);
        return glm_hc_prefill::expand(slice_last(p.residual), slice_last(p.out), post,
            slice_last(p.comb), glm_hc_prefill::status_slot().expand_mode);
    }
};

template<class Branch>
void hyper_prefill_carry(const Weights& w, const std::string& prefix, PrefillHidden& carry,
                         const Array& norm_weight, Branch&& branch) {
    if (carry.pending) {
        const auto& p = *carry.pending;
        const int rows = p.residual.shape(0);
        const auto& fn = w.get(prefix + "fn");
        const auto& scale = w.get(prefix + "scale");
        const auto& base = w.get(prefix + "base");
        const auto partitions = glm_hc_prefill::chain_partitions(rows);
        if (partitions && glm_hc_prefill::eligible(p.residual, norm_weight) &&
            glm_hc_prefill::weights_supported(fn, scale, base)) {
            const auto& on = glm_hc_prefill::status_slot();
            ++glm_hc_prefill::counts.calls;
            glm_hc_prefill::counts.rows += rows;
            auto site = glm_hc_prefill::chain(p.residual, p.out, p.post, p.comb, fn, fp32(scale),
                                              fp32(base), norm_weight, eps, *partitions,
                                              on.expand_mode, on.collapse_order);
            auto out = branch(site.pre.branch);
            if (hyper_prefill_expands(on, site.residual, out)) {
                carry.pending = PrefillHidden::Pending{std::move(site.residual), std::move(out),
                                                       std::move(site.pre.post),
                                                       std::move(site.pre.comb)};
                return;
            }
            carry.pending.reset();
            carry.x = finish_hyper(HyperInput{fp32(site.residual), site.pre.pre, site.pre.post,
                                              site.pre.comb, site.pre.branch,
                                              site.residual.dtype(), false},
                                   out, norm_weight, nullptr);
            return;
        }
    }
    const Array residual = carry.value();
    if (const auto* on = hyper_prefill_status(w, prefix, residual, norm_weight)) {
        auto input = hyper_prefill_input(w, prefix, residual, norm_weight, *on);
        auto out = branch(input.branch);
        if (hyper_prefill_expands(*on, residual, out)) {
            if (glm_hc_prefill::chain_partitions(residual.shape(0))) {
                carry.pending = PrefillHidden::Pending{residual, std::move(out),
                                                       std::move(input.post),
                                                       std::move(input.comb)};
                return;
            }
            carry.x = glm_hc_prefill::expand(residual, out, input.post, input.comb, on->expand_mode);
            return;
        }
        carry.x = finish_hyper(input, out, norm_weight, nullptr);
        return;
    }
    auto input = prepare_hyper(w, prefix, residual, norm_weight, nullptr);
    carry.x = finish_hyper(input, branch(input.branch), norm_weight, nullptr);
}

// Decode hidden state between hyper-connection sites. With the HC path the
// last site's write stays pending until the next site folds it into its mix.
struct Hidden {
    Array x;
    std::optional<glm_hc_decode::Pending> pending{};
    const glm_hc_decode::Status* status = nullptr;

    // The materialized [rows, 4, 4096] hidden state.
    const Array& value() {
        if (pending) {
            x = glm_hc_decode::flush(*pending, *status);
            pending.reset();
        }
        return x;
    }

    // An array whose evaluation completes every site so far.
    const Array& handle() const { return pending ? pending->y : x; }
};

// The decode HC status for this site, or null for the stock path. Stock decode
// fuses hyper connections one lane row at a time, so `rows` counts independent lanes.
inline const glm_hc_decode::Status* hc_decode_v2(const Weights& w, const std::string& prefix,
                                                 const Hidden& carry, const Array& norm_weight,
                                                 const glm_schedule::Decode* decode) {
    const auto& residual = carry.pending ? carry.pending->residual : carry.x;
    const int rows = residual.ndim() == 3 ? residual.shape(0) : 0;
    if (!decode || !decode->fused_hc() || decode->verify_g6() ||
        mx::default_device() != mx::Device::gpu ||
        !glm_decode_profile::allows(glm_decode_profile::hc_v2_widths(), rows)) {
        return nullptr;
    }
    const auto& fn = w.get(prefix + "fn");
    const auto& scale = w.get(prefix + "scale");
    const auto& base = w.get(prefix + "base");
    if (!glm_hc_decode::supports(residual, fn, scale, base, norm_weight)) {
        return nullptr;
    }
    const glm_hc_decode::Weights4 weights{fn, fp32_weight(scale), fp32_weight(base), norm_weight};
    const uint64_t gen = precision::current().model_generation
        ? precision::current().model_generation
        : w.generation;
    const auto& on = glm_hc_decode::status(weights, eps,
        [&](const Array& row) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return prepare_hyper(w, prefix, row, norm_weight, &stock);
        },
        [&](const HyperInput& input, const Array& out) {
            glm_schedule::Decode stock(32, 1);
            --glm_schedule::counts.decode_steps;
            return finish_hyper(input, out, norm_weight, &stock);
        },
        gen);
    return on.enabled ? &on : nullptr;
}

template<class Branch>
void hyper_decode(const Weights& w, const std::string& prefix, Hidden& carry,
                  const Array& norm_weight, const glm_schedule::Decode* decode, Branch&& branch) {
    if (const auto* on = hc_decode_v2(w, prefix, carry, norm_weight, decode)) {
        const glm_hc_decode::Weights4 weights{w.get(prefix + "fn"),
                                              fp32_weight(w.get(prefix + "scale")),
                                              fp32_weight(w.get(prefix + "base")), norm_weight};
        auto site = glm_hc_decode::pre(weights, carry.x,
                                       carry.pending ? &*carry.pending : nullptr, eps, *on);
        auto out = branch(site.branch);
        if (out.dtype() != site.residual.dtype() ||
            out.shape() != mx::Shape{site.residual.shape(0), hidden}) {
            throw std::logic_error("GLM decode branch returned an unexpected shape");
        }
        carry.pending = glm_hc_decode::Pending{std::move(out), std::move(site.residual),
                                                std::move(site.post), std::move(site.comb)};
        carry.status = on;
        return;
    }
    carry.x = hyper(w, prefix, carry.value(), norm_weight, decode, branch);
}

inline thread_local uint64_t clamped_swiglu_kernel_calls = 0;

inline Array clamped_swiglu_kernel(const Array& gate, const Array& up,
                                   mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_clamped_swiglu", {"gate", "up", "limit", "n"}, {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint base = gid * 4u;
        if (base + 4u <= uint(n)) {
            const vec<T, 4> g_in = *(const device vec<T, 4>*)(gate + base);
            const vec<T, 4> u_in = *(const device vec<T, 4>*)(up + base);
            vec<T, 4> res;
            const T hi = T(limit);
            const T lo = T(-limit);
            for (uint i = 0; i < 4; ++i) {
                const T g = g_in[i] < hi ? g_in[i] : hi;
                const T u = u_in[i] < lo ? lo : (u_in[i] > hi ? hi : u_in[i]);
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
                const T s = static_cast<T>((g < T(0)) ? sy : 1 - sy);
                res[i] = static_cast<T>(static_cast<T>(g * s) * u);
            }
            *(device vec<T, 4>*)(out + base) = res;
        } else {
            const T hi = T(limit);
            const T lo = T(-limit);
            for (uint i = 0; i < 4 && base + i < uint(n); ++i) {
                const uint idx = base + i;
                const T g = gate[idx] < hi ? gate[idx] : hi;
                const T u = up[idx] < lo ? lo : (up[idx] > hi ? hi : up[idx]);
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
                const T s = static_cast<T>((g < T(0)) ? sy : 1 - sy);
                out[idx] = static_cast<T>(static_cast<T>(g * s) * u);
            }
        }
        )metal");
    auto g_c = mx::contiguous(gate, false, stream);
    auto u_c = mx::contiguous(up, false, stream);
    const int total = static_cast<int>(g_c.size());
    const int groups = (total + 3) / 4;
    const int tg = std::min(groups, 256);
    const int grid = ((groups + tg - 1) / tg) * tg;
    return kernel({g_c, u_c, Array(glm_prefill_moe::clamped_limit, g_c.dtype()), Array(total, mx::int32)},
                  {g_c.shape()}, {g_c.dtype()},
                  {grid, 1, 1}, {tg, 1, 1},
                  {{"T", g_c.dtype()}}, std::nullopt, false, stream)[0];
}

inline bool clamped_swiglu_kernel_available() {
    if (!glm_kda_prefill::env_flag("VESPERFORGE_GLM_SWIGLU_KERNEL", true) ||
        mx::default_device() != mx::Device::gpu) {
        return false;
    }
    static std::atomic<bool> done{false};
    static bool passed = false;
    if (done.load(std::memory_order_acquire)) {
        return passed;
    }
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (done.load(std::memory_order_relaxed)) {
        return passed;
    }
    try {
        const auto probe_stream = vf::new_stream(mx::Device::gpu);
        mx::StreamContext context(probe_stream);
        constexpr int rows = 16;
        constexpr int cols = glm_prefill_moe::intermediate;
        auto keys = mx::random::split(mx::random::key(0x676c6d73u), 2);
        auto k = [&](int i) { return mx::reshape(mx::slice(keys, {i, 0}, {i + 1, 2}), {2}); };
        auto gate = mx::astype(
            mx::random::normal({rows, cols}, mx::float32, 0.f, 6.0f, k(0), probe_stream),
            mx::bfloat16, probe_stream);
        auto up = mx::astype(
            mx::random::normal({rows, cols}, mx::float32, 0.f, 6.0f, k(1), probe_stream),
            mx::bfloat16, probe_stream);
        mx::eval(gate, up);
        auto expected = glm_prefill_moe::clamped_swiglu(gate, up, glm_prefill_moe::clamped_limit, probe_stream);
        auto actual = clamped_swiglu_kernel(gate, up, probe_stream);
        passed = mx::array_equal(mx::view(actual, mx::uint16, probe_stream),
                                 mx::view(expected, mx::uint16, probe_stream),
                                 probe_stream)
                     .item<bool>();
    } catch (...) {
        passed = false;
    }
    done.store(true, std::memory_order_release);
    return passed;
}

inline Array swiglu(const Array& gate, const Array& up) {
    if (gate.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16 &&
        gate.shape() == up.shape() && gate.size() > 0 &&
        clamped_swiglu_kernel_available()) {
        ++clamped_swiglu_kernel_calls;
        return clamped_swiglu_kernel(gate, up);
    }
    return glm_prefill_moe::clamped_swiglu(gate, up);
}

// gate_proj, up_proj and the clamped SwiGLU of one decode row in one
// dispatch, probed bitwise against the stock QMVs and swiglu(). Stock MLX takes another
// kernel for 2..4 rows (and the fused grid is slower there), so those stay stock.
inline std::optional<Array> mlp_gate_up_fused(const Weights& w, const std::string& name,
                                            const Array& x) {
    const int k = x.ndim() == 2 ? x.shape(1) : 0;
    if (!glm_proj::gate_up_enabled() || !glm_proj::input_ok(x, k) || x.shape(0) != 1) {
        return std::nullopt;
    }
    const auto gate = glm_proj::bind(w, name + ".gate_proj", k);
    const auto up = glm_proj::bind(w, name + ".up_proj", k);
    if (!gate || !up || !glm_proj::gate_up_ready(*gate, *up, k, x.shape(0), [&](const Array& probe) {
            return swiglu(w.linear(probe, name + ".gate_proj"), w.linear(probe, name + ".up_proj"));
        })) {
        return std::nullopt;
    }
    return glm_proj::gate_up(x, *gate, *up);
}

inline Array mlp(const Weights& w, const std::string& name, const Array& x) {
    if (auto activated = mlp_gate_up_fused(w, name, x)) {
        return w.linear(*activated, name + ".down_proj");
    }
    return w.linear(swiglu(w.linear(x, name + ".gate_proj"), w.linear(x, name + ".up_proj")),
                    name + ".down_proj");
}

inline void stack_experts(Weights& w, int layer) {
    const auto prefix = layer_name(layer) + ".mlp.";
    for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
        for (const auto* part : {".weight", ".scales", ".biases"}) {
            const auto packed_key = prefix + "switch_mlp." + projection + part;
            // Unquantized checkpoints stack only `.weight`.
            if (w.has(packed_key) || (std::string_view(part) != ".weight" &&
                                      !w.has(prefix + "experts.0." + projection + part))) {
                continue;
            }
            std::vector<std::string> keys;
            std::vector<Array> arrays;
            keys.reserve(routed);
            arrays.reserve(routed);
            for (int expert = 0; expert < routed; ++expert) {
                keys.push_back(prefix + "experts." + std::to_string(expert) + "." + projection + part);
                arrays.push_back(w.get(keys.back()));
            }
            auto packed = mx::stack(arrays, 0);
            arrays.clear();
            mx::eval(packed);
            w.tensors.emplace(packed_key, std::move(packed));
            for (const auto& key : keys) {
                w.tensors.erase(key);
            }
            mx::synchronize();
            mx::clear_cache();
        }
    }
}

inline std::optional<glm_router::Selection> decode_router(const Weights& w, const std::string& name,
                                                           const Array& x, int layer) {
    if (!glm_router::enabled(x.shape(0))) {
        return std::nullopt;
    }
    return glm_router::candidate(x, w.get(name + ".gate.weight"),
                                 w.get(name + ".gate.e_score_correction_bias"), layer);
}

// Decode expert routes for `lanes` independent rows with a bound fused plan:
// rows per simdgroup from the MoE v2 probe and, where the two-launch router applies,
// route selection inside the gate/up kernel. Null keeps the baseline kernels.
inline const glm_decode_moe::V2Status* moe_decode_v2(const Weights& w, const std::string& name,
                                                     const glm_decode_moe::Plan& plan, int lanes,
                                                     const glm_schedule::Decode& decode) {
    if (decode.verify_moe() || !glm_decode_profile::allows(glm_decode_profile::moe_v2_widths(), lanes)) {
        return nullptr;
    }
    const auto& gate = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    return &glm_decode_moe::v2_status(plan,
        [&](const Array& x) {
            if (glm_router::supports(x, gate, bias)) {
                auto scores = glm_router::score(x, gate, bias, false);
                return std::pair{scores[0], scores[1]};
            }
            auto stock = glm_router::stock(x, gate, bias);
            return std::pair{stock.sigmoid, stock.biased};
        },
        [&](const Array& sigmoid, const Array& biased) {
            auto selected = glm_router::select(sigmoid, biased);
            return std::pair{selected.ids, selected.weights};
        });
}

// Routed (+ fused shared) experts of `lanes` rows through the v2 kernels.
inline Array moe_decode_v2_apply(const Weights& w, const std::string& name, const Array& x,
                                 int layer, const glm_decode_moe::Plan& plan,
                                 const glm_decode_moe::V2Status& on, bool fuse_shared,
                                 std::optional<glm_router::Selection> routes) {
    const int lanes = x.shape(0);
    const auto& gate = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    glm_decode_moe::Activated active{x, std::nullopt, std::nullopt};
    if (!routes && on.select && lanes <= glm_decode_moe::select_max_lanes &&
        glm_router::enabled(lanes) && glm_router::supports(x, gate, bias) &&
        !glm_router::verify_enabled()) {
        auto scores = glm_router::score(x, gate, bias, false);
        active = glm_decode_moe::activate_rows(plan, x, nullptr, fuse_shared,
                                               &scores[0], &scores[1]);
        routes.emplace(glm_router::Selection{*active.ids, *active.weights});
        if (lanes >= 0 && lanes < static_cast<int>(glm_router::counters.size())) {
            auto& row = glm_router::counters[lanes];
            ++row[glm_router::calls];
            row[glm_router::layer_mask] |= uint64_t{1} << layer;
        }
        if (lanes >= 0 && lanes < static_cast<int>(glm_decode_moe::v2_counts.selected.size())) {
            ++glm_decode_moe::v2_counts.selected[lanes];
        }
    } else {
        if (!routes) {
            routes = decode_router(w, name, x, layer);
        }
        if (!routes) {
            std::vector<Array> ids, weights;
            for (int r = 0; r < lanes; ++r) {
                auto selected = glm_router::stock(row_slice(x, r, r + 1), gate, bias).selected;
                ids.push_back(std::move(selected.ids));
                weights.push_back(std::move(selected.weights));
            }
            routes.emplace(glm_router::Selection{mx::concatenate(ids, 0), mx::concatenate(weights, 0)});
        }
        active = glm_decode_moe::activate_rows(plan, x, &routes->ids, fuse_shared);
    }
    if (lanes >= 0 && lanes < static_cast<int>(glm_decode_moe::v2_counts.layers.size())) {
        ++glm_decode_moe::v2_counts.layers[lanes];
    }
    return glm_decode_moe::combine_rows(plan, active.out, routes->ids, routes->weights, fuse_shared,
                                        on.down_rows);
}

inline Array moe(const Weights& w, const std::string& name, const Array& x, int layer,
                 bool sort_prefill, glm_decode_moe::State& state, const glm_schedule::Decode* decode,
                 bool routed_only = false, std::optional<glm_router::Selection> routes = std::nullopt) {
    const int rows = x.shape(0);
    if (decode && !routed_only && rows == 1 && decode->fused_moe() && x.dtype() == mx::bfloat16) {
        const auto& bound = state.plans.get(precision::current().effective(), [&] {
            return glm_decode_moe::make_plan(w, name);
        });
        if (bound) {
            if (const auto* on = moe_decode_v2(w, name, *bound, 1, *decode)) {
                const bool fuse_shared = bound->fuses_shared(!w.has_fast_mlp(name + ".shared_experts"));
                auto out = moe_decode_v2_apply(w, name, x, layer, *bound, *on, fuse_shared,
                                               std::move(routes));
                ++glm_decode_moe::counts.layers;
                return fuse_shared ? out : out + mlp(w, name + ".shared_experts", x);
            }
        }
    }
    if (!routes && decode && !routed_only) {
        routes = decode_router(w, name, x, layer);
    }
    auto [ids, weights] = routes ? std::move(*routes) :
        glm_router::stock(x, w.get(name + ".gate.weight"),
                          w.get(name + ".gate.e_score_correction_bias")).selected;
    const auto shared = name + ".shared_experts";
    bool fuse_shared = !routed_only && !w.has_fast_mlp(shared);
    const auto add_shared = [&](const Array& mixed) {
        return routed_only ? mixed : mixed + mlp(w, shared, x);
    };
    if (!decode && (rows < glm_decode_moe::union_direct_sum_min_rows || sort_prefill) && glm_decode_moe::union_input(x) &&
        glm_decode_moe::union_routes(x, ids, weights)) {
        if (const auto plan = glm_decode_moe::make_union_plan(w, name)) {
            if (const auto launch = plan->launch(rows, false)) {
                return add_shared(glm_decode_moe::union_routed_moe(*plan, x, ids, weights, *launch));
            }
        }
    }
    std::optional<Array> fused;
    if (decode && decode->fused_moe() && rows == 1 && x.dtype() == mx::bfloat16 &&
        weights.dtype() == mx::float32) {
        const auto& bound = state.plans.get(precision::current().effective(), [&] {
            return glm_decode_moe::make_plan(w, name);
        });
        if (bound) {
            const auto& plan = *bound;
            fuse_shared = plan.fuses_shared(fuse_shared);
            auto active = glm_decode_moe::activate(plan, x, ids, fuse_shared);
            fused = glm_decode_moe::combine(plan, active, ids, weights, fuse_shared);
            ++glm_decode_moe::counts.layers;
            if (!decode->verify_moe()) {
                return fuse_shared ? *fused : add_shared(*fused);
            }
        }
    }

    const auto experts = name + ".switch_mlp.";
    // A rotated bank (`omlx_oqh`) reads its inputs in the rotated basis: gate and up rotate x,
    // down rotates the activations. The router and the shared expert read x.
    const auto* rotation = w.rotation(name + ".switch_mlp");
    const auto rotate = [&](const std::shared_ptr<const oqh::Mask>& mask) {
        return mask ? oqh::fwht(x, *mask) : x;
    };
    const Array x_gate = rotation ? rotate(rotation->gate) : x;
    const bool one_input = !rotation || rotation->gate == rotation->up;
    const Array x_up = one_input ? x_gate : rotate(rotation->up);
    const auto* down_mask = rotation ? rotation->down.get() : nullptr;
    const bool sort = sort_prefill && rows >= 64;
    const bool compiled_act = glm_prefill_moe::compiled_act_enabled();
    auto act_fn = [&](const Array& gate, const Array& up) {
        if (compiled_act) {
            ++glm_prefill_moe::usage.compiled_act_calls;
            return glm_prefill_moe::clamped_swiglu_compiled(gate, up);
        }
        return swiglu(gate, up);
    };

    std::optional<Array> inverse;
    std::optional<Array> activated;
    std::optional<Array> sorted_down;
    if (sort) {
        const bool use_fused_ws = glm_prefill_moe::weighted_sum_enabled() &&
            (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16);
        std::optional<Array> row_map;
        std::optional<glm_prefill_moe::RouteMaps> counted;
        if (use_fused_ws && ids.ndim() == 2) {
            counted = glm_prefill_moe::route_maps(ids, w.get(experts + "gate_proj.weight").shape(0));
        }
        if (counted) {
            ids = std::move(counted->sorted_ids);
            row_map = std::move(counted->row_map);
            inverse = std::move(counted->inverse);
        } else {
            auto flat = mx::reshape(ids, {-1});
            auto order = mx::argsort(flat);
            ids = mx::take(flat, order, 0);
            if (use_fused_ws && mx::default_device() == mx::Device::gpu) {
                auto maps = glm_prefill_moe::invert_order_and_row_map(order, active_experts);
                row_map = std::move(maps.first);
                inverse = std::move(maps.second);
            } else {
                inverse = mx::argsort(order);
                row_map = mx::floor_divide(order, Array(active_experts, mx::uint32));
            }
        }
        ++moe_counts.sorted_layers;
        moe_counts.sorted_routes += rows * active_experts;
        if (glm_prefill_phases::enabled()) {
            glm_prefill_phases::charge(glm_prefill_phases::moe_sort, ids, *row_map, *inverse);
        }

        // The fused kernels require gate and up to share the same input basis.
        if (one_input) {
            sorted_down = glm_prefill_moe::routed(w, experts, x_gate, ids, *row_map, down_mask);
            if (!sorted_down) {
                activated = glm_prefill_moe::activate(w, experts, x_gate, ids, *row_map);
            }
        }
        if (!activated && !sorted_down) {
            auto input = mx::expand_dims(mx::take(x_gate, *row_map, 0), 1);
            auto input_up = one_input ? input : mx::expand_dims(mx::take(x_up, *row_map, 0), 1);
            auto up = w.expert(input_up, ids, experts + "up_proj", true);
            auto gate = w.expert(input, ids, experts + "gate_proj", true);
            activated = act_fn(gate, up);
        }
        if (!sorted_down && activated) {
            glm_prefill_phases::charge(glm_prefill_phases::moe_gate_up, *activated);
        }
    } else {
        auto input = mx::expand_dims(x_gate, std::vector<int>{1, 2});
        auto input_up = one_input ? input : mx::expand_dims(x_up, std::vector<int>{1, 2});
        auto up = w.expert(input_up, ids, experts + "up_proj", false);
        auto gate = w.expert(input, ids, experts + "gate_proj", false);
        activated = act_fn(gate, up);
        glm_prefill_phases::charge(glm_prefill_phases::moe_gate_up, *activated);
    }
    if (activated && down_mask) {
        activated = oqh::fwht(*activated, *down_mask);
    }

    auto down = [&] {
        if (sorted_down) {
            return std::move(*sorted_down);
        }
        auto d_out = w.expert(*activated, ids, experts + "down_proj", sort);
        glm_prefill_phases::charge(glm_prefill_phases::moe_down, d_out);
        return d_out;
    }();
    const bool combine_with_shared = !fused || fuse_shared;
    if (inverse && !fused && !routed_only &&
        glm_prefill_moe::weighted_sum_add_enabled() &&
        (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
        mx::default_device() == mx::Device::gpu) {
        auto shared_out = mlp(w, shared, x);
        if (glm_prefill_moe::can_use_weighted_sum_add(down, *inverse, weights, shared_out)) {
            auto result = glm_prefill_moe::weighted_sum_add(down, *inverse, weights, shared_out);
            glm_prefill_phases::charge(glm_prefill_phases::moe_wsum, result);
            return result;
        }
        ++glm_prefill_moe::usage.weighted_sum_calls;
        auto ws = glm_prefill_moe::weighted_sum(down, *inverse, weights);
        glm_prefill_phases::charge(glm_prefill_phases::moe_wsum, ws);
        return ws + shared_out;
    }
    Array mixed = [&] {
        if (inverse && glm_prefill_moe::weighted_sum_enabled() &&
            (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
            mx::default_device() == mx::Device::gpu) {
            ++glm_prefill_moe::usage.weighted_sum_calls;
            auto ws = glm_prefill_moe::weighted_sum(down, *inverse, weights);
            glm_prefill_phases::charge(glm_prefill_phases::moe_wsum, ws);
            return ws;
        }
        if (inverse) {
            down = mx::take(down, *inverse, 0);
        }
        auto routed_rows = mx::reshape(down, {rows, active_experts, hidden});
        auto ws = mx::astype(mx::sum(fp32(routed_rows) * mx::expand_dims(weights, -1), 1),
                             x.dtype());
        glm_prefill_phases::charge(glm_prefill_phases::moe_wsum, ws);
        return ws;
    }();
    auto result = combine_with_shared ? add_shared(mixed) : mixed;
    if (fused) {
        if (!mx::array_equal(mx::view(*fused, mx::uint16), mx::view(result, mx::uint16)).item<bool>()) {
            throw std::runtime_error("GLM fused decode MoE differs from stock MLX");
        }
        ++glm_decode_moe::counts.verified;
        return fuse_shared ? *fused : add_shared(*fused);
    }
    return result;
}

inline std::vector<Array> scan(const Array& q, const Array& k, const Array& v,
                               const Array& decay, const Array& beta,
                               const std::optional<Array>& previous) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_kda", {"q","k","v","decay","beta","initial","steps"}, {"output","next"},
        R"metal(
        const uint h = thread_position_in_grid.z;
        const uint channel = thread_position_in_grid.y;
        const uint key = thread_position_in_threadgroup.x * 4;
        const uint base = (h * 128 + channel) * 128 + key;
        float state[4];
        for (uint i = 0; i < 4; ++i) state[i] = initial[base + i];
        for (int t = 0; t < steps; ++t) {
            const uint head = t * 64 + h;
            const uint off = head * 128;
            float prediction = 0.f;
            for (uint i = 0; i < 4; ++i) {
                state[i] *= decay[off + key + i];
                prediction += state[i] * float(k[off + key + i]);
            }
            const float delta = (float(v[off + channel]) - simd_sum(prediction)) * float(beta[head]);
            float result = 0.f;
            for (uint i = 0; i < 4; ++i) {
                state[i] += float(k[off + key + i]) * delta;
                result += state[i] * float(q[off + key + i]);
            }
            result = simd_sum(result);
            if (thread_index_in_simdgroup == 0) output[off + channel] = static_cast<InType>(result);
        }
        for (uint i = 0; i < 4; ++i) next[base + i] = state[i];
        )metal");
    auto initial = previous ? *previous : mx::zeros({heads,kda_dim,kda_dim}, mx::float32);
    return kernel({q,k,v,decay,beta,initial,Array(q.shape(0))}, {v.shape(),initial.shape()},
                  {q.dtype(),mx::float32}, {32,kda_dim,heads}, {32,4,1},
                  {{"InType",q.dtype()}}, std::nullopt, false, {});
}

inline Array own_conv_tail(const Array& view, const Array& window, bool verify) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_kda_conv_tail_copy", {"tail"}, {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < N) {
            reinterpret_cast<device uint*>(out)[i] = reinterpret_cast<const device uint*>(tail)[i];
        }
        )metal");
    const int size = static_cast<int>(view.nbytes() / sizeof(uint32_t));
    auto copied = kernel({view}, {view.shape()}, {view.dtype()}, {size, 1, 1}, {256, 1, 1},
                         {{"N", size}}, std::nullopt, false, {})[0];
    ++conv_tail_counts.copies;
    conv_tail_counts.copied_bytes += copied.nbytes();
    if (verify) {
        mx::eval(copied, window);
        if (copied.buffer().raw_ptr() == window.buffer().raw_ptr() ||
            copied.data_size() != copied.size() || copied.buffer_size() > 2 * copied.nbytes()) {
            throw std::runtime_error("GLM convolution tail does not own a bounded buffer");
        }
        const auto bits = copied.itemsize() == 2 ? mx::uint16 : mx::uint32;
        if (!mx::array_equal(mx::view(copied, bits), mx::view(view, bits)).item<bool>()) {
            throw std::runtime_error("GLM convolution tail copy changed its bits");
        }
        ++conv_tail_counts.checked;
        conv_tail_counts.verified_backing_bytes += copied.buffer_size();
    }
    return copied;
}

struct KdaInput {
    Array combined;
    Array forget;
    Array beta;
    Array gate;
};

template<class Linear>
KdaInput project_kda(const std::string& prefix, const Array& x, Linear&& linear) {
    auto combined = mx::concatenate({linear(x,prefix+"q_proj"), linear(x,prefix+"k_proj"),
                                     linear(x,prefix+"v_proj")}, 1);
    auto forget = linear(linear(x,prefix+"f_a_proj"),prefix+"f_b_proj");
    auto beta = linear(x,prefix+"b_proj");
    auto gate = linear(linear(x,prefix+"g_a_proj"),prefix+"g_b_proj");
    return {combined, forget, beta, gate};
}

// The logical [..., out, in] shape of the projection `name`, packed or not.
inline mx::Shape logical_shape(const Weights& w, const std::string& name) {
    auto shape = w.get(name + ".weight").shape();
    if (w.has(name + ".scales")) {
        shape.back() = shape.back() * 32 / w.quant(name).bits;
    }
    return shape;
}

// Each GLM layer stores one of two attention layouts, checked at load. A KDA layer joins its
// q, k and v convolutions in `conv1d.weight` [3 * heads * kda_dim, 4, 1] or keeps them apart.
// An MLA layer (and the NextN layer) keeps `kv_b_proj` or splits it into `embed_q`
// [heads, rank, q_dim] and `unembed_out` [heads, q_dim, rank]. A layer never mixes the two
// or keeps part of one. A layer that stores neither is left to the forward pass.
inline size_t prewarm_union_moe(const Weights& w, bool nextn) {
    namespace moe = glm_decode_moe;
    namespace ds = dsv41::moe_fused;
    if (!moe::union_enabled() || mx::default_device() != mx::Device::gpu) return 0;
    struct CounterGuard {
        const uint64_t small = ds::w2_union_calls;
        const uint64_t compact = ds::w2_compact_calls;
        ~CounterGuard() {
            ds::w2_union_calls = small;
            ds::w2_compact_calls = compact;
        }
    } guard;
    // The small table specializes per row count. The compact table and down
    // kernels share a specialization across rows for the same quant layout.
    std::set<std::tuple<moe::UnionKey, int, int, int>> seen;
    size_t warmed = 0;
    try {
        for (int layer = 3; layer < layers + int(nextn); ++layer) {
            const auto plan = moe::make_union_plan(w, layer_name(layer) + ".mlp");
            if (!plan) continue;
            const auto warm = [&](const moe::UnionKey& key, int rows, bool batch) {
                const auto launch = *plan->launch(rows, batch);
                const auto block = [](const auto& mask) { return mask ? mask->block : 0; };
                const bool small = launch == moe::UnionLaunch::legacy && rows <= ds::kSmallMaxRows;
                const bool direct = launch == moe::UnionLaunch::compact_direct ||
                    rows >= moe::union_direct_sum_min_rows;
                const int size_key = small ? rows : (direct ? -2 : -1);
                if (!seen.emplace(key, size_key, block(plan->input_rotation),
                                  block(plan->down_rotation)).second) return;
                const auto x = mx::ones({rows, hidden}, mx::bfloat16);
                const auto ids = mx::reshape(mx::remainder(
                    mx::arange(rows * moe::top_k, mx::uint32),
                    Array(plan->gate.packed.shape(0), mx::uint32)), {rows, moe::top_k});
                const auto weights = mx::ones({rows, moe::top_k}, mx::float32);
                mx::eval(moe::union_routed_moe(*plan, x, ids, weights, launch));
                ++warmed;
            };
            for (const auto profiles : {std::span<const moe::UnionProfile>(moe::union_profiles),
                                        std::span<const moe::UnionProfile>(moe::compact_union_profiles)}) {
                const auto* profile = plan->profile(profiles);
                if (!profile) continue;
                for (int rows : profile->prefill) warm(profile->key, rows, false);
                for (const auto& band : profile->prefill_bands) warm(profile->key, band.first, false);
                if (nextn) {
                    for (int rows : profile->batch) warm(profile->key, rows, true);
                }
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM union MoE prewarm skipped: %s\n", error.what());
    }
    return warmed;
}

inline void check_layout(const Weights& w, bool nextn) {
    const auto count = [&](const std::string& p, std::initializer_list<const char*> names) {
        int found = 0;
        for (const auto* name : names) {
            found += w.has(p + name + std::string(".weight"));
        }
        return found;
    };
    for (int layer = 0; layer < layers + int(nextn); ++layer) {
        const auto p = layer_name(layer) + ".self_attn.";
        const auto where = " in GLM layer " + std::to_string(layer);
        if (layer == layers || sparse(layer)) {
            const bool kv_b = w.has(p + "kv_b_proj.weight");
            const int split = count(p, {"embed_q", "unembed_out"});
            if ((kv_b && split != 0) || split == 1) {
                throw std::runtime_error("kv_b_proj or both embed_q and unembed_out are needed" + where);
            }
            if (split && (logical_shape(w, p + "embed_q") != mx::Shape{heads, rank, q_dim} ||
                          logical_shape(w, p + "unembed_out") != mx::Shape{heads, q_dim, rank})) {
                throw std::runtime_error("invalid embed_q or unembed_out shape" + where);
            }
            continue;
        }
        const bool joined = w.has(p + "conv1d.weight");
        const int apart = count(p, {"q_conv1d", "k_conv1d", "v_conv1d"});
        if ((joined && apart != 0) || apart == 1 || apart == 2) {
            throw std::runtime_error("conv1d or all of q_conv1d, k_conv1d and v_conv1d are needed" + where);
        }
        if (joined) {
            const auto& conv = w.get(p + "conv1d.weight");
            if (conv.shape() != mx::Shape{3 * heads * kda_dim, 4, 1} || w.has(p + "conv1d.scales") ||
                !mx::issubdtype(conv.dtype(), mx::floating)) {
                throw std::runtime_error("invalid KDA conv1d weight" + where);
            }
        }
    }
    prewarm_union_moe(w, nextn);
    try {
        for (int layer = 3; layer < layers + int(nextn); ++layer) {
            if (glm_prefill_moe::prewarm_native_mixed(w, layer_name(layer) + ".mlp.switch_mlp.")) {
                break;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM native mixed MoE prewarm skipped: %s\n", error.what());
    }
}

// The q, k and v convolutions of a KDA layer as one [3 * heads * kda_dim, 4, 1] weight. An
// mlx-vlm checkpoint stores it joined as `conv1d.weight` in this layout.
inline const Array& kda_conv_weight(const Weights& w, Parameters& params, int layer,
                                    const std::string& p) {
    auto& weight = params.conv[layer];
    if (!weight) {
        weight = w.has(p + "conv1d.weight")
            ? w.get(p + "conv1d.weight")
            : mx::concatenate({mx::swapaxes(w.get(p+"q_conv1d.weight"),1,2),
                               mx::swapaxes(w.get(p+"k_conv1d.weight"),1,2),
                               mx::swapaxes(w.get(p+"v_conv1d.weight"),1,2)}, 0);
    }
    return *weight;
}

// Master's prefill/decode KDA operators for one segment: {mixed, conv tail, state}.
inline std::vector<Array> kda_stock(const Parameters& params, const KdaInput& input,
                                    const Array& history, const Array& weight,
                                    const Array& a_log, const Array& dt_bias,
                                    const Array& norm_weight,
                                    const std::optional<Array>& recurrent, mx::Dtype dtype,
                                    const glm_schedule::Decode* decode) {
    constexpr int width = heads * kda_dim;
    const auto& [combined, forget, beta, gate] = input;
    const int rows = combined.shape(0);
    auto window = mx::concatenate({history, combined}, 0);
    auto tail = row_slice(window, rows, rows + 3);
    // A contiguous slice can keep the entire multi-row window resident.
    auto conv_next = params.own_conv_tail && rows > 1
        ? own_conv_tail(tail, window, params.verify_conv_tail) : tail;
    const bool prework = !decode && params.kda_prefill_prework &&
        glm_kda_prefill::eligible(combined,history,weight);
    auto qkv = prework ? glm_kda_prefill::prepare(combined,history,weight)
                       : glm_kda_prefill::stock(window,weight,rows);
    if (prework) {
        ++kda_prefill_counts[0];
        kda_prefill_counts[1] += rows;
    }
    auto a = mx::reshape(fp32(forget) + fp32(dt_bias), {rows,heads,kda_dim});
    auto rate = mx::reshape(mx::exp(fp32(a_log)),{heads,1});
    auto decay = mx::exp(-5.f*mx::sigmoid(a*rate));
    auto state = scan(qkv[0],qkv[1],qkv[2],decay,mx::sigmoid(beta),recurrent);
    auto y = mx::fast::rms_norm(fp32(state.front()),fp32(norm_weight),eps);
    y = y * mx::sigmoid(mx::reshape(fp32(gate),{rows,heads,kda_dim}));
    return std::vector<Array>{mx::astype(mx::reshape(y,{rows,width}),dtype),
                              conv_next, state[1]};
}

// The fused prefill KDA plan (glm_kda_prefill::advance), probed once against
// kda_stock on this layer's weights; disabled plans keep kda_stock.
inline const glm_kda_prefill::Plan& kda_fused_plan(const Parameters& params, const Array& weight,
                                                   const Array& a_log, const Array& dt_bias,
                                                   const Array& norm_weight, mx::Dtype dtype) {
    const uint64_t gen = precision::current().model_generation
        ? precision::current().model_generation
        : params.generation;
    return glm_kda_prefill::plan(weight, a_log, dt_bias, norm_weight,
        [&](const Array& combined, const Array& forget, const Array& beta, const Array& gate,
            const Array& history, const std::optional<Array>& recurrent) {
            return kda_stock(params, KdaInput{combined, forget, beta, gate}, history, weight,
                             a_log, dt_bias, norm_weight, recurrent, dtype, nullptr);
        },
        gen);
}

inline Array advance_kda(const Weights& w, Parameters& params, int layer, const std::string& p,
                         const KdaInput& input, mx::Dtype dtype, Cache& cache,
                         const glm_schedule::Decode* decode) {
    constexpr int width = heads * kda_dim;
    constexpr int channels = width * 3;
    const auto& [combined, forget, beta, gate] = input;
    const int rows = combined.shape(0);
    auto history = cache.conv ? *cache.conv : mx::zeros({3,channels}, dtype);
    const auto& weight = kda_conv_weight(w, params, layer, p);
    const auto& a_log = w.get(p+"A_log");
    const auto& dt_bias = w.get(p+"dt_bias");
    const auto& norm_weight = w.get(p+"o_norm.weight");
    if (!decode && params.kda_prefill_prework && dtype == mx::bfloat16 &&
        glm_kda_prefill::supports(combined, forget, beta, gate, weight)) {
        const glm_kda_prefill::Lane lane{cache.conv, cache.recurrent, 0, rows};
        if (glm_kda_prefill::lane_supported(lane, dtype)) {
            const auto& plan = kda_fused_plan(params, weight, a_log, dt_bias, norm_weight, dtype);
            if (plan.enabled) {
                auto fused = glm_kda_prefill::advance(combined, forget, beta, gate, weight, a_log,
                                                      dt_bias, norm_weight, {&lane, 1},
                                                      plan);
                ++kda_prefill_counts[0];
                kda_prefill_counts[1] += rows;
                cache.conv = std::move(fused.conv.front());
                cache.recurrent = std::move(fused.recurrent.front());
                return fused.mixed;
            }
        }
    }
    auto stock = [&] {
        return kda_stock(params, input, history, weight, a_log, dt_bias, norm_weight,
                         cache.recurrent, dtype, decode);
    };
    const bool fused = decode && decode->fused_kda() && rows == 1 &&
        dtype == mx::bfloat16 && combined.dtype() == dtype &&
        cache.conv && cache.recurrent && history.shape() == mx::Shape{3,channels} &&
        history.dtype() == dtype && weight.dtype() == dtype &&
        cache.recurrent->shape() == mx::Shape{heads,kda_dim,kda_dim} &&
        cache.recurrent->dtype() == mx::float32 && forget.dtype() == dtype &&
        beta.dtype() == dtype && gate.dtype() == dtype;
    auto result = fused
        ? glm_g6::kda(combined,history,weight,*cache.recurrent,forget,gate,beta,a_log,dt_bias,norm_weight)
        : stock();
    if (fused) {
        ++glm_g6::counts[glm_g6::kda_calls];
        if (decode->verify_g6()) {
            auto reference = stock();
            ++glm_g6::counts[glm_g6::kda_checks];
            glm_g6::counts[glm_g6::kda_output_diff] += !glm_g6::same_bits(result[0], reference[0]);
            glm_g6::counts[glm_g6::kda_conv_diff] += !glm_g6::same_bits(result[1], reference[1]);
            glm_g6::counts[glm_g6::kda_state_diff] += !glm_g6::same_bits(result[2], reference[2]);
        }
    }
    cache.conv = std::move(result[1]);
    cache.recurrent = std::move(result[2]);
    return std::move(result[0]);
}

inline bool kda_decode_v2_enabled(const Array& x, const glm_schedule::Decode* decode) {
    const int rows = x.ndim() == 2 ? x.shape(0) : 0;
    return decode && decode->fused_kda() && !decode->verify_g6() &&
        mx::default_device() == mx::Device::gpu && x.dtype() == mx::bfloat16 &&
        glm_decode_profile::allows(glm_decode_profile::kda_v2_widths(), rows) && x.shape(1) == hidden;
}

struct KdaDecodeBinding {
    std::array<glm_kda_decode::Projection, 6> inputs;
    glm_kda_decode::Layer layer;
    int fb_mode;
};

inline std::optional<KdaDecodeBinding> bind_kda_decode(const Weights& w, Parameters& params,
                                                        int layer, const std::string& p) {
    const auto projection = [&](const char* suffix) -> std::optional<glm_kda_decode::Projection> {
        const auto name = p + suffix;
        if (w.has_fast(name) || !w.has(name + ".scales") || !w.has(name + ".biases")) {
            return std::nullopt;
        }
        return glm_kda_decode::Projection{w.get(name + ".weight"), w.get(name + ".scales"),
                                          w.get(name + ".biases"), w.quant(name)};
    };
    const std::array names{"q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj"};
    std::vector<glm_kda_decode::Projection> found;
    for (const auto* name : names) {
        auto bound = projection(name);
        if (!bound) {
            return std::nullopt;
        }
        found.push_back(*bound);
    }
    const std::array<glm_kda_decode::Projection, 6> inputs{found[0], found[1], found[2],
                                                          found[3], found[4], found[5]};
    const auto fb = projection("f_b_proj");
    const auto gb = projection("g_b_proj");
    if (!fb || !gb || !glm_kda_decode::inputs_supported(inputs) ||
        !glm_kda_decode::gates_supported(*fb, *gb)) {
        return std::nullopt;
    }
    const auto& weight = kda_conv_weight(w, params, layer, p);
    const glm_kda_decode::Layer desc{weight, w.get(p + "A_log"), w.get(p + "dt_bias"),
                                     w.get(p + "o_norm.weight"), *fb, *gb};
    if (weight.dtype() != mx::bfloat16 || weight.size() != 4 * glm_kda_decode::channels) {
        return std::nullopt;
    }
    const auto& on = glm_kda_decode::status(inputs, desc,
        [&](const Array& xs, std::span<const glm_kda_decode::Lane> probe_lanes) {
            // The stock decode operators: singleton QMVs, row-exact shared QMVs at
            // rows >= 2 where they apply, and the G6 recurrent kernel per lane.
            auto linear = [&](const Array& value, const std::string& name) -> Array {
                if (value.shape(0) == 1) {
                    return w.linear(value, name);
                }
                const auto quant = w.quant(name);
                if (auto out = row_exact_qmv::project(
                        mx::contiguous(value), w.get(name + ".weight"), w.get(name + ".scales"),
                        w.get(name + ".biases"), quant.group_size, quant.bits)) {
                    return *out;
                }
                std::vector<Array> parts;
                for (int r = 0; r < value.shape(0); ++r) {
                    parts.push_back(w.linear(row_slice(value, r, r + 1), name));
                }
                return mx::concatenate(parts, 0);
            };
            const auto saved_rows = row_exact_qmv::calls;
            const auto saved_reg = row_exact_qmv::register_tile_calls;
            auto input = project_kda(p, xs, linear);
            row_exact_qmv::calls = saved_rows;
            row_exact_qmv::register_tile_calls = saved_reg;
            std::vector<Array> mixed, conv, state;
            for (int r = 0; r < xs.shape(0); ++r) {
                auto out = glm_g6::kda(row_slice(input.combined, r, r + 1), probe_lanes[r].conv,
                                       weight, probe_lanes[r].state,
                                       row_slice(input.forget, r, r + 1),
                                       row_slice(input.gate, r, r + 1),
                                       row_slice(input.beta, r, r + 1),
                                       desc.a_log, desc.dt_bias, desc.norm);
                mixed.push_back(out[0]);
                conv.push_back(out[1]);
                state.push_back(out[2]);
            }
            return std::tuple{mx::concatenate(mixed, 0), conv, state};
        },
        params.generation);
    if (!on.enabled) {
        return std::nullopt;
    }
    return KdaDecodeBinding{inputs, desc, on.fb_mode};
}

// KDA decode (glm_kda_decode) for one row per independent lane. Returns the
// mixed [lanes, 8192] activation before o_proj, or nullopt for the stock path.
inline std::optional<Array> kda_decode_v2(const Weights& w, Parameters& params, int layer,
                                          const std::string& p, const Array& x,
                                          std::span<Cache* const> caches,
                                          const glm_schedule::Decode* decode) {
    if (!kda_decode_v2_enabled(x, decode) || x.shape(0) != static_cast<int>(caches.size())) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    std::vector<glm_kda_decode::Lane> lanes;
    for (auto* cache : caches) {
        if (!cache->conv || !cache->recurrent) {
            return std::nullopt;
        }
        lanes.push_back({*cache->conv, *cache->recurrent});
        if (!glm_kda_decode::lane_supported(lanes.back(), x.dtype())) {
            return std::nullopt;
        }
    }
    const auto bound = bind_kda_decode(w, params, layer, p);
    if (!bound) {
        return std::nullopt;
    }
    auto out = glm_kda_decode::step(glm_kda_decode::project(x, bound->inputs), lanes, bound->layer, bound->fb_mode);
    for (int r = 0; r < rows; ++r) {
        caches[r]->conv = std::move(out.conv[r]);
        caches[r]->recurrent = std::move(out.state[r]);
    }
    glm_g6::counts[glm_g6::kda_calls] += rows;
    return std::move(out.mixed);
}

inline Array kda(const Weights& w, Parameters& params, int layer, const Array& x, Cache& cache,
                 const glm_schedule::Decode* decode) {
    const auto p = layer_name(layer) + ".self_attn.";
    if (decode && x.ndim() == 2 && x.shape(0) == 1) {
        Cache* lane = &cache;
        if (auto mixed = kda_decode_v2(w, params, layer, p, x, {&lane, 1}, decode)) {
            return w.linear(*mixed, p + "o_proj");
        }
    }
    auto input = project_kda(p, x, [&](const Array& value, const std::string& name) {
        return w.linear(value, name);
    });
    return w.linear(advance_kda(w, params, layer, p, input, x.dtype(), cache, decode), p+"o_proj");
}

inline std::atomic<uint64_t> pool_compress_fused_hits{0};
inline std::atomic<uint64_t> append_pools_batch_hits{0};

// Set VESPERFORGE_GLM_POOL_COMPRESS_FUSED=0 to disable the fused 4-row pool compression kernel.
inline bool pool_compress_fused_enabled() {
    const char* flag = std::getenv("VESPERFORGE_GLM_POOL_COMPRESS_FUSED");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

// Set VESPERFORGE_GLM_BATCH_APPEND_POOLS=0 to disable batched k_norm and cross-lane pool tail merging.
inline bool append_pools_batch_enabled() {
    if (!pool_compress_fused_enabled()) {
        return false;
    }
    const char* flag = std::getenv("VESPERFORGE_GLM_BATCH_APPEND_POOLS");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

// Set VESPERFORGE_GLM_SPARSE_SUBSET_BATCH=0 to disable mixed-length sparse subset batching.
inline bool sparse_subset_batch_enabled() {
    const char* flag = std::getenv("VESPERFORGE_GLM_SPARSE_SUBSET_BATCH");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

// Fused gate + ape + softmax(axis=1, precise=true) + weighted sum over 4-row pools.
inline Array compress_pools_4(const Array& keys, const Array& gate, const Array& ape) {
    const bool shape_ok = keys.ndim() == 2 && gate.ndim() == 2 && ape.ndim() == 2 &&
                          keys.shape(0) >= pool_width && (keys.shape(0) % pool_width == 0) &&
                          keys.shape(1) == index_dim && gate.shape() == keys.shape() &&
                          ape.shape() == mx::Shape{pool_width, index_dim} &&
                          keys.dtype() == mx::bfloat16 && gate.dtype() == mx::bfloat16 &&
                          ape.dtype() == mx::bfloat16 &&
                          is_known_row_contiguous(keys) && is_known_row_contiguous(gate) &&
                          is_known_row_contiguous(ape) &&
                          mx::default_device() == mx::Device::gpu;
    if (shape_ok && pool_compress_fused_enabled()) {
        pool_compress_fused_hits.fetch_add(1, std::memory_order_relaxed);
        const int pools = keys.shape(0) / pool_width;
        static const auto kernel = vf::metal_kernel(
            "vf_glm53_pool_compress_4",
            {"keys", "gate", "ape"},
            {"pools_out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t pool_idx = size_t(thread_position_in_grid.y);
            const uint lane = thread_position_in_grid.x;
            if (lane >= 32u) return;
            const device packed_bfloat4* k4 = (const device packed_bfloat4*)keys + pool_idx * 128ul;
            const device packed_bfloat4* g4 = (const device packed_bfloat4*)gate + pool_idx * 128ul;
            const device packed_bfloat4* a4 = (const device packed_bfloat4*)ape;

            bfloat4 kb[4];
            float4 lf[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                kb[r] = bfloat4(k4[r * 32u + lane]);
                const bfloat4 gv = bfloat4(g4[r * 32u + lane]);
                const bfloat4 av = bfloat4(a4[r * 32u + lane]);
                lf[r] = float4(bfloat4(gv.x + av.x, gv.y + av.y, gv.z + av.z, gv.w + av.w));
            }
            const float4 mxv = max(max(lf[0], lf[1]), max(lf[2], lf[3]));
            const float4 e0 = metal::precise::exp(lf[0] - mxv);
            const float4 e1 = metal::precise::exp(lf[1] - mxv);
            const float4 e2 = metal::precise::exp(lf[2] - mxv);
            const float4 e3 = metal::precise::exp(lf[3] - mxv);
            const float4 sum_e = e0 + e1 + e2 + e3;
            const bfloat4 p0 = bfloat4(e0 / sum_e);
            const bfloat4 p1 = bfloat4(e1 / sum_e);
            const bfloat4 p2 = bfloat4(e2 / sum_e);
            const bfloat4 p3 = bfloat4(e3 / sum_e);
            const bfloat4 m0 = p0 * kb[0];
            const bfloat4 m1 = p1 * kb[1];
            const bfloat4 m2 = p2 * kb[2];
            const bfloat4 m3 = p3 * kb[3];
            bfloat4 acc = bfloat4(bfloat(0.0f));
            acc = acc + m0;
            acc = acc + m1;
            acc = acc + m2;
            acc = acc + m3;
            ((device packed_bfloat4*)pools_out)[pool_idx * 32ul + size_t(lane)] = packed_bfloat4(acc);
            )metal",
            "",
            true);
        return kernel(
            {keys, gate, ape},
            {{pools, index_dim}},
            {mx::bfloat16},
            {32, pools, 1},
            {32, std::min(pools, 4), 1},
            {},
            std::nullopt,
            false,
            {})[0];
    }
    auto logits = mx::reshape(gate, {-1, pool_width, index_dim}) + ape;
    auto packed = mx::reshape(keys, {-1, pool_width, index_dim});
    auto prob = mx::softmax(logits, 1, true);
    return mx::sum(prob * packed, 1);
}

struct PoolSegment {
    Cache* cache;
    int first;
    int rows;
};

// VESPERFORGE_GLM_COHORT_POOLS=0 selects the per-segment pool graph.
inline bool cohort_pools_enabled() {
    const char* flag = std::getenv("VESPERFORGE_GLM_COHORT_POOLS");
    return pool_compress_fused_enabled() && !(flag && std::string_view(flag) == "0") &&
           mx::default_device() == mx::Device::gpu;
}

inline bool try_append_pools_cohort(const Array& keys, const Array& gate, const Array& ape,
                                    std::span<const PoolSegment> segments,
                                    std::vector<Array>* release_slabs = nullptr,
                                    bool* retired_slab = nullptr) {
    const auto supported = [](const Array& a) {
        return a.ndim() == 2 && a.shape(0) > 0 && a.shape(1) == index_dim &&
               a.dtype() == mx::bfloat16 && is_known_row_contiguous(a);
    };
    if (!cohort_pools_enabled() || segments.empty() || segments.size() > 4 ||
        !supported(keys) || !supported(gate) || gate.shape() != keys.shape() ||
        !supported(ape) || ape.shape(0) != pool_width) {
        return false;
    }
    // Each entry stores its input start, old tail length, cumulative pool end
    // and tail output start. Slot 14 is therefore the total pool count.
    std::array<int32_t, 16> meta{};
    std::vector<Array> inputs{keys, gate, ape, keys, keys, keys, keys, gate, gate, gate, gate};
    int pools = 0;
    int tail_rows = 0;
    for (size_t n = 0; n < segments.size(); ++n) {
        const auto& [cache, first, rows] = segments[n];
        if (rows <= 0 || first < 0 || rows > keys.shape(0) - first ||
            cache->keys_tail.has_value() != cache->gate_tail.has_value()) {
            return false;
        }
        for (size_t prior = 0; prior < n; ++prior) {
            if (segments[prior].cache == cache) return false;
        }
        int tail = 0;
        if (cache->keys_tail) {
            const auto& kt = *cache->keys_tail;
            const auto& gt = *cache->gate_tail;
            if (!supported(kt) || !supported(gt) || gt.shape() != kt.shape() ||
                kt.shape(0) >= pool_width) {
                return false;
            }
            tail = kt.shape(0);
            inputs[3 + n] = kt;
            inputs[7 + n] = gt;
        }
        const int complete = (rows + tail) / pool_width;
        pools += complete;
        meta[n * 4] = first;
        meta[n * 4 + 1] = tail;
        meta[n * 4 + 2] = pools;
        meta[n * 4 + 3] = tail_rows;
        tail_rows += (rows + tail) % pool_width;
    }
    if (pools == 0) {
        return false;
    }
    for (size_t n = segments.size(); n < 4; ++n) {
        meta[n * 4 + 2] = pools;
        meta[n * 4 + 3] = tail_rows;
    }
    inputs.emplace_back(meta.data(), mx::Shape{16}, mx::int32);
    // Pass the start of each tail range plus a final sentinel to the same kernel.
    static const auto kernel = vf::metal_kernel(
        "vf_glm53_pool_compress_4_cohort",
        {"keys", "gate", "ape", "kt0", "kt1", "kt2", "kt3", "gt0", "gt1", "gt2", "gt3", "meta"},
        {"pools_out", "keys_out", "gate_out"},
        R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const uint lane = thread_position_in_grid.x;
            const int packet = int(thread_position_in_grid.y);
            const bool is_tail = packet >= meta[14];
            const int row = is_tail ? packet - meta[14] : packet;
            const int s = is_tail ? (row >= meta[15] ? 3 : row >= meta[11] ? 2 : row >= meta[7] ? 1 : 0)
                                  : (row >= meta[10] ? 3 : row >= meta[6] ? 2 : row >= meta[2] ? 1 : 0);
            const int first = meta[4 * s];
            const int tail = meta[4 * s + 1];
            const int pool_start = s == 0 ? 0 : meta[4 * s - 2];
            const int complete = meta[4 * s + 2] - pool_start;
            const device bfloat* kt = s == 0 ? kt0 : s == 1 ? kt1 : s == 2 ? kt2 : kt3;
            const device bfloat* gt = s == 0 ? gt0 : s == 1 ? gt1 : s == 2 ? gt2 : gt3;
            const device packed_bfloat4* a4 = (const device packed_bfloat4*)ape;
            if (is_tail) {
                const int r = complete * 4 + row - meta[4 * s + 3];
                const size_t src = size_t(r < tail ? r : first + r - tail) * 32ul + lane;
                const size_t dst = size_t(row) * 32ul + lane;
                ((device packed_bfloat4*)keys_out)[dst] =
                    ((const device packed_bfloat4*)(r < tail ? kt : keys))[src];
                ((device packed_bfloat4*)gate_out)[dst] =
                    ((const device packed_bfloat4*)(r < tail ? gt : gate))[src];
                return;
            }
            bfloat4 kb[4];
            float4 lf[4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const int input = (row - pool_start) * 4 + r;
                const size_t src = size_t(input < tail ? input : first + input - tail) * 32ul + lane;
                kb[r] = bfloat4(((const device packed_bfloat4*)(input < tail ? kt : keys))[src]);
                const bfloat4 gv = bfloat4(((const device packed_bfloat4*)(input < tail ? gt : gate))[src]);
                const bfloat4 av = bfloat4(a4[r * 32 + lane]);
                lf[r] = float4(bfloat4(gv.x + av.x, gv.y + av.y, gv.z + av.z, gv.w + av.w));
            }
            const float4 mxv = max(max(lf[0], lf[1]), max(lf[2], lf[3]));
            const float4 e0 = metal::precise::exp(lf[0] - mxv);
            const float4 e1 = metal::precise::exp(lf[1] - mxv);
            const float4 e2 = metal::precise::exp(lf[2] - mxv);
            const float4 e3 = metal::precise::exp(lf[3] - mxv);
            const float4 sum_e = e0 + e1 + e2 + e3;
            const bfloat4 p0 = bfloat4(e0 / sum_e);
            const bfloat4 p1 = bfloat4(e1 / sum_e);
            const bfloat4 p2 = bfloat4(e2 / sum_e);
            const bfloat4 p3 = bfloat4(e3 / sum_e);
            const bfloat4 m0 = p0 * kb[0];
            const bfloat4 m1 = p1 * kb[1];
            const bfloat4 m2 = p2 * kb[2];
            const bfloat4 m3 = p3 * kb[3];
            bfloat4 acc = bfloat4(bfloat(0.0f));
            acc = acc + m0;
            acc = acc + m1;
            acc = acc + m2;
            acc = acc + m3;
            ((device packed_bfloat4*)pools_out)[size_t(row) * 32ul + lane] = packed_bfloat4(acc);
        )metal",
        "", true);
    // The 2D dispatch can use the pool count directly without specializing by shape.
    const int tail_storage = std::max(1, tail_rows);
    const auto out = kernel(inputs,
        {{pools, index_dim}, {tail_storage, index_dim}, {tail_storage, index_dim}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {32, pools + tail_rows, 1}, {32, 1, 1}, {},
        std::nullopt, false, {});
    std::vector<Array> local_slabs;
    bool local_retired = false;
    auto* slabs = release_slabs ? release_slabs : &local_slabs;
    auto* retired = retired_slab ? retired_slab : &local_retired;
    int pool_start = 0;
    for (size_t n = 0; n < segments.size(); ++n) {
        auto& cache = *segments[n].cache;
        const int end = meta[n * 4 + 2];
        if (end > pool_start) {
            cache.pools.append(row_slice(out[0], pool_start, end), slabs, retired);
        }
        pool_start = end;
        const int tail_start = meta[n * 4 + 3];
        const int tail_end = n + 1 < segments.size() ? meta[n * 4 + 7] : tail_rows;
        if (tail_start < tail_end) {
            cache.keys_tail = row_slice(out[1], tail_start, tail_end);
            cache.gate_tail = row_slice(out[2], tail_start, tail_end);
        } else {
            cache.keys_tail.reset();
            cache.gate_tail.reset();
        }
    }
    if (release_slabs == nullptr && retired_slab == nullptr) {
        retire_grown_rows_slabs(local_slabs, local_retired);
    }
    pool_compress_fused_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

inline void prewarm_cohort_pools() {
    if (!cohort_pools_enabled()) return;
    const auto keys = glm_proj::random_rows({16, index_dim}, 0x70726568u);
    const auto tail = glm_proj::random_rows({3, index_dim}, 0x70726569u);
    const auto ape = row_slice(keys, 0, pool_width);
    mx::eval(keys, tail);
    Cache first, second;
    first.keys_tail = first.gate_tail = tail;
    second.keys_tail = second.gate_tail = tail;
    const std::array segments{PoolSegment{&first, 0, 8}, PoolSegment{&second, 8, 8}};
    struct Restore {
        bool counted = false;
        ~Restore() {
            if (counted) pool_compress_fused_hits.fetch_sub(1, std::memory_order_relaxed);
        }
    } restore;
    restore.counted = try_append_pools_cohort(keys, keys, ape, segments);
    if (restore.counted) {
        mx::eval(first.pools.active(), second.pools.active(), *first.keys_tail, *second.gate_tail);
    }
}

inline void append_pools_normed(const Weights& w, const std::string& name, Array keys,
                                Array gate, Cache& cache,
                                std::vector<Array>* release_slabs = nullptr,
                                bool* retired_slab = nullptr) {
    if (cache.keys_tail && keys.ndim() == 2 && keys.shape(0) >= pool_width &&
        cohort_pools_enabled()) {
        const std::array segments{PoolSegment{&cache, 0, keys.shape(0)}};
        if (try_append_pools_cohort(keys, gate, w.get(name + ".index_kpool_compress_ape"),
                                    segments, release_slabs, retired_slab)) {
            return;
        }
    }
    if (cache.keys_tail) {
        keys = mx::concatenate({*cache.keys_tail, keys}, 0);
        gate = mx::concatenate({*cache.gate_tail, gate}, 0);
    }
    const int n = keys.shape(0);
    const int complete = n / pool_width * pool_width;
    if (complete > 0) {
        auto k_comp = (complete == n) ? keys : row_slice(keys, 0, complete);
        auto g_comp = (complete == n) ? gate : row_slice(gate, 0, complete);
        cache.pools.append(
            compress_pools_4(k_comp, g_comp, w.get(name + ".index_kpool_compress_ape")),
            release_slabs, retired_slab);
    }
    if (n > complete) {
        cache.keys_tail = row_slice(keys, complete, n);
        cache.gate_tail = row_slice(gate, complete, n);
    } else {
        cache.keys_tail.reset();
        cache.gate_tail.reset();
    }
}

inline void append_pools(const Weights& w, const std::string& name, const Array& raw,
                         Array gate, Cache& cache,
                         std::vector<Array>* release_slabs = nullptr,
                         bool* retired_slab = nullptr) {
    auto keys = mx::fast::layer_norm(raw, w.get(name + ".k_norm.weight"), w.get(name + ".k_norm.bias"), 1e-6f);
    append_pools_normed(w, name, std::move(keys), std::move(gate), cache,
                        release_slabs, retired_slab);
}

struct PoolFirstSnapshot {
    int pools_length = 0;
    bool pools_present = false;
    std::optional<Array> keys_tail;
    std::optional<Array> gate_tail;
};

// Cross-lane batched k_norm + pool tail merge and 4-row compression for W in [2, 4] lanes
// with rpl in {1, 2}. When rpl == 2 and first_snaps is non-empty, records each lane's
// rollback snapshot after its first row without splitting into two dispatches per lane.
inline void append_pools_lanes(const Weights& w, const std::string& name, const Array& raw_keys,
                               const Array& gate_all, std::span<Cache* const> caches, int rpl,
                               std::span<PoolFirstSnapshot> first_snaps = {}) {
    const int width = static_cast<int>(caches.size());
    if (width == 0) {
        return;
    }
    const auto fallback = [&] {
        for (int l = 0; l < width; ++l) {
            const int r0 = l * rpl;
            append_pools(w, name, row_slice(raw_keys, r0, r0 + 1),
                         row_slice(gate_all, r0, r0 + 1), *caches[l]);
            if (rpl == 2) {
                if (!first_snaps.empty()) {
                    first_snaps[l] = {
                        caches[l]->pools.size(),
                        caches[l]->pools.storage().has_value(),
                        caches[l]->keys_tail,
                        caches[l]->gate_tail,
                    };
                }
                append_pools(w, name, row_slice(raw_keys, r0 + 1, r0 + 2),
                             row_slice(gate_all, r0 + 1, r0 + 2), *caches[l]);
            }
        }
    };

    if (!append_pools_batch_enabled() || mx::default_device() != mx::Device::gpu ||
        width < 2 || width > 4 || (rpl != 1 && rpl != 2) ||
        (!first_snaps.empty() && (rpl != 2 || static_cast<int>(first_snaps.size()) != width))) {
        fallback();
        return;
    }
    const auto& k_norm_w = w.get(name + ".k_norm.weight");
    const auto& k_norm_b = w.get(name + ".k_norm.bias");
    const auto& ape = w.get(name + ".index_kpool_compress_ape");
    bool ok = raw_keys.ndim() == 2 && gate_all.ndim() == 2 && ape.ndim() == 2 &&
              raw_keys.shape(0) == width * rpl && raw_keys.shape(1) == index_dim &&
              gate_all.shape() == raw_keys.shape() &&
              ape.shape() == mx::Shape{pool_width, index_dim} &&
              raw_keys.dtype() == mx::bfloat16 && gate_all.dtype() == mx::bfloat16 &&
              ape.dtype() == mx::bfloat16 &&
              is_known_row_contiguous(raw_keys) && is_known_row_contiguous(gate_all) &&
              is_known_row_contiguous(ape);
    std::array<int32_t, 12> meta_host{};
    meta_host.fill(-1);
    for (int l = 0; l < 4; ++l) {
        meta_host[static_cast<size_t>(l)] = 0;
    }
    int total_tail_rows = 0;
    int total_pools = 0;
    const bool need_first = !first_snaps.empty();
    for (int l = 0; ok && l < width; ++l) {
        const auto& cache = *caches[l];
        if (cache.keys_tail.has_value() != cache.gate_tail.has_value()) {
            ok = false;
            break;
        }
        int t = 0;
        if (cache.keys_tail) {
            const auto& kt = *cache.keys_tail;
            const auto& gt = *cache.gate_tail;
            t = kt.ndim() == 2 ? kt.shape(0) : -1;
            if (kt.ndim() != 2 || gt.ndim() != 2 || t < 1 || t >= pool_width ||
                kt.shape(1) != index_dim || gt.shape() != kt.shape() ||
                kt.dtype() != mx::bfloat16 || gt.dtype() != mx::bfloat16 ||
                !is_known_row_contiguous(kt) || !is_known_row_contiguous(gt)) {
                ok = false;
                break;
            }
        }
        meta_host[static_cast<size_t>(l)] = t;
        int tail_rows = 0;
        if (rpl == 1) {
            tail_rows = (t < 3) ? (t + 1) : 0;
        } else {
            if (t == 0) {
                tail_rows = 2;
            } else if (t == 1) {
                tail_rows = 3;
            } else if (t == 2) {
                tail_rows = need_first ? 3 : 0;
            } else {
                tail_rows = 1;
            }
        }
        if (tail_rows > 0) {
            meta_host[static_cast<size_t>(4 + l)] = total_tail_rows;
            total_tail_rows += tail_rows;
        }
        if (t + rpl >= pool_width) {
            meta_host[static_cast<size_t>(8 + l)] = total_pools;
            total_pools += 1;
        }
    }
    if (!ok) {
        fallback();
        return;
    }

    auto normed = mx::fast::layer_norm(raw_keys, k_norm_w, k_norm_b, 1e-6f);
    if (normed.dtype() != mx::bfloat16 || !is_known_row_contiguous(normed)) {
        fallback();
        return;
    }

    const int pools_out_rows = std::max(1, total_pools);
    const int tails_out_rows = std::max(1, total_tail_rows);
    const Array meta(meta_host.data(), {12}, mx::int32);
    const Array& kt0 = (meta_host[0] > 0) ? *caches[0]->keys_tail : normed;
    const Array& kt1 = (width > 1 && meta_host[1] > 0) ? *caches[1]->keys_tail : normed;
    const Array& kt2 = (width > 2 && meta_host[2] > 0) ? *caches[2]->keys_tail : normed;
    const Array& kt3 = (width > 3 && meta_host[3] > 0) ? *caches[3]->keys_tail : normed;
    const Array& gt0 = (meta_host[0] > 0) ? *caches[0]->gate_tail : gate_all;
    const Array& gt1 = (width > 1 && meta_host[1] > 0) ? *caches[1]->gate_tail : gate_all;
    const Array& gt2 = (width > 2 && meta_host[2] > 0) ? *caches[2]->gate_tail : gate_all;
    const Array& gt3 = (width > 3 && meta_host[3] > 0) ? *caches[3]->gate_tail : gate_all;

    static const auto kernel = vf::metal_kernel(
        "vf_glm53_append_pools_lanes",
        {"keys", "gate", "ape", "kt0", "kt1", "kt2", "kt3", "gt0", "gt1", "gt2", "gt3", "meta"},
        {"pools_out", "tails_k_out", "tails_g_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint w_idx = thread_position_in_grid.y;
        const uint lane = thread_position_in_grid.x;
        if (lane >= 32u) return;

        const device packed_bfloat4* kt =
            w_idx == 0u ? (const device packed_bfloat4*)kt0 :
            w_idx == 1u ? (const device packed_bfloat4*)kt1 :
            w_idx == 2u ? (const device packed_bfloat4*)kt2 :
                          (const device packed_bfloat4*)kt3;
        const device packed_bfloat4* gt =
            w_idx == 0u ? (const device packed_bfloat4*)gt0 :
            w_idx == 1u ? (const device packed_bfloat4*)gt1 :
            w_idx == 2u ? (const device packed_bfloat4*)gt2 :
                          (const device packed_bfloat4*)gt3;
        const device packed_bfloat4* k_in =
            (const device packed_bfloat4*)keys + size_t(w_idx) * (size_t(RPL) * 32ul);
        const device packed_bfloat4* g_in =
            (const device packed_bfloat4*)gate + size_t(w_idx) * (size_t(RPL) * 32ul);
        const device packed_bfloat4* a4 = (const device packed_bfloat4*)ape;
        device packed_bfloat4* p_base = (device packed_bfloat4*)pools_out;
        device packed_bfloat4* tk_base = (device packed_bfloat4*)tails_k_out;
        device packed_bfloat4* tg_base = (device packed_bfloat4*)tails_g_out;

        const int t = meta[w_idx];
        const int tail_off = meta[4u + w_idx];
        const int pool_off = meta[8u + w_idx];
        const bfloat4 zero4 = bfloat4(bfloat(0.0f));
        if (w_idx == 0u) {
            if (meta[8u] < 0 && meta[9u] < 0 && meta[10u] < 0 && meta[11u] < 0) {
                p_base[lane] = packed_bfloat4(zero4);
            }
            if (meta[4u] < 0 && meta[5u] < 0 && meta[6u] < 0 && meta[7u] < 0) {
                tk_base[lane] = packed_bfloat4(zero4);
                tg_base[lane] = packed_bfloat4(zero4);
            }
        }

        bfloat4 kb[5];
        bfloat4 gb[5];
        for (int r = 0; r < t; ++r) {
            kb[r] = bfloat4(kt[size_t(r) * 32ul + size_t(lane)]);
            gb[r] = bfloat4(gt[size_t(r) * 32ul + size_t(lane)]);
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPL; ++r) {
            kb[t + r] = bfloat4(k_in[size_t(r) * 32ul + size_t(lane)]);
            gb[t + r] = bfloat4(g_in[size_t(r) * 32ul + size_t(lane)]);
        }

        if (pool_off >= 0) {
            float4 lf[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const bfloat4 gv = gb[r];
                const bfloat4 av = bfloat4(a4[r * 32u + lane]);
                lf[r] = float4(bfloat4(gv.x + av.x, gv.y + av.y, gv.z + av.z, gv.w + av.w));
            }
            const float4 mxv = max(max(lf[0], lf[1]), max(lf[2], lf[3]));
            const float4 e0 = metal::precise::exp(lf[0] - mxv);
            const float4 e1 = metal::precise::exp(lf[1] - mxv);
            const float4 e2 = metal::precise::exp(lf[2] - mxv);
            const float4 e3 = metal::precise::exp(lf[3] - mxv);
            const float4 sum_e = e0 + e1 + e2 + e3;
            const bfloat4 p0 = bfloat4(e0 / sum_e);
            const bfloat4 p1 = bfloat4(e1 / sum_e);
            const bfloat4 p2 = bfloat4(e2 / sum_e);
            const bfloat4 p3 = bfloat4(e3 / sum_e);
            const bfloat4 m0 = p0 * kb[0];
            const bfloat4 m1 = p1 * kb[1];
            const bfloat4 m2 = p2 * kb[2];
            const bfloat4 m3 = p3 * kb[3];
            bfloat4 acc = bfloat4(bfloat(0.0f));
            acc = acc + m0;
            acc = acc + m1;
            acc = acc + m2;
            acc = acc + m3;
            p_base[size_t(pool_off) * 32ul + size_t(lane)] = packed_bfloat4(acc);
        }

        if (tail_off >= 0) {
            device packed_bfloat4* tk_out = tk_base + size_t(tail_off) * 32ul;
            device packed_bfloat4* tg_out = tg_base + size_t(tail_off) * 32ul;
            if (RPL == 1) {
                for (int r = 0; r <= t; ++r) {
                    tk_out[size_t(r) * 32ul + size_t(lane)] = packed_bfloat4(kb[r]);
                    tg_out[size_t(r) * 32ul + size_t(lane)] = packed_bfloat4(gb[r]);
                }
            } else {
                if (t == 0) {
                    tk_out[lane] = packed_bfloat4(kb[0]);
                    tg_out[lane] = packed_bfloat4(gb[0]);
                    tk_out[32u + lane] = packed_bfloat4(kb[1]);
                    tg_out[32u + lane] = packed_bfloat4(gb[1]);
                } else if (t == 1 || t == 2) {
                    tk_out[lane] = packed_bfloat4(kb[0]);
                    tg_out[lane] = packed_bfloat4(gb[0]);
                    tk_out[32u + lane] = packed_bfloat4(kb[1]);
                    tg_out[32u + lane] = packed_bfloat4(gb[1]);
                    tk_out[64u + lane] = packed_bfloat4(kb[2]);
                    tg_out[64u + lane] = packed_bfloat4(gb[2]);
                } else {
                    tk_out[lane] = packed_bfloat4(kb[4]);
                    tg_out[lane] = packed_bfloat4(gb[4]);
                }
            }
        }
        )metal",
        "",
        true);

    auto outs = kernel(
        {normed, gate_all, ape, kt0, kt1, kt2, kt3, gt0, gt1, gt2, gt3, meta},
        {{pools_out_rows, index_dim}, {tails_out_rows, index_dim}, {tails_out_rows, index_dim}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {32, width, 1},
        {32, width, 1},
        {{"RPL", rpl}},
        std::nullopt,
        false,
        {});
    append_pools_batch_hits.fetch_add(1, std::memory_order_relaxed);
    const auto& pools_out = outs[0];
    const auto& tails_k_out = outs[1];
    const auto& tails_g_out = outs[2];

    std::vector<Array> release_slabs;
    bool retired_slab = false;
    for (int l = 0; l < width; ++l) {
        auto& cache = *caches[l];
        const int t = meta_host[static_cast<size_t>(l)];
        const int base = meta_host[static_cast<size_t>(4 + l)];
        const int pool_off = meta_host[static_cast<size_t>(8 + l)];
        const int pools_before = cache.pools.size();
        const bool pools_present_before = cache.pools.storage().has_value();
        if (rpl == 1) {
            if (pool_off >= 0) {
                cache.pools.append(row_slice(pools_out, pool_off, pool_off + 1),
                                   &release_slabs, &retired_slab);
                cache.keys_tail.reset();
                cache.gate_tail.reset();
            } else {
                cache.keys_tail = row_slice(tails_k_out, base, base + t + 1);
                cache.gate_tail = row_slice(tails_g_out, base, base + t + 1);
            }
        } else {
            if (t == 0) {
                if (need_first) {
                    first_snaps[l] = {
                        pools_before, pools_present_before,
                        row_slice(tails_k_out, base, base + 1),
                        row_slice(tails_g_out, base, base + 1),
                    };
                }
                cache.keys_tail = row_slice(tails_k_out, base, base + 2);
                cache.gate_tail = row_slice(tails_g_out, base, base + 2);
            } else if (t == 1) {
                if (need_first) {
                    first_snaps[l] = {
                        pools_before, pools_present_before,
                        row_slice(tails_k_out, base, base + 2),
                        row_slice(tails_g_out, base, base + 2),
                    };
                }
                cache.keys_tail = row_slice(tails_k_out, base, base + 3);
                cache.gate_tail = row_slice(tails_g_out, base, base + 3);
            } else if (t == 2) {
                if (need_first) {
                    first_snaps[l] = {
                        pools_before, pools_present_before,
                        row_slice(tails_k_out, base, base + 3),
                        row_slice(tails_g_out, base, base + 3),
                    };
                }
                cache.pools.append(row_slice(pools_out, pool_off, pool_off + 1),
                                   &release_slabs, &retired_slab);
                cache.keys_tail.reset();
                cache.gate_tail.reset();
            } else {
                cache.pools.append(row_slice(pools_out, pool_off, pool_off + 1),
                                   &release_slabs, &retired_slab);
                if (need_first) {
                    first_snaps[l] = {
                        pools_before + 1, cache.pools.storage().has_value(),
                        std::nullopt, std::nullopt,
                    };
                }
                cache.keys_tail = row_slice(tails_k_out, base, base + 1);
                cache.gate_tail = row_slice(tails_g_out, base, base + 1);
            }
        }
    }
    retire_grown_rows_slabs(release_slabs, retired_slab);
}

inline Array expand_pool_indices(Array chosen, const Array& valid, const Array& end,
                                 const Array& complete, int pools, int top, int rows, int context) {
    chosen = mx::sort(mx::where(valid,mx::astype(chosen,mx::int32),Array(pools)),1);
    auto ids = mx::expand_dims(chosen,-1) * pool_width + mx::arange(pool_width,mx::int32);
    ids = mx::where((ids < context) & mx::expand_dims(chosen < pools, -1),ids,Array(-1));
    ids = mx::reshape(ids,{rows,top*pool_width});
    auto tail = mx::expand_dims(complete * pool_width,1) + mx::arange(pool_width-1,mx::int32);
    tail = mx::where(tail < mx::expand_dims(end,1),tail,Array(-1));
    return mx::concatenate({ids,tail},-1);
}

inline bool persist_decode_pool_scores() {
    const auto* flag = std::getenv("VESPERFORGE_GLM_FUSED_POOL_SCORE");
    return !flag || std::string_view(flag) != "0";
}

inline Array pool_scores(const Array& q, const Array& weights, const Array& bank) {
    auto dots = mx::matmul(mx::transpose(fp32(q),{1,0,2}), mx::transpose(bank));
    auto weight = mx::expand_dims(mx::transpose(fp32(weights)), -1);
    return mx::sum(mx::maximum(dots,Array(0.0f)) * weight,0);
}

inline Array select_from_scores(Array scores, int past, int rows, int context) {
    const int pools = scores.shape(1);
    const int top = std::min(pools, pool_budget);
    auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    auto complete = mx::floor_divide(end, Array(pool_width));
    auto range = mx::arange(pools, mx::int32);
    auto visible = range < mx::expand_dims(complete, 1);
    scores = mx::where(visible, scores, Array(-std::numeric_limits<float>::infinity(), scores.dtype()));
    auto chosen = columns(mx::argpartition(-scores, top - 1, -1), 0, top);
    auto valid = mx::take_along_axis(visible, chosen, 1);
    auto ids = expand_pool_indices(std::move(chosen), valid, end, complete, pools, top, rows, context);
    glm_prefill_phases::charge(glm_prefill_phases::mla_radix, ids);
    return ids;
}

inline Array select(const Array& q, const Array& weights, const Array& bank,
                    int past, int rows, int context) {
    // Serving accumulates the dots and head scores in FP32, then rounds each pool score once.
    auto scores = mx::astype(pool_scores(q, weights, bank), q.dtype());
    glm_prefill_phases::charge(glm_prefill_phases::mla_score, scores);
    return select_from_scores(std::move(scores), past, rows, context);
}

// Short-query scoring uses the oMLX GLM5-Next 8x8 FP32 SIMD-group tiling
// (Apache-2.0, native/vendor/omlx_glm/LICENSE). Keep the per-head scores in
// threadgroup memory and round the reduced score only once, like select().
// The bank may be BF16 or FP32: each key converts to FP32 before the first product,
// so a BF16 bank scores bitwise like its FP32 promotion while reading half the bytes.
inline Array decode_pool_scores(const Array& q, const Array& weights, const Array& bank) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_pool_scores", {"query", "weights", "bank"}, {"scores"}, R"metal(
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint tid = thread_position_in_threadgroup.x;
        const int first = int(threadgroup_position_in_grid.x) * 8;
        const int pools = int(bank_shape[0]);
        const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
        threadgroup float dots[32][8][8];

        simdgroup_matrix<float, 8, 8> keys[16];
        for (int tile = 0; tile < 16; ++tile) {
            float2 values(0);
            for (int col = 0; col < 2; ++col) {
                const int pool = first + int(fragment_col) + col;
                if (pool < pools) {
                    values[col] = float(bank[size_t(pool) * 128 + tile * 8 + fragment_row]);
                }
            }
            reinterpret_cast<thread float2&>(keys[tile].thread_elements()) = values;
        }
        for (int head = int(group); head < 32; head += 8) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (int tile = 0; tile < 16; ++tile) {
                float2 values(0);
                if (fragment_row < ROWS) {
                    const device T* input = query + (fragment_row * 32 + head) * 128
                        + tile * 8 + fragment_col;
                    values = float2(float(input[0]), float(input[1]));
                }
                simdgroup_matrix<float, 8, 8> queries;
                reinterpret_cast<thread float2&>(queries.thread_elements()) = values;
                simdgroup_multiply_accumulate(acc, queries, keys[tile], acc);
            }
            const float2 values = reinterpret_cast<thread float2&>(acc.thread_elements());
            dots[head][fragment_row][fragment_col] = values[0];
            dots[head][fragment_row][fragment_col + 1] = values[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int row = int(tid) / 8;
        const int col = int(tid) % 8;
        if (row < ROWS && first + col < pools) {
            float sum = 0.0f;
            for (int head = 0; head < 32; ++head) {
                const float dot = dots[head][row][col];
                const float positive = isnan(dot) ? dot : max(dot, 0.0f);
                sum += positive * float(weights[row * 32 + head]);
            }
            scores[size_t(row) * pools + first + col] = T(sum);
        }
        )metal", "#include <metal_simdgroup_matrix>\n");
    const int rows = q.shape(0), pools = bank.shape(0);
    return kernel({q, weights, bank}, {{rows, pools}}, {q.dtype()},
                  {((pools + 7) / 8) * 256, 1, 1}, {256, 1, 1},
                  {{"T", q.dtype()}, {"B", bank.dtype()}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

// M5 Max, L = 200,000, one row, BF16 bank (tests/native_glm_longctx.cpp --sweep):
// row-tiled 300-302 us per layer; direct keys 81-99 us at 8..64 pools per group;
// staged keys 61-64 us at 16 pools, 68-70 at 8 and 78-81 at 32.
inline constexpr bool decode_head_tiles_stage = true;
inline constexpr int decode_head_tiles_pools = 16;

// VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC=0 selects the scalar PAD=129 head-tiled
// pool scoring kernel for A/B comparison.
inline bool decode_head_tiles_vec_enabled() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_DECODE_HEAD_TILES_VEC", true);
}

inline constexpr const char* decode_pool_scores_vec_header = R"metal(
#include <metal_simdgroup_matrix>
template <typename Elem> struct GlmPackTraits;
template <> struct GlmPackTraits<bfloat> {
    using pack4 = packed_bfloat4;
    using vec4 = bfloat4;
    using pack2 = packed_bfloat2;
    using vec2 = bfloat2;
};
template <> struct GlmPackTraits<float> {
    using pack4 = packed_float4;
    using vec4 = float4;
    using pack2 = packed_float2;
    using vec2 = float2;
};
template <> struct GlmPackTraits<half> {
    using pack4 = packed_half4;
    using vec4 = half4;
    using pack2 = packed_half2;
    using vec2 = half2;
};
)metal";

// Same dots and head reduction as decode_pool_scores, with the 8x8 SIMD-group tiles
// laid out as [8 heads x 8 dims] x [8 dims x 8 pools] instead of [8 query rows x 8 dims]:
// at one to four decode rows the row layout leaves 4..7 of 8 fragment rows empty, so the
// head layout issues 8 / ROWS times fewer multiplies. Each dot still accumulates the
// sixteen 8-dim tiles in order from zero, and the per-pool sum walks heads 0..31 as
// before. A threadgroup of 4 * ROWS SIMD-groups (row, 8-head block) covers P pools.
// stage: copy each threadgroup's keys to threadgroup memory first (in the bank's own
// type) instead of reading the fragments from device memory. pools_per_group: pools per
// threadgroup (0 picks the default).
inline Array decode_pool_scores_heads(const Array& q, const Array& weights, const Array& bank,
                                      int stage = -1, int pools_per_group = 0) {
    static const auto scalar_kernel = vf::metal_kernel(
        "vf_glm_decode_pool_scores_heads_scalar", {"query", "weights", "bank"}, {"scores"}, R"metal(
        #pragma clang fp contract(off)
        constexpr int D = 128, PAD = D + 1;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint tid = thread_position_in_threadgroup.x;
        constexpr uint threads = 4 * ROWS * 32;
        const int first = int(threadgroup_position_in_grid.x) * P;
        const int pools = int(bank_shape[0]);
        const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
        threadgroup B keys[STAGE ? P * PAD : 1];
        threadgroup float dots[ROWS * 32][P];

        if (STAGE) {
            for (uint i = tid; i < uint(P * D); i += threads) {
                const int pool = first + int(i / D);
                keys[(i / D) * PAD + i % D] = pool < pools ? bank[size_t(pool) * D + i % D] : B(0);
            }
        }
        // SIMD-group (row, head block): its query fragments stay in registers.
        const uint row = group / 4;
        const uint heads = (group % 4) * 8;
        simdgroup_matrix<float, 8, 8> queries[16];
        for (int tile = 0; tile < 16; ++tile) {
            const device T* input = query + (row * 32 + heads + fragment_row) * D
                + tile * 8 + fragment_col;
            const float2 values = float2(float(input[0]), float(input[1]));
            reinterpret_cast<thread float2&>(queries[tile].thread_elements()) = values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int block = 0; block < P / 8; ++block) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (int tile = 0; tile < 16; ++tile) {
                float2 values(0.0f);
                if (STAGE) {
                    const threadgroup B* key = keys + (block * 8 + fragment_col) * PAD
                        + tile * 8 + fragment_row;
                    values = float2(float(key[0]), float(key[PAD]));
                } else {
                    for (int c = 0; c < 2; ++c) {
                        const int pool = first + block * 8 + int(fragment_col) + c;
                        if (pool < pools) {
                            values[c] = float(bank[size_t(pool) * D + tile * 8 + fragment_row]);
                        }
                    }
                }
                simdgroup_matrix<float, 8, 8> k;
                reinterpret_cast<thread float2&>(k.thread_elements()) = values;
                simdgroup_multiply_accumulate(acc, queries[tile], k, acc);
            }
            const float2 values = reinterpret_cast<thread float2&>(acc.thread_elements());
            dots[row * 32 + heads + fragment_row][block * 8 + fragment_col] = values[0];
            dots[row * 32 + heads + fragment_row][block * 8 + fragment_col + 1] = values[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(ROWS * P)) {
            const uint r = tid / P;
            const uint col = tid % P;
            if (first + int(col) < pools) {
                float sum = 0.0f;
                for (int head = 0; head < 32; ++head) {
                    const float dot = dots[r * 32 + head][col];
                    const float positive = isnan(dot) ? dot : max(dot, 0.0f);
                    sum += positive * float(weights[r * 32 + head]);
                }
                scores[size_t(r) * pools + first + col] = T(sum);
            }
        }
        )metal", "#include <metal_simdgroup_matrix>\n");
    static const auto vec_kernel = vf::metal_kernel(
        "vf_glm_decode_pool_scores_heads", {"query", "weights", "bank"}, {"scores"}, R"metal(
        #pragma clang fp contract(off)
        constexpr int D = 128, PAD = 136, DOT_STRIDE = P + 1;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint tid = thread_position_in_threadgroup.x;
        constexpr uint threads = 4 * ROWS * 32;
        const int first = int(threadgroup_position_in_grid.x) * P;
        const int pools = int(bank_shape[0]);
        const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
        constexpr uint KEYS_BYTES = STAGE ? uint(P * PAD * sizeof(B)) : 16u;
        constexpr uint DOTS_BYTES = uint(ROWS * 32 * DOT_STRIDE * sizeof(float));
        constexpr uint SMEM_BYTES = KEYS_BYTES > DOTS_BYTES ? KEYS_BYTES : DOTS_BYTES;
        threadgroup uint4 smem[(SMEM_BYTES + 15u) / 16u];
        threadgroup B* keys = reinterpret_cast<threadgroup B*>(smem);

        if (STAGE) {
            threadgroup typename GlmPackTraits<B>::vec4* keys4 =
                reinterpret_cast<threadgroup typename GlmPackTraits<B>::vec4*>(smem);
            for (uint i4 = tid; i4 < uint(P * 32); i4 += threads) {
                const uint p_idx = i4 >> 5;
                const uint c4 = i4 & 31u;
                const int pool = first + int(p_idx);
                keys4[p_idx * 34u + c4] = pool < pools
                    ? typename GlmPackTraits<B>::vec4(
                          *(const device typename GlmPackTraits<B>::pack4*)(bank + size_t(pool) * D + (c4 << 2)))
                    : typename GlmPackTraits<B>::vec4(B(0));
            }
        }
        const uint row = group / 4;
        const uint heads = (group % 4) * 8;
        const device T* q_row = query + (row * 32 + heads + fragment_row) * D + fragment_col;
        simdgroup_matrix<float, 8, 8> queries[16];
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            const auto pair = typename GlmPackTraits<T>::vec2(
                *(const device typename GlmPackTraits<T>::pack2*)(q_row + tile * 8));
            reinterpret_cast<thread float2&>(queries[tile].thread_elements()) = float2(pair);
        }
        const float w_h = float(weights[row * 32 + heads + fragment_row]);
        if (STAGE) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float2 acc_vals[P / 8];
        for (int block = 0; block < P / 8; ++block) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (int tile = 0; tile < 16; ++tile) {
                float2 values(0.0f);
                if (STAGE) {
                    const threadgroup B* key = keys + (block * 8 + fragment_col) * PAD
                        + tile * 8 + fragment_row;
                    values = float2(float(key[0]), float(key[PAD]));
                } else {
                    for (int c = 0; c < 2; ++c) {
                        const int pool = first + block * 8 + int(fragment_col) + c;
                        if (pool < pools) {
                            values[c] = float(bank[size_t(pool) * D + tile * 8 + fragment_row]);
                        }
                    }
                }
                simdgroup_matrix<float, 8, 8> k;
                reinterpret_cast<thread float2&>(k.thread_elements()) = values;
                simdgroup_multiply_accumulate(acc, queries[tile], k, acc);
            }
            acc_vals[block] = reinterpret_cast<thread float2&>(acc.thread_elements());
        }
        if (STAGE) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* dots = reinterpret_cast<threadgroup float*>(smem);
        const uint dot_row = (row * 32 + heads + fragment_row) * DOT_STRIDE + fragment_col;
        #pragma unroll
        for (int block = 0; block < P / 8; ++block) {
            const float2 v = acc_vals[block];
            const float p0 = isnan(v.x) ? v.x : max(v.x, 0.0f);
            const float p1 = isnan(v.y) ? v.y : max(v.y, 0.0f);
            dots[dot_row + block * 8] = p0 * w_h;
            dots[dot_row + block * 8 + 1] = p1 * w_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(ROWS * P)) {
            const uint r = tid / P;
            const uint col = tid % P;
            if (first + int(col) < pools) {
                const threadgroup float* col_dots = dots + (r * 32) * DOT_STRIDE + col;
                float sum = 0.0f;
                #pragma unroll
                for (int head = 0; head < 32; ++head) {
                    sum += col_dots[head * DOT_STRIDE];
                }
                scores[size_t(r) * pools + first + col] = T(sum);
            }
        }
        )metal", decode_pool_scores_vec_header);
    const int rows = q.shape(0), pools = bank.shape(0);
    const bool staged = stage < 0 ? decode_head_tiles_stage : stage != 0;
    const int row_denom = rows <= 2 ? rows : (rows <= 4 ? 4 : 8);
    if (!decode_head_tiles_vec_enabled()) {
        // Threadgroup memory: dots take ROWS * 32 * P floats, staged keys P * 129 elements.
        const int limit = std::max(8, (staged ? 32 : 64) / row_denom);
        const int per_group = std::min(pools_per_group > 0 ? pools_per_group
                                                           : decode_head_tiles_pools, limit);
        return scalar_kernel({q, weights, bank}, {{rows, pools}}, {q.dtype()},
                             {((pools + per_group - 1) / per_group) * 128 * rows, 1, 1},
                             {128 * rows, 1, 1},
                             {{"T", q.dtype()}, {"B", bank.dtype()}, {"ROWS", rows},
                              {"P", per_group}, {"STAGE", staged}},
                             std::nullopt, false, {})[0];
    }
    const bool bf16_bank = bank.dtype() == mx::bfloat16;
    const int limit = std::max(8, staged
        ? ((bf16_bank ? 64 : 32) / row_denom)
        : (64 / row_denom));
    const int default_pools = (bf16_bank && rows <= 2) ? 32 : decode_head_tiles_pools;
    const int per_group = std::min(pools_per_group > 0 ? pools_per_group : default_pools, limit);
    return vec_kernel({q, weights, bank}, {{rows, pools}}, {q.dtype()},
                      {((pools + per_group - 1) / per_group) * 128 * rows, 1, 1},
                      {128 * rows, 1, 1},
                      {{"T", q.dtype()}, {"B", bank.dtype()}, {"ROWS", rows}, {"P", per_group},
                       {"STAGE", staged}},
                      std::nullopt, false, {})[0];
}

inline constexpr int decode_radix_max_words = 16;
inline constexpr int decode_max_radix_pools = decode_radix_max_words * 64 * 1024;

inline int decode_radix_words(int pools) {
    int words = 1;
    while (words * 64 * 1024 < pools) {
        words *= 2;
    }
    return words;
}

// VESPERFORGE_GLM_DECODE_FAST_SELECT=0 forces the 4-pass 8-bit baseline selector on all GPUs.
// VESPERFORGE_GLM_DECODE_FAST_SELECT=1 forces the fast radix selector on all GPUs.
// Unset (-1, auto) enables the fast selector on GPUs with <= 32 cores and uses the 8-bit
// baseline selector on GPUs with > 32 cores.
inline int decode_fast_select_mode() {
    const char* flag = std::getenv("VESPERFORGE_GLM_DECODE_FAST_SELECT");
    if (!flag || flag[0] == '\0') {
        return -1;
    }
    if (flag[0] == '0' && flag[1] == '\0') {
        return 0;
    }
    if (flag[0] == '1' && flag[1] == '\0') {
        return 1;
    }
    return -1;
}

inline bool decode_fast_select_enabled_for_cores(int32_t gpu_cores) {
    const int mode = decode_fast_select_mode();
    if (mode == 0) {
        return false;
    }
    if (mode == 1) {
        return true;
    }
    return gpu_cores <= 32;
}

inline bool decode_fast_select_enabled() {
    return decode_fast_select_enabled_for_cores(vf::device_gpu_cores());
}

// VESPERFORGE_GLM_DECODE_SELECT_SEG=0 disables multi-TG segmented radix selection
// for narrow decode batches and falls back to the single-TG radix path.
inline bool decode_select_seg_enabled() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_DECODE_SELECT_SEG", true);
}

// VESPERFORGE_GLM_DECODE_REFINE_BIN=0 disables refined high-bin partitioning in
// decode radix top-K and falls back to the uniform >> 5 map.
inline bool decode_refine_bin_enabled() {
    const char* flag = std::getenv("VESPERFORGE_GLM_DECODE_REFINE_BIN");
    return !flag || std::string_view(flag) != "0";
}

// VESPERFORGE_GLM_DECODE_SEG_MODE selects segmented decode radix scheduling for
// A/B runs: 0 forces the narrow-GPU schedule, 1 forces the wide-GPU schedule,
// and unset uses vf::device_gpu_cores() > 32.
inline int decode_seg_mode() {
    const char* flag = std::getenv("VESPERFORGE_GLM_DECODE_SEG_MODE");
    if (!flag || flag[0] == '\0') {
        return -1;
    }
    if (std::string_view(flag) == "0") {
        return 0;
    }
    if (std::string_view(flag) == "1") {
        return 1;
    }
    return -1;
}

inline constexpr uint32_t decode_hi_bin_host(uint32_t k) {
    if (k > 0xFFFFu) return 2048u;
    if (k < 0xBC00u) return k >> 7u;
    if (k < 0xC800u) return 376u + ((k - 0xBC00u) >> 1u);
    return 1912u + ((k - 0xC800u) >> 7u);
}

inline constexpr void decode_bin_range_host(uint32_t bin, uint32_t& base,
                                            uint32_t& rem_mask, uint32_t& lo_bins) {
    if (bin < 376u) {
        base = bin << 7u;
        rem_mask = 0x7Fu;
        lo_bins = 128u;
    } else if (bin < 1912u) {
        base = 0xBC00u + ((bin - 376u) << 1u);
        rem_mask = 0x01u;
        lo_bins = 2u;
    } else {
        base = 0xC800u + ((bin - 1912u) << 7u);
        rem_mask = 0x7Fu;
        lo_bins = 128u;
    }
}

inline const std::string& decode_bin_header() {
    static const std::string header = R"metal(
inline uint glm_decode_hi_bin(uint k) {
    if (k > 0xFFFFu) return 2048u;
    if (k < 0xBC00u) return k >> 7u;
    if (k < 0xC800u) return 376u + ((k - 0xBC00u) >> 1u);
    return 1912u + ((k - 0xC800u) >> 7u);
}
inline void glm_decode_bin_range(uint bin, thread uint& base, thread uint& rem_mask, thread uint& lo_bins) {
    if (bin < 376u)       { base = bin << 7u;                       rem_mask = 0x7Fu; lo_bins = 128u; }
    else if (bin < 1912u) { base = 0xBC00u + ((bin - 376u) << 1u);  rem_mask = 0x01u; lo_bins = 2u;   }
    else                  { base = 0xC800u + ((bin - 1912u) << 7u); rem_mask = 0x7Fu; lo_bins = 128u; }
}
)metal";
    return header;
}

inline Array decode_pool_indices_segmented(const Array& scores, const Array& bounds,
                                           int total_rows, int rows_per_lane, int max_pools,
                                           int segs) {
    segs = std::clamp(segs, 1, 16);
    static const auto seg_hist_kernel = vf::metal_kernel(
        "vf_glm_decode_radix_seg_hist",
        {"scores", "bounds", "params"}, {"part_hist"},
        R"metal(
        constexpr uint TG = TG1;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint SHARDS = HI_BINS <= 256u ? 4u : (HI_BINS <= 1024u ? 4u : 2u);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint rpl = uint(params[1]);
        const uint num_segs = uint(params[2]);
        if (row >= num_rows || seg >= num_segs) return;

        const uint batch_lane = row / rpl;
        const uint row_in_lane = row % rpl;
        const int past = bounds[batch_lane * 4u + 0u];
        const int bank_pools = bounds[batch_lane * 4u + 2u];
        const int score_stride = bounds[batch_lane * 4u + 3u];
        const int end = past + int(row_in_lane) + 1;
        const uint visible = end >= 4 ? min(uint(end / 4), uint(bank_pools)) : 0u;
        if (visible <= 512u) return;

        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 3u) & ~3u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        const device T* input = scores + size_t(row) * size_t(score_stride);
        device H* dst = part_hist + (size_t(row) * size_t(num_segs) + size_t(seg)) * HI_BINS;

        if (seg_start >= seg_stop) {
            for (uint b = tid; b < HI_BINS; b += TG) dst[b] = H(0);
            return;
        }

        threadgroup atomic_uint local_hist[SHARDS * HI_BINS];
        static_assert(sizeof(local_hist) <= 32 * 1024, "seg hist exceeds 32 KiB TG SRAM");
        for (uint i = tid; i < SHARDS * HI_BINS; i += TG) {
            atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto desc_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x7fffu;
            if (magnitude > 0x7f80u) return 0xffffu;
            const uint asc = (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu)
                                              : (uint(bits) | 0x8000u);
            return (~asc) & 0xffffu;
        };
        const uint shard_off = (group % SHARDS) * HI_BINS;
        const auto add_bin = [&](uint bin) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < HI_BINS && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&local_hist[shard_off + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 127u) & ~127u;
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint4 keys(0x10000u);
            if (i + 4u <= seg_stop) {
                const auto words = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                for (uint j = 0u; j < 4u; ++j) keys[j] = desc_key(words[j]);
            } else {
                for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                    keys[j] = desc_key(as_type<ushort>(input[i + j]));
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const uint bin = REFINE_BIN ? glm_decode_hi_bin(keys[j]) : (keys[j] >> LO_BITS);
                add_bin(bin);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < HI_BINS; b += TG) {
            uint sum = 0u;
            for (uint s = 0u; s < SHARDS; ++s) {
                sum += atomic_load_explicit(&local_hist[s * HI_BINS + b], memory_order_relaxed);
            }
            dst[b] = H(sum);
        }
        )metal", decode_bin_header());

    static const auto seg_capture_kernel = vf::metal_kernel(
        "vf_glm_decode_radix_seg_capture",
        {"scores", "bounds", "params", "part_hist"}, {"seg_meta", "seg_cands"},
        R"metal(
        constexpr uint TG = TG2;
        constexpr uint HI_BINS = 1u << HI_BITS;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint MAX_LO_BINS = REFINE_BIN ? 128u : LO_BINS_UNIFORM;
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : (LO_BITS + 1u);
        constexpr uint BPT = HI_BINS / TG;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint rpl = uint(params[1]);
        const uint num_segs = uint(params[2]);
        const uint cap_slots = uint(params[3]);
        if (row >= num_rows || seg >= num_segs) return;

        const uint batch_lane = row / rpl;
        const uint row_in_lane = row % rpl;
        const int past = bounds[batch_lane * 4u + 0u];
        const int bank_pools = bounds[batch_lane * 4u + 2u];
        const int score_stride = bounds[batch_lane * 4u + 3u];
        const int end = past + int(row_in_lane) + 1;
        const uint visible = end >= 4 ? min(uint(end / 4), uint(bank_pools)) : 0u;
        if (visible <= 512u) return;

        const uint top = 512u;
        const device H* row_hist = part_hist + size_t(row) * size_t(num_segs) * HI_BINS;

        threadgroup uint sg_vals[32];
        threadgroup uint tg_cutoff_bin, tg_need, tg_bucket_cnt, tg_strict_tot;
        threadgroup atomic_uint local_cnt;
        threadgroup atomic_uint lo_hist[MAX_LO_BINS * 4u];

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };
        const auto tg_sum = [&](uint v) -> uint {
            const uint s = simd_sum(v);
            if (lane == 0u) sg_vals[group] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint n_sg = TG / 32u;
                const uint x = lane < n_sg ? sg_vals[lane] : 0u;
                sg_vals[0] = simd_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint res = sg_vals[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return res;
        };

        uint tot_b[BPT], pre_b[BPT], my_b[BPT];
        uint thread_tot = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            tot_b[j] = 0u;
            pre_b[j] = 0u;
            my_b[j] = 0u;
        }
        const uint b0 = tid * BPT;
        for (uint s = 0u; s < num_segs; ++s) {
            const device H* sh = row_hist + size_t(s) * HI_BINS + b0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = uint(sh[j]);
                tot_b[j] += c;
                if (s < seg) pre_b[j] += c;
                if (s == seg) my_b[j] = c;
            }
        }
        for (uint j = 0u; j < BPT; ++j) thread_tot += tot_b[j];
        const uint before0 = tg_excl_scan(thread_tot);
        {
            uint bef = before0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = tot_b[j];
                if (bef < top && top <= bef + c) {
                    tg_cutoff_bin = b0 + j;
                    tg_need = top - bef;
                    tg_bucket_cnt = c;
                    tg_strict_tot = bef;
                }
                bef += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = tg_cutoff_bin;
        const uint need = tg_need;
        const uint bucket_cnt = tg_bucket_cnt;
        const uint strict_tot = tg_strict_tot;
        const uint total_cands = strict_tot + bucket_cnt;
        const bool overflow = total_cands > cap_slots;
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_decode_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;

        if (seg == 0u && tid == 0u) {
            device uint* meta = seg_meta + size_t(row) * 8u;
            meta[0] = overflow ? 1u : 0u;
            meta[1] = cutoff_bin;
            meta[2] = need;
            meta[3] = strict_tot;
            meta[4] = bucket_cnt;
            meta[5] = total_cands;
            meta[6] = visible;
            meta[7] = top;
        }

        const uint seg_span = (((visible + num_segs - 1u) / num_segs) + 3u) & ~3u;
        const uint seg_start = min(seg * seg_span, visible);
        const uint seg_stop = min(seg_start + seg_span, visible);
        const device T* input = scores + size_t(row) * size_t(score_stride);
        device uint* dst_cands = seg_cands + size_t(row) * size_t(cap_slots);

        const auto desc_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x7fffu;
            if (magnitude > 0x7f80u) return 0xffffu;
            const uint asc = (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu)
                                              : (uint(bits) | 0x8000u);
            return (~asc) & 0xffffu;
        };

        if (overflow) {
            // Compute per-segment low-bit histogram in place into seg_cands[row, seg * lo_bins..].
            uint my_cut = 0u;
            for (uint j = 0u; j < BPT; ++j) {
                if (b0 + j == cutoff_bin) my_cut = my_b[j];
            }
            const uint seg_cut_cnt = tg_sum(my_cut);
            device uint* lo_dst = dst_cands + size_t(seg) * lo_bins;
            if (seg_cut_cnt == 0u || seg_start >= seg_stop) {
                for (uint b = tid; b < lo_bins; b += TG) lo_dst[b] = 0u;
                return;
            }
            for (uint i = tid; i < lo_bins * 4u; i += TG) {
                atomic_store_explicit(&lo_hist[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint shard_off = (group % 4u) * lo_bins;
            const uint seg_len = seg_stop - seg_start;
            const uint loop_len = (seg_len + 127u) & ~127u;
            for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                const uint i = seg_start + off;
                uint4 keys(0x10000u);
                if (i + 4u <= seg_stop) {
                    const auto words = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                    for (uint j = 0u; j < 4u; ++j) keys[j] = desc_key(words[j]);
                } else {
                    for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                        keys[j] = desc_key(as_type<ushort>(input[i + j]));
                    }
                }
                for (uint j = 0u; j < 4u; ++j) {
                    const uint k = keys[j];
                    const uint bin = (k >= hi_base && k <= hi_end) ? (k - hi_base) : lo_bins;
                    const uint first = simd_broadcast_first(bin);
                    const bool uniform = simd_all(first == bin);
                    if (bin < lo_bins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(&lo_hist[shard_off + bin],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b < lo_bins; b += TG) {
                uint sum = 0u;
                for (uint s = 0u; s < 4u; ++s) {
                    sum += atomic_load_explicit(&lo_hist[s * lo_bins + b], memory_order_relaxed);
                }
                lo_dst[b] = sum;
            }
            return;
        }

        uint p_cands = 0u, m_cands = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            if (b0 + j <= cutoff_bin) {
                p_cands += pre_b[j];
                m_cands += my_b[j];
            }
        }
        const uint seg_pre_cands = tg_sum(p_cands);
        const uint seg_my_cands = tg_sum(m_cands);
        if (seg_my_cands == 0u || seg_start >= seg_stop) return;

        if (tid == 0u) atomic_store_explicit(&local_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto reserve_slots = [&](uint n) -> uint {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(&local_cnt, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = (seg_len + 127u) & ~127u;
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint4 keys(0x10000u);
            if (i + 4u <= seg_stop) {
                const auto words = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                for (uint j = 0u; j < 4u; ++j) keys[j] = desc_key(words[j]);
            } else {
                for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                    keys[j] = desc_key(as_type<ushort>(input[i + j]));
                }
            }
            uint cap_mask = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                cap_mask |= uint(keys[j] <= hi_end) << j;
            }
            uint slot = seg_pre_cands + reserve_slots(popcount(cap_mask));
            for (uint j = 0u; j < 4u; ++j) {
                if ((cap_mask & (1u << j)) != 0u) {
                    const uint k = keys[j];
                    const uint code = (k >= hi_base) ? ((k - hi_base) + 1u) : 0u;
                    dst_cands[slot++] = ((i + j) << CODE_SHIFT) | code;
                }
            }
        }
        )metal", decode_bin_header());

    static const auto seg_finish_kernel = vf::metal_kernel(
        "vf_glm_decode_radix_seg_finish",
        {"scores", "bounds", "params", "seg_meta", "seg_cands"}, {"ids"},
        R"metal(
        constexpr uint TG = 1024u;
        constexpr uint LO_BITS = 16u - HI_BITS;
        constexpr uint LO_BINS_UNIFORM = 1u << LO_BITS;
        constexpr uint LO_MASK_UNIFORM = LO_BINS_UNIFORM - 1u;
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : (LO_BITS + 1u);
        constexpr uint CODE_MASK = (1u << CODE_SHIFT) - 1u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.z;
        const uint num_rows = uint(params[0]);
        const uint rpl = uint(params[1]);
        const uint num_segs = uint(params[2]);
        const uint cap_slots = uint(params[3]);
        if (row >= num_rows) return;

        const uint batch_lane = row / rpl;
        const uint row_in_lane = row % rpl;
        const int past = bounds[batch_lane * 4u + 0u];
        const int context = bounds[batch_lane * 4u + 1u];
        const int bank_pools = bounds[batch_lane * 4u + 2u];
        const int score_stride = bounds[batch_lane * 4u + 3u];
        const int end = past + int(row_in_lane) + 1;
        const uint visible = end >= 4 ? min(uint(end / 4), uint(bank_pools)) : 0u;
        const uint top = min(512u, visible);
        device int* out = ids + size_t(row) * 2051u;

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0u; j < 4u; ++j) out[tid * 4u + j] = -1;
        }
        if (tid < 3u) {
            const int tail = (end / 4) * 4 + int(tid);
            out[2048u + tid] = (tail < end && tail < context) ? tail : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0u; j < 4u; ++j) {
                const int index = int(pool * 4u + j);
                out[slot * 4u + j] = index < context ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        threadgroup atomic_uint scratch[512];
        threadgroup atomic_uint selected_count;
        threadgroup uint selected[512];
        threadgroup uint ties_before[32], hits_before[32];
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        static_assert(sizeof(scratch) + sizeof(selected_count) + sizeof(selected) +
                      sizeof(ties_before) + sizeof(hits_before) + 4 * sizeof(uint) <= 32 * 1024,
                      "seg finish exceeds 32 KiB TG SRAM");

        const device uint* meta = seg_meta + size_t(row) * 8u;
        const uint overflow = meta[0];
        const uint cutoff_bin = meta[1];
        uint need = meta[2];
        const uint total_cands = meta[5];
        const device uint* src_cands = seg_cands + size_t(row) * size_t(cap_slots);
        uint hi_base = cutoff_bin << LO_BITS;
        uint lo_mask = LO_MASK_UNIFORM;
        uint lo_bins = LO_BINS_UNIFORM;
        if (REFINE_BIN) {
            glm_decode_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }

        const auto reserve_slots = [&](threadgroup atomic_uint* counter, uint n) {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        if (overflow == 0u) {
            if (tid < lo_bins) {
                atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < total_cands; j += TG) {
                const uint code = src_cands[j] & CODE_MASK;
                if (code > 0u) {
                    atomic_fetch_add_explicit(&scratch[code - 1u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint lbpl = max(1u, lo_bins / 32u);
                uint counts[4];
                uint total = 0u;
                const uint base_bin = lane * lbpl;
                for (uint k = 0u; k < lbpl; ++k) {
                    const uint b = base_bin + k;
                    counts[k] = b < lo_bins
                        ? atomic_load_explicit(&scratch[b], memory_order_relaxed)
                        : 0u;
                    total += counts[k];
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint k = 0u; k < lbpl; ++k) {
                        if (need <= before + counts[k]) {
                            cutoff = hi_base + base_bin + k;
                            remaining = need - before;
                            bucket_count = counts[k];
                            break;
                        }
                        before += counts[k];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tie_code = (cutoff - hi_base) + 1u;
            need = remaining;
            uint max_tie_pool = visible;
            if (need < bucket_count) {
                uint id_prefix = 0u;
                uint id_need = need;
                const int first_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_shift; shift >= 0; shift -= 9) {
                    if (tid < 512u) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < total_cands; j += TG) {
                        const uint cand = src_cands[j];
                        const uint id = cand >> CODE_SHIFT;
                        if ((cand & CODE_MASK) == tie_code && (id >> (shift + 9)) == id_prefix) {
                            atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0u) {
                        uint counts[16];
                        uint total = 0u;
                        for (uint k = 0u; k < 16u; ++k) {
                            counts[k] = atomic_load_explicit(&scratch[lane * 16u + k],
                                                             memory_order_relaxed);
                            total += counts[k];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint k = 0u; k < 16u; ++k) {
                                if (id_need <= before + counts[k]) {
                                    tie_pool = (id_prefix << 9) | (lane * 16u + k);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += counts[k];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0u) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < total_cands; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < total_cands) {
                    const uint cand = src_cands[j];
                    const uint code = cand & CODE_MASK;
                    id = cand >> CODE_SHIFT;
                    keep = (code < tie_code) || (code == tie_code && id <= max_tie_pool);
                }
                const uint slot = reserve_slots(&selected_count, uint(keep));
                if (keep) selected[slot] = id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 256u) {
                for (uint size = 2u; size <= 64u; size *= 2u) {
                    for (uint stride = size / 2u; stride != 0u; stride /= 2u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 128u; size <= 512u; size *= 2u) {
                for (uint stride = size / 2u; stride >= 64u; stride /= 2u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 256u) {
                    for (uint stride = 32u; stride != 0u; stride /= 2u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < 512u) write_pool(tid, selected[tid]);
            return;
        }

        // Overflow fallback: reduce per-segment low-bit histograms written into seg_cands,
        // then emit ascending pool IDs from contiguous per-thread spans.
        if (tid < lo_bins) {
            uint sum = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                sum += src_cands[size_t(s) * lo_bins + tid];
            }
            atomic_store_explicit(&scratch[tid], sum, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const uint lbpl = max(1u, lo_bins / 32u);
            uint counts[4];
            uint total = 0u;
            const uint base_bin = lane * lbpl;
            for (uint k = 0u; k < lbpl; ++k) {
                const uint b = base_bin + k;
                counts[k] = b < lo_bins
                    ? atomic_load_explicit(&scratch[b], memory_order_relaxed)
                    : 0u;
                total += counts[k];
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < need && need <= before + total) {
                for (uint k = 0u; k < lbpl; ++k) {
                    if (need <= before + counts[k]) {
                        cutoff = hi_base + base_bin + k;
                        remaining = need - before;
                        break;
                    }
                    before += counts[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = cutoff;
        need = remaining;

        const auto desc_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x7fffu;
            if (magnitude > 0x7f80u) return 0xffffu;
            const uint asc = (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu)
                                              : (uint(bits) | 0x8000u);
            return (~asc) & 0xffffu;
        };
        const device T* input = scores + size_t(row) * size_t(score_stride);
        const uint span = (visible + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        uint ties = 0u, higher = 0u;
        for (uint i = start; i < stop; ++i) {
            const uint key = desc_key(as_type<ushort>(input[i]));
            ties += uint(key == prefix);
            higher += uint(key < prefix);
        }
        uint tie_rank = simd_prefix_exclusive_sum(ties);
        if (lane == 31u) ties_before[group] = tie_rank + ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint hits = higher + min(ties, need - min(need, tie_rank));
        uint slot = simd_prefix_exclusive_sum(hits);
        if (lane == 31u) hits_before[group] = slot + hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint i = start; i < stop; ++i) {
            const uint key = desc_key(as_type<ushort>(input[i]));
            if (key < prefix || (key == prefix && tie_rank++ < need)) {
                write_pool(slot++, i);
            }
        }
        )metal", decode_bin_header());

    constexpr int hi_bits = 11;
    constexpr int hi_bins = 1 << hi_bits;
    constexpr int tg1 = 512;
    constexpr int tg2 = 512;
    constexpr int cap_slots = 3584;
    const bool refine_bin = decode_refine_bin_enabled();
    const int seg_span_max = (((max_pools + segs - 1) / segs) + 3) & ~3;
    const mx::Dtype hist_dtype = seg_span_max <= 65535 ? mx::uint16 : mx::uint32;
    const std::array<int32_t, 8> params_host{
        total_rows, rows_per_lane, segs, cap_slots, max_pools, 0, 0, 0};
    const Array params(params_host.data(), {8}, mx::int32);
    auto part_hist = seg_hist_kernel(
        {scores, bounds, params}, {{total_rows, segs, hi_bins}}, {hist_dtype},
        {tg1 * segs, total_rows, 1}, {tg1, 1, 1},
        {{"T", scores.dtype()}, {"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG1", tg1},
         {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {})[0];
    auto cap = seg_capture_kernel(
        {scores, bounds, params, part_hist},
        {{total_rows, 8}, {total_rows, cap_slots}}, {mx::uint32, mx::uint32},
        {tg2 * segs, total_rows, 1}, {tg2, 1, 1},
        {{"T", scores.dtype()}, {"H", hist_dtype}, {"HI_BITS", hi_bits}, {"TG2", tg2},
         {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {});
    return seg_finish_kernel(
        {scores, bounds, params, cap[0], cap[1]},
        {{total_rows, pool_budget * pool_width + 3}}, {mx::int32},
        {1024, 1, total_rows}, {1024, 1, 1},
        {{"T", scores.dtype()}, {"HI_BITS", hi_bits}, {"REFINE_BIN", refine_bin}},
        std::nullopt, false, {})[0];
}

inline const std::string& decode_pool_indices_metal_body() {
    static const std::string body = R"metal(
        constexpr uint TG = 1024, capture_cap = 3072, hi_bins = 2048, hi_shards = 2, lo_shards = 4;
        const uint top = min(512u, visible);

        if (top < 512u && tid >= top && tid < 512u) {
            for (uint j = 0; j < 4; ++j) out[tid * 4 + j] = -1;
        }
        if (tid < 3u) {
            const int tail = (end / 4) * 4 + int(tid);
            out[2048 + tid] = (tail < end && tail < context) ? tail : -1;
        }
        if (top == 0u) return;

        const auto write_pool = [&](uint slot, uint pool) {
            for (uint j = 0; j < 4; ++j) {
                const int index = int(pool * 4 + j);
                out[slot * 4 + j] = index < context ? index : -1;
            }
        };
        if (visible == top) {
            if (tid < top) write_pool(tid, tid);
            return;
        }

        // Baseline path uses 1,288 B of threadgroup memory; capture path uses 18,712 B.
        threadgroup atomic_uint scratch[CAPTURE ? hi_shards * hi_bins : 256];
        threadgroup atomic_uint captured_count, selected_count;
        threadgroup uint cutoff, remaining, bucket_count, tie_pool;
        threadgroup uint selected[CAPTURE ? 512 : 1];
        threadgroup uint ties_before[32], hits_before[32];
        static_assert(sizeof(scratch) + sizeof(captured_count) + sizeof(selected_count) +
                      sizeof(cutoff) + sizeof(remaining) + sizeof(bucket_count) +
                      sizeof(tie_pool) + sizeof(selected) + sizeof(ties_before) +
                      sizeof(hits_before) <= 32 * 1024,
                      "decode radix topk exceeds 32 KiB threadgroup memory");

        if (!CAPTURE) {
            // Assign contiguous segments so prefix scans also order the selected IDs.
            const uint span = (visible + TG - 1) / TG;
            const uint start = tid * span;
            const uint stop = min(start + span, visible);
            const auto order_key = [](T value) {
                const ushort bits = as_type<ushort>(value);
                if ((bits & 0x7fffu) == 0u) return 0x8000u;
                if (isnan(float(value))) return 0u;
                return (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
            };

            uint prefix = 0;
            uint need = top;
            for (int shift = 8; shift >= 0; shift -= 8) {
                if (tid < 256u) {
                    atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = start; i < stop; ++i) {
                    const uint key = order_key(input[i]);
                    if (shift == 8 || (key >> 8) == (prefix >> 8)) {
                        atomic_fetch_add_explicit(&scratch[(key >> shift) & 255u],
                                                  1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0) {
                    // Each lane owns eight consecutive buckets, highest first.
                    uint bins[8];
                    uint total = 0;
                    for (uint j = 0; j < 8; ++j) {
                        bins[j] = atomic_load_explicit(&scratch[255 - lane * 8 - j],
                                                       memory_order_relaxed);
                        total += bins[j];
                    }
                    uint higher = simd_prefix_exclusive_sum(total);
                    if (higher < need && need <= higher + total) {
                        for (uint j = 0; j < 8; ++j) {
                            if (need <= higher + bins[j]) {
                                cutoff = prefix | ((255u - lane * 8 - j) << shift);
                                remaining = need - higher;
                                break;
                            }
                            higher += bins[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = cutoff;
                need = remaining;
            }

            uint ties = 0, higher = 0;
            for (uint i = start; i < stop; ++i) {
                const uint key = order_key(input[i]);
                ties += uint(key == prefix);
                higher += uint(key > prefix);
            }
            uint tie_rank = simd_prefix_exclusive_sum(ties);
            if (lane == 31) ties_before[group] = tie_rank + ties;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0) {
                const uint before = simd_prefix_exclusive_sum(ties_before[lane]);
                ties_before[lane] = before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tie_rank += ties_before[group];
            // Stock sorts negative scores ascending, retaining lower IDs at ties.
            const uint hits = higher + min(ties, need - min(need, tie_rank));
            uint slot = simd_prefix_exclusive_sum(hits);
            if (lane == 31) hits_before[group] = slot + hits;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0) {
                const uint before = simd_prefix_exclusive_sum(hits_before[lane]);
                hits_before[lane] = before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            slot += hits_before[group];

            for (uint i = start; i < stop; ++i) {
                const uint key = order_key(input[i]);
                if (key > prefix || (key == prefix && tie_rank++ < need)) {
                    write_pool(slot, i);
                    ++slot;
                }
            }
            return;
        }

        // Order-reversing bijection on all 65,536 BF16 bit patterns:
        // desc_key(bits) == 0xffffu - baseline_order_key(bits).
        // Signed zeros tie at 0x7fffu, NaNs rank last at 0xffffu, +Inf ranks first at 0x007fu.
        const auto desc_key = [](ushort bits) {
            const uint magnitude = bits & 0x7fffu;
            if (magnitude == 0u) return 0x7fffu;
            if (magnitude > 0x7f80u) return 0xffffu;
            const uint asc = (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu)
                                              : (uint(bits) | 0x8000u);
            return (~asc) & 0xffffu;
        };
        const auto count_bits = [](ulong bits) {
            return popcount(uint(bits)) + popcount(uint(bits >> 32));
        };
        const auto read_keys = [&](uint i) {
            uint4 keys(0x10000u);
            if (i + 4 <= visible) {
                // Metal packed vectors only require element alignment.
                const auto words = ushort4(*reinterpret_cast<const device packed_ushort4*>(input + i));
                for (uint j = 0; j < 4; ++j) keys[j] = desc_key(words[j]);
            } else {
                for (uint j = 0; j < 4 && i + j < visible; ++j) {
                    keys[j] = desc_key(as_type<ushort>(input[i + j]));
                }
            }
            return keys;
        };
        const auto add_bin = [&](uint bin, uint limit, uint offset) {
            const uint first = simd_broadcast_first(bin);
            const bool uniform = simd_all(first == bin);
            if (bin < limit && (!uniform || lane == 0)) {
                atomic_fetch_add_explicit(&scratch[offset + bin],
                                          uniform ? 32u : 1u, memory_order_relaxed);
            }
        };
        const auto reserve_slots = [&](threadgroup atomic_uint* counter, uint n) {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        // Pass 1: 11-bit high histogram (2,048 bins x 2 shards = 16 KiB).
        constexpr uint CODE_SHIFT = REFINE_BIN ? 8u : 6u;
        constexpr uint CODE_MASK = (1u << CODE_SHIFT) - 1u;
        for (uint s = 0; s < 4u; ++s) {
            atomic_store_explicit(&scratch[s * TG + tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < ((visible + 127u) & ~127u); i += TG * 4) {
            const auto keys = read_keys(i);
            for (uint j = 0; j < 4; ++j) {
                const uint bin = REFINE_BIN ? glm_decode_hi_bin(keys[j]) : (keys[j] >> 5);
                add_bin(bin, hi_bins, (group % hi_shards) * hi_bins);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint b0 = tid * 2u;
            const uint b1 = b0 + 1u;
            const uint c0 = atomic_load_explicit(&scratch[b0], memory_order_relaxed) +
                            atomic_load_explicit(&scratch[hi_bins + b0], memory_order_relaxed);
            const uint c1 = atomic_load_explicit(&scratch[b1], memory_order_relaxed) +
                            atomic_load_explicit(&scratch[hi_bins + b1], memory_order_relaxed);
            const uint pair = c0 + c1;
            const uint lane_before = simd_prefix_exclusive_sum(pair);
            if (lane == 31u) hits_before[group] = lane_before + pair;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const uint sg_before = simd_prefix_exclusive_sum(hits_before[lane]);
                hits_before[lane] = sg_before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint before = hits_before[group] + lane_before;
            if (before < top && top <= before + pair) {
                const uint which = top > before + c0 ? 1u : 0u;
                cutoff = b0 + which;
                remaining = top - before - (which == 1u ? c0 : 0u);
                bucket_count = which == 1u ? c1 : c0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cutoff_bin = cutoff;
        uint hi_base = cutoff_bin << 5u;
        uint lo_mask = 31u;
        uint lo_bins = 32u;
        if (REFINE_BIN) {
            glm_decode_bin_range(cutoff_bin, hi_base, lo_mask, lo_bins);
        }
        const uint hi_end = hi_base + lo_mask;
        uint need = remaining;
        const bool capture = bucket_count <= capture_cap;
        const uint candidates = bucket_count + top - need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: low histogram (up to 128 bins x 4 shards = 512 slots) + TG candidate capture.
        if (tid < lo_shards * lo_bins) {
            atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
        }
        if (tid == 0) atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4; i < ((visible + 127u) & ~127u); i += TG * 4) {
            const auto keys = read_keys(i);
            uint cap_mask = 0u;
            for (uint j = 0; j < 4; ++j) {
                const uint key = keys[j];
                const bool in_bucket = key >= hi_base && key <= hi_end;
                add_bin(in_bucket ? (key - hi_base) : lo_bins, lo_bins, (group % lo_shards) * lo_bins);
                cap_mask |= uint(capture && key <= hi_end) << j;
            }
            if (capture) {
                uint slot = reserve_slots(&captured_count, popcount(cap_mask));
                for (uint j = 0; j < 4; ++j) {
                    if ((cap_mask & (1u << j)) != 0u) {
                        const uint key = keys[j];
                        // Low codes 1..lo_bins follow code 0 for all strict high hits.
                        const uint code = (key >= hi_base) ? ((key - hi_base) + 1u) : 0u;
                        atomic_store_explicit(&scratch[512 + slot], ((i + j) << CODE_SHIFT) | code,
                                              memory_order_relaxed);
                        ++slot;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const uint lbpl = max(1u, lo_bins / 32u);
            uint counts[4];
            uint total = 0u;
            const uint base_bin = lane * lbpl;
            for (uint k = 0u; k < lbpl; ++k) {
                const uint b = base_bin + k;
                uint c = 0u;
                if (b < lo_bins) {
                    for (uint s = 0; s < lo_shards; ++s) {
                        c += atomic_load_explicit(&scratch[s * lo_bins + b], memory_order_relaxed);
                    }
                }
                counts[k] = c;
                total += c;
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < need && need <= before + total) {
                for (uint k = 0u; k < lbpl; ++k) {
                    if (need <= before + counts[k]) {
                        cutoff = hi_base + base_bin + k;
                        remaining = need - before;
                        bucket_count = counts[k];
                        break;
                    }
                    before += counts[k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = cutoff;
        need = remaining;

        if (capture) {
            const uint tie_code = (prefix - hi_base) + 1u;
            uint max_tie_pool = visible;
            if (need < bucket_count) {
                uint id_prefix = 0;
                uint id_need = need;
                const int first_shift = visible > (1u << 18) ? 18 : 9;
                for (int shift = first_shift; shift >= 0; shift -= 9) {
                    if (tid < 512) atomic_store_explicit(&scratch[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint j = tid; j < candidates; j += TG) {
                        const uint candidate = atomic_load_explicit(&scratch[512 + j], memory_order_relaxed);
                        const uint id = candidate >> CODE_SHIFT;
                        if ((candidate & CODE_MASK) == tie_code && (id >> (shift + 9)) == id_prefix) {
                            atomic_fetch_add_explicit(&scratch[(id >> shift) & 511u], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (group == 0) {
                        uint counts[16];
                        uint total = 0;
                        for (uint j = 0; j < 16; ++j) {
                            counts[j] = atomic_load_explicit(&scratch[lane * 16 + j], memory_order_relaxed);
                            total += counts[j];
                        }
                        uint before = simd_prefix_exclusive_sum(total);
                        if (before < id_need && id_need <= before + total) {
                            for (uint j = 0; j < 16; ++j) {
                                if (id_need <= before + counts[j]) {
                                    tie_pool = (id_prefix << 9) | (lane * 16 + j);
                                    remaining = id_need - before;
                                    break;
                                }
                                before += counts[j];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix = tie_pool;
                    id_need = remaining;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                max_tie_pool = id_prefix;
            }

            if (tid == 0) atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0; base < candidates; base += TG) {
                const uint j = base + tid;
                bool keep = false;
                uint id = 0u;
                if (j < candidates) {
                    const uint candidate = atomic_load_explicit(&scratch[512 + j], memory_order_relaxed);
                    const uint code = candidate & CODE_MASK;
                    id = candidate >> CODE_SHIFT;
                    keep = (code < tie_code) || (code == tie_code && id <= max_tie_pool);
                }
                const uint slot = reserve_slots(&selected_count, uint(keep));
                if (keep) selected[slot] = id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Bitonic sort selected[512]: steps with stride <= 32 stay within one 64-element
            // block owned by a single simdgroup, cutting full threadgroup barriers from 45 to 10.
            if (tid < 256u) {
                for (uint size = 2u; size <= 64u; size *= 2u) {
                    for (uint stride = size / 2u; stride != 0u; stride /= 2u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint size = 128u; size <= 512u; size *= 2u) {
                for (uint stride = size / 2u; stride >= 64u; stride /= 2u) {
                    if (tid < 256u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid < 256u) {
                    for (uint stride = 32u; stride != 0u; stride /= 2u) {
                        const uint left = 2u * tid - (tid & (stride - 1u));
                        const uint right = left + stride;
                        const uint a = selected[left], b = selected[right];
                        const bool asc = (left & size) == 0u;
                        selected[left] = asc ? min(a, b) : max(a, b);
                        selected[right] = asc ? max(a, b) : min(a, b);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < top) write_pool(tid, selected[tid]);
            return;
        }

        // Contiguous segments make both exclusive scans follow ascending IDs.
        // Each thread owns `span` consecutive pools (at most 64 * W), one bit
        // each in W 64-bit words.
        const uint span = (visible + TG - 1) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, visible);
        ulong hits[W], ties[W];
        for (uint w = 0; w < W; ++w) {
            hits[w] = 0;
            ties[w] = 0;
        }
        for (uint i = start; i < stop; ++i) {
            const uint key = desc_key(as_type<ushort>(input[i]));
            const uint at = i - start;
            const ulong bit = 1ul << (at % 64);
            if (key < prefix) hits[at / 64] |= bit;
            else if (key == prefix) ties[at / 64] |= bit;
        }
        uint tie_count = 0;
        for (uint w = 0; w < W; ++w) tie_count += count_bits(ties[w]);
        uint tie_rank = simd_prefix_exclusive_sum(tie_count);
        if (lane == 31) ties_before[group] = tie_rank + tie_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const uint before = simd_prefix_exclusive_sum(ties_before[lane]);
            ties_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint take = min(tie_count, need - min(need, tie_rank));
        // Drop high tie bits to keep the lowest pool IDs at the cutoff.
        uint drop = tie_count - take;
        for (int w = int(W) - 1; w >= 0 && drop != 0; --w) {
            while (drop != 0 && ties[w] != 0) {
                const uint hi_word = uint(ties[w] >> 32);
                const uint bit = hi_word ? 63u - clz(hi_word) : 31u - clz(uint(ties[w]));
                ties[w] ^= 1ul << bit;
                --drop;
            }
        }
        uint hit_count = 0;
        for (uint w = 0; w < W; ++w) {
            hits[w] |= ties[w];
            hit_count += count_bits(hits[w]);
        }
        uint slot = simd_prefix_exclusive_sum(hit_count);
        if (lane == 31) hits_before[group] = slot + hit_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0) {
            const uint before = simd_prefix_exclusive_sum(hits_before[lane]);
            hits_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        for (uint w = 0; w < W; ++w) {
            ulong bits = hits[w];
            while (bits != 0) {
                const uint lo_word = uint(bits);
                const uint bit = lo_word ? ctz(lo_word) : 32u + ctz(uint(bits >> 32));
                write_pool(slot, start + w * 64 + bit);
                bits &= bits - 1ul;
                ++slot;
            }
        }
        )metal";
    return body;
}

inline int decode_select_seg_count(int max_pools, int total_rows) {
    if (max_pools < 32768 || max_pools > decode_max_radix_pools || total_rows <= 0) {
        return 0;
    }
    const int mode = decode_seg_mode();
    if (!decode_refine_bin_enabled() && mode == 0) {
        const int max_rows = (max_pools >= 98304) ? 8 : 1;
        if (total_rows > max_rows) {
            return 0;
        }
        const int by_pools = std::clamp(max_pools / 4096, 4, 16);
        const int by_rows = std::max(4, 32 / std::max(total_rows, 1));
        return std::min(by_pools, by_rows);
    }
    const bool wide_gpu = (mode == 1) || (mode < 0 && vf::device_gpu_cores() > 32);
    const int max_rows = wide_gpu ? 16 : ((max_pools >= 98304) ? 8 : 1);
    if (total_rows > max_rows) {
        return 0;
    }
    const int target_tgs = wide_gpu ? 128 : 32;
    const int by_pools = std::clamp(max_pools / 4096, 4, 16);
    const int by_rows = std::clamp(target_tgs / total_rows, 4, 16);
    return std::min(by_pools, by_rows);
}

inline Array decode_pool_indices(const Array& scores, int past, int context) {
    const int rows = scores.shape(0);
    const int pools = scores.shape(1);
    const int segs = (decode_fast_select_enabled() && decode_select_seg_enabled() &&
                      scores.dtype() == mx::bfloat16 && scores.size() >= 8)
                         ? decode_select_seg_count(pools, rows)
                         : 0;
    if (segs > 0) {
        const std::array<int32_t, 16> bounds_host{past, context, pools, pools};
        return decode_pool_indices_segmented(scores, Array(bounds_host.data(), {16}, mx::int32),
                                             rows, rows, pools, segs);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_pool_indices", {"scores", "bounds"}, {"ids"},
        std::string(R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int row = int(threadgroup_position_in_grid.y);
        const int end = bounds[0] + row + 1;
        const int context = bounds[1];
        const uint visible = end >= 4 ? min(uint(end / 4), uint(scores_shape[1])) : 0u;
        const device T* input = scores + size_t(row) * size_t(scores_shape[1]);
        device int* out = ids + size_t(row) * 2051;
        )metal") + decode_pool_indices_metal_body(),
        decode_bin_header());
    const bool capture = decode_fast_select_enabled() && scores.dtype() == mx::bfloat16 &&
                         scores.size() >= 8 && pools >= 16384 && pools <= decode_max_radix_pools;
    const bool refine_bin = decode_refine_bin_enabled();
    const int words = capture ? decode_radix_words(pools) : 1;
    return kernel({scores, Array({past, context})}, {{rows, pool_budget * pool_width + 3}},
                  {mx::int32}, {1024, rows, 1}, {1024, 1, 1},
                  {{"T", scores.dtype()}, {"CAPTURE", capture}, {"W", words},
                   {"REFINE_BIN", refine_bin}},
                  std::nullopt, false, {})[0];
}

// Prefill top-512 radix pool selection: reuses vf_glm_decode_pool_indices with CAPTURE
// active from 16,384 pools up to decode_max_radix_pools regardless of GPU core count, and
// falls back to CAPTURE = false past decode_max_radix_pools without a context ceiling.
inline Array prefill_pool_indices(const Array& scores, int past, int context) {
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_pool_indices", {"scores", "bounds"}, {"ids"},
        std::string(R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int row = int(threadgroup_position_in_grid.y);
        const int end = bounds[0] + row + 1;
        const int context = bounds[1];
        const uint visible = end >= 4 ? min(uint(end / 4), uint(scores_shape[1])) : 0u;
        const device T* input = scores + size_t(row) * size_t(scores_shape[1]);
        device int* out = ids + size_t(row) * 2051;
        )metal") + decode_pool_indices_metal_body(),
        decode_bin_header());
    const int rows = scores.shape(0);
    const int pools = scores.shape(1);
    const bool capture = scores.dtype() == mx::bfloat16 && scores.size() >= 8 &&
                         pools >= 16384 && pools <= decode_max_radix_pools;
    const bool refine_bin = decode_refine_bin_enabled();
    const int words = capture ? decode_radix_words(pools) : 1;
    return kernel({scores, Array({past, context})}, {{rows, pool_budget * pool_width + 3}},
                  {mx::int32}, {1024, rows, 1}, {1024, 1, 1},
                  {{"T", scores.dtype()}, {"CAPTURE", capture}, {"W", words},
                   {"REFINE_BIN", refine_bin}},
                  std::nullopt, false, {})[0];
}

// Decode top-512 selection; heads scores with decode_pool_scores_heads instead of the
// row-tiled kernel (bitwise equal scores).
inline Array fast_decode_select(const Array& q, const Array& weights, const Array& bank,
                                int past, int context, bool heads) {
    return decode_pool_indices(heads ? decode_pool_scores_heads(q, weights, bank)
                                     : decode_pool_scores(q, weights, bank),
                               past, context);
}

// Score decode pools straight from the BF16 rows instead of promoting the bank to FP32.
inline bool decode_bf16_bank() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_DECODE_BF16_BANK", true);
}

inline bool decode_head_tiles() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_DECODE_HEAD_TILES", true);
}

inline bool probe_decode_pool_selection(int rows, mx::Dtype bank_dtype, bool heads) {
    try {
        static thread_local const auto stream = vf::new_stream(mx::default_device());
        struct StreamDrain {
            mx::Stream s;
            ~StreamDrain() noexcept {
                try {
                    mx::synchronize(s);
                } catch (...) {
                }
            }
        } drain{stream};
        const mx::StreamContext scope(stream);
        const int pools = pool_budget + (rows + pool_width - 1) / pool_width;
        constexpr int past = pool_budget * pool_width;
        const int context = pools * pool_width;
        auto probe_q = mx::astype(
            mx::random::normal({rows, index_heads, index_dim}, mx::float32, 0.f, 1.f,
                               mx::random::key(0x676c7031u)),
            mx::bfloat16);
        auto probe_weights = mx::astype(
            mx::random::normal({rows, index_heads}, mx::float32, 0.f, 1.f,
                               mx::random::key(0x676c7032u)),
            mx::bfloat16);
        auto probe_bank = mx::random::normal(
            {pools, index_dim}, mx::float32, 0.f, 1.f, mx::random::key(0x676c7033u));
        if (bank_dtype == mx::bfloat16) {
            probe_bank = mx::astype(probe_bank, mx::bfloat16);
        }
        auto candidate = fast_decode_select(probe_q, probe_weights, probe_bank, past, context, heads);
        auto stock = select(probe_q, probe_weights, fp32(probe_bank), past, rows, context);
        if (!mx::array_equal(candidate, stock).item<bool>()) {
            return false;
        }
        if (heads) {
            // The head-tiled scores must keep the row-tiled kernel's raw bits.
            auto tiled = mx::view(decode_pool_scores_heads(probe_q, probe_weights, probe_bank), mx::uint16);
            auto rows_tiled = mx::view(decode_pool_scores(probe_q, probe_weights, fp32(probe_bank)), mx::uint16);
            if (!mx::array_equal(tiled, rows_tiled).item<bool>()) {
                return false;
            }
        }
        // Force a cutoff tie that extends across multiple MLX sort blocks.
        auto ties = mx::zeros({rows, pools}, probe_q.dtype());
        auto tied_ids = decode_pool_indices(ties, past, context);
        auto chosen = columns(mx::argpartition(ties, pool_budget - 1, -1), 0, pool_budget);
        auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
        auto complete = mx::floor_divide(end, Array(pool_width));
        auto expected = expand_pool_indices(chosen, chosen < mx::expand_dims(complete, 1),
                                            end, complete, pools, pool_budget, rows, context);
        return mx::array_equal(tied_ids, expected).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

struct FastSelectCounts {
    uint64_t probes = 0;
    uint64_t disabled = 0;
    uint64_t calls = 0;
    uint64_t batch_probes = 0;
    uint64_t batch_disabled = 0;
    uint64_t batch_calls = 0;
};
inline thread_local FastSelectCounts fast_select_counts;

// Multi-lane head-tiled pool scoring over W in {2, 3, 4} independent pool banks in one dispatch
// (8 Metal buffer slots <= 31). grid.z carries the batch lane; each threadgroup covers P pools
// for all ROWS rows of that lane and skips past the lane's pool count without reading device memory.
inline Array decode_pool_scores_heads_batch(const Array& q, const Array& weights,
                                            std::span<const Array* const> banks,
                                            const Array& bounds, int rows_per_lane, int max_pools,
                                            int stage = -1, int pools_per_group = 0) {
    static const auto scalar_kernel = vf::metal_kernel(
        "vf_glm_decode_pool_scores_heads_batch_scalar",
        {"query", "weights", "bank0", "bank1", "bank2", "bank3", "bounds"}, {"scores"}, R"metal(
        #pragma clang fp contract(off)
        constexpr int D = 128, PAD = D + 1;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint tid = thread_position_in_threadgroup.x;
        constexpr uint threads = 4 * ROWS * 32;
        const int batch_lane = int(threadgroup_position_in_grid.z);
        const int pools = bounds[batch_lane * 4 + 2];
        const int stride = bounds[batch_lane * 4 + 3];
        const int first = int(threadgroup_position_in_grid.x) * P;
        if (first >= pools) {
            return;
        }
        const device B* bank = batch_lane == 0 ? bank0
                             : batch_lane == 1 ? bank1
                             : batch_lane == 2 ? bank2 : bank3;
        const device T* q_lane = query + size_t(batch_lane * ROWS) * (32 * D);
        const device T* w_lane = weights + size_t(batch_lane * ROWS) * 32;
        device T* s_lane = scores + size_t(batch_lane * ROWS) * size_t(stride);
        const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
        threadgroup B keys[STAGE ? P * PAD : 1];
        threadgroup float dots[ROWS * 32][P];

        if (STAGE) {
            for (uint i = tid; i < uint(P * D); i += threads) {
                const int pool = first + int(i / D);
                keys[(i / D) * PAD + i % D] = pool < pools ? bank[size_t(pool) * D + i % D] : B(0);
            }
        }
        const uint row = group / 4;
        const uint heads = (group % 4) * 8;
        simdgroup_matrix<float, 8, 8> queries[16];
        for (int tile = 0; tile < 16; ++tile) {
            const device T* input = q_lane + (row * 32 + heads + fragment_row) * D
                + tile * 8 + fragment_col;
            const float2 values = float2(float(input[0]), float(input[1]));
            reinterpret_cast<thread float2&>(queries[tile].thread_elements()) = values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int block = 0; block < P / 8; ++block) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (int tile = 0; tile < 16; ++tile) {
                float2 values(0.0f);
                if (STAGE) {
                    const threadgroup B* key = keys + (block * 8 + fragment_col) * PAD
                        + tile * 8 + fragment_row;
                    values = float2(float(key[0]), float(key[PAD]));
                } else {
                    for (int c = 0; c < 2; ++c) {
                        const int pool = first + block * 8 + int(fragment_col) + c;
                        if (pool < pools) {
                            values[c] = float(bank[size_t(pool) * D + tile * 8 + fragment_row]);
                        }
                    }
                }
                simdgroup_matrix<float, 8, 8> k;
                reinterpret_cast<thread float2&>(k.thread_elements()) = values;
                simdgroup_multiply_accumulate(acc, queries[tile], k, acc);
            }
            const float2 values = reinterpret_cast<thread float2&>(acc.thread_elements());
            dots[row * 32 + heads + fragment_row][block * 8 + fragment_col] = values[0];
            dots[row * 32 + heads + fragment_row][block * 8 + fragment_col + 1] = values[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(ROWS * P)) {
            const uint r = tid / P;
            const uint col = tid % P;
            if (first + int(col) < pools) {
                float sum = 0.0f;
                for (int head = 0; head < 32; ++head) {
                    const float dot = dots[r * 32 + head][col];
                    const float positive = isnan(dot) ? dot : max(dot, 0.0f);
                    sum += positive * float(w_lane[r * 32 + head]);
                }
                s_lane[size_t(r) * size_t(stride) + first + col] = T(sum);
            }
        }
        )metal", "#include <metal_simdgroup_matrix>\n");
    static const auto vec_kernel = vf::metal_kernel(
        "vf_glm_decode_pool_scores_heads_batch",
        {"query", "weights", "bank0", "bank1", "bank2", "bank3", "bounds"}, {"scores"}, R"metal(
        #pragma clang fp contract(off)
        constexpr int D = 128, PAD = 136, DOT_STRIDE = P + 1;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint tid = thread_position_in_threadgroup.x;
        constexpr uint threads = 4 * ROWS * 32;
        const int batch_lane = int(threadgroup_position_in_grid.z);
        const int pools = bounds[batch_lane * 4 + 2];
        const int stride = bounds[batch_lane * 4 + 3];
        const int first = int(threadgroup_position_in_grid.x) * P;
        if (first >= pools) {
            return;
        }
        const device B* bank = batch_lane == 0 ? bank0
                             : batch_lane == 1 ? bank1
                             : batch_lane == 2 ? bank2 : bank3;
        const device T* q_lane = query + size_t(batch_lane * ROWS) * (32 * D);
        const device T* w_lane = weights + size_t(batch_lane * ROWS) * 32;
        device T* s_lane = scores + size_t(batch_lane * ROWS) * size_t(stride);
        const uint fragment_row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fragment_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
        constexpr uint KEYS_BYTES = STAGE ? uint(P * PAD * sizeof(B)) : 16u;
        constexpr uint DOTS_BYTES = uint(ROWS * 32 * DOT_STRIDE * sizeof(float));
        constexpr uint SMEM_BYTES = KEYS_BYTES > DOTS_BYTES ? KEYS_BYTES : DOTS_BYTES;
        threadgroup uint4 smem[(SMEM_BYTES + 15u) / 16u];
        threadgroup B* keys = reinterpret_cast<threadgroup B*>(smem);

        if (STAGE) {
            threadgroup typename GlmPackTraits<B>::vec4* keys4 =
                reinterpret_cast<threadgroup typename GlmPackTraits<B>::vec4*>(smem);
            for (uint i4 = tid; i4 < uint(P * 32); i4 += threads) {
                const uint p_idx = i4 >> 5;
                const uint c4 = i4 & 31u;
                const int pool = first + int(p_idx);
                keys4[p_idx * 34u + c4] = pool < pools
                    ? typename GlmPackTraits<B>::vec4(
                          *(const device typename GlmPackTraits<B>::pack4*)(bank + size_t(pool) * D + (c4 << 2)))
                    : typename GlmPackTraits<B>::vec4(B(0));
            }
        }
        const uint row = group / 4;
        const uint heads = (group % 4) * 8;
        const device T* q_row = q_lane + (row * 32 + heads + fragment_row) * D + fragment_col;
        simdgroup_matrix<float, 8, 8> queries[16];
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            const auto pair = typename GlmPackTraits<T>::vec2(
                *(const device typename GlmPackTraits<T>::pack2*)(q_row + tile * 8));
            reinterpret_cast<thread float2&>(queries[tile].thread_elements()) = float2(pair);
        }
        const float w_h = float(w_lane[row * 32 + heads + fragment_row]);
        if (STAGE) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float2 acc_vals[P / 8];
        for (int block = 0; block < P / 8; ++block) {
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (int tile = 0; tile < 16; ++tile) {
                float2 values(0.0f);
                if (STAGE) {
                    const threadgroup B* key = keys + (block * 8 + fragment_col) * PAD
                        + tile * 8 + fragment_row;
                    values = float2(float(key[0]), float(key[PAD]));
                } else {
                    for (int c = 0; c < 2; ++c) {
                        const int pool = first + block * 8 + int(fragment_col) + c;
                        if (pool < pools) {
                            values[c] = float(bank[size_t(pool) * D + tile * 8 + fragment_row]);
                        }
                    }
                }
                simdgroup_matrix<float, 8, 8> k;
                reinterpret_cast<thread float2&>(k.thread_elements()) = values;
                simdgroup_multiply_accumulate(acc, queries[tile], k, acc);
            }
            acc_vals[block] = reinterpret_cast<thread float2&>(acc.thread_elements());
        }
        if (STAGE) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* dots = reinterpret_cast<threadgroup float*>(smem);
        const uint dot_row = (row * 32 + heads + fragment_row) * DOT_STRIDE + fragment_col;
        #pragma unroll
        for (int block = 0; block < P / 8; ++block) {
            const float2 v = acc_vals[block];
            const float p0 = isnan(v.x) ? v.x : max(v.x, 0.0f);
            const float p1 = isnan(v.y) ? v.y : max(v.y, 0.0f);
            dots[dot_row + block * 8] = p0 * w_h;
            dots[dot_row + block * 8 + 1] = p1 * w_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(ROWS * P)) {
            const uint r = tid / P;
            const uint col = tid % P;
            if (first + int(col) < pools) {
                const threadgroup float* col_dots = dots + (r * 32) * DOT_STRIDE + col;
                float sum = 0.0f;
                #pragma unroll
                for (int head = 0; head < 32; ++head) {
                    sum += col_dots[head * DOT_STRIDE];
                }
                s_lane[size_t(r) * size_t(stride) + first + col] = T(sum);
            }
        }
        )metal", decode_pool_scores_vec_header);
    const size_t width = banks.size();
    const int total_rows = static_cast<int>(width) * rows_per_lane;
    const bool staged = stage < 0 ? decode_head_tiles_stage : stage != 0;
    const Array& b0 = *banks[0];
    const Array& b1 = *banks[1];
    const Array& b2 = width > 2 ? *banks[2] : b0;
    const Array& b3 = width > 3 ? *banks[3] : b0;
    if (!decode_head_tiles_vec_enabled()) {
        const int limit = (staged ? 32 : 64) / (rows_per_lane <= 2 ? rows_per_lane : 4);
        const int per_group = std::min(pools_per_group > 0 ? pools_per_group
                                                           : decode_head_tiles_pools, limit);
        return scalar_kernel({q, weights, b0, b1, b2, b3, bounds}, {{total_rows, max_pools}},
                             {q.dtype()},
                             {((max_pools + per_group - 1) / per_group) * 128 * rows_per_lane, 1,
                              static_cast<int>(width)},
                             {128 * rows_per_lane, 1, 1},
                             {{"T", q.dtype()}, {"B", b0.dtype()}, {"ROWS", rows_per_lane},
                              {"P", per_group}, {"STAGE", staged}},
                             std::nullopt, false, {})[0];
    }
    const bool bf16_bank = b0.dtype() == mx::bfloat16;
    const int limit = staged
        ? ((bf16_bank ? 64 : 32) / (rows_per_lane <= 2 ? rows_per_lane : 4))
        : (64 / (rows_per_lane <= 2 ? rows_per_lane : 4));
    const int default_pools = (bf16_bank && rows_per_lane <= 2) ? 32 : decode_head_tiles_pools;
    const int per_group = std::min(pools_per_group > 0 ? pools_per_group : default_pools, limit);
    return vec_kernel({q, weights, b0, b1, b2, b3, bounds}, {{total_rows, max_pools}},
                      {q.dtype()},
                      {((max_pools + per_group - 1) / per_group) * 128 * rows_per_lane, 1,
                       static_cast<int>(width)},
                      {128 * rows_per_lane, 1, 1},
                      {{"T", q.dtype()}, {"B", b0.dtype()}, {"ROWS", rows_per_lane},
                       {"P", per_group}, {"STAGE", staged}},
                      std::nullopt, false, {})[0];
}

// Multi-lane top-512 radix pool index selection (3 Metal buffer slots <= 31).
// grid.z carries global_row = lane * ROWS + row_in_lane; shorter lanes scan only their own
// pools without touching padded score columns.
inline Array decode_pool_indices_batch(const Array& scores, const Array& bounds,
                                       int width, int rows_per_lane) {
    const int total_rows = width * rows_per_lane;
    const int max_pools = scores.shape(1);
    const int segs = (decode_fast_select_enabled() && decode_select_seg_enabled() &&
                      scores.dtype() == mx::bfloat16 && scores.size() >= 8)
                         ? decode_select_seg_count(max_pools, total_rows)
                         : 0;
    if (segs > 0) {
        return decode_pool_indices_segmented(scores, bounds, total_rows, rows_per_lane, max_pools,
                                             segs);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_decode_pool_indices_batch", {"scores", "bounds"}, {"ids"},
        std::string(R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const int global_row = int(threadgroup_position_in_grid.z);
        const int batch_lane = global_row / ROWS;
        const int row_in_lane = global_row % ROWS;
        const int past = bounds[batch_lane * 4 + 0];
        const int context = bounds[batch_lane * 4 + 1];
        const int bank_pools = bounds[batch_lane * 4 + 2];
        const int score_stride = bounds[batch_lane * 4 + 3];
        const int end = past + row_in_lane + 1;
        const uint visible = end >= 4 ? min(uint(end / 4), uint(bank_pools)) : 0u;
        const device T* input = scores + size_t(global_row) * size_t(score_stride);
        device int* out = ids + size_t(global_row) * 2051;
        )metal") + decode_pool_indices_metal_body(),
        decode_bin_header());
    const bool capture = decode_fast_select_enabled() && scores.dtype() == mx::bfloat16 &&
                         scores.size() >= 8 && max_pools >= 16384 &&
                         max_pools <= decode_max_radix_pools;
    const bool refine_bin = decode_refine_bin_enabled();
    const int words = capture ? decode_radix_words(max_pools) : 1;
    return kernel({scores, bounds}, {{total_rows, pool_budget * pool_width + 3}},
                  {mx::int32}, {1024, 1, total_rows}, {1024, 1, 1},
                  {{"T", scores.dtype()}, {"ROWS", rows_per_lane},
                   {"CAPTURE", capture}, {"W", words}, {"REFINE_BIN", refine_bin}},
                  std::nullopt, false, {})[0];
}

inline Array fast_decode_select_batch(const Array& q, const Array& weights,
                                      std::span<const Array* const> banks,
                                      std::span<const int> pasts,
                                      std::span<const int> contexts,
                                      int rows_per_lane) {
    const size_t width = banks.size();
    int max_pools = 0;
    for (size_t l = 0; l < width; ++l) {
        max_pools = std::max(max_pools, banks[l]->shape(0));
    }
    std::array<int32_t, 16> bounds_host{};
    for (size_t l = 0; l < width; ++l) {
        bounds_host[l * 4 + 0] = pasts[l];
        bounds_host[l * 4 + 1] = contexts[l];
        bounds_host[l * 4 + 2] = banks[l]->shape(0);
        bounds_host[l * 4 + 3] = max_pools;
    }
    const Array bounds(bounds_host.data(), {16}, mx::int32);
    auto scores = decode_pool_scores_heads_batch(q, weights, banks, bounds, rows_per_lane, max_pools);
    return decode_pool_indices_batch(scores, bounds, static_cast<int>(width), rows_per_lane);
}

inline bool probe_decode_pool_selection_batch(int rows_per_lane, mx::Dtype bank_dtype) {
    try {
        static thread_local const auto stream = vf::new_stream(mx::default_device());
        struct StreamDrainGuard {
            mx::Stream s;
            ~StreamDrainGuard() noexcept {
                try {
                    mx::synchronize(s);
                } catch (...) {
                }
            }
        } drain{stream};
        const mx::StreamContext scope(stream);
        constexpr int lanes = 4;
        const std::array<int, lanes> pool_counts{pool_budget + 1, pool_budget + 3,
                                                 pool_budget + 5, pool_budget + 8};
        const std::array<int, lanes> pasts{pool_budget * pool_width,
                                           (pool_budget + 2) * pool_width + 1,
                                           (pool_budget + 4) * pool_width + 2,
                                           (pool_budget + 7) * pool_width + 3};
        const std::array<int, lanes> contexts{pasts[0] + rows_per_lane, pasts[1] + rows_per_lane,
                                              pasts[2] + rows_per_lane, pasts[3] + rows_per_lane};
        const int total_rows = lanes * rows_per_lane;
        auto probe_q = mx::astype(
            mx::random::normal({total_rows, index_heads, index_dim}, mx::float32, 0.f, 1.f,
                               mx::random::key(0x676c7041u)),
            mx::bfloat16);
        auto probe_weights = mx::astype(
            mx::random::normal({total_rows, index_heads}, mx::float32, 0.f, 1.f,
                               mx::random::key(0x676c7042u)),
            mx::bfloat16);
        std::vector<Array> bank_storage;
        bank_storage.reserve(lanes);
        std::array<const Array*, lanes> banks{};
        for (int l = 0; l < lanes; ++l) {
            auto b = mx::random::normal({pool_counts[l], index_dim}, mx::float32, 0.f, 1.f,
                                        mx::random::key(0x676c7043u + static_cast<uint64_t>(l)));
            if (bank_dtype == mx::bfloat16) {
                b = mx::astype(b, mx::bfloat16);
            }
            bank_storage.push_back(std::move(b));
        }
        for (int l = 0; l < lanes; ++l) {
            banks[l] = &bank_storage[l];
        }
        auto candidate = fast_decode_select_batch(probe_q, probe_weights, banks, pasts, contexts,
                                                  rows_per_lane);
        std::vector<Array> ref_parts;
        ref_parts.reserve(lanes);
        for (int l = 0; l < lanes; ++l) {
            const int r0 = l * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            ref_parts.push_back(select(
                mx::slice(probe_q, {r0, 0, 0}, {r1, index_heads, index_dim}),
                row_slice(probe_weights, r0, r1), fp32(bank_storage[l]),
                pasts[l], rows_per_lane, contexts[l]));
        }
        auto expected = mx::concatenate(std::move(ref_parts), 0);
        if (!mx::array_equal(candidate, expected).item<bool>()) {
            return false;
        }
        // Raw score bits must match row-tiled decode_pool_scores per lane.
        const int max_pools = pool_counts.back();
        std::array<int32_t, 16> bounds_host{};
        for (int l = 0; l < lanes; ++l) {
            bounds_host[l * 4 + 0] = pasts[l];
            bounds_host[l * 4 + 1] = contexts[l];
            bounds_host[l * 4 + 2] = pool_counts[l];
            bounds_host[l * 4 + 3] = max_pools;
        }
        const Array bounds(bounds_host.data(), {16}, mx::int32);
        auto batch_scores = decode_pool_scores_heads_batch(
            probe_q, probe_weights, banks, bounds, rows_per_lane, max_pools);
        for (int l = 0; l < lanes; ++l) {
            const int r0 = l * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            auto got = mx::view(mx::slice(batch_scores, {r0, 0}, {r1, pool_counts[l]}), mx::uint16);
            auto ref = mx::view(decode_pool_scores(
                mx::slice(probe_q, {r0, 0, 0}, {r1, index_heads, index_dim}),
                row_slice(probe_weights, r0, r1), fp32(bank_storage[l])), mx::uint16);
            if (!mx::array_equal(got, ref).item<bool>()) {
                return false;
            }
        }
        // Cutoff tie across all lanes must preserve lower-index tie order.
        auto ties = mx::zeros({total_rows, max_pools}, probe_q.dtype());
        auto tied_ids = decode_pool_indices_batch(ties, bounds, lanes, rows_per_lane);
        std::vector<Array> tie_parts;
        tie_parts.reserve(lanes);
        for (int l = 0; l < lanes; ++l) {
            auto tl = mx::zeros({rows_per_lane, pool_counts[l]}, probe_q.dtype());
            auto chosen = columns(mx::argpartition(tl, pool_budget - 1, -1), 0, pool_budget);
            auto end = mx::arange(pasts[l] + 1, pasts[l] + rows_per_lane + 1, mx::int32);
            auto complete = mx::floor_divide(end, Array(pool_width));
            tie_parts.push_back(expand_pool_indices(
                chosen, chosen < mx::expand_dims(complete, 1),
                end, complete, pool_counts[l], pool_budget, rows_per_lane, contexts[l]));
        }
        return mx::array_equal(tied_ids, mx::concatenate(std::move(tie_parts), 0)).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

// Batched multi-lane sparse pool selector for W in {2, 3, 4} full-sparse lanes.
// VESPERFORGE_GLM_BATCH_SPARSE_SELECT=0 falls back to per-lane select_decode (A/B ablation).
inline std::optional<Array> select_decode_batch(const Array& q, const Array& weights,
                                                std::span<const Array* const> banks,
                                                std::span<const int> pasts,
                                                std::span<const int> contexts,
                                                int rows_per_lane) {
    const size_t width = banks.size();
    if (!glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_FAST_SELECT", true) ||
        !glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_BATCH_SPARSE_SELECT", true) ||
        !decode_head_tiles() || mx::default_device() != mx::Device::gpu ||
        width < 2 || width > 4 || pasts.size() != width || contexts.size() != width ||
        rows_per_lane < 1 || rows_per_lane > 4 ||
        q.ndim() != 3 || q.shape(0) != static_cast<int>(width) * rows_per_lane ||
        q.shape(1) != index_heads || q.shape(2) != index_dim ||
        q.dtype() != mx::bfloat16 || weights.ndim() != 2 ||
        weights.shape(0) != q.shape(0) || weights.shape(1) != index_heads ||
        weights.dtype() != q.dtype()) {
        return std::nullopt;
    }
    if (!banks[0]) {
        return std::nullopt;
    }
    const mx::Dtype bank_dtype = banks[0]->dtype();
    if (bank_dtype != mx::float32 && bank_dtype != mx::bfloat16) {
        return std::nullopt;
    }
    for (size_t l = 0; l < width; ++l) {
        if (!banks[l] || banks[l]->dtype() != bank_dtype || banks[l]->ndim() != 2 ||
            banks[l]->shape(1) != index_dim || banks[l]->shape(0) < pool_budget ||
            (pasts[l] + 1) / pool_width < pool_budget ||
            pasts[l] + rows_per_lane > contexts[l]) {
            return std::nullopt;
        }
    }
    auto& available =
        select_decode_batch_qualified_cache()[(rows_per_lane - 1) * 2 + (bank_dtype == mx::bfloat16)];
    if (!available) {
        ++fast_select_counts.batch_probes;
        available = probe_decode_pool_selection_batch(rows_per_lane, bank_dtype);
        fast_select_counts.batch_disabled += !*available;
    }
    if (!*available) {
        return std::nullopt;
    }
    ++fast_select_counts.batch_calls;
    auto fast = fast_decode_select_batch(q, weights, banks, pasts, contexts, rows_per_lane);
    if (!glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_VERIFY_FAST_SELECT", false)) {
        return fast;
    }
    std::vector<Array> ref_parts;
    ref_parts.reserve(width);
    for (size_t l = 0; l < width; ++l) {
        const int r0 = static_cast<int>(l) * rows_per_lane;
        const int r1 = r0 + rows_per_lane;
        ref_parts.push_back(select(
            mx::slice(q, {r0, 0, 0}, {r1, index_heads, index_dim}),
            row_slice(weights, r0, r1), fp32(*banks[l]), pasts[l], rows_per_lane, contexts[l]));
    }
    if (mx::array_equal(fast, mx::concatenate(std::move(ref_parts), 0)).item<bool>()) {
        return fast;
    }
    available = false;
    ++fast_select_counts.batch_disabled;
    return std::nullopt;
}

// Probed once per row count against stock select() + multi-block tie parity before activation.
inline Array select_decode(const Array& q, const Array& weights, const Array& bank,
                           int past, int rows, int context) {
    const int pools = bank.shape(0);
    if (glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_FAST_SELECT", true) &&
        mx::default_device() == mx::Device::gpu && rows <= 8 &&
        q.dtype() == mx::bfloat16 && weights.dtype() == q.dtype() &&
        (bank.dtype() == mx::float32 || bank.dtype() == mx::bfloat16) &&
        pools >= pool_budget &&
        (past + 1) / pool_width >= pool_budget && past + rows <= context) {
        // One qualification per row count, bank type and scoring kernel.
        const bool heads = decode_head_tiles();
        auto& available =
            select_decode_qualified_cache()[(rows - 1) * 4 + (bank.dtype() == mx::bfloat16) * 2 + heads];
        if (!available) {
            ++fast_select_counts.probes;
            available = probe_decode_pool_selection(rows, bank.dtype(), heads);
            fast_select_counts.disabled += !*available;
        }
        if (*available) {
            ++fast_select_counts.calls;
            auto fast = fast_decode_select(q, weights, bank, past, context, heads);
            if (!glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_VERIFY_FAST_SELECT", false)) {
                return fast;
            }
            auto stock = select(q, weights, fp32(bank), past, rows, context);
            if (mx::array_equal(fast, stock).item<bool>()) {
                return fast;
            }
            available = false;
            ++fast_select_counts.disabled;
            return stock;
        }
    }
    return select(q, weights, fp32(bank), past, rows, context);
}

inline Array attend_sparse_stock_prefill(const Array& q, const Array& latent, const Array& index_q,
                                         const Array& index_weights, const Array& bank_in, int past,
                                         bool defer_sync, int prefill_tiles) {
    const int rows = q.shape(0);
    const int total = latent.shape(0);
    const auto bank = fp32(bank_in);
    std::vector<Array> output;
    constexpr int query_tile = 8;
    std::vector<Array> pending;
    if (prefill_tiles > 1) {
        pending.reserve(prefill_tiles);
    }
    for (int start = 0; start < rows; start += query_tile) {
        const int end = std::min(rows, start + query_tile);
        const int count = end - start;
        auto query = mx::slice(q, {start, 0, 0}, {end, heads, rank});
        auto idx_query = mx::slice(index_q, {start, 0, 0}, {end, index_heads, index_dim});
        auto weights = row_slice(index_weights, start, end);
        auto ids = select(idx_query, weights, bank, past + start, count, total);
        auto out = glm_mla_decode_sdpa::stock(query, latent, ids);
        glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
        if (defer_sync) {
            ++glm_schedule::counts.sparse_deferred;
        } else if (prefill_tiles == 1) {
            mx::eval(out);
            ++glm_schedule::counts.sparse_sync;
        } else {
            pending.push_back(out);
            if (pending.size() == static_cast<size_t>(prefill_tiles) || end == rows) {
                mx::eval(pending);
                ++glm_schedule::counts.sparse_sync;
                ++sparse_prefill_counts.groups;
                sparse_prefill_counts.tiles += pending.size();
                sparse_prefill_counts.max_pending =
                    std::max<uint64_t>(sparse_prefill_counts.max_pending, pending.size());
                pending.clear();
            }
        }
        output.push_back(std::move(out));
    }
    return mx::concatenate(output, 0);
}

inline Array prefill_sparse_attention(const Array& q, const Array& latent, const Array& index_q,
                                      const Array& index_weights, const Array& bank, int past,
                                      bool head_major) {
    return glm_mla_prefill::attend_sparse(
        q, latent, index_q, index_weights, bank, past, head_major,
        [](const Array& scores, int tile_past, int ctx) {
            return prefill_pool_indices(scores, tile_past, ctx);
        },
        [](const Array& iq, const Array& iw, const Array& b, int tile_past, int count, int ctx) {
            return select(iq, iw, fp32(b), tile_past, count, ctx);
        });
}

inline Array attend_sparse(const Array& q, const Array& latent, const Array& index_q,
                           const Array& index_weights, Rows& pools, int past, bool defer_sync,
                           int prefill_tiles, bool decode) {
    const int rows = q.shape(0);
    const int total = latent.shape(0);
    if (!decode && pools.size() >= pool_budget) {
        const auto bank = pools.float32_backing() ? pools.float32_active(false) : pools.active();
        if (glm_mla_prefill::usable(q, latent, index_q, index_weights, bank, false)) {
            return prefill_sparse_attention(q, latent, index_q, index_weights, bank, past, false);
        }
    }
    const bool decode_rows = decode && rows <= 8;
    const auto bank = decode_rows && decode_bf16_bank() && !pools.float32_backing()
        ? pools.active()
        : pools.float32_active(decode_rows && persist_decode_pool_scores());
    std::vector<Array> output;
    constexpr int query_tile = 8;
    std::vector<Array> pending;
    if (prefill_tiles > 1) {
        pending.reserve(prefill_tiles);
    }
    for (int start = 0; start < rows; start += query_tile) {
        const int end = std::min(rows,start+query_tile);
        const int count = end - start;
        auto query = mx::slice(q,{start,0,0},{end,heads,rank});
        auto idx_query = mx::slice(index_q,{start,0,0},{end,index_heads,index_dim});
        auto weights = row_slice(index_weights, start, end);
        auto ids = decode ? select_decode(idx_query, weights, bank, past + start, count, total)
                          : select(idx_query, weights, bank, past + start, count, total);
        // Decode reads the selected latent rows in place (no [count, 2051, 512] gather).
        auto out = decode ? glm_mla_decode_sdpa::run(query, latent, ids)
                          : glm_mla_decode_sdpa::stock(query, latent, ids);
        glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
        if (defer_sync) {
            ++glm_schedule::counts.sparse_deferred;
        } else if (prefill_tiles == 1) {
            mx::eval(out);
            ++glm_schedule::counts.sparse_sync;
        } else {
            pending.push_back(out);
            if (pending.size() == static_cast<size_t>(prefill_tiles) || end == rows) {
                // Evaluation releases each tile graph before creating the next group.
                mx::eval(pending);
                ++glm_schedule::counts.sparse_sync;
                ++sparse_prefill_counts.groups;
                sparse_prefill_counts.tiles += pending.size();
                sparse_prefill_counts.max_pending =
                    std::max<uint64_t>(sparse_prefill_counts.max_pending, pending.size());
                pending.clear();
            }
        }
        output.push_back(std::move(out));
    }
    return mx::concatenate(output,0);
}

// Batched sparse decode attention across W in {2, 3, 4} all-sparse lanes, writing
// contiguous [W * rows_per_lane, heads, rank] without per-lane loops or stack/concat.
inline Array attend_sparse_batch(const Array& q,
                                 std::span<const Array* const> latents,
                                 const Array& index_q,
                                 const Array& index_weights,
                                 std::span<Rows* const> pool_caches,
                                 std::span<const int> pasts,
                                 int rows_per_lane,
                                 bool defer_sync) {
    const size_t width = latents.size();
    std::vector<Array> banks_storage;
    banks_storage.reserve(width);
    std::array<const Array*, 4> banks{};
    std::array<int, 4> contexts{};
    const bool use_bf16_bank = decode_bf16_bank();
    const bool persist = persist_decode_pool_scores();
    for (size_t l = 0; l < width; ++l) {
        banks_storage.push_back(use_bf16_bank && !pool_caches[l]->float32_backing()
            ? pool_caches[l]->active()
            : pool_caches[l]->float32_active(persist));
        banks[l] = &banks_storage.back();
        contexts[l] = latents[l]->shape(0);
    }
    auto batch_ids = select_decode_batch(
        index_q, index_weights,
        std::span<const Array* const>(banks.data(), width),
        pasts,
        std::span<const int>(contexts.data(), width),
        rows_per_lane);
    Array ids = [&] {
        if (batch_ids) {
            return std::move(*batch_ids);
        }
        std::vector<Array> parts;
        parts.reserve(width);
        for (size_t l = 0; l < width; ++l) {
            const int r0 = static_cast<int>(l) * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            parts.push_back(select_decode(
                mx::slice(index_q, {r0, 0, 0}, {r1, index_heads, index_dim}),
                row_slice(index_weights, r0, r1),
                banks_storage[l], pasts[l], rows_per_lane, contexts[l]));
        }
        return mx::concatenate(std::move(parts), 0);
    }();
    auto out = glm_mla_decode_sdpa::run_batch(q, latents, ids, rows_per_lane);
    glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
    if (defer_sync) {
        glm_schedule::counts.sparse_deferred += width;
    } else {
        mx::eval(out);
        glm_schedule::counts.sparse_sync += width;
    }
    return out;
}

// Whether the MLA layer at `p` stores its head projections split, as mlx-vlm does:
// `embed_q` [heads, rank, q_dim] and `unembed_out` [heads, q_dim, rank] in place of `kv_b_proj`.
inline bool split_mla_heads(const Weights& w, const std::string& p) {
    return w.has(p + "embed_q.weight");
}

// The weight of `name` as stored, or dequantized when packed.
inline Array dense_weight(const Weights& w, const std::string& name) {
    const auto quant = w.quant(name);
    auto dense = w.get(name + ".weight");
    if (w.has(name + ".scales")) {
        dense = w.affine(name)
            ? mx::dequantize(dense, w.get(name + ".scales"), w.biases(name), quant.group_size, quant.bits)
            : mx::dequantize(dense, w.get(name + ".scales"), std::nullopt, quant.group_size, quant.bits,
                             mode_name(w.mode(name)), w.global_scale(name), mx::bfloat16);
    }
    return dense;
}

// The absorbed key [heads, q_dim, rank] and value [heads, q_dim, rank] head weights.
inline void prepare_mla_weights(const Weights& w, std::optional<Array>& key_weight,
                                std::optional<Array>& value_weight, const std::string& p) {
    if (!key_weight) {
        if (split_mla_heads(w, p)) {
            key_weight = mx::contiguous(mx::swapaxes(dense_weight(w, p + "embed_q"), -1, -2));
            value_weight = mx::contiguous(dense_weight(w, p + "unembed_out"));
        } else {
            auto dense = mx::reshape(dense_weight(w, p + "kv_b_proj"), {heads, 2 * q_dim, rank});
            key_weight = mx::contiguous(mx::slice(dense,{0,0,0},{heads,q_dim,rank}));
            value_weight = mx::contiguous(mx::slice(dense,{0,q_dim,0},{heads,2*q_dim,rank}));
        }
        mx::eval(*key_weight,*value_weight);
    }
}

// Set VESPERFORGE_GLM_ABSORB_BF16_ROWS=0 to keep stock 4D matmul for multi-row BF16
// MLA key and value absorption.
inline bool absorb_bf16_rows_enabled() {
    const char* value = std::getenv("VESPERFORGE_GLM_ABSORB_BF16_ROWS");
    return !(value && std::string_view(value) == "0");
}

struct AbsorbBf16RowsCounts {
    uint64_t key_calls = 0;
    uint64_t value_calls = 0;
    uint64_t total_calls = 0;
};
inline thread_local AbsorbBf16RowsCounts absorb_bf16_rows_counts;

// Multi-row BF16 MLA key/value absorption for R in [2, 8].
//   value == false: x [R, 64, 128] or [R, 64*128], w [64, 128, 512] -> [R, 64, 512]
//   value == true : x [R, 64, 512] or [R, 64, 1, 512], w [64, 128, 512] -> [R, 64 * 128]
// Reads each 8 MiB head weight once across all R rows with 3 Metal buffers, 0 B TG SRAM,
// 4B-alignment-safe packed_bfloat4 loads, and exact MLX FP32 fma + simd_shuffle_down order.
inline std::optional<Array> mla_absorb_bf16_rows_dispatch(
    const Array& x, const Array& w, bool value, bool count) {
    if (mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::bfloat16 ||
        w.ndim() != 3 || w.shape(0) != heads || w.shape(1) != q_dim || w.shape(2) != rank) {
        return std::nullopt;
    }
    int rows = 0;
    if (!value) {
        if (x.ndim() == 3 && x.shape(1) == heads && x.shape(2) == q_dim) {
            rows = x.shape(0);
        } else if (x.ndim() == 2 && x.shape(1) == heads * q_dim) {
            rows = x.shape(0);
        } else {
            return std::nullopt;
        }
    } else {
        if (x.ndim() == 3 && x.shape(1) == heads && x.shape(2) == rank) {
            rows = x.shape(0);
        } else if (x.ndim() == 4 && x.shape(1) == heads && x.shape(2) == 1 && x.shape(3) == rank) {
            rows = x.shape(0);
        } else {
            return std::nullopt;
        }
    }
    if (rows < 2 || rows > 8) {
        return std::nullopt;
    }
    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    if (!value) {
        static const auto key_kernel = vf::metal_kernel(
            "vf_glm_absorb_key_bf16_rows", {"x", "w"}, {"out"}, R"metal(
            const uint h = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint n_lane = lane & 3u;
            const uint k_lane = lane >> 2u;
            const uint n4 = threadgroup_position_in_grid.x * 16u + sg * 4u + n_lane;
            const device packed_bfloat4* wp =
                (const device packed_bfloat4*)(w + size_t(h) * 131072ul);
            float4 acc[R];
            for (uint r = 0; r < R; ++r) {
                acc[r] = float4(0.0f);
            }
            for (uint step = 0; step < 8u; ++step) {
                const uint kb = step * 32u + k_lane * 4u;
                for (uint dk = 0; dk < 4u; ++dk) {
                    const uint k = kb + dk;
                    const float4 wv = float4(wp[size_t(k) * 128ul + size_t(n4)]);
                    for (uint r = 0; r < R; ++r) {
                        const float xv =
                            float(x[(size_t(r) * 64ul + size_t(h)) * 256ul + size_t(k)]);
                        acc[r] = metal::fma(wv, float4(xv), acc[r]);
                    }
                }
            }
            for (uint r = 0; r < R; ++r) {
                float4 v = acc[r];
                v += simd_shuffle_down(v, 16);
                v += simd_shuffle_down(v, 8);
                v += simd_shuffle_down(v, 4);
                if (k_lane == 0u) {
                    device packed_bfloat4* op =
                        (device packed_bfloat4*)(out + (size_t(r) * 64ul + size_t(h)) * 512ul);
                    op[n4] = packed_bfloat4(bfloat16_t(v[0]), bfloat16_t(v[1]),
                                            bfloat16_t(v[2]), bfloat16_t(v[3]));
                }
            }
            )metal");
        auto out = key_kernel({xc, wc}, {{rows, heads, rank}}, {mx::bfloat16},
                              {1024, heads, 1}, {128, 1, 1}, {{"R", rows}},
                              std::nullopt, false, {})[0];
        if (count) {
            ++absorb_bf16_rows_counts.key_calls;
            ++absorb_bf16_rows_counts.total_calls;
        }
        return out;
    }
    static const auto val_kernel = vf::metal_kernel(
        "vf_glm_absorb_val_bf16_rows", {"x", "w"}, {"out"}, R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n = threadgroup_position_in_grid.x * 4u + sg;
        const device packed_bfloat4* wp =
            (const device packed_bfloat4*)(w + (size_t(h) * 256ul + size_t(n)) * 512ul);
        float acc[R];
        for (uint r = 0; r < R; ++r) {
            acc[r] = 0.0f;
        }
        for (uint step = 0; step < 4u; ++step) {
            const uint k4 = step * 32u + lane;
            const float4 wv = float4(wp[k4]);
            for (uint r = 0; r < R; ++r) {
                const device packed_bfloat4* xp =
                    (const device packed_bfloat4*)(x + (size_t(r) * 64ul + size_t(h)) * 512ul);
                const float4 xv = float4(xp[k4]);
                float t = acc[r];
                t = metal::fma(wv[0], xv[0], t);
                t = metal::fma(wv[1], xv[1], t);
                t = metal::fma(wv[2], xv[2], t);
                t = metal::fma(wv[3], xv[3], t);
                acc[r] = t;
            }
        }
        for (uint r = 0; r < R; ++r) {
            float v = acc[r];
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            v += simd_shuffle_down(v, 2);
            v += simd_shuffle_down(v, 1);
            if (lane == 0u) {
                out[(size_t(r) * 64ul + size_t(h)) * 256ul + size_t(n)] = bfloat16_t(v);
            }
        }
        )metal");
    auto out = val_kernel({xc, wc}, {{rows, heads * q_dim}}, {mx::bfloat16},
                          {8192, heads, 1}, {128, 1, 1}, {{"R", rows}},
                          std::nullopt, false, {})[0];
    if (count) {
        ++absorb_bf16_rows_counts.value_calls;
        ++absorb_bf16_rows_counts.total_calls;
    }
    return out;
}

inline std::optional<Array> mla_absorb_bf16_rows(const Array& x, const Array& w, bool value) {
    if (!absorb_bf16_rows_enabled()) {
        return std::nullopt;
    }
    const auto& qualified = absorb_bf16_rows_qualified_cache()[value ? 1 : 0];
    if (qualified.has_value() && !*qualified) {
        return std::nullopt;
    }
    return mla_absorb_bf16_rows_dispatch(x, w, value, true);
}

inline Array mla_index_weights(const Array& weights) {
    return weights * Array(1.0f/std::sqrt(static_cast<float>(index_heads*index_dim)), weights.dtype());
}

// The packed affine kv_b_proj from the decode hot weight overlay when active.
inline std::optional<AffineProjection> packed_kv_b(const Weights& w, const std::string& p) {
    const auto kv = p + "kv_b_proj";
    if (w.has_fast(kv)) {
        return w.fast_projection(kv);
    }
    return std::nullopt;
}

// embed_q (value == false) or unembed_out (value == true) for [heads, rows, *] inputs.
inline Array mla_head_projection(const std::optional<AffineProjection>& packed,
                                 const std::optional<Array>& key_weight,
                                 const std::optional<Array>& value_weight,
                                 const Array& input, bool value) {
    if (!packed) {
        return value ? mx::matmul(input, mx::swapaxes(*value_weight, -1, -2))
                     : mx::matmul(input, *key_weight);
    }
    // Slice the packed heads along the unquantized output axis. Both
    // contractions keep the G64 companion packed, including key absorption.
    const auto stock = [&](const Array& x, bool v) {
        const auto slice_half = [v](const Array& array) {
            const int columns = array.shape(-1);
            return mx::slice(mx::reshape(array, {heads, 2 * q_dim, columns}),
                             {0, v ? q_dim : 0, 0},
                             {heads, v ? 2 * q_dim : q_dim, columns});
        };
        return mx::quantized_matmul(x, slice_half(packed->weight), slice_half(packed->scales),
                                    slice_half(packed->biases), v, packed->params.group_size,
                                    packed->params.bits);
    };
    // One row per head (singleton decode and each batch lane) reads the
    // packed heads in place. Multi-row inputs arrive strided ([rows, 64, *] transposed),
    // where stock MLX takes another kernel, so they keep the stock contraction.
    const int rows = input.ndim() == 3 ? input.shape(1) : 0;
    if (rows == 1 && input.shape(0) == heads &&
        input.shape(2) == (value ? rank : q_dim) && input.dtype() == mx::bfloat16 &&
        (packed->params.bits == 4 || packed->params.bits == 8) &&
        packed->weight.dtype() == mx::uint32 && packed->scales.dtype() == mx::bfloat16 &&
        packed->biases.dtype() == mx::bfloat16 && glm_proj::usable(packed->weight) &&
        glm_proj::usable(packed->scales) && glm_proj::usable(packed->biases)) {
        const glm_proj::Projection p{packed->weight, packed->scales, packed->biases, packed->params};
        if (glm_proj::head_ready(p, value, heads, rows, q_dim, rank, stock)) {
            return value ? glm_proj::unembed(input, p, q_dim) : glm_proj::embed(input, p, rank);
        }
    }
    return stock(input, value);
}

// Whether the dense prefix attention asks MLX for its fused kernel. MLX has one for head
// dimension 512 only on a NAX GPU, for BF16 and more than eight query rows. It throws when
// asked anywhere else: its vector kernel takes query rows * 64 heads per K/V head <= 32.
inline bool dense_mla_fused(int rows, mx::Dtype dtype) {
    return rows > 8 && dtype == mx::bfloat16 && mx::default_device() == mx::Device::gpu &&
        mx::metal::is_nax_available();
}

// Attention on pre-appended zero-copy prefix views of latent and pool caches.
// Returns [heads, rows, rank] before unembed_out.
template<class Indices>
Array mla_attention_on_views(const Array& embedded, const Array& latent, const Array& pools_view,
                             int past, int rows, bool defer_sync, int prefill_tiles,
                             Indices&& indices) {
    if (past + rows <= 2048) {
        auto kv = mx::reshape(latent, {1, 1, past + rows, rank});
        const bool force_fused = dense_mla_fused(rows, embedded.dtype());
        auto out = mx::squeeze(mx::fast::scaled_dot_product_attention(
            mx::expand_dims(embedded, 0), kv, kv, 0.0625f, -1, rows == 1 ? "" : "causal",
            {}, {}, force_fused), 0);
        glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
        return out;
    }
    auto [index_q, weights] = indices();
    if (pools_view.ndim() == 2 && pools_view.shape(0) >= pool_budget &&
        glm_mla_prefill::usable(embedded, latent, index_q, weights, pools_view, true)) {
        return prefill_sparse_attention(embedded, latent, index_q, weights, pools_view, past, true);
    }
    auto out = attend_sparse_stock_prefill(
        mx::transpose(embedded, {1, 0, 2}), latent, index_q, weights, pools_view, past, defer_sync,
        prefill_tiles);
    return mx::transpose(out, {1, 0, 2});
}

// Cache appends and attention for embedded [heads, rows, rank] queries. Returns the
// attention output [heads, rows, rank] before unembed_out.
template<class Indices>
Array mla_attention(const Weights& w, const std::string& p,
                    const Array& embedded, const Array& latent_rows, const Array& pool_keys,
                    const Array& pool_gate, Cache& cache, bool defer_sync, int prefill_tiles,
                    bool decode, Indices&& indices, bool pool_keys_normed = false) {
    const int rows = latent_rows.shape(0);
    const int past = cache.latent.size();
    std::vector<Array> release_slabs;
    bool retired_slab = false;
    cache.latent.append(latent_rows, &release_slabs, &retired_slab);
    auto latent = cache.latent.active();
    if (pool_keys_normed) {
        append_pools_normed(w, p + "indexer", pool_keys, pool_gate, cache,
                            &release_slabs, &retired_slab);
    } else {
        append_pools(w, p + "indexer", pool_keys, pool_gate, cache,
                     &release_slabs, &retired_slab);
    }
    retire_grown_rows_slabs(release_slabs, retired_slab);
    if (glm_prefill_phases::enabled()) {
        std::vector<Array> roots{latent, cache.pools.active()};
        if (cache.keys_tail) roots.push_back(*cache.keys_tail);
        if (cache.gate_tail) roots.push_back(*cache.gate_tail);
        glm_prefill_phases::charge_all(glm_prefill_phases::mla_attn, std::move(roots));
    }
    if (past + rows <= 2048) {
        auto kv = mx::reshape(latent,{1,1,past+rows,rank});
        const bool force_fused = dense_mla_fused(rows, embedded.dtype());
        auto out = mx::squeeze(mx::fast::scaled_dot_product_attention(
            mx::expand_dims(embedded,0),kv,kv,0.0625f,-1,rows == 1 ? "" : "causal",
            {}, {}, force_fused),0);
        glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
        return out;
    }
    auto [index_q, weights] = indices();
    if (!decode && cache.pools.size() >= pool_budget) {
        const auto bank = cache.pools.float32_backing() ? cache.pools.float32_active(false)
                                                        : cache.pools.active();
        if (glm_mla_prefill::usable(embedded, latent, index_q, weights, bank, true)) {
            return prefill_sparse_attention(embedded, latent, index_q, weights, bank, past, true);
        }
    }
    auto out = attend_sparse(mx::transpose(embedded,{1,0,2}), latent, index_q,
                             weights, cache.pools, past, defer_sync, prefill_tiles, decode);
    return mx::transpose(out,{1,0,2});
}

template<class Indices>
Array advance_mla_with_weights(const Weights& w, std::optional<Array>& key_weight,
                  std::optional<Array>& value_weight,
                  const std::string& p, const Array& q, const Array& latent_rows, const Array& pool_keys,
                  const Array& pool_gate, Cache& cache, bool defer_sync, int prefill_tiles,
                  bool decode, Indices&& indices, bool pool_keys_normed = false,
                  bool transpose_out = true) {
    const auto packed = packed_kv_b(w, p);
    if (!packed) {
        prepare_mla_weights(w, key_weight, value_weight, p);
        if (glm_prefill_phases::enabled() && key_weight && value_weight) {
            glm_prefill_phases::charge(glm_prefill_phases::mla_attn, *key_weight, *value_weight);
        }
    }
    const int rows = latent_rows.shape(0);
    auto embedded = mla_head_projection(packed, key_weight, value_weight, q, false);
    glm_prefill_phases::charge(glm_prefill_phases::mla_absorb_q, embedded);
    auto output = mla_attention(w, p, embedded, latent_rows, pool_keys,
                                pool_gate, cache, defer_sync, prefill_tiles, decode,
                                std::forward<Indices>(indices), pool_keys_normed);
    auto projected = mla_head_projection(packed, key_weight, value_weight, output, true);
    if (!transpose_out) {
        glm_prefill_phases::charge(glm_prefill_phases::mla_absorb_v, projected);
        return projected;
    }
    auto out = mx::reshape(mx::transpose(projected,{1,0,2}),{rows,heads*q_dim});
    glm_prefill_phases::charge(glm_prefill_phases::mla_absorb_v, out);
    return out;
}

template<class Indices>
Array advance_mla(const Weights& w, Parameters& params, int layer, const std::string& p,
                  const Array& q, const Array& latent_rows, const Array& pool_keys,
                  const Array& pool_gate, Cache& cache, bool defer_sync, int prefill_tiles,
                  bool decode, Indices&& indices, bool pool_keys_normed = false,
                  bool transpose_out = true) {
    return advance_mla_with_weights(w, params.absorb_key[layer], params.absorb_value[layer],
        p, q, latent_rows, pool_keys, pool_gate, cache,
        defer_sync, prefill_tiles, decode, std::forward<Indices>(indices),
        pool_keys_normed, transpose_out);
}

// The outputs of `names` (one input, same K and quantization) from one
// multi-QMV dispatch over the first `active` of them, or nullopt for stock QMVs. One
// decode row only: for 2..4 rows stock MLX uses another kernel whose rounding a random
// probe cannot certify for every input.
inline std::optional<std::vector<Array>> mla_projections_fused(const Weights& w, const Array& x,
                                                             std::vector<std::string> names,
                                                             int active) {
    const int k = x.ndim() == 2 ? x.shape(1) : 0;
    if (!glm_proj::multi_enabled() || !glm_proj::input_ok(x, k) || x.shape(0) != 1) {
        return std::nullopt;
    }
    std::vector<glm_proj::Projection> ps;
    ps.reserve(names.size());
    for (const auto& name : names) {
        auto bound = glm_proj::bind(w, name, k);
        if (!bound) {
            return std::nullopt;
        }
        ps.push_back(std::move(*bound));
    }
    if (!glm_proj::multi_ready(ps, k, x.shape(0), [&](const Array& probe, int i) {
            return w.linear(probe, names[i]);
        })) {
        return std::nullopt;
    }
    return glm_proj::multi_qmv(x, ps, active);
}

inline Array mla_with_weights(const Weights& w, std::optional<Array>& key_weight,
                 std::optional<Array>& value_weight,
                 const std::string& p, const Array& x, Cache& cache,
                 bool defer_sync, int prefill_tiles, bool decode) {
    const auto name = p + "indexer";
    const int rows = x.shape(0);
    const bool sparse_step = cache.latent.size() + rows > 2048;
    auto q_resid = mx::fast::rms_norm(w.linear(x, p + "q_a_proj"),
                                      w.get(p+"q_a_layernorm.weight"),eps);
    const auto resid = decode ? mla_projections_fused(w, q_resid,
        {p + "q_b_proj", name + ".wq_b"}, sparse_step ? 2 : 1) : std::nullopt;
    auto q = mx::transpose(mx::reshape(resid ? (*resid)[0] : w.linear(q_resid,p+"q_b_proj"),
                                       {rows,heads,q_dim}),{1,0,2});
    auto latent_rows = mx::fast::rms_norm(w.linear(x, p + "kv_a_proj_with_mqa"),
                                         w.get(p+"kv_a_layernorm.weight"),eps);
    auto pool_keys = w.linear(x, name + ".wk");
    auto pool_gate = mx::matmul(x, mx::transpose(w.get(name + ".index_kpool_compress_gate")));
    auto out = advance_mla_with_weights(w, key_weight, value_weight,
        p, q, latent_rows, pool_keys, pool_gate, cache, defer_sync, prefill_tiles, decode, [&] {
            auto index_q = mx::reshape(sparse_step && resid ? (*resid)[1]
                                                            : w.linear(q_resid,name+".wq_b"),
                                       {rows,index_heads,index_dim});
            return std::pair{index_q, mla_index_weights(w.linear(x, name + ".weights_proj"))};
        });
    return w.linear(out,p+"o_proj");
}

inline Array mla(const Weights& w, Parameters& params, int layer, const Array& x, Cache& cache,
                 bool defer_sync, int prefill_tiles, bool decode) {
    return mla_with_weights(w, params.absorb_key[layer], params.absorb_value[layer],
        layer_name(layer) + ".self_attn.", x, cache, defer_sync, prefill_tiles, decode);
}

inline void retain_cache(const Cache& cache, std::vector<Array>& roots, glm_schedule::Decode* decode) {
    using glm_schedule::Root;
    if (cache.latent.retain(roots) && decode) {
        decode->remember(Root::latent);
    }
    if (cache.pools.retain(roots) && decode) {
        decode->remember(Root::pools, cache.latent.size() <= 2048);
    }
    const std::array parts{
        std::pair{Root::conv, &cache.conv}, std::pair{Root::recurrent, &cache.recurrent},
        std::pair{Root::keys_tail, &cache.keys_tail}, std::pair{Root::gate_tail, &cache.gate_tail},
    };
    for (const auto& [kind, entry] : parts) {
        if (*entry) {
            // Evaluate what a deferred KDA state is made of, not the state itself.
            const auto* record = kind == Root::recurrent
                ? glm_kda_decode::deferred_record(**entry) : nullptr;
            roots.push_back(record ? *record : **entry);
            if (decode) {
                decode->remember(kind);
            }
        }
    }
}

// Compile and probe the decode-only pipelines once per thread before the
// first token, instead of inside the first sparse decode step (the 1,025-token warmup
// stays on dense MLA, so the first long-context token used to pay for them). Uses tiny
// random tensors and the real layer weights; counters are restored afterwards.
// VESPERFORGE_GLM_DECODE_PREWARM=0 disables it.
struct PrewarmCounts {
    uint64_t runs = 0;
    uint64_t failures = 0;
    double ms = 0;
};
inline thread_local PrewarmCounts prewarm_counts;

inline void prewarm_decode(const Weights& w) {
    bool& done = prewarm_decode_done();
    if (done || mx::default_device() != mx::Device::gpu ||
        !glm_proj::env_flag("VESPERFORGE_GLM_DECODE_PREWARM")) {
        return;
    }
    done = true;
    struct Guard {
        const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        const uint64_t select_calls = fast_select_counts.calls;
        const uint64_t select_batch_calls = fast_select_counts.batch_calls;
        const glm_mla_decode_sdpa::Counts sdpa = glm_mla_decode_sdpa::counts;
        const glm_proj::Counts proj = glm_proj::counts;
        const std::array<uint64_t, 33> rows = row_exact_qmv::calls;
        const uint64_t reg = row_exact_qmv::register_tile_calls;
        const uint64_t dense = dense_stock_m4_projection_calls;
        const uint64_t fast_hot = fast_hot_weight_calls;
        const decltype(nax_verify_qmv::calls) nax = nax_verify_qmv::calls;
        const uint64_t nax_wide = nax_verify_qmv::wide_calls;
        const uint64_t swiglu_calls = clamped_swiglu_kernel_calls;
        uint64_t pool_compress_delta = 0;

        ~Guard() {
            fast_select_counts.calls = select_calls;
            fast_select_counts.batch_calls = select_batch_calls;
            glm_mla_decode_sdpa::counts = sdpa;
            const auto probes = glm_proj::counts.probes;
            const auto failures = glm_proj::counts.probe_failures;
            glm_proj::counts = proj;
            glm_proj::counts.probes = probes;
            glm_proj::counts.probe_failures = failures;
            row_exact_qmv::calls = rows;
            row_exact_qmv::register_tile_calls = reg;
            dense_stock_m4_projection_calls = dense;
            fast_hot_weight_calls = fast_hot;
            nax_verify_qmv::calls = nax;
            nax_verify_qmv::wide_calls = nax_wide;
            clamped_swiglu_kernel_calls = swiglu_calls;
            if (pool_compress_delta > 0) {
                pool_compress_fused_hits.fetch_sub(pool_compress_delta, std::memory_order_relaxed);
            }
            prewarm_counts.ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
    } guard;
    try {
        std::vector<Array> outputs;
        // An append copies the whole latent or pool buffer when a snapshot or an unfinished
        // step holds it. MLX picks the copy pipeline by type and element count (<= 65536 vs
        // > 65536 elements), so copy a small and a large held buffer for both BF16 and FP32.
        // `held` must outlive the evaluation, or the update runs in place.
        const auto prewarm_held_rows = [](int cols, int rows, mx::Dtype dtype) {
            const Array held = mx::zeros({rows, cols}, dtype);
            mx::eval(held);
            mx::eval(mx::slice_update(held, mx::zeros({1, cols}, dtype), {0, 0}, {1, cols}));
        };
        prewarm_held_rows(rank, 64, mx::bfloat16);
        prewarm_held_rows(rank, 129, mx::bfloat16);
        prewarm_held_rows(index_dim, 64, mx::float32);
        prewarm_held_rows(index_dim, 513, mx::float32);

        // Decode helper ops: clamped SwiGLU, 4-row pool compression, indexer layer norm,
        // dense MLA attention, greedy argmax, embedding gather, and BF16 elementwise/copy ops.
        const auto sw_g = glm_proj::random_rows({2, 64}, 0x70726540u);
        const auto sw_u = glm_proj::random_rows({2, 64}, 0x70726541u);
        outputs.push_back(swiglu(sw_g, sw_u));
        const auto k4 = glm_proj::random_rows({pool_width, index_dim}, 0x70726542u);
        const auto g4 = glm_proj::random_rows({pool_width, index_dim}, 0x70726543u);
        const auto ape = glm_proj::random_rows({pool_width, index_dim}, 0x70726544u);
        const uint64_t hits_before = pool_compress_fused_hits.load(std::memory_order_relaxed);
        outputs.push_back(compress_pools_4(k4, g4, ape));
        if (pool_compress_fused_hits.load(std::memory_order_relaxed) > hits_before) {
            guard.pool_compress_delta += 1;
        }
        outputs.push_back(mx::fast::layer_norm(
            k4, mx::ones({index_dim}, mx::bfloat16), mx::zeros({index_dim}, mx::bfloat16), eps));
        const auto dq = glm_proj::random_rows({1, heads, 2, rank}, 0x70726545u);
        const auto dkv = glm_proj::random_rows({1, 1, 16, rank}, 0x70726546u);
        outputs.push_back(mx::fast::scaled_dot_product_attention(dq, dkv, dkv, 0.0625f, -1, "causal"));
        outputs.push_back(mx::argmax(glm_proj::random_rows({1, 256}, 0x70726547u), -1));
        const auto tbl = glm_proj::random_rows({4, 16}, 0x70726548u);
        outputs.push_back(mx::take(tbl, mx::zeros({1}, mx::uint32), 0));
        outputs.push_back(mx::take(tbl, mx::zeros({1}, mx::int32), 0));
        outputs.push_back(k4 + g4);
        outputs.push_back(Array(0.5f, mx::bfloat16) * k4);
        outputs.push_back(mx::contiguous(mx::broadcast_to(Array(0.5f, mx::bfloat16), {4})));

        // Sparse selector: 512 complete pools at the first sparse position (row count 1).
        const int past = pool_budget * pool_width - 1;
        const auto q = glm_proj::random_rows({1, index_heads, index_dim}, 0x70726531u);
        const auto weights = glm_proj::random_rows({1, index_heads}, 0x70726532u);
        // BF16 pool rows (the default decode bank) and the FP32 promoted bank.
        const auto bank = mx::random::normal({pool_budget, index_dim}, mx::float32, 0.f, 1.f,
                                             mx::random::key(0x70726533u));
        const auto bank16 = mx::astype(bank, mx::bfloat16);
        mx::eval(q, weights, bank, bank16);
        outputs.push_back(select_decode(q, weights, bank16, past, 1, past + 1));
        outputs.push_back(select_decode(q, weights, bank, past, 1, past + 1));
        if (decode_fast_select_enabled() && decode_select_seg_enabled()) {
            const std::array<int32_t, 16> seg_bounds{0, 0, 8, 8};
            outputs.push_back(decode_pool_indices_segmented(
                mx::zeros({1, 8}, mx::bfloat16), Array(seg_bounds.data(), {16}, mx::int32),
                1, 1, 8, 2));
        }
        // Sparse MLA attention partials and reduce.
        const auto query = glm_proj::random_rows({1, heads, rank}, 0x70726534u);
        const auto latent = glm_proj::random_rows({64, rank}, 0x70726535u);
        const auto ids = mx::reshape(mx::where(mx::arange(2051, mx::int32) < 2048,
                                               mx::remainder(mx::arange(2051, mx::int32), Array(64)),
                                               Array(-1)), {1, 2051});
        outputs.push_back(glm_mla_decode_sdpa::run(query, latent, ids));
        // Projection routes on the first dense and MLA layers.
        const auto x = glm_proj::random_rows({1, hidden}, 0x70726536u);
        if (w.has(layer_name(0) + ".mlp.gate_proj.weight")) {
            if (auto out = mlp_gate_up_fused(w, layer_name(0) + ".mlp", x)) {
                outputs.push_back(*out);
            }
        }
        const auto p = layer_name(3) + ".self_attn.";
        if (w.has(p + "q_a_proj.weight")) {
            const auto name = p + "indexer";
            const auto q_resid = glm_proj::random_rows({1, 1536}, 0x70726539u);
            if (w.has(p + "q_b_proj.weight") && w.get(p + "q_b_proj.scales").ndim() == 2 &&
                w.get(p + "q_b_proj.scales").shape(1) * w.quant(p + "q_b_proj").group_size == 1536) {
                if (auto resid = mla_projections_fused(w, q_resid, {p + "q_b_proj", name + ".wq_b"}, 2)) {
                    outputs.insert(outputs.end(), resid->begin(), resid->end());
                }
            }
            if (const auto packed = packed_kv_b(w, p)) {
                const std::optional<Array> none;
                outputs.push_back(mla_head_projection(
                    packed, none, none, glm_proj::random_rows({heads, 1, q_dim}, 0x70726537u), false));
                outputs.push_back(mla_head_projection(
                    packed, none, none, glm_proj::random_rows({heads, 1, rank}, 0x70726538u), true));
            }
        }
        mx::eval(outputs);
        ++prewarm_counts.runs;
    } catch (const std::exception& error) {
        ++prewarm_counts.failures;
        std::fprintf(stderr, "vesperforge: GLM decode prewarm skipped: %s\n", error.what());
    }
}

template<int layer_count = layers>
inline Array forward(Weights& w, Parameters& params, std::span<Cache> states,
                     const Array& embedded, glm_schedule::Decode* decode = nullptr,
                     bool decoding = false,
                     std::optional<Array>* raw_hidden = nullptr) {
    static_assert(layer_count > 0 && layer_count <= layers);
    prewarm_decode(w);
    const int rows = embedded.shape(0);
    const bool is_decode = decoding || decode != nullptr;
    const bool sparse_lazy = decode && decode->defer_sparse() && rows <= 32;
    const int prefill_tiles = decode ? 1 : params.sparse_prefill_tiles;
    const bool grouped = decode && decode->grouped();
    const bool paired_prefill = !decode && params.pair_prefill_layers &&
        mx::default_device() == mx::Device::gpu;
    std::vector<Array> prefill_pending;
    size_t prefill_submitted = 0;
    constexpr int prefill_eval_step = 15;
    if (paired_prefill) {
        prefill_pending.reserve(prefill_eval_step * 6 + 4);
    }
    if (grouped) {
        decode->roots().reserve(layer_count * 4 + 2);
    }
    const auto initial = mx::broadcast_to(mx::expand_dims(embedded,1),{rows,streams,hidden});
    Hidden state{initial};
    PrefillHidden carry{initial};
    const bool chain_prefill = !is_decode && rows >= glm_hc_prefill::chain_min_rows &&
        mx::default_device() == mx::Device::gpu && glm_hc_prefill::chain_requested();
    const auto retain_hidden = [&](std::vector<Array>& roots) {
        if (chain_prefill) {
            carry.roots(roots);
        } else {
            roots.push_back(state.handle());
        }
    };
    // Stock decode fuses hyper connections for one row only.
    const bool hc_lanes = decode && rows == 1;
    const auto site = [&](const std::string& prefix, const Array& norm_weight, auto&& branch) {
        if (hc_lanes) {
            hyper_decode(w, prefix, state, norm_weight, decode, branch);
        } else if (chain_prefill) {
            hyper_prefill_carry(w, prefix, carry, norm_weight, branch);
        } else {
            state.x = hyper(w, prefix, state.x, norm_weight, decode, branch);
        }
    };
    for (int i=0; i<layer_count; ++i) {
        const auto prefix = layer_name(i);
        auto& cache = states[i];
        site(prefix+".hc_attn_",w.get(prefix+".input_layernorm.weight"),
            [&](const Array& h) {
                return sparse(i) ? mla(w, params, i, h, cache, sparse_lazy, prefill_tiles, is_decode)
                                 : kda(w, params, i, h, cache, decode);
            });
        if (i >= 3 && !params.experts_ready[i]) {
            if (chain_prefill) {
                std::vector<Array> roots;
                carry.roots(roots);
                mx::eval(roots);
            } else {
                mx::eval(state.value());
            }
            stack_experts(w,i);
            params.experts_ready[i] = true;
        }
        site(prefix+".hc_ffn_",w.get(prefix+".post_attention_layernorm.weight"),
            [&](const Array& h) {
                return i < 3 ? mlp(w, prefix + ".mlp", h) : moe(
                    w, prefix + ".mlp", h, i, !decode && params.sort_prefill, cache.decode_moe, decode);
            });
        if (decode) {
            decode->start_layer(i, layer_count);
        }
        if (grouped) {
            auto& roots = decode->roots();
            const auto before = roots.size();
            retain_cache(cache, roots, decode);
            glm_schedule::counts.cache_roots += roots.size() - before;
            // The next token needs cache roots that do not feed the hidden state.
            // Submit each group early and retain every root for the final readout.
            decode->submit(i + 1, layer_count, state.handle());
        } else if (paired_prefill) {
            const auto before = prefill_pending.size();
            retain_cache(cache, prefill_pending, nullptr);
            glm_schedule::counts.cache_roots += prefill_pending.size() - before;
            if (!chain_prefill) retain_hidden(prefill_pending);
            if ((i + 1) % prefill_eval_step != 0 && i + 1 < layer_count) {
                if (i % 3 == 2) {
                    std::vector<Array> chunk(prefill_pending.begin() + prefill_submitted,
                                             prefill_pending.end());
                    if (chain_prefill) carry.roots(chunk);
                    vf::async_eval(std::move(chunk));
                    prefill_submitted = prefill_pending.size();
                    ++glm_schedule::counts.layer_async;
                }
            } else {
                // Drain the group before retaining roots from the next group.
                if (chain_prefill) carry.roots(prefill_pending);
                mx::eval(prefill_pending);
                prefill_pending.clear();
                prefill_submitted = 0;
                ++glm_schedule::counts.layer_sync;
            }
        } else {
            std::vector<Array> ready;
            retain_hidden(ready);
            const auto before = ready.size();
            retain_cache(cache, ready, decode);
            glm_schedule::counts.cache_roots += ready.size() - before;
            if (decode && decode->verify()) {
                mx::eval(ready);
                decode->check_cache(ready, 1, ready.size());
            } else {
                mx::eval(std::move(ready));
            }
            ++glm_schedule::counts.layer_sync;
        }
    }
    const auto last = [&] {
        if (chain_prefill && !raw_hidden) return carry.last_row();
        const auto& x = chain_prefill ? carry.value() : state.value();
        if (raw_hidden) raw_hidden->emplace(mx::mean(x, 1));
        return mx::slice(x, {rows-1,0,0}, {rows,streams,hidden});
    }();
    return mx::fast::rms_norm(mx::mean(last, 1), w.get(std::string(trunk) + "norm.weight"), eps);
}

}  // namespace vf::glm53
