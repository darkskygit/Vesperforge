#pragma once

// DeepSeek-V4.1 configuration, GPU-paged CSA2 global KV/index pools, GPU-paged
// COW sliding-window rings, ratio-2 pending GPU state, GPU cone midpoint buffer,
// and two-level TurnMark / StepMark transaction state.

#include "deepseek41_profile.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vf::dsv41 {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kDefaultGlobalPageRows = 4096;
inline constexpr int kDefaultRingSlack = 8;
inline constexpr int MAX_SINGLE_VERIFY_ROWS = 16;
inline constexpr int kEngramHistoryLen = 3;
// VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS selects 1024, 2048, or 4096 for production.
inline int prefill_chunk_rows_for_streams(size_t max_streams) {
    const char* raw = std::getenv("VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS");
    const std::string_view value(raw ? raw : "");
    if (value == "1024") return 1024;
    if (value == "2048") return 2048;
    if (value == "4096") return 4096;
    return max_streams <= 1 ? 4096 : (max_streams == 2 ? 2048 : 1024);
}

struct Config {
    int vocab_size = 129280;
    int bos_token_id = 0;
    int hidden_size = 5120;
    int num_layers = 40;
    int num_heads = 64;
    static constexpr int num_kv_heads = 1;
    int head_dim = 512;
    int rope_head_dim = 64;
    int q_lora_rank = 1280;
    int o_groups = 8;
    int o_lora_rank = 1024;
    int window_size = 128;

    int moe_experts = 384;
    int moe_topk = 6;
    int moe_inter_dim = 2304;
    int shared_experts = 1;
    float route_scale = 1.5f;
    float gate_temp = 1.0f;
    bool norm_topk_prob = true;
    float swiglu_limit = 10.0f;

    int hc_mult = 4;
    int hc_sinkhorn_iters = 20;
    float hc_eps = 1e-6f;
    float norm_eps = 1e-20f;

    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 512;
    int candidate_source_layer = 20;
    int candidate_topk_blocks = 2048;
    int candidate_block_size = 8;

    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    int original_max_position_embeddings = 65536;
    float rope_factor = 16.0f;
    int beta_fast = 32;
    int beta_slow = 1;

    int max_position_embeddings = 1048576;

    // Topology vectors (parameterized so 40-layer production and 4-layer mini share one code path).
    std::vector<int> compress_ratios;
    std::vector<int> kv_sources;
    std::vector<int> index_sources;
    std::vector<int> engram_layers;
    int engram_n_cols = 24;
    int engram_head_dim = 256;
    int engram_pad_id = 2;

    // Paged storage geometry and cone midpoint rows.
    int global_page_rows = kDefaultGlobalPageRows;
    int swa_ring_size = window_size + MAX_SINGLE_VERIFY_ROWS;  // Zero-copy verify slack.
    int cone_rows = default_cone_rows();
    int prefill_chunk_rows = prefill_chunk_rows_for_streams(1);

    int swa_main_group_size = 32;
    int global_kv_group_size = 16;
    int index_k_group_size = 32;

    // Optional checkpoint-local 3-layer DSpark speculative draft configuration.
    int dspark_num_stages = 0;
    int dspark_block_size = 5;
    int dspark_noise_token_id = 128799;
    std::vector<int> dspark_target_layer_ids;
    int dspark_markov_rank = 256;
    int dspark_n_routed_experts = 128;
    int dspark_num_experts_per_tok = 3;
    int dspark_ring_size = 256;

    bool has_dspark() const {
        return dspark_num_stages > 0 && !dspark_target_layer_ids.empty();
    }

    int dspark_tap_index(int layer) const {
        for (int idx = 0; idx < static_cast<int>(dspark_target_layer_ids.size()); ++idx) {
            if (dspark_target_layer_ids[static_cast<size_t>(idx)] == layer) {
                return idx;
            }
        }
        return -1;
    }

    Config dspark_stage_config() const {
        Config s = *this;
        s.num_layers = dspark_num_stages;
        s.moe_experts = dspark_n_routed_experts;
        s.moe_topk = dspark_num_experts_per_tok;
        s.compress_ratios.assign(static_cast<size_t>(std::max(0, dspark_num_stages)), 0);
        s.kv_sources.clear();
        s.index_sources.clear();
        s.engram_layers.clear();
        s.candidate_source_layer = -1;
        s.swa_ring_size = dspark_ring_size;
        s.dspark_num_stages = 0;
        s.dspark_target_layer_ids.clear();
        return s;
    }

    static Config production_40() {
        Config c;
        c.compress_ratios.assign(40, 1);
        c.compress_ratios[0] = 0;
        c.compress_ratios[1] = 0;
        for (int l = 2; l < 20; ++l) {
            c.compress_ratios[l] = 2;
        }
        c.kv_sources = {2, 8, 14, 20};
        c.index_sources = {2, 8, 14, 20, 24, 28, 32, 36};
        c.engram_layers = {1, 14};
        c.candidate_source_layer = 20;
        c.cone_rows = c.default_cone_rows();
        return c;
    }

    static Config mini_4() {
        Config c;
        c.vocab_size = 256;
        c.hidden_size = 64;
        c.num_layers = 4;
        c.num_heads = 8;
        c.head_dim = 64;
        c.rope_head_dim = 32;
        c.q_lora_rank = 64;
        c.o_groups = 2;
        c.o_lora_rank = 32;
        c.window_size = 8;
        c.moe_experts = 8;
        c.moe_topk = 2;
        c.moe_inter_dim = 64;
        c.shared_experts = 1;
        c.route_scale = 1.5f;
        c.swiglu_limit = 10.0f;
        c.hc_mult = 4;
        c.hc_sinkhorn_iters = 20;
        c.hc_eps = 1e-6f;
        c.norm_eps = 1e-20f;
        c.index_n_heads = 4;
        c.index_head_dim = 64;
        c.index_topk = 8;
        c.candidate_source_layer = 2;
        c.candidate_topk_blocks = 4;
        c.candidate_block_size = 4;
        c.rope_theta = 10000.0f;
        c.compress_rope_theta = 160000.0f;
        c.original_max_position_embeddings = 64;
        c.rope_factor = 4.0f;
        c.beta_fast = 32;
        c.beta_slow = 1;
        c.max_position_embeddings = 2048;
        c.prefill_chunk_rows = 256;
        // Layer 0: SWA only (ratio 0)
        // Layer 1: ratio 2 owner + Engram
        // Layer 2: ratio 1 owner + candidate source (midpoint)
        // Layer 3: ratio 1 reindex consumer using Layer 2's pool and candidates
        c.compress_ratios = {0, 2, 1, 1};
        c.kv_sources = {1, 2};
        c.index_sources = {1, 2, 3};
        c.engram_layers = {1};
        c.engram_n_cols = 4;
        c.engram_head_dim = 32;
        c.engram_pad_id = 2;
        c.global_page_rows = 32;
        c.swa_ring_size = c.window_size + MAX_SINGLE_VERIFY_ROWS;
        c.cone_rows = c.default_cone_rows();
        return c;
    }

    static Config checkpoint(int layers) {
        if (layers == 40) return production_40();
        if (layers == 4) {
            auto c = mini_4();
            c.engram_layers = {0, 1};
            c.engram_n_cols = 24;
            c.engram_head_dim = 256;
            return c;
        }
        throw std::invalid_argument("invalid DeepSeek model geometry");
    }

    int default_cone_rows() const {
        return window_size + (num_layers - candidate_source_layer) * (window_size - 1);
    }

    int compress_ratio(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) {
            throw std::out_of_range("layer index out of range for compress_ratios");
        }
        return compress_ratios[layer];
    }

    bool is_kv_source(int layer) const {
        return std::find(kv_sources.begin(), kv_sources.end(), layer) != kv_sources.end();
    }

    bool is_index_source(int layer) const {
        return std::find(index_sources.begin(), index_sources.end(), layer) != index_sources.end();
    }

    bool has_engram(int layer) const {
        return std::find(engram_layers.begin(), engram_layers.end(), layer) != engram_layers.end();
    }

    int kv_source_index(int layer) const {
        int owner = -1;
        for (int idx = 0; idx < static_cast<int>(kv_sources.size()); ++idx) {
            if (kv_sources[idx] <= layer) {
                owner = idx;
            }
        }
        return owner;
    }

    int engram_layer_index(int layer) const {
        for (int idx = 0; idx < static_cast<int>(engram_layers.size()); ++idx) {
            if (engram_layers[idx] == layer) {
                return idx;
            }
        }
        return -1;
    }

    int packed_global_kv_bytes_per_row() const {
        return head_dim / 2 + head_dim / global_kv_group_size;
    }

    int packed_index_k_bytes_per_row() const {
        return index_head_dim / 2 + index_head_dim / index_k_group_size;
    }

    int packed_swa_bytes_per_row() const {
        return head_dim + head_dim / swa_main_group_size;
    }

    void validate() const {
        if (num_layers <= 0 || hidden_size <= 0 || num_heads <= 0 || head_dim <= 0) {
            throw std::invalid_argument("invalid model dimensions");
        }
        if (static_cast<int>(compress_ratios.size()) < num_layers) {
            throw std::invalid_argument("compress_ratios shorter than num_layers");
        }
        if (head_dim % global_kv_group_size != 0 || head_dim % swa_main_group_size != 0 ||
            index_head_dim % index_k_group_size != 0) {
            throw std::invalid_argument("head dimensions must align with quantization group sizes");
        }
        if (rope_head_dim <= 0 || rope_head_dim > head_dim || rope_head_dim > index_head_dim ||
            (rope_head_dim % 2) != 0) {
            throw std::invalid_argument("invalid rope_head_dim");
        }
        if (num_heads % o_groups != 0) {
            throw std::invalid_argument("num_heads must be divisible by o_groups");
        }
        if (swa_ring_size < window_size) {
            throw std::invalid_argument("swa_ring_size must be at least window_size");
        }
        if (global_page_rows <= 0 || max_position_embeddings <= 0) {
            throw std::invalid_argument("invalid paging or position limit");
        }
        if (dspark_num_stages < 0) {
            throw std::invalid_argument("invalid dspark_num_stages");
        }
        if (dspark_num_stages > 0) {
            if (dspark_block_size < 1 || dspark_block_size >= window_size ||
                dspark_noise_token_id < 0 || dspark_noise_token_id >= vocab_size ||
                dspark_markov_rank <= 0 || dspark_n_routed_experts <= 0 ||
                dspark_num_experts_per_tok <= 0 ||
                dspark_num_experts_per_tok > dspark_n_routed_experts ||
                dspark_ring_size < window_size + kDefaultRingSlack ||
                dspark_target_layer_ids.empty()) {
                throw std::invalid_argument("invalid DSpark configuration");
            }
            for (size_t i = 0; i < dspark_target_layer_ids.size(); ++i) {
                const int tid = dspark_target_layer_ids[i];
                if (tid < 0 || tid >= num_layers) {
                    throw std::invalid_argument("DSpark target layer out of range");
                }
                if (i > 0 && tid <= dspark_target_layer_ids[i - 1]) {
                    throw std::invalid_argument("DSpark target layers must be strictly ascending");
                }
            }
        }
    }
};

// Set VESPERFORGE_DSV41_FUSED_POOL_GROW=0 to disable the fused Metal grow kernel and use stock
// zeros and slice_update under the same working-set and concurrency release schedule, or =1 to
// force decoupled synchronous prefix materialization on every replacement grow. Unset (-1, auto)
// enables the fused kernel, eagerly releases old slabs on < 36 GiB working sets, at >= 65536
// rows on multi-lane cohorts, at >= 262144 rows on 36..128 GiB single-lane runs, and at
// >= 327680 rows (> 200K) on >= 128 GiB single-lane runs.
inline int dsv41_fused_pool_grow_mode() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_FUSED_POOL_GROW");
    if (flag == nullptr || flag[0] == '\0') {
        return -1;
    }
    const std::string_view view(flag);
    if (view == "0") {
        return 0;
    }
    if (view == "1") {
        return 1;
    }
    return -1;
}

inline bool dsv41_fused_pool_grow_enabled() {
    return dsv41_fused_pool_grow_mode() != 0;
}

// Set VESPERFORGE_DSV41_POOL_FINAL_JUMP=0 to disable the final jump to max_rows_ when
// max_rows_ <= 2 * needed above the exponential growth region.
inline bool dsv41_pool_final_jump_enabled() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_POOL_FINAL_JUMP");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

inline size_t dsv41_pool_working_set_bytes() {
    return static_cast<size_t>(vf::gpu_working_set_bytes());
}

inline constexpr int dsv41_pool_eager_release_min_capacity(int mode,
                                                           size_t working_set_bytes,
                                                           bool multi_lane = false) {
    constexpr size_t kMediumWorkingSetBytes = 36ull * 1024 * 1024 * 1024;
    constexpr size_t kHighWorkingSetBytes = 128ull * 1024 * 1024 * 1024;
    if (mode == 1 || working_set_bytes < kMediumWorkingSetBytes) {
        return 0;
    }
    if (multi_lane) {
        return 65536;
    }
    if (working_set_bytes < kHighWorkingSetBytes) {
        return 262144;
    }
    return 327680;
}

inline bool dsv41_pool_should_eager_eval(int new_cap,
                                         bool unsubmitted_old,
                                         bool multi_lane = false) {
    return unsubmitted_old ||
           new_cap >= dsv41_pool_eager_release_min_capacity(
                          dsv41_fused_pool_grow_mode(),
                          dsv41_pool_working_set_bytes(),
                          multi_lane);
}

// Detect multi-lane cohort appends (`mx::slice(packed->main, {row, 0}, {row + len, stride})`
// where `packed->main` holds >= 2 active lanes).
inline bool dsv41_is_multi_lane_pool_src(const Array& src) {
    if (src.status() != mx::array::Status::unscheduled || !src.has_primitive()) {
        return false;
    }
    if (std::string_view(src.primitive().name()) != "Slice" || src.inputs().empty()) {
        return false;
    }
    const auto& parent = src.inputs()[0];
    return parent.ndim() == src.ndim() && src.ndim() >= 1 && parent.shape(0) > src.shape(0);
}

inline Array launch_pool_bytes_grow_kernel(const std::optional<Array>& old,
                                           const Array& src_or_old,
                                           int past,
                                           int add,
                                           int capacity) {
    const int dim = src_or_old.shape(1);
    const mx::Shape shape{capacity, dim};
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_pool_grow_append", {"old_bytes", "src_bytes", "params"}, {"out"}, R"(
        const uint2 p = thread_position_in_grid.xy;
        const uint col = p.x * VecBytes;
        const uint row = p.y;
        const uint past = uint(params[0]);
        const uint end = uint(params[1]);
        const uint capacity = uint(params[2]);
        const uint dim = uint(params[3]);
        if (row >= capacity || col >= dim) return;
        const device uchar* src = nullptr;
        long stride = 1;
        if (row < past && params[4] != 0) {
            stride = old_bytes_strides[1];
            const long i = long(row) * old_bytes_strides[0] + long(col) * stride;
            src = old_bytes + i;
        } else if (row >= past && row < end) {
            stride = src_bytes_strides[1];
            const long i = long(row - past) * src_bytes_strides[0] + long(col) * stride;
            src = src_bytes + i;
        }
        const size_t dst_off = size_t(row) * size_t(dim) + size_t(col);
        device uchar* dst = out + dst_off;
        if constexpr (VecBytes == 16) {
            using Pack = packed_vec<uint, 4>;
            Pack bits = Pack(vec<uint, 4>(0));
            if (src) {
                if (stride == 1 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
                    bits = *reinterpret_cast<device const Pack*>(src);
                } else {
                    for (int w = 0; w < 4; ++w) {
                        const long b = long(w * 4) * stride;
                        bits[w] = uint(src[b]) |
                                  (uint(src[b + stride]) << 8) |
                                  (uint(src[b + 2 * stride]) << 16) |
                                  (uint(src[b + 3 * stride]) << 24);
                    }
                }
            }
            *reinterpret_cast<device Pack*>(dst) = bits;
        } else if constexpr (VecBytes == 4) {
            uint bits = 0u;
            if (src) {
                if (stride == 1 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
                    bits = *reinterpret_cast<device const uint*>(src);
                } else {
                    bits = uint(src[0]) |
                           (uint(src[stride]) << 8) |
                           (uint(src[2 * stride]) << 16) |
                           (uint(src[3 * stride]) << 24);
                }
            }
            *reinterpret_cast<device uint*>(dst) = bits;
        } else {
            *dst = src ? *src : uchar(0);
        }
    )", "", false);
    const int vec_bytes = (dim % 16 == 0) ? 16 : ((dim % 4 == 0) ? 4 : 1);
    const int columns = dim / vec_bytes;
    const int tg_x = std::min(columns, 128);
    const int tg_y = std::min(capacity, std::max(1, 256 / tg_x));
    const std::array<int32_t, 8> meta{
        past, past + add, capacity, dim, old.has_value() ? 1 : 0, 0, 0, 0};
    const auto params = Array(meta.data(), {8}, mx::int32);
    return kernel({old ? *old : src_or_old, src_or_old, params}, {shape}, {mx::uint8},
                  {columns, capacity, 1}, {tg_x, tg_y, 1},
                  {{"VecBytes", vec_bytes}}, std::nullopt, false, {})[0];
}

// Copy active prefix rows and zero the unused tail in a single 2D GPU pass without depending
// on the current layer's appended source tensor.
inline Array pool_bytes_grow_prefix(const Array& old, int past, int capacity) {
    const int dim = old.shape(1);
    const mx::Shape shape{capacity, dim};
    if (dsv41_fused_pool_grow_enabled() && mx::default_device() == mx::Device::gpu &&
        old.dtype() == mx::uint8 && old.ndim() == 2 && old.size() >= 8 &&
        past > 0 && old.shape(0) >= past && past <= capacity) {
        return launch_pool_bytes_grow_kernel(
            std::optional<Array>(old), old, past, /*add=*/0, capacity);
    }

    auto next = mx::zeros(shape, old.dtype());
    if (past > 0) {
        auto prefix = mx::slice(old, {0, 0}, {past, dim});
        next = mx::slice_update(next, prefix, {0, 0}, {past, dim});
    }
    return next;
}

// Copy active prefix rows, append new rows, and zero the unused tail in a single 2D GPU pass.
inline Array pool_bytes_grow_append(const std::optional<Array>& old,
                                    const Array& src,
                                    int past,
                                    int capacity) {
    const int add = src.shape(0);
    const int dim = src.shape(1);
    const mx::Shape shape{capacity, dim};
    if (dsv41_fused_pool_grow_enabled() && mx::default_device() == mx::Device::gpu &&
        src.dtype() == mx::uint8 && src.ndim() == 2 && src.size() >= 8 &&
        (!old || (old->dtype() == mx::uint8 && old->ndim() == 2 && old->size() >= 8 &&
                  old->shape(0) >= past && old->shape(1) == dim)) &&
        past >= 0 && add > 0 && past + add <= capacity) {
        return launch_pool_bytes_grow_kernel(old, src, past, add, capacity);
    }

    auto next = mx::zeros(shape, src.dtype());
    if (old && past > 0) {
        auto prefix = mx::slice(*old, {0, 0}, {past, dim});
        next = mx::slice_update(next, prefix, {0, 0}, {past, dim});
    }
    return mx::slice_update(next, src, {past, 0}, {past + add, dim});
}

// GPU-resident growing contiguous slab for one CSA2 KV owner layer ([2, 8, 14, 20]).
// Starts at 0 rows (never preallocates max_position_embeddings) and grows on demand
// (page_rows -> 2x -> 4x -> 8x -> 16x, then +16x steps, clamped to max_rows_).
// main_view(count) and index_view(count) are always O(1) zero-copy mx::slice calls.
struct GlobalKvSlab {
    Array main_bytes;
    Array index_bytes;
    int capacity_rows = 0;

    GlobalKvSlab(int cap_rows, int main_stride, int index_stride)
        : main_bytes(mx::zeros({cap_rows, main_stride}, mx::uint8)),
          index_bytes(mx::zeros({cap_rows, index_stride}, mx::uint8)),
          capacity_rows(cap_rows) {}

    GlobalKvSlab(int cap_rows, Array main_in, Array index_in)
        : main_bytes(std::move(main_in)),
          index_bytes(std::move(index_in)),
          capacity_rows(cap_rows) {}

    static std::shared_ptr<GlobalKvSlab> make_uninitialized(int cap_rows, int main_stride, int index_stride) {
        const size_t m_bytes = static_cast<size_t>(cap_rows) * static_cast<size_t>(main_stride);
        const size_t i_bytes = static_cast<size_t>(cap_rows) * static_cast<size_t>(index_stride);
        auto m_buf = mx::allocator::malloc(std::max<size_t>(m_bytes, 1));
        auto i_buf = mx::allocator::malloc(std::max<size_t>(i_bytes, 1));
        Array m_arr(std::move(m_buf), {cap_rows, main_stride}, mx::uint8);
        Array i_arr(std::move(i_buf), {cap_rows, index_stride}, mx::uint8);
        return std::make_shared<GlobalKvSlab>(cap_rows, std::move(m_arr), std::move(i_arr));
    }
};

class PagedGlobalPool {
public:
    PagedGlobalPool() = default;
    PagedGlobalPool(int ratio, int page_rows, int main_stride, int index_stride, int max_rows)
        : ratio_(ratio),
          page_rows_(page_rows),
          main_stride_(main_stride),
          index_stride_(index_stride),
          max_rows_(max_rows) {}

    int ratio() const { return ratio_; }
    int length() const { return length_; }
    int page_rows() const { return page_rows_; }
    int capacity_rows() const { return slab_ ? slab_->capacity_rows : 0; }
    int main_stride() const { return main_stride_; }
    int index_stride() const { return index_stride_; }
    int max_rows() const { return max_rows_; }
    void set_max_rows(int rows) { max_rows_ = rows; }
    size_t page_count() const { return slab_ ? 1u : 0u; }

    const GlobalKvSlab* page_ptr(size_t idx) const {
        return (idx == 0 && slab_) ? slab_.get() : nullptr;
    }

    int next_capacity(int needed) const {
        const int step_cap = page_rows_ * 16;  // 65536 for page_rows=4096
        if (max_rows_ > 0 && needed > step_cap && dsv41_pool_final_jump_enabled() &&
            static_cast<uint64_t>(max_rows_) <= 2ull * static_cast<uint64_t>(needed)) {
            return max_rows_;
        }
        int cap = capacity_rows();
        if (cap == 0) {
            cap = page_rows_;
        }
        while (cap < needed) {
            if (cap < step_cap) {
                cap *= 2;
            } else {
                cap += step_cap;
            }
        }
        if (max_rows_ > 0 && cap > max_rows_) {
            cap = max_rows_;
        }
        return cap;
    }

    void ensure_capacity(int needed, bool multi_lane = false) {
        if (max_rows_ > 0 && needed > max_rows_) {
            throw std::length_error("CSA2 global pool resize exceeds session context limit");
        }
        if (needed <= capacity_rows()) {
            return;
        }
        ProfileTimer resize(active_profile ? &active_profile->totals.phase(ProfilePhase::pool_resize) : nullptr);
        const int new_cap = next_capacity(needed);
        const bool has_old = slab_ && length_ > 0;
        if (!has_old) {
            auto next = std::make_shared<GlobalKvSlab>(new_cap, main_stride_, index_stride_);
            profile_materialize(next->main_bytes, next->index_bytes);
            slab_ = std::move(next);
            return;
        }
        const bool unsubmitted_old =
            ((slab_->main_bytes.status() == mx::array::Status::unscheduled &&
              slab_->main_bytes.has_primitive()) ||
             (slab_->index_bytes.status() == mx::array::Status::unscheduled &&
              slab_->index_bytes.has_primitive()));
        const bool eager = dsv41_pool_should_eager_eval(new_cap, unsubmitted_old, multi_lane);
        Array next_main = pool_bytes_grow_prefix(slab_->main_bytes, length_, new_cap);
        Array next_index = pool_bytes_grow_prefix(slab_->index_bytes, length_, new_cap);
        slab_ = std::make_shared<GlobalKvSlab>(new_cap, std::move(next_main), std::move(next_index));
        if (eager) {
            mx::eval({slab_->main_bytes, slab_->index_bytes});
            mx::synchronize();
        } else {
            profile_materialize(slab_->main_bytes, slab_->index_bytes);
        }
    }

    // Lazy GPU append: writes [count, main_stride] and [count, index_stride] uint8 arrays
    // into the contiguous GPU slab via slice_update with zero CPU copies.
    void append_gpu(const Array& main_src, const Array& index_src) {
        const int count = main_src.shape(0);
        if (count <= 0) {
            return;
        }
        const int64_t end = static_cast<int64_t>(length_) + static_cast<int64_t>(count);
        if (max_rows_ > 0 && end > max_rows_) {
            throw std::length_error("CSA2 global pool append exceeds session context limit");
        }
        const int end_rows = static_cast<int>(end);
        const bool multi_lane = dsv41_is_multi_lane_pool_src(main_src);
        if (end_rows > capacity_rows() && dsv41_fused_pool_grow_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            main_src.ndim() == 2 && index_src.ndim() == 2 &&
            main_src.shape(1) == main_stride_ && index_src.shape(1) == index_stride_ &&
            index_src.shape(0) == count) {
            const int new_cap = next_capacity(end_rows);
            const bool has_old = slab_ && length_ > 0;
            const bool unsubmitted_old =
                has_old &&
                ((slab_->main_bytes.status() == mx::array::Status::unscheduled &&
                  slab_->main_bytes.has_primitive()) ||
                 (slab_->index_bytes.status() == mx::array::Status::unscheduled &&
                  slab_->index_bytes.has_primitive()));
            if (!has_old || !dsv41_pool_should_eager_eval(new_cap, unsubmitted_old, multi_lane)) {
                ProfileTimer resize(active_profile ? &active_profile->totals.phase(ProfilePhase::pool_resize) : nullptr);
                const std::optional<Array> old_main =
                    has_old ? std::optional<Array>(slab_->main_bytes) : std::nullopt;
                const std::optional<Array> old_index =
                    has_old ? std::optional<Array>(slab_->index_bytes) : std::nullopt;
                Array next_main = pool_bytes_grow_append(old_main, main_src, length_, new_cap);
                Array next_index = pool_bytes_grow_append(old_index, index_src, length_, new_cap);
                profile_materialize(next_main, next_index);
                slab_ = std::make_shared<GlobalKvSlab>(new_cap, std::move(next_main), std::move(next_index));
                length_ = end_rows;
                return;
            }
        }
        ensure_capacity(end_rows, multi_lane);
        slab_->main_bytes = mx::slice_update(slab_->main_bytes, main_src,
                                             {length_, 0}, {end_rows, main_stride_});
        slab_->index_bytes = mx::slice_update(slab_->index_bytes, index_src,
                                              {length_, 0}, {end_rows, index_stride_});
        length_ = end_rows;
    }

    // Allocate a direct-write slab sized by `next_capacity(needed)` for snapshot restore.
    // Buffers are immediately owned by MLX Arrays inside `GlobalKvSlab` (no raw leaks on throw).
    void allocate_restored_slab(int needed) {
        if (needed <= 0) {
            return;
        }
        if (max_rows_ > 0 && needed > max_rows_) {
            throw std::length_error("CSA2 global pool restore exceeds session context limit");
        }
        const int new_cap = next_capacity(needed);
        slab_ = GlobalKvSlab::make_uninitialized(new_cap, main_stride_, index_stride_);
        length_ = 0;
    }

    // Write planar main and index bytes directly into the restored slab without slice_update.
    void write_restored_rows(int row_start,
                             std::span<const uint8_t> main_src,
                             std::span<const uint8_t> index_src,
                             int count) {
        if (row_start < 0 || count < 0) {
            throw std::invalid_argument("CSA2 global pool restore negative row range");
        }
        if (count == 0) {
            return;
        }
        if (!slab_ || row_start + count > slab_->capacity_rows) {
            throw std::out_of_range("CSA2 global pool restore exceeds slab capacity");
        }
        const size_t m_bytes = static_cast<size_t>(count) * static_cast<size_t>(main_stride_);
        const size_t i_bytes = static_cast<size_t>(count) * static_cast<size_t>(index_stride_);
        if (main_src.size() != m_bytes || index_src.size() != i_bytes) {
            throw std::invalid_argument("CSA2 global pool restore source byte count mismatch");
        }
        auto validate = [&](const Array& arr, int stride, const char* which) {
            if (!arr.is_available()) {
                throw std::runtime_error(std::string("CSA2 restore slab ") + which + " not available");
            }
            if (arr.dtype() != mx::uint8 || !arr.flags().row_contiguous ||
                arr.ndim() != 2 || arr.shape(0) != slab_->capacity_rows || arr.shape(1) != stride) {
                throw std::runtime_error(std::string("CSA2 restore slab ") + which + " geometry mismatch");
            }
            if (arr.data<uint8_t>() == nullptr) {
                throw std::runtime_error(std::string("CSA2 restore slab ") + which + " pointer is null");
            }
        };
        validate(slab_->main_bytes, main_stride_, "main");
        validate(slab_->index_bytes, index_stride_, "index");

        const size_t m_off = static_cast<size_t>(row_start) * static_cast<size_t>(main_stride_);
        const size_t i_off = static_cast<size_t>(row_start) * static_cast<size_t>(index_stride_);
        if (m_off + m_bytes > slab_->main_bytes.nbytes() ||
            i_off + i_bytes > slab_->index_bytes.nbytes()) {
            throw std::runtime_error("CSA2 global pool restore copy out of bounds");
        }
        std::memcpy(slab_->main_bytes.data<uint8_t>() + m_off, main_src.data(), m_bytes);
        std::memcpy(slab_->index_bytes.data<uint8_t>() + i_off, index_src.data(), i_bytes);
    }

    // Checked length commit for restored slabs, zero-filling any unwritten capacity tail.
    void set_restored_rows(int rows) {
        if (rows < 0 || rows > capacity_rows()) {
            throw std::out_of_range("CSA2 global pool restored rows exceed capacity");
        }
        if (rows > 0 && !slab_) {
            throw std::runtime_error("CSA2 global pool missing slab for restored rows");
        }
        if (slab_ && rows < slab_->capacity_rows) {
            const size_t tail = static_cast<size_t>(slab_->capacity_rows - rows);
            const size_t m_off = static_cast<size_t>(rows) * static_cast<size_t>(main_stride_);
            const size_t m_tail = tail * static_cast<size_t>(main_stride_);
            const size_t i_off = static_cast<size_t>(rows) * static_cast<size_t>(index_stride_);
            const size_t i_tail = tail * static_cast<size_t>(index_stride_);
            if (m_off + m_tail > slab_->main_bytes.nbytes() ||
                i_off + i_tail > slab_->index_bytes.nbytes()) {
                throw std::runtime_error("CSA2 global pool tail zero-fill out of bounds");
            }
            std::memset(slab_->main_bytes.data<uint8_t>() + m_off, 0, m_tail);
            std::memset(slab_->index_bytes.data<uint8_t>() + i_off, 0, i_tail);
        }
        length_ = rows;
    }

    void collect_unevaluated_slab_roots(std::vector<Array>& out) const {
        if (!slab_) {
            return;
        }
        if (!slab_->main_bytes.is_available()) {
            out.push_back(slab_->main_bytes);
        }
        if (!slab_->index_bytes.is_available()) {
            out.push_back(slab_->index_bytes);
        }
    }

    // Sparse attention uses causal Top-K row IDs to address this allocation.
    // Check the visible prefix while preserving the slab's identity across rows.
    Array main_slab_bytes(int visible_rows) const {
        if (visible_rows < 0 || visible_rows > length_) {
            throw std::out_of_range("CSA2 global pool visible rows exceed the stored range");
        }
        return visible_rows > 0 ? slab_->main_bytes : mx::zeros({1, main_stride_}, mx::uint8);
    }

    // O(1) zero-copy GPU slice of rows [0 .. count) (never concatenates pages).
    Array main_view(int count) const {
        if (count <= 0 || !slab_) {
            return mx::zeros({1, main_stride_}, mx::uint8);
        }
        return mx::slice(slab_->main_bytes, {0, 0}, {count, main_stride_});
    }

    Array index_view(int count) const {
        if (count <= 0 || !slab_) {
            return mx::zeros({1, index_stride_}, mx::uint8);
        }
        return mx::slice(slab_->index_bytes, {0, 0}, {count, index_stride_});
    }

    // Copy planar [row_start, row_start + count) main bytes then index bytes directly into `writer`.
    template <typename WriterT>
    void copy_planar_rows_into(int row_start, int count, WriterT& writer) const {
        if (row_start < 0 || count < 0 || row_start + count > length_) {
            throw std::out_of_range("CSA2 global pool planar read out of range");
        }
        if (count == 0) {
            return;
        }
        if (!slab_) {
            throw std::runtime_error("CSA2 global pool slab is null");
        }
        std::vector<Array> pending;
        collect_unevaluated_slab_roots(pending);
        if (!pending.empty()) {
            mx::eval(pending);
        }
        auto validate = [&](const Array& arr, int stride, const char* which) {
            const size_t expected_bytes =
                static_cast<size_t>(slab_->capacity_rows) * static_cast<size_t>(stride);
            if (!arr.is_available()) {
                throw std::runtime_error(std::string("CSA2 export slab ") + which + " not evaluated");
            }
            if (arr.dtype() != mx::uint8 || !arr.flags().row_contiguous ||
                arr.ndim() != 2 || arr.shape(0) != slab_->capacity_rows ||
                arr.shape(1) != stride || arr.nbytes() != expected_bytes) {
                throw std::runtime_error(std::string("CSA2 export slab ") + which + " geometry mismatch");
            }
            if (arr.template data<uint8_t>() == nullptr) {
                throw std::runtime_error(std::string("CSA2 export slab ") + which + " pointer is null");
            }
        };
        validate(slab_->main_bytes, main_stride_, "main");
        validate(slab_->index_bytes, index_stride_, "index");

        const size_t m_off = static_cast<size_t>(row_start) * static_cast<size_t>(main_stride_);
        const size_t m_bytes = static_cast<size_t>(count) * static_cast<size_t>(main_stride_);
        const size_t i_off = static_cast<size_t>(row_start) * static_cast<size_t>(index_stride_);
        const size_t i_bytes = static_cast<size_t>(count) * static_cast<size_t>(index_stride_);
        writer.bytes(slab_->main_bytes.template data<uint8_t>() + m_off, m_bytes);
        writer.bytes(slab_->index_bytes.template data<uint8_t>() + i_off, i_bytes);
    }

    // O(1) zero-copy truncation: lowers logical length only, leaving GPU slab intact.
    void truncate(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("CSA2 global pool rollback past current length");
        }
        length_ = new_length;
    }

    size_t allocated_bytes() const {
        return static_cast<size_t>(capacity_rows()) *
               static_cast<size_t>(main_stride_ + index_stride_);
    }

private:
    int ratio_ = 1;
    int page_rows_ = kDefaultGlobalPageRows;
    int main_stride_ = 288;
    int index_stride_ = 68;
    int max_rows_ = 0;
    int length_ = 0;
    std::shared_ptr<GlobalKvSlab> slab_;
};

// Single-page COW GPU sliding-window ring buffer.
// ring_array() returns the GPU buffer directly with zero concatenation.
// Outer TurnMark captures the shared_ptr handle in O(1). Subsequent writes COW-copy
// the single page only while an outer mark is active.
struct SwaRingPage {
    Array packed_bytes;  // [ring_size, swa_stride] uint8 on GPU
    int slots = 0;

    SwaRingPage(int num_slots, int stride)
        : packed_bytes(mx::zeros({num_slots, stride}, mx::uint8)), slots(num_slots) {}
    SwaRingPage(Array bytes, int num_slots)
        : packed_bytes(std::move(bytes)), slots(num_slots) {}
    SwaRingPage(const SwaRingPage& other)
        : packed_bytes(mx::copy(other.packed_bytes)), slots(other.slots) {}
};

struct SwaRingMark {
    int length = 0;
    std::shared_ptr<SwaRingPage> page;
};

class PagedSwaRing {
public:
    PagedSwaRing() = default;
    PagedSwaRing(int ring_size, int window_size, int stride)
        : ring_size_(ring_size),
          window_size_(window_size),
          stride_(stride),
          page_(std::make_shared<SwaRingPage>(ring_size, stride)) {}

    int ring_size() const { return ring_size_; }
    int window_size() const { return window_size_; }
    int stride() const { return stride_; }
    int length() const { return length_; }
    size_t page_count() const { return page_ ? 1u : 0u; }

    const SwaRingPage* page_identity(size_t idx) const {
        return (idx == 0 && page_) ? page_.get() : nullptr;
    }

    void write_rows_gpu(int start_pos, const Array& packed_rows) {
        const int count = packed_rows.shape(0);
        if (count <= 0) {
            return;
        }
        if (page_.use_count() > 1) {
            page_ = std::make_shared<SwaRingPage>(*page_);
        }
        const int keep = std::min(count, ring_size_);
        const int src_base = count - keep;
        const int pos_base = start_pos + src_base;

        int written = 0;
        while (written < keep) {
            const int slot = (pos_base + written) % ring_size_;
            const int take = std::min(keep - written, ring_size_ - slot);
            auto chunk = (src_base + written == 0 && take == count)
                             ? packed_rows
                             : mx::slice(packed_rows, {src_base + written, 0},
                                         {src_base + written + take, stride_});
            page_->packed_bytes = mx::slice_update(page_->packed_bytes, chunk,
                                                   {slot, 0}, {slot + take, stride_});
            written += take;
        }
        if (start_pos + count > length_) {
            length_ = start_pos + count;
        }
    }

    void write_host_rows(int start_pos, const uint8_t* src, int count) {
        if (count <= 0) {
            return;
        }
        const size_t bytes = static_cast<size_t>(count) * static_cast<size_t>(stride_);
        auto buf = mx::allocator::malloc(bytes);
        std::memcpy(buf.buffer().raw_ptr(), src, bytes);
        write_rows_gpu(start_pos, Array(std::move(buf), {count, stride_}, mx::uint8));
    }

    // Zero-copy direct GPU array (zero concatenation).
    Array ring_array() const {
        return page_->packed_bytes;
    }

    // True when this ring exclusively owns its evaluated contiguous GPU buffer with no active
    // COW marks or external array handles, so a multi-output primitive may donate it in place.
    bool is_donatable_exclusive() const {
        return page_ && page_.use_count() == 1 &&
               page_->packed_bytes.is_available() &&
               page_->packed_bytes.flags().row_contiguous &&
               page_->packed_bytes.is_donatable();
    }

    // Replace the backing ring array after a batched GPU update while preserving COW marks.
    void replace_ring_gpu(Array new_packed_bytes, int start_pos, int count = 1) {
        if (count <= 0) {
            return;
        }
        if (page_.use_count() > 1) {
            page_ = std::make_shared<SwaRingPage>(std::move(new_packed_bytes), ring_size_);
        } else {
            page_->packed_bytes = std::move(new_packed_bytes);
        }
        if (start_pos + count > length_) {
            length_ = start_pos + count;
        }
    }

    Array read_chronological_eval() const {
        const int valid = std::min(length_, window_size_);
        if (valid <= 0) {
            return mx::zeros({0, stride_}, mx::uint8);
        }
        const int start_pos = length_ - valid;
        const Array& full = page_->packed_bytes;
        const int s0 = start_pos % ring_size_;
        Array out = (s0 + valid <= ring_size_)
                        ? mx::slice(full, {s0, 0}, {s0 + valid, stride_})
                        : mx::concatenate({mx::slice(full, {s0, 0}, {ring_size_, stride_}),
                                           mx::slice(full, {0, 0}, {s0 + valid - ring_size_, stride_})}, 0);
        out = mx::contiguous(out);
        mx::eval(out);
        return out;
    }

    SwaRingMark capture_cow() const {
        return {length_, page_};
    }

    void restore_cow(const SwaRingMark& mark) {
        if (mark.length < 0 || mark.length > length_) {
            throw std::logic_error("SWA ring COW rollback past current length");
        }
        length_ = mark.length;
        page_ = mark.page;
    }

    void truncate_zero_copy(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("SWA ring step rollback past current length");
        }
        if (length_ - new_length > (ring_size_ - window_size_)) {
            throw std::logic_error("SWA ring zero-copy rollback exceeds ring slack");
        }
        length_ = new_length;
    }

    void set_length_unchecked(int new_length) {
        length_ = new_length;
    }

private:
    int ring_size_ = 128 + MAX_SINGLE_VERIFY_ROWS;
    int window_size_ = 128;
    int stride_ = 528;
    int length_ = 0;
    std::shared_ptr<SwaRingPage> page_;
};

// Single-page COW GPU BF16 ring buffer for one DSpark draft stage (DR = 256 default).
// Holds FP8-round-tripped BF16 KV rows [ring_size, head_dim] with zero-copy rollback
// across at least window_size + 8 positions.
struct DsparkRingPage {
    Array kv_bf16;
    int slots = 0;

    DsparkRingPage(int num_slots, int head_dim)
        : kv_bf16(mx::zeros({num_slots, head_dim}, mx::bfloat16)), slots(num_slots) {}
    DsparkRingPage(const DsparkRingPage& other)
        : kv_bf16(mx::copy(other.kv_bf16)), slots(other.slots) {}
};

struct DsparkRingMark {
    int length = 0;
    int valid_start = 0;
    std::shared_ptr<DsparkRingPage> page;
};

class DsparkRing {
public:
    DsparkRing() = default;
    DsparkRing(int ring_size, int window_size, int head_dim)
        : ring_size_(ring_size),
          window_size_(window_size),
          head_dim_(head_dim),
          page_(std::make_shared<DsparkRingPage>(ring_size, head_dim)) {}

    int ring_size() const { return ring_size_; }
    int window_size() const { return window_size_; }
    int head_dim() const { return head_dim_; }
    int length() const { return length_; }
    int valid_start() const { return valid_start_; }

    void write_rows_gpu(int start_pos, const Array& bf16_rows) {
        const int count = bf16_rows.shape(0);
        if (count <= 0) {
            return;
        }
        if (page_.use_count() > 1) {
            page_ = std::make_shared<DsparkRingPage>(*page_);
        }
        const Array src = bf16_rows.dtype() == mx::bfloat16 ? bf16_rows : mx::astype(bf16_rows, mx::bfloat16);
        const int keep = std::min(count, ring_size_);
        const int src_base = count - keep;
        const int pos_base = start_pos + src_base;

        int written = 0;
        while (written < keep) {
            const int slot = (pos_base + written) % ring_size_;
            const int take = std::min(keep - written, ring_size_ - slot);
            auto chunk = (src_base + written == 0 && take == count)
                             ? src
                             : mx::slice(src, {src_base + written, 0},
                                         {src_base + written + take, head_dim_});
            page_->kv_bf16 = mx::slice_update(page_->kv_bf16, chunk,
                                              {slot, 0}, {slot + take, head_dim_});
            written += take;
        }
        if (length_ == 0 || pos_base > length_) {
            valid_start_ = pos_base;
        }
        if (start_pos + count > length_) {
            length_ = start_pos + count;
        }
        if (length_ - valid_start_ > ring_size_) {
            valid_start_ = length_ - ring_size_;
        }
        high_water_ = std::max(high_water_, length_);
    }

    Array ring_array() const {
        return page_->kv_bf16;
    }

    // Read the chronological history window ending at `end_pos` (up to `window_size_` rows).
    Array read_window_gpu(int end_pos) const {
        const int clamped_end = std::min(end_pos, length_);
        const int avail = std::max(0, clamped_end - valid_start_);
        const int valid = std::min(avail, window_size_);
        if (valid <= 0 || !page_) {
            return mx::zeros({0, head_dim_}, mx::bfloat16);
        }
        const int start_pos = clamped_end - valid;
        const Array& full = page_->kv_bf16;
        const int s0 = start_pos % ring_size_;
        if (s0 + valid <= ring_size_) {
            return mx::slice(full, {s0, 0}, {s0 + valid, head_dim_});
        }
        return mx::concatenate({mx::slice(full, {s0, 0}, {ring_size_, head_dim_}),
                                mx::slice(full, {0, 0}, {s0 + valid - ring_size_, head_dim_})}, 0);
    }

    DsparkRingMark capture_cow() const {
        return {length_, valid_start_, page_};
    }

    void restore_cow(const DsparkRingMark& mark) {
        if (mark.length < 0 || mark.length > length_) {
            throw std::logic_error("DSpark ring COW rollback past current length");
        }
        length_ = mark.length;
        high_water_ = length_;
        valid_start_ = mark.valid_start;
        page_ = mark.page;
    }

    DsparkRingMark capture_step(int cursor) const {
        // Resuming a ring behind the trunk can advance it beyond the rollback slack.
        return {length_, valid_start_, length_ < cursor ? page_ : nullptr};
    }

    void restore_step(const DsparkRingMark& mark) {
        if (mark.page) {
            restore_cow(mark);
            return;
        }
        if (mark.length < 0 || mark.length > length_) {
            throw std::logic_error("DSpark ring step rollback past current length");
        }
        if (high_water_ - mark.length > ring_size_ - window_size_) {
            throw std::logic_error("DSpark ring zero-copy rollback exceeds ring slack");
        }
        const int oldest = mark.valid_start < mark.length
            ? std::max({mark.valid_start, valid_start_ <= mark.length ? valid_start_ : 0, high_water_ - ring_size_})
            : mark.valid_start;
        length_ = mark.length;
        high_water_ = length_;
        valid_start_ = oldest;
    }

    void truncate_zero_copy(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("DSpark ring step rollback past current length");
        }
        if (length_ - new_length > (ring_size_ - window_size_)) {
            throw std::logic_error("DSpark ring zero-copy rollback exceeds ring slack");
        }
        length_ = new_length;
        high_water_ = length_;
        if (valid_start_ > length_) {
            valid_start_ = length_;
        }
    }

    void set_length_unchecked(int new_length) {
        length_ = new_length;
        high_water_ = length_;
        if (valid_start_ > length_) {
            valid_start_ = length_;
        }
    }

private:
    int ring_size_ = 256;
    int window_size_ = 128;
    int head_dim_ = 512;
    int length_ = 0;
    int high_water_ = 0;
    int valid_start_ = 0;
    std::shared_ptr<DsparkRingPage> page_;
};

// Odd-token pending GPU FP32 state for a ratio-2 compressor owner ([2, 8, 14]).
struct Ratio2Pending {
    bool has_pending = false;
    int pending_pos = -1;
    std::optional<Array> kv_f32;     // [1, head_dim] float32 on GPU
    std::optional<Array> score_f32;  // [1, head_dim] float32 on GPU
};

struct Ratio2TapeEntry {
    int pos = -1;
    Array kv_f32;     // [1, head_dim] float32 on GPU
    Array score_f32;  // [1, head_dim] float32 on GPU
};

// Per-lane deterministic RNG state (SplitMix64-backed, saved/restored with marks).
struct LaneRng {
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    uint64_t step_count = 0;
};

// Set VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT=0 to fall back to stock zeros + slice_update init.
inline bool dsv41_fused_midpoint_init_enabled() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

inline Array cached_midpoint_init_params(const std::array<int32_t, 8>& meta) {
    struct Entry {
        std::array<int32_t, 8> key;
        Array arr;
    };
    static thread_local std::vector<Entry> cache;
    static thread_local size_t next_evict = 0;
    for (const auto& entry : cache) {
        if (entry.key == meta) {
            return entry.arr;
        }
    }
    Array arr(meta.data(), {8}, mx::int32);
    constexpr size_t kMaxEntries = 32;
    if (cache.size() < kMaxEntries) {
        cache.push_back({meta, arr});
    } else {
        cache[next_evict] = {meta, arr};
        next_evict = (next_evict + 1) % kMaxEntries;
    }
    return arr;
}

inline std::vector<Array> init_cone_midpoint_gpu(const Array& h_rows,
                                                 const Array& pre_rows,
                                                 int capacity,
                                                 int hc_mult,
                                                 int hidden_size,
                                                 int slot0,
                                                 int keep,
                                                 int src_base) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_init_cone_midpoint",
        {"h_in", "pre_in", "params"},
        {"h_out", "pre_out"},
        R"(
        const uint col_chunk = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint capacity = uint(params[0]);
        const uint hc_mult = uint(params[1]);
        const uint hidden_size = uint(params[2]);
        const uint slot0 = uint(params[3]);
        const uint keep = uint(params[4]);
        const uint src_base = uint(params[5]);
        const size_t row_elems = size_t(hc_mult) * size_t(hidden_size);
        const size_t col0 = size_t(col_chunk) * 8u;
        if (row >= capacity || col0 >= row_elems) return;

        const uint rel = (row >= slot0) ? (row - slot0) : (row + capacity - slot0);
        const bool valid = (rel < keep);
        const long src_row = long(src_base + rel);

        const size_t dst_off = size_t(row) * row_elems + col0;
        device ushort* dst = reinterpret_cast<device ushort*>(h_out) + dst_off;
        const device ushort* src_u16 = reinterpret_cast<const device ushort*>(h_in);
        const long s0 = h_in_strides[0];
        const long s1 = h_in_strides[1];
        const long s2 = h_in_strides[2];

        if (col0 + 8u <= row_elems) {
            if (valid) {
                const size_t hc0 = col0 / size_t(hidden_size);
                const size_t d0 = col0 - hc0 * size_t(hidden_size);
                const bool src_contig =
                    (s2 == 1) && (d0 + 8u <= size_t(hidden_size) || s1 == long(hidden_size));
                if (src_contig) {
                    const long src_off = src_row * s0 + long(hc0) * s1 + long(d0);
                    const device ushort* sp = src_u16 + src_off;
                    if (((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
                        *reinterpret_cast<device uint4*>(dst) = *reinterpret_cast<const device uint4*>(sp);
                    } else {
                        const packed_ushort4 v0 = reinterpret_cast<const device packed_ushort4*>(sp)[0];
                        const packed_ushort4 v1 = reinterpret_cast<const device packed_ushort4*>(sp)[1];
                        reinterpret_cast<device packed_ushort4*>(dst)[0] = v0;
                        reinterpret_cast<device packed_ushort4*>(dst)[1] = v1;
                    }
                } else {
                    for (uint k = 0; k < 8u; ++k) {
                        const size_t c = col0 + size_t(k);
                        const size_t hc = c / size_t(hidden_size);
                        const size_t d = c - hc * size_t(hidden_size);
                        dst[k] = src_u16[src_row * s0 + long(hc) * s1 + long(d) * s2];
                    }
                }
            } else {
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    *reinterpret_cast<device uint4*>(dst) = uint4(0u);
                } else {
                    reinterpret_cast<device packed_ushort4*>(dst)[0] = packed_ushort4(0);
                    reinterpret_cast<device packed_ushort4*>(dst)[1] = packed_ushort4(0);
                }
            }
        } else {
            const uint rem = uint(row_elems - col0);
            if (valid) {
                for (uint k = 0; k < rem; ++k) {
                    const size_t c = col0 + size_t(k);
                    const size_t hc = c / size_t(hidden_size);
                    const size_t d = c - hc * size_t(hidden_size);
                    dst[k] = src_u16[src_row * s0 + long(hc) * s1 + long(d) * s2];
                }
            } else {
                for (uint k = 0; k < rem; ++k) {
                    dst[k] = ushort(0);
                }
            }
        }

        if (col_chunk == 0u) {
            device uint* p_dst = reinterpret_cast<device uint*>(pre_out) + size_t(row) * size_t(hc_mult);
            if (valid) {
                const device uint* p_src = reinterpret_cast<const device uint*>(pre_in);
                const long ps0 = pre_in_strides[0];
                const long ps1 = pre_in_strides[1];
                const long base = src_row * ps0;
                for (uint h = 0; h < hc_mult; ++h) {
                    p_dst[h] = p_src[base + long(h) * ps1];
                }
            } else {
                for (uint h = 0; h < hc_mult; ++h) {
                    p_dst[h] = 0u;
                }
            }
        }
        )",
        "", false);

    const int64_t row_elems = static_cast<int64_t>(hc_mult) * static_cast<int64_t>(hidden_size);
    const int col_chunks = static_cast<int>((row_elems + 7) / 8);
    const int tg_x = std::min(col_chunks, 128);
    const int tg_y = std::min(capacity, std::max(1, 256 / tg_x));
    const std::array<int32_t, 8> meta{
        capacity, hc_mult, hidden_size, slot0, keep, src_base, 0, 0};
    const Array params = cached_midpoint_init_params(meta);
    return kernel({h_rows, pre_rows, params},
                  {{capacity, hc_mult, hidden_size}, {capacity, hc_mult}},
                  {mx::bfloat16, mx::float32},
                  {col_chunks, capacity, 1}, {tg_x, tg_y, 1},
                  {}, std::nullopt, false, {});
}

// GPU midpoint ring sized for the causal horizon and one whole prefill chunk.
struct ConeMidpointBuffer {
    int capacity = 0;
    int hc_mult = 4;
    int hidden_size = 0;

    std::optional<Array> h_bf16;       // [capacity, hc_mult, hidden_size] bfloat16
    std::optional<Array> pre_mix_f32;  // [capacity, hc_mult] float32
    std::vector<uint8_t> image_mask;   // [capacity] host metadata

    ConeMidpointBuffer() = default;
    ConeMidpointBuffer(int cap, int hc, int dim)
        : capacity(cap), hc_mult(hc), hidden_size(dim), image_mask(static_cast<size_t>(cap), 0) {}

    void ensure_allocated() {
        if (!h_bf16) {
            h_bf16 = mx::zeros({capacity, hc_mult, hidden_size}, mx::bfloat16);
            pre_mix_f32 = mx::zeros({capacity, hc_mult}, mx::float32);
        }
    }

    void push_rows_gpu(int start_pos, const Array& h_rows, const Array& pre_rows,
                       const std::vector<uint8_t>* img_mask, uint8_t default_kind = 0) {
        const int count = h_rows.shape(0);
        if (!h_bf16 && !pre_mix_f32 && dsv41_fused_midpoint_init_enabled() &&
            count > 0 && capacity > 0 && hc_mult > 0 && hidden_size > 0 && start_pos >= 0 &&
            h_rows.dtype() == mx::bfloat16 && pre_rows.dtype() == mx::float32 &&
            h_rows.ndim() == 3 && h_rows.shape(1) == hc_mult && h_rows.shape(2) == hidden_size &&
            pre_rows.ndim() == 2 && pre_rows.shape(0) == count && pre_rows.shape(1) == hc_mult) {
            const int keep = std::min(count, capacity);
            const int src_base = count - keep;
            const int pos_base = start_pos + src_base;
            const int slot0 = pos_base % capacity;

            auto write_image_mask = [&]() {
                const int first = std::min(keep, capacity - slot0);
                const int second = keep - first;
                auto fill_span = [&](int dst_start, int src_start, int len) {
                    if (len <= 0) return;
                    int copy_len = 0;
                    if (img_mask != nullptr && src_start < static_cast<int>(img_mask->size())) {
                        copy_len = std::min(len, static_cast<int>(img_mask->size()) - src_start);
                        std::memcpy(image_mask.data() + dst_start,
                                    img_mask->data() + src_start,
                                    static_cast<size_t>(copy_len));
                    }
                    if (copy_len < len) {
                        std::fill_n(image_mask.data() + dst_start + copy_len,
                                    len - copy_len, default_kind);
                    }
                };
                fill_span(slot0, src_base, first);
                fill_span(0, src_base + first, second);
            };

            if (keep == capacity && slot0 == 0) {
                auto h_tail = (src_base == 0)
                                  ? h_rows
                                  : mx::slice(h_rows, {src_base, 0, 0}, {count, hc_mult, hidden_size});
                auto pre_tail = (src_base == 0)
                                    ? pre_rows
                                    : mx::slice(pre_rows, {src_base, 0}, {count, hc_mult});
                auto is_own_exact = [](const Array& a) -> bool {
                    if (!a.is_available() || !a.data_shared_ptr() ||
                        !a.flags().row_contiguous || a.offset() != 0 ||
                        a.data_size() != a.size()) {
                        return false;
                    }
                    const size_t nb = a.nbytes();
                    const size_t max_buf = nb < 16384u ? nb : ((nb + 16383u) & ~size_t(16383u));
                    return a.buffer_size() <= max_buf;
                };
                if (is_own_exact(h_tail) && is_own_exact(pre_tail)) {
                    h_bf16 = std::move(h_tail);
                    pre_mix_f32 = std::move(pre_tail);
                    write_image_mask();
                    return;
                }
                const int64_t row_elems = static_cast<int64_t>(hc_mult) * static_cast<int64_t>(hidden_size);
                if (!(mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                      h_rows.size() >= 8 && pre_rows.size() >= 8 &&
                      row_elems <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 7)) {
                    h_bf16 = is_own_exact(h_tail) ? std::move(h_tail) : mx::contiguous(h_tail);
                    pre_mix_f32 = is_own_exact(pre_tail) ? std::move(pre_tail) : mx::contiguous(pre_tail);
                    write_image_mask();
                    return;
                }
            }

            const int64_t row_elems = static_cast<int64_t>(hc_mult) * static_cast<int64_t>(hidden_size);
            if (mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                h_rows.size() >= 8 && pre_rows.size() >= 8 &&
                row_elems <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 7) {
                auto outputs = init_cone_midpoint_gpu(
                    h_rows, pre_rows, capacity, hc_mult, hidden_size, slot0, keep, src_base);
                h_bf16 = std::move(outputs[0]);
                pre_mix_f32 = std::move(outputs[1]);
                write_image_mask();
                return;
            }
        }

        ensure_allocated();

        int written = 0;
        while (written < count) {
            const int abs_pos = start_pos + written;
            const int slot = abs_pos % capacity;
            const int take = std::min(count - written, capacity - slot);
            auto h_part = mx::slice(h_rows, {written, 0, 0},
                                    {written + take, hc_mult, hidden_size});
            auto p_part = mx::slice(pre_rows, {written, 0},
                                    {written + take, hc_mult});
            h_bf16 = mx::slice_update(*h_bf16, h_part, {slot, 0, 0}, {slot + take, hc_mult, hidden_size});
            pre_mix_f32 = mx::slice_update(*pre_mix_f32, p_part, {slot, 0}, {slot + take, hc_mult});
            for (int i = 0; i < take; ++i) {
                const int src_i = written + i;
                image_mask[static_cast<size_t>(slot + i)] =
                    (img_mask != nullptr && src_i < static_cast<int>(img_mask->size()))
                        ? (*img_mask)[static_cast<size_t>(src_i)]
                        : default_kind;
            }
            written += take;
        }
    }

    // Read one original prefill chunk in chronological order.
    void read_range_gpu(int replay_start, int replay_len,
                        Array& out_h, Array& out_pre, std::vector<uint8_t>& out_img) const {
        const int s0 = replay_start % capacity;
        if (s0 + replay_len <= capacity) {
            out_h = mx::slice(*h_bf16, {s0, 0, 0}, {s0 + replay_len, hc_mult, hidden_size});
            out_pre = mx::slice(*pre_mix_f32, {s0, 0}, {s0 + replay_len, hc_mult});
        } else {
            const int first = capacity - s0;
            const int second = replay_len - first;
            out_h = mx::concatenate({mx::slice(*h_bf16, {s0, 0, 0}, {capacity, hc_mult, hidden_size}),
                                     mx::slice(*h_bf16, {0, 0, 0}, {second, hc_mult, hidden_size})}, 0);
            out_pre = mx::concatenate({mx::slice(*pre_mix_f32, {s0, 0}, {capacity, hc_mult}),
                                       mx::slice(*pre_mix_f32, {0, 0}, {second, hc_mult})}, 0);
        }
        out_img.resize(static_cast<size_t>(replay_len));
        for (int i = 0; i < replay_len; ++i) {
            out_img[static_cast<size_t>(i)] = image_mask[static_cast<size_t>((replay_start + i) % capacity)];
        }
    }
};

struct ConeCohort;

struct ConeState {
    std::shared_ptr<ConeCohort> active;
    size_t lane = 0;
    uint64_t evicted_chunks = 0;
    uint64_t skipped_upper_rows = 0;
};

// Outer transaction savepoint can roll back past the SWA ring via COW GPU pages.
struct TurnMark {
    uint64_t id = 0;
    int cursor = 0;
    std::vector<int> global_lengths;           // append-only integer lengths only
    std::vector<SwaRingMark> swa_marks;        // COW page handles per layer
    std::vector<DsparkRingMark> dspark_marks;  // COW page handles per DSpark stage
    std::vector<Ratio2Pending> ratio2_pending; // per kv_source owner
    std::array<int32_t, kEngramHistoryLen> eng_hist = {-1, -1, -1};
    std::array<uint8_t, kEngramHistoryLen> eng_hist_image = {0, 0, 0};
    LaneRng rng;
    bool multimodal = false;
};

// Step savepoint within SWA slack, with GPU ratio-2 odd tape.
struct StepMark {
    uint64_t id = 0;
    int start_cursor = 0;
    std::vector<int> global_lengths;
    std::vector<int> swa_lengths;
    std::vector<DsparkRingMark> dspark_marks;
    std::vector<Ratio2Pending> ratio2_mark0;
    std::vector<std::vector<Ratio2TapeEntry>> ratio2_tape;
    std::array<int32_t, kEngramHistoryLen> eng_hist = {-1, -1, -1};
    std::array<uint8_t, kEngramHistoryLen> eng_hist_image = {0, 0, 0};
    LaneRng rng;
    bool multimodal = false;
};

struct Session {
    Config config;
    int cursor = 0;
    int context_limit = 0;

    std::vector<PagedGlobalPool> global_pools;
    std::vector<PagedSwaRing> swa_rings;
    std::vector<DsparkRing> dspark_rings;
    std::vector<Ratio2Pending> ratio2_pending;
    std::array<int32_t, kEngramHistoryLen> eng_hist = {-1, -1, -1};
    std::array<uint8_t, kEngramHistoryLen> eng_hist_image = {0, 0, 0};
    LaneRng rng;
    ConeState cone;
    bool multimodal_ = false;
    bool bos_sink_guard = false;
    bool profiling = false;
    std::shared_ptr<ProfileRun> prefill_profile;
    std::shared_ptr<ProfileRun> generation_profile;

    std::optional<TurnMark> active_turn;
    std::optional<StepMark> active_step;
    uint64_t next_mark_id = 1;
    // Nonzero while a paused prefill has written the rows of some layers but not the others.
    uint64_t prefill_pause = 0;

    Session() = default;
    Session(Session&&) noexcept = default;
    Session& operator=(Session&&) noexcept = default;

    explicit Session(const Config& cfg, int max_ctx = 0, uint64_t rng_seed = 0x9e3779b97f4a7c15ULL)
        : config(cfg),
          context_limit(max_ctx > 0 ? std::min(max_ctx, cfg.max_position_embeddings)
                                    : cfg.max_position_embeddings),
          profiling(profile_enabled()) {
        config.validate();
        rng.state = rng_seed;
        rng.step_count = 0;

        const int main_stride = config.packed_global_kv_bytes_per_row();
        const int idx_stride = config.packed_index_k_bytes_per_row();
        const int swa_stride = config.packed_swa_bytes_per_row();

        global_pools.reserve(config.kv_sources.size());
        ratio2_pending.resize(config.kv_sources.size());
        for (size_t i = 0; i < config.kv_sources.size(); ++i) {
            const int layer = config.kv_sources[i];
            const int ratio = config.compress_ratio(layer);
            const int max_rows = (context_limit + ratio - 1) / ratio;
            global_pools.emplace_back(ratio, config.global_page_rows, main_stride, idx_stride, max_rows);
        }

        swa_rings.reserve(static_cast<size_t>(config.num_layers));
        for (int l = 0; l < config.num_layers; ++l) {
            swa_rings.emplace_back(config.swa_ring_size, config.window_size, swa_stride);
        }

        if (config.has_dspark()) {
            dspark_rings.reserve(static_cast<size_t>(config.dspark_num_stages));
            for (int s = 0; s < config.dspark_num_stages; ++s) {
                dspark_rings.emplace_back(config.dspark_ring_size, config.window_size, config.head_dim);
            }
        }
    }

    bool is_multimodal() const {
        return multimodal_;
    }

    void mark_multimodal() {
        multimodal_ = true;
    }

    bool dspark_warm() const {
        if (!config.has_dspark() ||
            static_cast<int>(dspark_rings.size()) != config.dspark_num_stages) {
            return false;
        }
        if (cursor == 0) {
            return true;
        }
        const auto& ring = dspark_rings[0];
        const int required = std::min(cursor, config.window_size);
        return ring.length() == cursor && (ring.length() - ring.valid_start()) >= required;
    }

    void set_context_limit(int limit) {
        check_not_paused();
        if (limit <= 0 || limit < cursor || limit > config.max_position_embeddings) {
            throw std::invalid_argument("invalid DeepSeek session context limit");
        }
        context_limit = limit;
        for (auto& pool : global_pools) {
            pool.set_max_rows(limit / pool.ratio() + (limit % pool.ratio() != 0));
        }
    }

    void check_not_paused() const {
        if (prefill_pause != 0) {
            throw std::logic_error("DeepSeek session has a paused prefill");
        }
    }

    void check_capacity(int add_tokens) const {
        check_not_paused();
        if (add_tokens < 0) {
            throw std::invalid_argument("negative token append");
        }
        const int64_t end = static_cast<int64_t>(cursor) + add_tokens;
        if (active_step && end - active_step->start_cursor > config.swa_ring_size - config.window_size) {
            throw std::length_error("DeepSeek step exceeds the rollback window");
        }
        if (end > context_limit) {
            throw std::length_error("append exceeds session max_position_embeddings limit");
        }
    }

    void push_engram_history(int32_t token_id, bool is_image) {
        eng_hist[0] = eng_hist[1];
        eng_hist[1] = eng_hist[2];
        eng_hist[2] = token_id;
        eng_hist_image[0] = eng_hist_image[1];
        eng_hist_image[1] = eng_hist_image[2];
        eng_hist_image[2] = is_image ? 1 : 0;
    }

    uint64_t save_turn_mark() {
        check_not_paused();
        if (active_turn.has_value()) {
            throw std::logic_error("turn mark already active");
        }
        if (active_step.has_value()) {
            throw std::logic_error("cannot save a turn mark inside a step");
        }
        if (cone.active) {
            throw std::logic_error("cannot save turn mark while cone midpoint buffer is active");
        }
        TurnMark mark;
        mark.id = next_mark_id++;
        mark.cursor = cursor;
        mark.global_lengths.reserve(global_pools.size());
        for (const auto& pool : global_pools) {
            mark.global_lengths.push_back(pool.length());
        }
        mark.swa_marks.reserve(swa_rings.size());
        for (const auto& ring : swa_rings) {
            mark.swa_marks.push_back(ring.capture_cow());
        }
        mark.dspark_marks.reserve(dspark_rings.size());
        for (const auto& ring : dspark_rings) {
            mark.dspark_marks.push_back(ring.capture_cow());
        }
        mark.ratio2_pending = ratio2_pending;
        mark.eng_hist = eng_hist;
        mark.eng_hist_image = eng_hist_image;
        mark.rng = rng;
        mark.multimodal = multimodal_;
        active_turn = std::move(mark);
        return active_turn->id;
    }

    void rollback_turn(uint64_t mark_id) {
        if (!active_turn.has_value() || active_turn->id != mark_id) {
            throw std::invalid_argument("unknown or inactive turn mark");
        }
        active_step.reset();
        const TurnMark& mark = *active_turn;
        cursor = mark.cursor;
        for (size_t i = 0; i < global_pools.size(); ++i) {
            global_pools[i].truncate(mark.global_lengths[i]);
        }
        for (size_t l = 0; l < swa_rings.size(); ++l) {
            swa_rings[l].restore_cow(mark.swa_marks[l]);
        }
        for (size_t s = 0; s < dspark_rings.size() && s < mark.dspark_marks.size(); ++s) {
            dspark_rings[s].restore_cow(mark.dspark_marks[s]);
        }
        ratio2_pending = mark.ratio2_pending;
        eng_hist = mark.eng_hist;
        eng_hist_image = mark.eng_hist_image;
        rng = mark.rng;
        multimodal_ = mark.multimodal;
        prefill_pause = 0;
    }

    void commit_turn(uint64_t mark_id) {
        check_not_paused();
        if (!active_turn.has_value() || active_turn->id != mark_id) {
            throw std::invalid_argument("unknown or inactive turn mark");
        }
        active_step.reset();
        active_turn.reset();
    }

    uint64_t save_step_mark() {
        check_not_paused();
        if (active_step.has_value()) {
            throw std::logic_error("step mark already active");
        }
        if (cone.active) {
            throw std::logic_error("cannot save step mark while cone midpoint buffer is active");
        }
        StepMark mark;
        mark.id = next_mark_id++;
        mark.start_cursor = cursor;
        mark.global_lengths.reserve(global_pools.size());
        for (const auto& pool : global_pools) {
            mark.global_lengths.push_back(pool.length());
        }
        mark.swa_lengths.reserve(swa_rings.size());
        for (const auto& ring : swa_rings) {
            mark.swa_lengths.push_back(ring.length());
        }
        mark.dspark_marks.reserve(dspark_rings.size());
        for (const auto& ring : dspark_rings) {
            mark.dspark_marks.push_back(ring.capture_step(cursor));
        }
        mark.ratio2_mark0 = ratio2_pending;
        mark.ratio2_tape.resize(global_pools.size());
        mark.eng_hist = eng_hist;
        mark.eng_hist_image = eng_hist_image;
        mark.rng = rng;
        mark.multimodal = multimodal_;
        active_step = std::move(mark);
        return active_step->id;
    }

    void record_ratio2_tape_gpu(size_t owner_idx, int abs_pos, const Array& kv_row,
                                const Array& score_row) {
        if (!active_step.has_value() || (abs_pos % 2) != 0) {
            return;
        }
        auto& tape = active_step->ratio2_tape[owner_idx];
        for (auto& entry : tape) {
            if (entry.pos == abs_pos) {
                entry.kv_f32 = kv_row;
                entry.score_f32 = score_row;
                return;
            }
        }
        tape.push_back({abs_pos, kv_row, score_row});
    }

    void rollback_step(uint64_t mark_id, int accepted_tokens = 0,
                       const int32_t* accepted_ids = nullptr,
                       const uint8_t* accepted_is_image = nullptr,
                       const LaneRng* post_accept_rng = nullptr) {
        if (!active_step.has_value() || active_step->id != mark_id) {
            throw std::invalid_argument("unknown or inactive step mark");
        }
        StepMark& mark = *active_step;
        const int produced = cursor - mark.start_cursor;
        if (accepted_tokens < 0 || accepted_tokens > produced) {
            throw std::out_of_range("accepted_tokens out of step range");
        }
        const int new_cursor = mark.start_cursor + accepted_tokens;
        cursor = new_cursor;

        for (size_t i = 0; i < global_pools.size(); ++i) {
            const int ratio = global_pools[i].ratio();
            const int target_len = new_cursor / ratio;
            global_pools[i].truncate(target_len);
            if (ratio == 2) {
                if ((new_cursor % 2) == 0) {
                    ratio2_pending[i].has_pending = false;
                    ratio2_pending[i].pending_pos = -1;
                    ratio2_pending[i].kv_f32.reset();
                    ratio2_pending[i].score_f32.reset();
                } else if (accepted_tokens == 0) {
                    ratio2_pending[i] = mark.ratio2_mark0[i];
                } else {
                    const int odd_pos = new_cursor - 1;
                    bool found = false;
                    for (const auto& entry : mark.ratio2_tape[i]) {
                        if (entry.pos == odd_pos) {
                            ratio2_pending[i].has_pending = true;
                            ratio2_pending[i].pending_pos = odd_pos;
                            ratio2_pending[i].kv_f32 = entry.kv_f32;
                            ratio2_pending[i].score_f32 = entry.score_f32;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        throw std::logic_error("missing ratio-2 tape entry for odd rollback position");
                    }
                }
                auto& tape = mark.ratio2_tape[i];
                tape.erase(std::remove_if(tape.begin(), tape.end(),
                                          [new_cursor](const Ratio2TapeEntry& entry) {
                                              return entry.pos >= new_cursor;
                                          }),
                           tape.end());
            }
        }

        for (size_t l = 0; l < swa_rings.size(); ++l) {
            swa_rings[l].truncate_zero_copy(new_cursor);
        }
        for (size_t s = 0; s < dspark_rings.size(); ++s) {
            if (accepted_tokens == 0) {
                dspark_rings[s].restore_step(mark.dspark_marks[s]);
            } else if (dspark_rings[s].length() > new_cursor) {
                dspark_rings[s].truncate_zero_copy(new_cursor);
            }
        }

        eng_hist = mark.eng_hist;
        eng_hist_image = mark.eng_hist_image;
        if (accepted_tokens > 0 && accepted_ids != nullptr) {
            for (int i = 0; i < accepted_tokens; ++i) {
                const bool img = accepted_is_image != nullptr && accepted_is_image[i] != 0;
                push_engram_history(accepted_ids[i], img);
            }
        }
        rng = post_accept_rng ? *post_accept_rng : mark.rng;
        if (accepted_tokens == 0) {
            multimodal_ = mark.multimodal;
        }
        prefill_pause = 0;
    }

    void commit_step(uint64_t mark_id) {
        check_not_paused();
        if (!active_step.has_value() || active_step->id != mark_id) {
            throw std::invalid_argument("unknown or inactive step mark");
        }
        active_step.reset();
    }
};

}  // namespace vf::dsv41
