#pragma once

// Inkling-2 looped transformer configuration, 4096-row paged global KV pool,
// 1040-slot sliding-window ring KV cache (1024 window + 16 rollback slack),
// 48x4 short-convolution states, and zero-copy StepMark rollback support.

#include "inkling2_rot4_kv.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::inkling2 {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kDefaultKvPageRows = 4096;
inline constexpr int kDefaultSwaWindow = 1024;
inline constexpr int kDefaultSwaRingSlack = 16;
inline constexpr int kDefaultSwaRingCapacity = kDefaultSwaWindow + kDefaultSwaRingSlack;
inline constexpr int kDefaultSconvKernelSize = 4;
inline constexpr int kDefaultMtpBlockSize = 8;
inline constexpr int kMtpLongWindow = 16384;
inline constexpr size_t kMaxSavepointDepth = 2;

struct Inkling2Config {
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    float final_logit_softcapping = 30.0f;

    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int sliding_window_size = kDefaultSwaWindow;
    int swa_ring_slack = kDefaultSwaRingSlack;
    int sconv_kernel_size = kDefaultSconvKernelSize;
    int d_rel = 16;
    int rel_extent = 1024;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;
    int log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;

    int n_layers_per_attn_res_block = 6;
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;

    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    float route_scale = 8.0f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    int nvfp4_layer_count = 20;

    int kv_page_rows = kDefaultKvPageRows;

    // DSpark 3-layer draft model parameters.
    bool has_mtp = true;
    int mtp_num_layers = 3;
    int mtp_intermediate_size = 9216;
    float mtp_rope_theta = 1000000.0f;
    int mtp_block_size = kDefaultMtpBlockSize;
    int mtp_markov_rank = 256;
    std::array<int, 4> mtp_target_layer_ids = {5, 23, 41, 48};

    int core_len() const { return core_end - core_start; }
    int num_visits() const { return num_hidden_layers + (num_passes - 1) * core_len(); }
    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int gqa_ratio() const { return num_attention_heads / num_key_value_heads; }
    int rel_proj_in_dim() const { return num_attention_heads * d_rel; }
    int swa_ring_capacity() const { return sliding_window_size + swa_ring_slack; }
    int conv_history_len() const { return sconv_kernel_size - 1; }

    bool is_global_physical_layer(int physical_layer) const {
        return physical_layer >= 0 && physical_layer < num_hidden_layers &&
               ((physical_layer + 1) % n_layers_per_attn_res_block) == 0;
    }

    bool is_core_physical_layer(int physical_layer) const {
        return physical_layer >= core_start && physical_layer < core_end;
    }

    bool is_nvfp4_layer(int physical_layer) const {
        return physical_layer >= 0 && physical_layer < nvfp4_layer_count;
    }

    // Logical cache slot [0..num_visits-1] for (physical_layer, pass_idx).
    int cache_id(int physical_layer, int pass_idx) const {
        if (pass_idx == 0) {
            return physical_layer;
        }
        return num_hidden_layers + (pass_idx - 1) * core_len() + (physical_layer - core_start);
    }

    int physical_layer_for_cache_id(int cid) const {
        if (cid < num_hidden_layers) {
            return cid;
        }
        const int rem = cid - num_hidden_layers;
        return core_start + (rem % core_len());
    }

    bool is_global_cache_slot(int cid) const {
        return is_global_physical_layer(physical_layer_for_cache_id(cid));
    }

    int mtp_window_size(int layer) const {
        return layer == 1 ? kMtpLongWindow : sliding_window_size;
    }

    static Inkling2Config inkling2_mini() {
        return Inkling2Config{};
    }

    // Compact synthetic topology that exercises all 48-style loop mechanics:
    // prelude (L0..L1), core (L2..L5) x 3 passes, coda (L6..L7) => 16 visits.
    // Global layers are L1, L3, L5, L7. L0..L5 use NVFP4, L6..L7 use MXFP8.
    static Inkling2Config mini_synthetic() {
        Inkling2Config c;
        c.vocab_size = 128;
        c.unpadded_vocab_size = 120;
        c.hidden_size = 128;
        c.num_hidden_layers = 8;
        c.max_position_embeddings = 16384;
        c.num_attention_heads = 6;
        c.num_key_value_heads = 2;
        c.head_dim = 32;
        c.sliding_window_size = 16;
        c.swa_ring_slack = 16;
        c.sconv_kernel_size = 4;
        c.d_rel = 8;
        c.rel_extent = 16;
        c.log_scaling_n_floor = 8;
        c.n_layers_per_attn_res_block = 2;
        c.core_start = 2;
        c.core_end = 6;
        c.num_passes = 3;
        c.gate_rank = 16;
        c.n_routed_experts = 16;
        c.num_experts_per_tok = 4;
        c.intermediate_size = 64;
        c.nvfp4_layer_count = 6;
        c.kv_page_rows = 16;
        c.has_mtp = true;
        c.mtp_num_layers = 3;
        c.mtp_intermediate_size = 128;
        c.mtp_block_size = 8;
        c.mtp_markov_rank = 32;
        c.mtp_target_layer_ids = {1, 7, 13, 16};
        return c;
    }

    void validate() const {
        if (vocab_size <= 0 || unpadded_vocab_size <= 0 || unpadded_vocab_size > vocab_size ||
            hidden_size <= 0 || num_hidden_layers <= 0 || max_position_embeddings <= 0) {
            throw std::invalid_argument("invalid Inkling2 base dimensions");
        }
        if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
            (num_attention_heads % num_key_value_heads) != 0 || head_dim <= 0 ||
            sliding_window_size <= 0 || swa_ring_slack < 8 ||
            sconv_kernel_size != 4 || d_rel <= 0 || rel_extent <= 0) {
            throw std::invalid_argument("invalid Inkling2 attention geometry");
        }
        if (n_layers_per_attn_res_block <= 0 ||
            (num_hidden_layers % n_layers_per_attn_res_block) != 0 ||
            core_start < 0 || core_end > num_hidden_layers || core_start >= core_end ||
            (core_start % n_layers_per_attn_res_block) != 0 ||
            (core_end % n_layers_per_attn_res_block) != 0 ||
            num_passes < 1 || gate_rank <= 0) {
            throw std::invalid_argument("invalid Inkling2 loop topology");
        }
        if (n_routed_experts <= 0 || num_experts_per_tok <= 0 ||
            num_experts_per_tok > n_routed_experts || intermediate_size <= 0 ||
            (hidden_size % 32) != 0 || (intermediate_size % 32) != 0 ||
            nvfp4_layer_count < 0 || nvfp4_layer_count > num_hidden_layers) {
            throw std::invalid_argument("invalid Inkling2 MoE geometry");
        }
        if (kv_page_rows <= 0) {
            throw std::invalid_argument("invalid Inkling2 KV page rows");
        }
        if (has_mtp) {
            if (mtp_num_layers != 3 || mtp_intermediate_size <= 0 ||
                mtp_block_size < 2 || mtp_block_size > swa_ring_slack ||
                mtp_markov_rank <= 0) {
                throw std::invalid_argument("invalid Inkling2 MTP configuration");
            }
        }
    }
};

// Set VESPERFORGE_INKLING2_FUSED_PAGE_INIT=0 to initialize new global KV pages with stock zeros + slice_update.
inline bool inkling2_fused_page_init_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT");
    return !(env && std::string_view(env) == "0");
}

// Initialize one BF16 global KV page [alloc_rows, num_kv_heads, head_dim] for K and V
// in a single dual-output Metal pass: copy rows [0, take) bitwise (0 ULP, preserving
// NaN payloads, signed zero, infinities, and subnormals) and zero-fill rows [take, alloc_rows).
inline std::pair<Array, Array> init_kv_page_bf16(const Array& k_in, const Array& v_in, int alloc_rows) {
    const int take = k_in.shape(0);
    const int num_kv_heads = k_in.shape(1);
    const int head_dim = k_in.shape(2);

    if (take == alloc_rows &&
        k_in.ndim() == 3 && v_in.ndim() == 3 &&
        k_in.shape() == v_in.shape() &&
        k_in.dtype() == mx::bfloat16 && v_in.dtype() == mx::bfloat16) {
        return {k_in.flags().row_contiguous ? k_in : mx::contiguous(k_in),
                v_in.flags().row_contiguous ? v_in : mx::contiguous(v_in)};
    }

    if (mx::default_device() == mx::Device::gpu &&
        k_in.ndim() == 3 && v_in.ndim() == 3 &&
        k_in.shape() == v_in.shape() &&
        k_in.dtype() == mx::bfloat16 && v_in.dtype() == mx::bfloat16 &&
        take > 0 && alloc_rows > take &&
        num_kv_heads > 0 && head_dim > 0 &&
        k_in.size() >= 8 && v_in.size() >= 8) {
        static const auto kernel = vf::metal_kernel(
            "vf_inkling2_init_kv_page", {"k_in", "v_in", "params"}, {"k_out", "v_out"}, R"metal(
            const uint col_chunk = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const uint take = uint(params[0]);
            const uint alloc_rows = uint(params[1]);
            const uint num_kv_heads = uint(params[2]);
            const uint head_dim = uint(params[3]);
            const uint d_chunks = uint(params[4]);
            if (row >= alloc_rows || col_chunk >= num_kv_heads * d_chunks) return;

            if (row >= take && (head_dim & 7u) == 0u) {
                const size_t dst_off =
                    size_t(row) * (size_t(num_kv_heads) * size_t(head_dim)) +
                    size_t(col_chunk) * 8u;
                device uint4* kd = reinterpret_cast<device uint4*>(
                    reinterpret_cast<device uint16_t*>(k_out) + dst_off);
                device uint4* vd = reinterpret_cast<device uint4*>(
                    reinterpret_cast<device uint16_t*>(v_out) + dst_off);
                const uint4 z(0u, 0u, 0u, 0u);
                *kd = z;
                *vd = z;
                return;
            }

            const uint h = col_chunk / d_chunks;
            const uint d = (col_chunk - h * d_chunks) * 8u;
            const size_t dst_off =
                (size_t(row) * size_t(num_kv_heads) + size_t(h)) * size_t(head_dim) + size_t(d);
            device uint16_t* kd = reinterpret_cast<device uint16_t*>(k_out) + dst_off;
            device uint16_t* vd = reinterpret_cast<device uint16_t*>(v_out) + dst_off;
            const bool full8 = (d + 8u <= head_dim);
            const bool dst_aligned16 =
                full8 &&
                (reinterpret_cast<uintptr_t>(kd) & 15u) == 0u &&
                (reinterpret_cast<uintptr_t>(vd) & 15u) == 0u;
            const bool dst_aligned8 =
                full8 &&
                (reinterpret_cast<uintptr_t>(kd) & 7u) == 0u &&
                (reinterpret_cast<uintptr_t>(vd) & 7u) == 0u;

            if (row >= take) {
                if (dst_aligned16) {
                    const uint4 z(0u, 0u, 0u, 0u);
                    *reinterpret_cast<device uint4*>(kd) = z;
                    *reinterpret_cast<device uint4*>(vd) = z;
                } else if (dst_aligned8) {
                    const packed_ushort4 z(0u, 0u, 0u, 0u);
                    *reinterpret_cast<device packed_ushort4*>(kd) = z;
                    *reinterpret_cast<device packed_ushort4*>(kd + 4u) = z;
                    *reinterpret_cast<device packed_ushort4*>(vd) = z;
                    *reinterpret_cast<device packed_ushort4*>(vd + 4u) = z;
                } else {
                    for (uint i = 0u; i < 8u && d + i < head_dim; ++i) {
                        kd[i] = uint16_t(0u);
                        vd[i] = uint16_t(0u);
                    }
                }
                return;
            }

            const long ks2 = k_in_strides[2];
            const device uint16_t* ks =
                reinterpret_cast<const device uint16_t*>(k_in) +
                long(row) * k_in_strides[0] +
                long(h) * k_in_strides[1] +
                long(d) * ks2;
            if (dst_aligned16 && ks2 == 1 && (reinterpret_cast<uintptr_t>(ks) & 15u) == 0u) {
                *reinterpret_cast<device uint4*>(kd) = *reinterpret_cast<const device uint4*>(ks);
            } else if (dst_aligned8 && ks2 == 1 && (reinterpret_cast<uintptr_t>(ks) & 7u) == 0u) {
                const ushort4 k0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(ks));
                const ushort4 k1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(ks + 4u));
                *reinterpret_cast<device packed_ushort4*>(kd) = packed_ushort4(k0);
                *reinterpret_cast<device packed_ushort4*>(kd + 4u) = packed_ushort4(k1);
            } else {
                for (uint i = 0u; i < 8u && d + i < head_dim; ++i) {
                    kd[i] = ks[long(i) * ks2];
                }
            }

            const long vs2 = v_in_strides[2];
            const device uint16_t* vs =
                reinterpret_cast<const device uint16_t*>(v_in) +
                long(row) * v_in_strides[0] +
                long(h) * v_in_strides[1] +
                long(d) * vs2;
            if (dst_aligned16 && vs2 == 1 && (reinterpret_cast<uintptr_t>(vs) & 15u) == 0u) {
                *reinterpret_cast<device uint4*>(vd) = *reinterpret_cast<const device uint4*>(vs);
            } else if (dst_aligned8 && vs2 == 1 && (reinterpret_cast<uintptr_t>(vs) & 7u) == 0u) {
                const ushort4 v0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(vs));
                const ushort4 v1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(vs + 4u));
                *reinterpret_cast<device packed_ushort4*>(vd) = packed_ushort4(v0);
                *reinterpret_cast<device packed_ushort4*>(vd + 4u) = packed_ushort4(v1);
            } else {
                for (uint i = 0u; i < 8u && d + i < head_dim; ++i) {
                    vd[i] = vs[long(i) * vs2];
                }
            }
            )metal",
            "", /*ensure_row_contiguous=*/false);
        const int d_chunks = (head_dim + 7) / 8;
        const int columns = num_kv_heads * d_chunks;
        const int tg_x = std::min(columns, 128);
        const int tg_y = std::min(alloc_rows, std::max(1, 256 / tg_x));
        const std::array<int32_t, 8> meta{take, alloc_rows, num_kv_heads, head_dim, d_chunks, 0, 0, 0};
        thread_local std::array<int32_t, 8> cached_meta{};
        thread_local std::optional<Array> cached_params;
        if (!cached_params.has_value() || cached_meta != meta) {
            cached_meta = meta;
            cached_params = Array(meta.data(), {8}, mx::int32);
        }
        const mx::Shape out_shape{alloc_rows, num_kv_heads, head_dim};
        auto outs = kernel({k_in, v_in, *cached_params},
                           {out_shape, out_shape}, {mx::bfloat16, mx::bfloat16},
                           {columns, alloc_rows, 1}, {tg_x, tg_y, 1}, {},
                           std::nullopt, false, {});
        return {std::move(outs[0]), std::move(outs[1])};
    }

    Array k_page = mx::zeros({alloc_rows, num_kv_heads, head_dim}, mx::bfloat16);
    Array v_page = mx::zeros({alloc_rows, num_kv_heads, head_dim}, mx::bfloat16);
    k_page = mx::slice_update(k_page, k_in, {0, 0, 0}, {take, num_kv_heads, head_dim});
    v_page = mx::slice_update(v_page, v_in, {0, 0, 0}, {take, num_kv_heads, head_dim});
    return {std::move(k_page), std::move(v_page)};
}

// Packed contiguous storage for one or more sealed rotated 4-bit KV pages.
// Layout inside blob (uint32 [cap_rows * num_kv_heads * 33]):
//   [0,                      cap_rows * num_kv_heads * 16) words : k_q
//   [cap_rows * num_kv_heads * 16, cap_rows * num_kv_heads * 32) : v_q
//   [cap_rows * num_kv_heads * 32, ...) as half[cap_rows * num_kv_heads] : k_scale, then v_scale
struct Rot4Chunk {
    Array blob{0u};
    int start_page = 0;
    int num_pages = 0;
    int cap_rows = 0;
};

// One fixed-size page of global KV storage.
// Mutually exclusive: holds either BF16 [capacity_rows, num_kv_heads, head_dim] K and V
// or a reference into PagedKvPool::rot4_chunks_.
struct KvPage {
    Array k = mx::zeros({0}, mx::bfloat16);
    Array v = mx::zeros({0}, mx::bfloat16);
    int capacity_rows = 0;
    int rot4_chunk_idx = -1;
    int rot4_page_offset = 0;

    KvPage() = default;

    KvPage(int rows, int num_kv_heads, int head_dim)
        : k(mx::zeros({rows, num_kv_heads, head_dim}, mx::bfloat16)),
          v(mx::zeros({rows, num_kv_heads, head_dim}, mx::bfloat16)),
          capacity_rows(rows) {}

    KvPage(int rows, Array k_in, Array v_in)
        : k(std::move(k_in)),
          v(std::move(v_in)),
          capacity_rows(rows) {}

    bool is_rot4() const { return rot4_chunk_idx >= 0; }

    static std::shared_ptr<KvPage> make_rot4(int rows, int chunk_idx, int page_offset) {
        auto page = std::make_shared<KvPage>();
        page->capacity_rows = rows;
        page->rot4_chunk_idx = chunk_idx;
        page->rot4_page_offset = page_offset;
        return page;
    }
};

// Demand-paged global KV pool using fixed page_rows (default 4096).
// Starts with 0 pages and never reallocates or doubles existing buffers.
class PagedKvPool {
public:
    PagedKvPool() = default;
    PagedKvPool(int num_kv_heads, int head_dim, int page_rows, int max_rows)
        : num_kv_heads_(num_kv_heads),
          head_dim_(head_dim),
          page_rows_(page_rows),
          max_rows_(max_rows) {}

    int num_kv_heads() const { return num_kv_heads_; }
    int head_dim() const { return head_dim_; }
    int page_rows() const { return page_rows_; }
    int max_rows() const { return max_rows_; }
    int length() const { return length_; }
    size_t page_count() const { return pages_.size(); }
    bool has_rot4_pages() const { return rot4_page_count_ > 0; }
    int rot4_page_count() const { return rot4_page_count_; }
    const std::vector<Rot4Chunk>& rot4_chunks() const { return rot4_chunks_; }

    int capacity_rows() const {
        int cap = 0;
        for (const auto& p : pages_) {
            cap += p->capacity_rows;
        }
        return cap;
    }

    size_t allocated_bytes() const {
        size_t total = 0;
        for (const auto& p : pages_) {
            if (!p->is_rot4()) {
                total += static_cast<size_t>(p->capacity_rows) *
                         static_cast<size_t>(num_kv_heads_) *
                         static_cast<size_t>(head_dim_) * 4u;
            }
        }
        for (const auto& chunk : rot4_chunks_) {
            total += chunk.blob.nbytes();
        }
        return total;
    }

    void ensure_capacity(int needed) {
        if (max_rows_ > 0 && needed > max_rows_) {
            throw std::length_error("global KV append exceeds max_position_embeddings");
        }
        while (capacity_rows() < needed) {
            const int remaining = max_rows_ > 0 ? (max_rows_ - capacity_rows()) : page_rows_;
            const int alloc_rows = std::min(page_rows_, remaining);
            pages_.push_back(std::make_shared<KvPage>(alloc_rows, num_kv_heads_, head_dim_));
        }
    }

    // Append k, v of shape [count, num_kv_heads, head_dim] BF16.
    void append(const Array& k, const Array& v) {
        const int count = k.shape(0);
        if (count <= 0) {
            return;
        }
        const int end = length_ + count;
        if (max_rows_ > 0 && end > max_rows_) {
            throw std::length_error("global KV append exceeds max_position_embeddings");
        }
        const bool fused_init = inkling2_fused_page_init_enabled();
        if (!fused_init) {
            ensure_capacity(end);
        }

        Array k_bf16 = k.dtype() == mx::bfloat16 ? k : mx::astype(k, mx::bfloat16);
        Array v_bf16 = v.dtype() == mx::bfloat16 ? v : mx::astype(v, mx::bfloat16);

        int src_off = 0;
        int dst_pos = length_;
        while (src_off < count) {
            const int page_idx = dst_pos / page_rows_;
            const int page_off = dst_pos % page_rows_;
            const bool fresh_page_write =
                fused_init && page_off == 0 && length_ <= page_idx * page_rows_;
            if (fresh_page_write) {
                const bool exists = static_cast<size_t>(page_idx) < pages_.size();
                const int alloc_rows = exists
                    ? pages_[static_cast<size_t>(page_idx)]->capacity_rows
                    : std::min(page_rows_,
                               max_rows_ > 0 ? (max_rows_ - capacity_rows()) : page_rows_);
                const int take = std::min(count - src_off, alloc_rows);
                Array k_part = (src_off == 0 && take == count)
                    ? k_bf16
                    : mx::slice(k_bf16, {src_off, 0, 0},
                                {src_off + take, num_kv_heads_, head_dim_});
                Array v_part = (src_off == 0 && take == count)
                    ? v_bf16
                    : mx::slice(v_bf16, {src_off, 0, 0},
                                {src_off + take, num_kv_heads_, head_dim_});

                auto [k_page, v_page] = init_kv_page_bf16(k_part, v_part, alloc_rows);
                auto new_page = std::make_shared<KvPage>(
                    alloc_rows, std::move(k_page), std::move(v_page));
                if (exists) {
                    const bool was_rot4 = pages_[static_cast<size_t>(page_idx)]->is_rot4();
                    pages_[static_cast<size_t>(page_idx)] = std::move(new_page);
                    if (was_rot4) {
                        --rot4_page_count_;
                        compact_rot4_chunks();
                    }
                } else {
                    pages_.push_back(std::move(new_page));
                }
                src_off += take;
                dst_pos += take;
                continue;
            }

            if (static_cast<size_t>(page_idx) >= pages_.size()) {
                ensure_capacity(dst_pos + 1);
            }
            if (pages_[static_cast<size_t>(page_idx)]->is_rot4()) {
                unseal_page_to_bf16(static_cast<size_t>(page_idx));
                compact_rot4_chunks();
            }
            auto& owner = pages_[static_cast<size_t>(page_idx)];
            if (owner.use_count() > 1) {
                owner = std::make_shared<KvPage>(*owner);
            }
            auto& page = *owner;
            const int take = std::min(count - src_off, page.capacity_rows - page_off);

            Array k_part = mx::slice(k_bf16, {src_off, 0, 0},
                                     {src_off + take, num_kv_heads_, head_dim_});
            Array v_part = mx::slice(v_bf16, {src_off, 0, 0},
                                     {src_off + take, num_kv_heads_, head_dim_});

            page.k = mx::slice_update(page.k, k_part, {page_off, 0, 0},
                                      {page_off + take, num_kv_heads_, head_dim_});
            page.v = mx::slice_update(page.v, v_part, {page_off, 0, 0},
                                      {page_off + take, num_kv_heads_, head_dim_});
            src_off += take;
            dst_pos += take;
        }
        length_ = end;
    }

    void retain_append_roots(int start, std::vector<Array>& out) const {
        for (int row = start; row < length_; row = (row / page_rows_ + 1) * page_rows_) {
            const auto& page = *pages_[static_cast<size_t>(row / page_rows_)];
            if (!page.is_rot4()) {
                out.push_back(page.k);
                out.push_back(page.v);
            }
        }
    }

    int page_valid_rows(size_t page_idx, int total_count) const {
        if (page_idx >= pages_.size() || total_count <= 0) {
            return 0;
        }
        const int page_start = static_cast<int>(page_idx) * page_rows_;
        if (page_start >= total_count) {
            return 0;
        }
        return std::min(total_count - page_start, pages_[page_idx]->capacity_rows);
    }

    std::pair<Array, Array> read_page(size_t page_idx, int rows) const {
        if (page_idx >= pages_.size()) {
            throw std::out_of_range("global KV page index out of range");
        }
        const auto& page = *pages_[page_idx];
        if (rows < 0 || rows > page.capacity_rows) {
            throw std::out_of_range("global KV page row count out of range");
        }
        if (rows == 0) {
            return {mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16),
                    mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16)};
        }
        if (page.is_rot4()) {
            const auto& chunk = rot4_chunks_.at(static_cast<size_t>(page.rot4_chunk_idx));
            auto [kd, vd] = dequant_page_rot4_to_bf16_metal(
                chunk.blob, chunk.cap_rows, page.rot4_page_offset,
                page.capacity_rows, num_kv_heads_, head_dim_);
            if (rows == page.capacity_rows) {
                return {std::move(kd), std::move(vd)};
            }
            return {mx::slice(kd, {0, 0, 0}, {rows, num_kv_heads_, head_dim_}),
                    mx::slice(vd, {0, 0, 0}, {rows, num_kv_heads_, head_dim_})};
        }
        return {mx::slice(page.k, {0, 0, 0}, {rows, num_kv_heads_, head_dim_}),
                mx::slice(page.v, {0, 0, 0}, {rows, num_kv_heads_, head_dim_})};
    }

    const KvPage& raw_page(size_t page_idx) const {
        return *pages_.at(page_idx);
    }

    std::pair<Array, Array> read_all(int count) const {
        if (count <= 0) {
            return {mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16),
                    mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16)};
        }
        if (count > length_) {
            throw std::out_of_range("global KV read exceeds length");
        }
        std::vector<Array> ks;
        std::vector<Array> vs;
        for (size_t i = 0; i < pages_.size(); ++i) {
            const int take = page_valid_rows(i, count);
            if (take <= 0) {
                break;
            }
            auto [kp, vp] = read_page(i, take);
            ks.push_back(std::move(kp));
            vs.push_back(std::move(vp));
        }
        if (ks.size() == 1) {
            return {ks[0], vs[0]};
        }
        return {mx::concatenate(ks, 0), mx::concatenate(vs, 0)};
    }

    void truncate(int new_length, int rel_extent = kDefaultSwaWindow) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("global KV rollback past current length");
        }
        length_ = new_length;
        if (rot4_page_count_ <= 0) {
            return;
        }
        const int keep_pages = (new_length + page_rows_ - 1) / page_rows_;
        for (size_t p = static_cast<size_t>(keep_pages); p < pages_.size(); ++p) {
            if (pages_[p] && pages_[p]->is_rot4()) {
                --rot4_page_count_;
            }
        }
        if (static_cast<size_t>(keep_pages) < pages_.size()) {
            pages_.resize(static_cast<size_t>(keep_pages));
        }

        int max_sealed_excl = std::max(1, (new_length - rel_extent) / page_rows_);
        if (new_length % page_rows_ != 0) {
            max_sealed_excl = std::min(max_sealed_excl, new_length / page_rows_);
        }
        for (size_t p = static_cast<size_t>(max_sealed_excl); p < pages_.size(); ++p) {
            if (pages_[p] && pages_[p]->is_rot4()) {
                unseal_page_to_bf16(p);
            }
        }
        compact_rot4_chunks();
    }

    void reset() {
        pages_.clear();
        rot4_chunks_.clear();
        rot4_page_count_ = 0;
        length_ = 0;
    }

    // Seal full remote pages p >= 1 with (p + 1) * page_rows <= safe_pos - rel_extent.
    // Evaluates each super-chunk and immediately releases the old BF16 shared_ptr pages.
    void seal_eligible_remote_pages(int safe_pos, int rel_extent) {
        if (head_dim_ != kRot4HeadDim || page_rows_ < kRot4DecodeSplitRows ||
            (page_rows_ % kRot4DecodeSplitRows) != 0 || mx::default_device() != mx::Device::gpu) {
            return;
        }
        const int max_sealed_excl = std::min(
            static_cast<int>(pages_.size()),
            std::max(1, (safe_pos - rel_extent) / page_rows_));
        if (max_sealed_excl <= 1) {
            return;
        }

        int p = 1;
        while (p < max_sealed_excl) {
            if (!pages_[static_cast<size_t>(p)] || pages_[static_cast<size_t>(p)]->is_rot4() ||
                pages_[static_cast<size_t>(p)]->capacity_rows != page_rows_) {
                ++p;
                continue;
            }
            int run_end = p;
            while (run_end < max_sealed_excl &&
                   (run_end - p) < kRot4SuperChunkPages &&
                   pages_[static_cast<size_t>(run_end)] &&
                   !pages_[static_cast<size_t>(run_end)]->is_rot4() &&
                   pages_[static_cast<size_t>(run_end)]->capacity_rows == page_rows_) {
                ++run_end;
            }
            const int run_pages = run_end - p;
            std::vector<Array> sub_blobs;
            std::vector<int> sub_rows;
            for (int off = 0; off < run_pages; off += kRot4SealBatchPages) {
                const int take = std::min(kRot4SealBatchPages, run_pages - off);
                std::vector<Array> ks;
                std::vector<Array> vs;
                ks.reserve(static_cast<size_t>(take));
                vs.reserve(static_cast<size_t>(take));
                for (int i = 0; i < take; ++i) {
                    const auto& pg = *pages_[static_cast<size_t>(p + off + i)];
                    ks.push_back(pg.k);
                    vs.push_back(pg.v);
                }
                sub_blobs.push_back(seal_pages_rot4_metal(ks, vs, page_rows_, num_kv_heads_, head_dim_));
                sub_rows.push_back(take * page_rows_);
            }
            Array chunk_blob = sub_blobs.size() == 1
                ? std::move(sub_blobs[0])
                : coalesce_rot4_chunks_metal(sub_blobs, sub_rows, num_kv_heads_);
            mx::eval(chunk_blob);

            const int chunk_idx = static_cast<int>(rot4_chunks_.size());
            rot4_chunks_.push_back(Rot4Chunk{std::move(chunk_blob), p, run_pages, run_pages * page_rows_});
            for (int i = 0; i < run_pages; ++i) {
                pages_[static_cast<size_t>(p + i)] = KvPage::make_rot4(page_rows_, chunk_idx, i);
            }
            rot4_page_count_ += run_pages;
            p = run_end;
        }

        // Keep total bound chunks strictly bounded for single-dispatch Metal binding.
        coalesce_trailing_rot4_chunks_if_needed();
    }

    // Copy raw packed rot4 K_q, V_q, K_scale, V_scale for [row_start, row_start + count)
    // located inside a single sealed rot4 page.
    template <typename WriterT>
    void copy_rot4_rows_into(int row_start, int count, WriterT& writer) const {
        if (row_start < 0 || count <= 0 || row_start + count > length_) {
            throw std::out_of_range("global KV rot4 raw read out of range");
        }
        const size_t page_idx = static_cast<size_t>(row_start / page_rows_);
        const int page_off = row_start % page_rows_;
        if (page_off + count > page_rows_) {
            throw std::invalid_argument("global KV rot4 raw read crosses page boundary");
        }
        const KvPage& page = *pages_.at(page_idx);
        if (!page.is_rot4()) {
            throw std::logic_error("global KV rot4 raw read requested on BF16 page");
        }
        const Rot4Chunk& chunk = rot4_chunks_.at(static_cast<size_t>(page.rot4_chunk_idx));
        Array blob = chunk.blob;
        if (!blob.is_available()) {
            mx::eval(blob);
        }
        const auto* base = static_cast<const uint8_t*>(blob.data<void>());
        const size_t total_heads = static_cast<size_t>(chunk.cap_rows) * static_cast<size_t>(num_kv_heads_);
        const size_t row_base = static_cast<size_t>(page.rot4_page_offset * page_rows_ + page_off);
        const size_t head_base = row_base * static_cast<size_t>(num_kv_heads_);
        const size_t q_bytes = static_cast<size_t>(count) * static_cast<size_t>(num_kv_heads_) * 64u;
        const size_t s_bytes = static_cast<size_t>(count) * static_cast<size_t>(num_kv_heads_) * 2u;

        const size_t kq_off = head_base * 64u;
        const size_t vq_off = total_heads * 64u + head_base * 64u;
        const size_t ks_off = total_heads * 128u + head_base * 2u;
        const size_t vs_off = total_heads * 130u + head_base * 2u;

        writer.bytes(base + kq_off, q_bytes);
        writer.bytes(base + vq_off, q_bytes);
        writer.bytes(base + ks_off, s_bytes);
        writer.bytes(base + vs_off, s_bytes);
    }

    // Install a pre-assembled Rot4Chunk directly (zero BF16 allocation on snapshot restore).
    void install_rot4_chunk(Rot4Chunk chunk) {
        if (chunk.start_page < 1 || chunk.num_pages <= 0 ||
            chunk.cap_rows != chunk.num_pages * page_rows_) {
            throw std::invalid_argument("invalid Rot4Chunk geometry");
        }
        const size_t end_page = static_cast<size_t>(chunk.start_page + chunk.num_pages);
        if (end_page > pages_.size()) {
            pages_.resize(end_page);
        }
        const int chunk_idx = static_cast<int>(rot4_chunks_.size());
        const int start_p = chunk.start_page;
        const int num_p = chunk.num_pages;
        rot4_chunks_.push_back(std::move(chunk));
        for (int i = 0; i < num_p; ++i) {
            const size_t pidx = static_cast<size_t>(start_p + i);
            if (pages_[pidx] && pages_[pidx]->is_rot4()) {
                --rot4_page_count_;
            }
            pages_[pidx] = KvPage::make_rot4(page_rows_, chunk_idx, i);
            ++rot4_page_count_;
        }
        coalesce_trailing_rot4_chunks_if_needed();
    }

    // Copy raw BF16 K rows followed by V rows for [row_start, row_start + count)
    // synchronously into `writer` across arbitrary `page_rows_` boundaries without
    // allocating intermediate MLX slice/concat arrays.
    template <typename WriterT>
    void copy_raw_rows_into(int row_start, int count, WriterT& writer) const {
        if (row_start < 0 || count < 0 || row_start + count > length_) {
            throw std::out_of_range("global KV raw read out of range");
        }
        if (count == 0) {
            return;
        }
        struct SliceSpan {
            const KvPage* page;
            int page_off;
            int take;
        };
        std::vector<SliceSpan> spans;
        std::vector<Array> pending_eval;
        int pos = row_start;
        int remaining = count;
        while (remaining > 0) {
            const size_t page_idx = static_cast<size_t>(pos / page_rows_);
            const int page_off = pos % page_rows_;
            const KvPage& page = *pages_.at(page_idx);
            const int take = std::min(remaining, page.capacity_rows - page_off);
            if (!page.k.is_available()) {
                pending_eval.push_back(page.k);
            }
            if (!page.v.is_available()) {
                pending_eval.push_back(page.v);
            }
            spans.push_back({&page, page_off, take});
            pos += take;
            remaining -= take;
        }
        if (!pending_eval.empty()) {
            mx::eval(pending_eval);
        }

        const size_t row_bytes =
            static_cast<size_t>(num_kv_heads_) * static_cast<size_t>(head_dim_) * 2u;
        for (const auto& s : spans) {
            const KvPage& page = *s.page;
            const size_t expected_bytes = static_cast<size_t>(page.capacity_rows) * row_bytes;
            auto validate = [&](const Array& arr, const char* which) {
                if (!arr.is_available()) {
                    throw std::runtime_error(std::string("global KV page ") + which + " not evaluated");
                }
                if (arr.dtype() != mx::bfloat16) {
                    throw std::runtime_error(std::string("global KV page ") + which + " dtype must be bfloat16");
                }
                if (!arr.flags().row_contiguous) {
                    throw std::runtime_error(std::string("global KV page ") + which + " must be row-contiguous");
                }
                if (arr.ndim() != 3 || arr.shape(0) != page.capacity_rows ||
                    arr.shape(1) != num_kv_heads_ || arr.shape(2) != head_dim_ ||
                    arr.nbytes() != expected_bytes) {
                    throw std::runtime_error(std::string("global KV page ") + which + " geometry mismatch");
                }
                if (arr.data<void>() == nullptr) {
                    throw std::runtime_error(std::string("global KV page ") + which + " data pointer is null");
                }
            };
            validate(page.k, "K");
            validate(page.v, "V");
        }

        for (const auto& s : spans) {
            const auto* base = static_cast<const uint8_t*>(s.page->k.template data<void>());
            writer.bytes(base + static_cast<size_t>(s.page_off) * row_bytes,
                         static_cast<size_t>(s.take) * row_bytes);
        }
        for (const auto& s : spans) {
            const auto* base = static_cast<const uint8_t*>(s.page->v.template data<void>());
            writer.bytes(base + static_cast<size_t>(s.page_off) * row_bytes,
                         static_cast<size_t>(s.take) * row_bytes);
        }
    }

    void install_page(size_t page_idx, std::shared_ptr<KvPage> page) {
        if (page_idx >= pages_.size()) {
            pages_.resize(page_idx + 1);
        }
        if (pages_[page_idx] && pages_[page_idx]->is_rot4()) {
            --rot4_page_count_;
        }
        pages_[page_idx] = std::move(page);
    }

    void set_length(int new_length) {
        if (new_length < 0 || new_length > capacity_rows()) {
            throw std::out_of_range("global KV length exceeds installed page capacity");
        }
        length_ = new_length;
    }

private:
    void coalesce_trailing_rot4_chunks_if_needed() {
        while (static_cast<int>(rot4_chunks_.size()) >= kRot4MaxBindChunks) {
            constexpr int kCoalesceCount = 8;
            const size_t base = rot4_chunks_.size() - kCoalesceCount;
            std::vector<Array> blobs;
            std::vector<int> caps;
            blobs.reserve(kCoalesceCount);
            caps.reserve(kCoalesceCount);
            int merged_pages = 0;
            int merged_rows = 0;
            const int start_page = rot4_chunks_[base].start_page;
            for (size_t i = base; i < rot4_chunks_.size(); ++i) {
                blobs.push_back(rot4_chunks_[i].blob);
                caps.push_back(rot4_chunks_[i].cap_rows);
                merged_pages += rot4_chunks_[i].num_pages;
                merged_rows += rot4_chunks_[i].cap_rows;
            }
            Array merged_blob = coalesce_rot4_chunks_metal(blobs, caps, num_kv_heads_);
            mx::eval(merged_blob);
            rot4_chunks_.resize(base);
            const int new_idx = static_cast<int>(rot4_chunks_.size());
            rot4_chunks_.push_back(Rot4Chunk{std::move(merged_blob), start_page, merged_pages, merged_rows});
            for (int i = 0; i < merged_pages; ++i) {
                const size_t pidx = static_cast<size_t>(start_page + i);
                if (pidx < pages_.size() && pages_[pidx] && pages_[pidx]->is_rot4()) {
                    pages_[pidx] = KvPage::make_rot4(page_rows_, new_idx, i);
                }
            }
        }
    }

    void unseal_page_to_bf16(size_t page_idx) {
        auto& owner = pages_.at(page_idx);
        if (!owner || !owner->is_rot4()) {
            return;
        }
        const auto& chunk = rot4_chunks_.at(static_cast<size_t>(owner->rot4_chunk_idx));
        auto [kd, vd] = dequant_page_rot4_to_bf16_metal(
            chunk.blob, chunk.cap_rows, owner->rot4_page_offset,
            owner->capacity_rows, num_kv_heads_, head_dim_);
        mx::eval({kd, vd});
        owner = std::make_shared<KvPage>(owner->capacity_rows, std::move(kd), std::move(vd));
        --rot4_page_count_;
    }

    void compact_rot4_chunks() {
        if (rot4_page_count_ <= 0) {
            rot4_chunks_.clear();
            rot4_page_count_ = 0;
            return;
        }
        std::vector<Rot4Chunk> compacted;
        compacted.reserve(rot4_chunks_.size());
        for (size_t ci = 0; ci < rot4_chunks_.size(); ++ci) {
            const auto& chunk = rot4_chunks_[ci];
            int min_off = chunk.num_pages;
            int max_off = -1;
            int live_count = 0;
            int first_page = -1;
            for (size_t p = 0; p < pages_.size(); ++p) {
                if (pages_[p] && pages_[p]->rot4_chunk_idx == static_cast<int>(ci)) {
                    const int off = pages_[p]->rot4_page_offset;
                    if (off < min_off) {
                        min_off = off;
                        first_page = static_cast<int>(p);
                    }
                    max_off = std::max(max_off, off);
                    ++live_count;
                }
            }
            if (live_count == 0) {
                continue;
            }
            const int new_idx = static_cast<int>(compacted.size());
            if (live_count == chunk.num_pages && min_off == 0) {
                compacted.push_back(chunk);
            } else {
                Array sliced = slice_rot4_chunk_metal(
                    chunk.blob, chunk.cap_rows, min_off * page_rows_,
                    live_count * page_rows_, num_kv_heads_);
                mx::eval(sliced);
                compacted.push_back(Rot4Chunk{
                    std::move(sliced), first_page, live_count, live_count * page_rows_});
            }
            for (size_t p = 0; p < pages_.size(); ++p) {
                if (pages_[p] && pages_[p]->rot4_chunk_idx == static_cast<int>(ci)) {
                    const int new_off = pages_[p]->rot4_page_offset - min_off;
                    pages_[p] = KvPage::make_rot4(pages_[p]->capacity_rows, new_idx, new_off);
                }
            }
        }
        rot4_chunks_ = std::move(compacted);
    }

    int num_kv_heads_ = 8;
    int head_dim_ = 128;
    int page_rows_ = kDefaultKvPageRows;
    int max_rows_ = 1048576;
    int length_ = 0;
    int rot4_page_count_ = 0;
    std::vector<std::shared_ptr<KvPage>> pages_;
    std::vector<Rot4Chunk> rot4_chunks_;
};

// Sliding-window KV ring buffer with physical capacity = window_size + slack
// (default 1024 + 16 = 1040). The extra slack guarantees that speculative
// verify writes up to slack rows never overwrite historical window slots, so
// rollback is O(1) integer truncation without copying or corrupting history.
class SwaRingKvCache {
public:
    SwaRingKvCache() = default;
    SwaRingKvCache(int num_kv_heads, int head_dim, int window_size, int slack)
        : num_kv_heads_(num_kv_heads),
          head_dim_(head_dim),
          window_size_(window_size),
          slack_(slack),
          ring_capacity_(window_size + slack) {}

    int num_kv_heads() const { return num_kv_heads_; }
    int head_dim() const { return head_dim_; }
    int window_size() const { return window_size_; }
    int slack() const { return slack_; }
    int ring_capacity() const { return ring_capacity_; }
    int length() const { return length_; }
    bool allocated() const { return k_.has_value(); }

    size_t allocated_bytes() const {
        if (!k_.has_value()) {
            return 0;
        }
        return k_->nbytes() + v_->nbytes();
    }

    void ensure_allocated() {
        if (!k_.has_value()) {
            k_.emplace(mx::zeros({ring_capacity_, num_kv_heads_, head_dim_}, mx::bfloat16));
            v_.emplace(mx::zeros({ring_capacity_, num_kv_heads_, head_dim_}, mx::bfloat16));
        }
    }

    // Append k, v of shape [count, num_kv_heads, head_dim] BF16 into ring slots
    // [length % ring_capacity .. (length + count - 1) % ring_capacity].
    void append(const Array& k, const Array& v) {
        const int count = k.shape(0);
        if (count <= 0) {
            return;
        }
        ensure_allocated();
        Array k_bf16 = k.dtype() == mx::bfloat16 ? k : mx::astype(k, mx::bfloat16);
        Array v_bf16 = v.dtype() == mx::bfloat16 ? v : mx::astype(v, mx::bfloat16);

        // If count exceeds ring_capacity, only the trailing ring_capacity rows survive.
        const int keep = std::min(count, ring_capacity_);
        const int skip = count - keep;
        int src_off = skip;
        int dst_pos = length_ + skip;
        int rem = keep;

        while (rem > 0) {
            const int slot = dst_pos % ring_capacity_;
            const int take = std::min(rem, ring_capacity_ - slot);
            Array k_part = mx::slice(k_bf16, {src_off, 0, 0},
                                     {src_off + take, num_kv_heads_, head_dim_});
            Array v_part = mx::slice(v_bf16, {src_off, 0, 0},
                                     {src_off + take, num_kv_heads_, head_dim_});
            *k_ = mx::slice_update(*k_, k_part, {slot, 0, 0},
                                   {slot + take, num_kv_heads_, head_dim_});
            *v_ = mx::slice_update(*v_, v_part, {slot, 0, 0},
                                   {slot + take, num_kv_heads_, head_dim_});
            src_off += take;
            dst_pos += take;
            rem -= take;
        }
        length_ += count;
        valid_rows_ = std::min(ring_capacity_, valid_rows_ + count);
    }

    // Advance logical length for rows guaranteed to be overwritten before the ring is read.
    void advance_overwritten(int count) {
        if (count < 0) {
            throw std::invalid_argument("SWA ring advance count cannot be negative");
        }
        if (count > 0) {
            valid_rows_ = 0;
        }
        length_ += count;
    }

    int valid_rows() const { return valid_rows_; }

    const Array& raw_k() const { return k_.value(); }
    const Array& raw_v() const { return v_.value(); }

    void retain_roots(std::vector<Array>& out) const {
        if (k_.has_value()) {
            out.push_back(*k_);
            out.push_back(*v_);
        }
    }

    // Read the chronological window [max(0, total_len - window_size), total_len).
    std::pair<Array, Array> read_window(int total_len) const {
        if (total_len <= 0 || !k_.has_value()) {
            return {mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16),
                    mx::zeros({0, num_kv_heads_, head_dim_}, mx::bfloat16)};
        }
        if (total_len > length_) {
            throw std::out_of_range("SWA ring read exceeds length");
        }
        const int start_pos = std::max(0, total_len - window_size_);
        if (start_pos < length_ - valid_rows_) {
            throw std::logic_error("SWA ring read hits pruned rows");
        }
        const int count = total_len - start_pos;
        const int first_slot = start_pos % ring_capacity_;
        if (first_slot + count <= ring_capacity_) {
            return {mx::slice(*k_, {first_slot, 0, 0},
                              {first_slot + count, num_kv_heads_, head_dim_}),
                    mx::slice(*v_, {first_slot, 0, 0},
                              {first_slot + count, num_kv_heads_, head_dim_})};
        }
        const int part1 = ring_capacity_ - first_slot;
        const int part2 = count - part1;
        Array k1 = mx::slice(*k_, {first_slot, 0, 0}, {ring_capacity_, num_kv_heads_, head_dim_});
        Array k2 = mx::slice(*k_, {0, 0, 0}, {part2, num_kv_heads_, head_dim_});
        Array v1 = mx::slice(*v_, {first_slot, 0, 0}, {ring_capacity_, num_kv_heads_, head_dim_});
        Array v2 = mx::slice(*v_, {0, 0, 0}, {part2, num_kv_heads_, head_dim_});
        return {mx::concatenate({k1, k2}, 0), mx::concatenate({v1, v2}, 0)};
    }

    void truncate(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("SWA ring rollback past current length");
        }
        const int rewound = length_ - new_length;
        if (length_ > ring_capacity_ && rewound > slack_) {
            throw std::logic_error("SWA ring rollback exceeds slack capacity");
        }
        valid_rows_ = std::min(new_length, std::max(0, valid_rows_ - rewound));
        length_ = new_length;
    }

    void reset() {
        k_.reset();
        v_.reset();
        length_ = 0;
        valid_rows_ = 0;
    }

    void restore_raw(int new_length, std::optional<Array> k_in, std::optional<Array> v_in) {
        if (new_length < 0) {
            throw std::invalid_argument("SWA ring restore length cannot be negative");
        }
        if (k_in.has_value() != v_in.has_value()) {
            throw std::invalid_argument("SWA ring restore requires both K and V");
        }
        valid_rows_ = k_in.has_value() ? std::min(new_length, ring_capacity_) : 0;
        k_ = std::move(k_in);
        v_ = std::move(v_in);
        length_ = new_length;
    }

private:
    int num_kv_heads_ = 8;
    int head_dim_ = 128;
    int window_size_ = kDefaultSwaWindow;
    int slack_ = kDefaultSwaRingSlack;
    int ring_capacity_ = kDefaultSwaRingCapacity;
    int length_ = 0;
    int valid_rows_ = 0;
    std::optional<Array> k_;
    std::optional<Array> v_;
};

// Causal short-convolution state for one logical visit (4 streams x 3 tokens).
struct SconvLayerState {
    Array k_conv;     // [3, kv_dim] BF16
    Array v_conv;     // [3, kv_dim] BF16
    Array attn_conv;  // [3, hidden_size] BF16
    Array mlp_conv;   // [3, hidden_size] BF16

    SconvLayerState()
        : k_conv(Array(0.0f)),
          v_conv(Array(0.0f)),
          attn_conv(Array(0.0f)),
          mlp_conv(Array(0.0f)) {}

    SconvLayerState(int kv_dim, int hidden_size, int history_len)
        : k_conv(mx::zeros({history_len, kv_dim}, mx::bfloat16)),
          v_conv(mx::zeros({history_len, kv_dim}, mx::bfloat16)),
          attn_conv(mx::zeros({history_len, hidden_size}, mx::bfloat16)),
          mlp_conv(mx::zeros({history_len, hidden_size}, mx::bfloat16)) {}

    void collect_roots(std::vector<Array>& out) const {
        out.push_back(k_conv);
        out.push_back(v_conv);
        out.push_back(attn_conv);
        out.push_back(mlp_conv);
    }

    size_t allocated_bytes() const {
        return k_conv.nbytes() + v_conv.nbytes() + attn_conv.nbytes() + mlp_conv.nbytes();
    }
};

// Hybrid KV slot wrapping either a paged global pool or a 1040-slot SWA ring.
struct HybridKvSlot {
    bool is_global = false;
    PagedKvPool global_pool;
    SwaRingKvCache swa_ring;

    int length() const {
        return is_global ? global_pool.length() : swa_ring.length();
    }

    void append(const Array& k, const Array& v) {
        if (is_global) {
            global_pool.append(k, v);
        } else {
            swa_ring.append(k, v);
        }
    }

    void advance_overwritten(int count) {
        if (is_global) {
            throw std::logic_error("global KV pool does not support advance_overwritten");
        }
        swa_ring.advance_overwritten(count);
    }

    void truncate(int new_length, int rel_extent = kDefaultSwaWindow) {
        if (is_global) {
            global_pool.truncate(new_length, rel_extent);
        } else {
            swa_ring.truncate(new_length);
        }
    }

    void retain_roots(int start, std::vector<Array>& out) const {
        if (is_global) {
            global_pool.retain_append_roots(start, out);
        } else {
            swa_ring.retain_roots(out);
        }
    }

    size_t allocated_bytes() const {
        return is_global ? global_pool.allocated_bytes() : swa_ring.allocated_bytes();
    }

    void reset() {
        if (is_global) {
            global_pool.reset();
        } else {
            swa_ring.reset();
        }
    }
};

// External draft tap capture request (independent of built-in DSpark weights).
struct ExternalTapSpec {
    std::vector<int> layer_ids;
    int window_size = 0;

    bool operator==(const ExternalTapSpec& other) const = default;
};

// Zero-copy rollback snapshot for Inkling2Session.
// Speculation records lengths. Turn savepoints also retain the sliding-window arrays.
// SConv states store functional Array handles (0 bytes copied).
struct StepMark {
    int position = 0;
    std::vector<int> kv_lengths;
    std::vector<SconvLayerState> sconv_states;
    std::vector<int> mtp_kv_lengths;
    std::vector<SwaRingKvCache> swa_rings;
    std::vector<SwaRingKvCache> mtp_swa_rings;
    std::vector<Array> last_target_hiddens;
    bool has_last_target_hiddens = false;
    std::vector<Array> last_external_taps;
    int last_external_tap_valid_start = 0;
    bool dspark_disabled = false;
    bool multimodal = false;
};

// Mutable inference session for one Inkling-2 sequence.
class Inkling2Session {
public:
    explicit Inkling2Session(const Inkling2Config& config) : config_(config) {
        config_.validate();
        reset();
    }

    const Inkling2Config& config() const { return config_; }
    int position() const { return position_; }
    void set_position(int pos) { position_ = pos; }

    HybridKvSlot& kv_slot(int cache_id) {
        return kv_slots_.at(static_cast<size_t>(cache_id));
    }

    const HybridKvSlot& kv_slot(int cache_id) const {
        return kv_slots_.at(static_cast<size_t>(cache_id));
    }

    SconvLayerState& sconv_state(int cache_id) {
        return sconv_states_.at(static_cast<size_t>(cache_id));
    }

    const SconvLayerState& sconv_state(int cache_id) const {
        return sconv_states_.at(static_cast<size_t>(cache_id));
    }

    HybridKvSlot& mtp_kv(int mtp_layer) {
        return mtp_kv_slots_.at(static_cast<size_t>(mtp_layer));
    }

    const HybridKvSlot& mtp_kv(int mtp_layer) const {
        return mtp_kv_slots_.at(static_cast<size_t>(mtp_layer));
    }

    bool dspark_disabled() const { return dspark_disabled_; }
    void disable_dspark() {
        dspark_disabled_ = true;
        set_last_target_hiddens({});
    }

    bool is_multimodal() const { return multimodal_; }
    void mark_multimodal() { multimodal_ = true; }

    bool has_last_target_hiddens() const { return has_last_target_hiddens_; }
    const std::vector<Array>& last_target_hiddens() const { return last_target_hiddens_; }

    void set_last_target_hiddens(std::vector<Array> hiddens) {
        last_target_hiddens_ = std::move(hiddens);
        has_last_target_hiddens_ = !last_target_hiddens_.empty();
    }

    bool has_external_taps() const { return external_taps_.has_value(); }
    const std::optional<ExternalTapSpec>& external_taps() const { return external_taps_; }

    void set_external_taps(ExternalTapSpec spec) {
        external_taps_ = std::move(spec);
        last_external_taps_.clear();
        last_external_tap_valid_start_ = 0;
    }

    void clear_external_taps() {
        external_taps_.reset();
        last_external_taps_.clear();
        last_external_tap_valid_start_ = 0;
    }

    void set_last_external_taps(std::vector<Array> taps, int valid_tail_start = 0) {
        last_external_taps_ = std::move(taps);
        last_external_tap_valid_start_ = valid_tail_start;
    }

    std::vector<Array> take_external_taps(int* out_valid_tail_start = nullptr) {
        if (out_valid_tail_start) {
            *out_valid_tail_start = last_external_tap_valid_start_;
        }
        std::vector<Array> out = std::move(last_external_taps_);
        last_external_taps_.clear();
        last_external_tap_valid_start_ = 0;
        return out;
    }

    void collect_state_roots(std::vector<Array>& out) const {
        for (const auto& sc : sconv_states_) {
            sc.collect_roots(out);
        }
        for (const auto& kv : kv_slots_) {
            if (!kv.is_global) {
                kv.swa_ring.retain_roots(out);
            }
        }
        for (const auto& mkv : mtp_kv_slots_) {
            if (!mkv.is_global) {
                mkv.swa_ring.retain_roots(out);
            }
        }
        for (const auto& h : last_target_hiddens_) {
            out.push_back(h);
        }
        for (const auto& h : last_external_taps_) {
            out.push_back(h);
        }
    }

    StepMark capture_step_mark(bool retain_rings = false) const {
        StepMark mark;
        mark.position = position_;
        mark.kv_lengths.reserve(kv_slots_.size());
        for (const auto& kv : kv_slots_) {
            mark.kv_lengths.push_back(kv.length());
            if (retain_rings && !kv.is_global) mark.swa_rings.push_back(kv.swa_ring);
        }
        mark.sconv_states = sconv_states_;
        mark.mtp_kv_lengths.reserve(mtp_kv_slots_.size());
        for (const auto& mkv : mtp_kv_slots_) {
            mark.mtp_kv_lengths.push_back(mkv.length());
            if (retain_rings && !mkv.is_global) mark.mtp_swa_rings.push_back(mkv.swa_ring);
        }
        mark.last_target_hiddens = last_target_hiddens_;
        mark.has_last_target_hiddens = has_last_target_hiddens_;
        mark.last_external_taps = last_external_taps_;
        mark.last_external_tap_valid_start = last_external_tap_valid_start_;
        mark.dspark_disabled = dspark_disabled_;
        mark.multimodal = multimodal_;
        return mark;
    }

    void restore_step_mark(const StepMark& mark) {
        if (mark.kv_lengths.size() != kv_slots_.size() ||
            mark.sconv_states.size() != sconv_states_.size() ||
            mark.mtp_kv_lengths.size() != mtp_kv_slots_.size()) {
            throw std::logic_error("StepMark shape mismatch with Inkling2Session");
        }
        position_ = mark.position;
        const auto restore = [rel = config_.rel_extent](auto& slots, const auto& lengths, const auto& rings) {
            size_t ring = 0;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (!slots[i].is_global && !rings.empty()) {
                    slots[i].swa_ring = rings.at(ring++);
                } else {
                    slots[i].truncate(lengths[i], rel);
                }
            }
        };
        restore(kv_slots_, mark.kv_lengths, mark.swa_rings);
        sconv_states_ = mark.sconv_states;
        restore(mtp_kv_slots_, mark.mtp_kv_lengths, mark.mtp_swa_rings);
        last_target_hiddens_ = mark.last_target_hiddens;
        has_last_target_hiddens_ = mark.has_last_target_hiddens;
        last_external_taps_ = mark.last_external_taps;
        last_external_tap_valid_start_ = mark.last_external_tap_valid_start;
        dspark_disabled_ = mark.dspark_disabled;
        multimodal_ = mark.multimodal;
    }

    // Nested SQL-style savepoint stack (depth <= 2) matching SessionTransaction.
    uint64_t savepoint() {
        if (savepoints_.size() >= kMaxSavepointDepth) {
            throw std::logic_error("Inkling2Session transactions nest at most two levels");
        }
        const uint64_t id = ++next_savepoint_id_;
        savepoints_.push_back({id, capture_step_mark(true)});
        return id;
    }

    void rollback(uint64_t id) {
        const size_t idx = find_savepoint(id);
        savepoints_.resize(idx + 1);
        restore_step_mark(savepoints_[idx].mark);
    }

    void commit(uint64_t id) {
        const size_t idx = find_savepoint(id);
        savepoints_.resize(idx);
    }

    size_t savepoint_depth() const { return savepoints_.size(); }

    int min_pinned_position() const {
        int safe = position_;
        for (const auto& sp : savepoints_) {
            safe = std::min(safe, sp.mark.position);
        }
        return safe;
    }

    bool has_rot4_pages() const {
        for (const auto& kv : kv_slots_) {
            if (kv.is_global && kv.global_pool.has_rot4_pages()) {
                return true;
            }
        }
        return false;
    }

    void seal_eligible_remote_pages() {
        if (multimodal_) {
            return;
        }
        const int safe_pos = min_pinned_position();
        for (auto& kv : kv_slots_) {
            if (kv.is_global) {
                kv.global_pool.seal_eligible_remote_pages(safe_pos, config_.rel_extent);
            }
        }
    }

    void reset() {
        position_ = 0;
        dspark_disabled_ = false;
        multimodal_ = false;
        set_last_target_hiddens({});
        last_external_taps_.clear();
        last_external_tap_valid_start_ = 0;
        savepoints_.clear();

        const int visits = config_.num_visits();
        kv_slots_.clear();
        kv_slots_.resize(static_cast<size_t>(visits));
        for (int cid = 0; cid < visits; ++cid) {
            auto& slot = kv_slots_[static_cast<size_t>(cid)];
            slot.is_global = config_.is_global_cache_slot(cid);
            if (slot.is_global) {
                slot.global_pool = PagedKvPool(
                    config_.num_key_value_heads, config_.head_dim,
                    config_.kv_page_rows, config_.max_position_embeddings);
            } else {
                slot.swa_ring = SwaRingKvCache(
                    config_.num_key_value_heads, config_.head_dim,
                    config_.sliding_window_size, config_.swa_ring_slack);
            }
        }

        sconv_states_.clear();
        sconv_states_.reserve(static_cast<size_t>(visits));
        for (int cid = 0; cid < visits; ++cid) {
            sconv_states_.emplace_back(
                config_.kv_dim(), config_.hidden_size, config_.conv_history_len());
        }

        mtp_kv_slots_.clear();
        if (config_.has_mtp) {
            mtp_kv_slots_.resize(static_cast<size_t>(config_.mtp_num_layers));
            for (int l = 0; l < config_.mtp_num_layers; ++l) {
                auto& slot = mtp_kv_slots_[static_cast<size_t>(l)];
                slot.swa_ring = SwaRingKvCache(
                    config_.num_key_value_heads, config_.head_dim,
                    config_.mtp_window_size(l), config_.swa_ring_slack);
            }
        }
    }

private:
    struct SavepointFrame {
        uint64_t id = 0;
        StepMark mark;
    };

    size_t find_savepoint(uint64_t id) const {
        for (size_t i = 0; i < savepoints_.size(); ++i) {
            if (savepoints_[i].id == id) {
                return i;
            }
        }
        throw std::invalid_argument("unknown or released Inkling2Session savepoint");
    }

    Inkling2Config config_;
    int position_ = 0;
    bool dspark_disabled_ = false;
    bool multimodal_ = false;
    bool has_last_target_hiddens_ = false;
    std::vector<Array> last_target_hiddens_;
    std::optional<ExternalTapSpec> external_taps_;
    std::vector<Array> last_external_taps_;
    int last_external_tap_valid_start_ = 0;
    std::vector<HybridKvSlot> kv_slots_;
    std::vector<SconvLayerState> sconv_states_;
    std::vector<HybridKvSlot> mtp_kv_slots_;
    std::vector<SavepointFrame> savepoints_;
    uint64_t next_savepoint_id_ = 0;
};

}  // namespace vf::inkling2
