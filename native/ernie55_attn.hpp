#pragma once

// ERNIE 5.5 Flash Preview native attention:
//   - 37-layer HCA-C128 (16x YaRN interleaved RoPE, FP32 block-128 compressor,
//     paged global compressed KV pool, COW SWA-128 ring, attn_sink, VHA, inv_rope)
//   - 6-layer MLA-DSA (interleaved plain RoPE, paged latent pool, NeoX+Hadamard
//     Lightning Indexer with chunked top-2048 + near-128 dedup, absorbed sparse MLA,
//     softmax_offset sink, VHA)
//   - Exact prefix commit and rollback across block and window boundaries

#include "ernie55_types.hpp"
#include "bailing_quant.hpp"
#include "metal_kernel.hpp"

#include <span>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::ernie55 {

namespace mx = mlx::core;
using Array = mx::array;
using LinearWeight = vf::bailing::LinearWeight;

inline constexpr int kDefaultHcaPageRows = 1024;
inline constexpr int kDefaultMlaPageRows = 4096;
inline constexpr int kDefaultSwaSlack = 16;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Ernie55AttnConfig {
    int hidden_size = 4096;
    int num_hidden_layers = 43;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    float index_layer_norm_eps = 1e-6f;

    // Layer schedule: 128 for HCA-C128, -2 for MLA-DSA.
    std::vector<int> compress_ratios;

    // HCA-C128 geometry.
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int qk_nope_head_dim = 448;
    int qk_rope_head_dim = 64;
    int v_head_dim = 512;
    int q_lora_rank = 1024;
    int o_groups = 8;
    int o_lora_rank = 1024;
    int sliding_window = 128;
    int compress_ratio = 128;
    float compress_rope_theta = 160000.0f;
    float yarn_factor = 16.0f;
    int original_max_position_embeddings = 65536;
    int yarn_beta_fast = 32;
    int yarn_beta_slow = 1;
    float yarn_mscale = 1.0f;
    int vha_rank = 16;
    int hca_global_page_rows = kDefaultHcaPageRows;
    int hca_swa_ring_slack = kDefaultSwaSlack;

    // MLA-DSA + Lightning Indexer geometry.
    int mla_num_attention_heads = 64;
    int mla_q_lora_rank = 1024;
    int mla_kv_lora_rank = 512;
    int mla_qk_nope_head_dim = 192;
    int mla_qk_rope_head_dim = 64;
    int mla_v_head_dim = 256;
    float mla_rope_theta = 8000000.0f;
    int index_n_heads = 64;
    int index_head_dim = 128;
    int index_rope_dim = 64;
    int index_topk = 2048;
    int mla_sliding_window = 128;
    int mla_page_rows = kDefaultMlaPageRows;

    bool is_mla_layer(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) {
            throw std::out_of_range("layer index out of range for compress_ratios");
        }
        return compress_ratios[static_cast<size_t>(layer)] == -2;
    }

    bool is_hca_layer(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) {
            throw std::out_of_range("layer index out of range for compress_ratios");
        }
        return compress_ratios[static_cast<size_t>(layer)] > 0;
    }

    int hca_heads_per_group() const { return num_attention_heads / o_groups; }
    int hca_o_group_in_dim() const { return hca_heads_per_group() * head_dim; }
    int hca_swa_ring_size() const { return sliding_window + hca_swa_ring_slack; }
    int mla_latent_stride() const { return mla_kv_lora_rank + mla_qk_rope_head_dim; }
    int mla_max_selected() const { return index_topk + mla_sliding_window; }

    static Ernie55AttnConfig production() {
        Ernie55AttnConfig c;
        c.compress_ratios.assign(static_cast<size_t>(c.num_hidden_layers), 128);
        for (int l = 7; l < c.num_hidden_layers; l += 7) {
            c.compress_ratios[static_cast<size_t>(l)] = -2;
        }
        return c;
    }

    static Ernie55AttnConfig mini_synthetic(int c_ratio = 128, int swa_win = 128, int topk = 2048) {
        Ernie55AttnConfig c;
        c.hidden_size = 128;
        c.num_hidden_layers = 4;
        c.max_position_embeddings = 1048576;
        c.compress_ratios = {c_ratio, c_ratio, c_ratio, -2};

        c.num_attention_heads = 16;
        c.num_key_value_heads = 1;
        c.head_dim = 128;
        c.qk_nope_head_dim = 64;
        c.qk_rope_head_dim = 64;
        c.v_head_dim = 128;
        c.q_lora_rank = 64;
        c.o_groups = 4;
        c.o_lora_rank = 128;
        c.sliding_window = swa_win;
        c.compress_ratio = c_ratio;
        c.vha_rank = 8;
        c.hca_global_page_rows = 4;
        c.hca_swa_ring_slack = 16;

        c.mla_num_attention_heads = 16;
        c.mla_q_lora_rank = 64;
        c.mla_kv_lora_rank = 128;
        c.mla_qk_nope_head_dim = 64;
        c.mla_qk_rope_head_dim = 64;
        c.mla_v_head_dim = 64;
        c.index_n_heads = 16;
        c.index_head_dim = 128;
        c.index_rope_dim = 64;
        c.index_topk = topk;
        c.mla_sliding_window = swa_win;
        c.mla_page_rows = 64;
        return c;
    }

    void validate() const {
        if (hidden_size <= 0 || num_hidden_layers <= 0 || max_position_embeddings <= 0 ||
            static_cast<int>(compress_ratios.size()) < num_hidden_layers) {
            throw std::invalid_argument("invalid ERNIE 5.5 base attention dimensions");
        }
        if (num_attention_heads <= 0 || head_dim <= 0 || (head_dim % 32) != 0 ||
            qk_rope_head_dim <= 0 || (qk_rope_head_dim % 2) != 0 ||
            qk_nope_head_dim + qk_rope_head_dim != head_dim || v_head_dim != head_dim ||
            q_lora_rank <= 0 || o_groups <= 0 || (num_attention_heads % o_groups) != 0 ||
            o_lora_rank <= 0 || sliding_window <= 0 || compress_ratio <= 0 ||
            vha_rank <= 0 || hca_global_page_rows <= 0 || hca_swa_ring_slack < 1) {
            throw std::invalid_argument("invalid ERNIE 5.5 HCA geometry");
        }
        if (mla_num_attention_heads <= 0 || mla_q_lora_rank <= 0 ||
            mla_kv_lora_rank <= 0 || (mla_kv_lora_rank % 32) != 0 ||
            mla_qk_nope_head_dim <= 0 || mla_qk_rope_head_dim <= 0 ||
            (mla_qk_rope_head_dim % 32) != 0 || mla_v_head_dim <= 0 ||
            index_n_heads <= 0 || index_head_dim <= 0 ||
            (index_head_dim & (index_head_dim - 1)) != 0 ||
            index_rope_dim <= 0 || index_rope_dim > index_head_dim ||
            (index_rope_dim % 2) != 0 || index_topk <= 0 ||
            mla_sliding_window <= 0 || mla_page_rows <= 0) {
            throw std::invalid_argument("invalid ERNIE 5.5 MLA-DSA geometry");
        }
    }
};

// ---------------------------------------------------------------------------
// Weight structures
// ---------------------------------------------------------------------------

struct Ernie55HcaWeights {
    LinearWeight linear_q_down_proj;       // [q_lora_rank, hidden_size]
    Array q_layernorm;                     // [q_lora_rank] BF16
    LinearWeight linear_q_up_proj;         // [num_attention_heads * head_dim, q_lora_rank]
    LinearWeight linear_kv_proj;           // [head_dim, hidden_size]
    Array kv_layernorm;                    // [head_dim] BF16
    Array attn_sink;                       // [num_attention_heads] F32
    Array compressor_ape;                  // [compress_ratio, head_dim] F32
    LinearWeight compressor_linear_wgate;  // [head_dim, hidden_size]
    LinearWeight compressor_linear_wkv;    // [head_dim, hidden_size]
    Array compressor_norm;                 // [head_dim] BF16
    Array vha_postmix_U;                   // [num_attention_heads, vha_rank] BF16
    Array vha_postmix_V;                   // [num_attention_heads, vha_rank] BF16
    LinearWeight linear_o_group_proj;      // [o_groups * o_lora_rank, o_group_in_dim]
    LinearWeight gate_proj;                // [o_groups * o_lora_rank, q_lora_rank]
    LinearWeight o_proj;                   // [hidden_size, o_groups * o_lora_rank]

    mutable std::vector<LinearWeight> cached_o_groups;

    Ernie55HcaWeights()
        : q_layernorm(Array(0.0f)),
          kv_layernorm(Array(0.0f)),
          attn_sink(Array(0.0f)),
          compressor_ape(Array(0.0f)),
          compressor_norm(Array(0.0f)),
          vha_postmix_U(Array(0.0f)),
          vha_postmix_V(Array(0.0f)) {}

    void invalidate_cache() const { cached_o_groups.clear(); }

    const std::vector<LinearWeight>& o_group_weights(const Ernie55AttnConfig& cfg) const {
        if (static_cast<int>(cached_o_groups.size()) == cfg.o_groups) {
            return cached_o_groups;
        }
        const int g_count = cfg.o_groups;
        const int g_out = cfg.o_lora_rank;
        const int g_in = cfg.hca_o_group_in_dim();
        if (linear_o_group_proj.out_dim != g_count * g_out ||
            linear_o_group_proj.in_dim != g_in) {
            throw std::invalid_argument("linear_o_group_proj shape mismatch");
        }
        cached_o_groups.clear();
        cached_o_groups.reserve(static_cast<size_t>(g_count));
        for (int g = 0; g < g_count; ++g) {
            const int r0 = g * g_out;
            const int r1 = (g + 1) * g_out;
            if (linear_o_group_proj.format == vf::bailing::WeightFormat::dense) {
                Array w_g = mx::slice(linear_o_group_proj.weight, {r0, 0}, {r1, g_in});
                cached_o_groups.push_back(LinearWeight::make_dense(w_g));
            } else if (linear_o_group_proj.format == vf::bailing::WeightFormat::fp8_block_128) {
                if ((g_out % vf::bailing::kFp8BlockSize) != 0) {
                    throw std::invalid_argument("FP8 o_group output rows must be divisible by 128");
                }
                const int sr0 = r0 / vf::bailing::kFp8BlockSize;
                const int sr1 = r1 / vf::bailing::kFp8BlockSize;
                const int kb = linear_o_group_proj.scales.shape(1);
                Array w_g = mx::slice(linear_o_group_proj.weight, {r0, 0}, {r1, g_in});
                Array s_g = mx::slice(linear_o_group_proj.scales, {sr0, 0}, {sr1, kb});
                cached_o_groups.push_back(LinearWeight::make_fp8_block(w_g, s_g));
            } else {
                const int gs = linear_o_group_proj.group_size;
                const int cols_packed = linear_o_group_proj.weight.shape(1);
                const int cols_sc = linear_o_group_proj.scales.shape(1);
                Array w_g = mx::slice(linear_o_group_proj.weight, {r0, 0}, {r1, cols_packed});
                Array s_g = mx::slice(linear_o_group_proj.scales, {r0, 0}, {r1, cols_sc});
                Array b_g = mx::slice(linear_o_group_proj.biases, {r0, 0}, {r1, cols_sc});
                cached_o_groups.push_back(
                    LinearWeight::make_affine(w_g, s_g, b_g, linear_o_group_proj.bits, gs));
            }
        }
        return cached_o_groups;
    }
};

struct Ernie55MlaDsaWeights {
    LinearWeight q_a_proj;               // [mla_q_lora_rank, hidden_size]
    Array q_a_layernorm;                 // [mla_q_lora_rank] BF16
    LinearWeight q_b_proj;               // [H * (nope + rope), mla_q_lora_rank]
    LinearWeight kv_a_proj_with_mqa;     // [mla_kv_lora_rank + mla_qk_rope_head_dim, hidden_size]
    Array kv_a_layernorm;                // [mla_kv_lora_rank] BF16
    LinearWeight kv_b_proj;              // [H * (nope + v_head_dim), mla_kv_lora_rank]
    Array softmax_offset;                // [H] BF16 or F32
    LinearWeight indexer_wq_b;           // [index_n_heads * index_head_dim, mla_q_lora_rank]
    LinearWeight indexer_wk;             // [index_head_dim, hidden_size]
    Array indexer_k_norm_weight;         // [index_head_dim] BF16
    Array indexer_k_norm_bias;           // [index_head_dim] BF16
    LinearWeight indexer_weights_proj;   // [index_n_heads, hidden_size]
    Array vha_postmix_U;                 // [H, vha_rank] BF16
    Array vha_postmix_V;                 // [H, vha_rank] BF16
    LinearWeight gate_proj;              // [H * mla_v_head_dim, mla_q_lora_rank]
    LinearWeight o_proj;                 // [hidden_size, H * mla_v_head_dim]

    mutable std::optional<Array> cached_w_uk;
    mutable std::optional<Array> cached_w_uv_t;
    mutable std::optional<Array> cached_softmax_offset_f32;

    Ernie55MlaDsaWeights()
        : q_a_layernorm(Array(0.0f)),
          kv_a_layernorm(Array(0.0f)),
          softmax_offset(Array(0.0f)),
          indexer_k_norm_weight(Array(0.0f)),
          indexer_k_norm_bias(Array(0.0f)),
          vha_postmix_U(Array(0.0f)),
          vha_postmix_V(Array(0.0f)) {}

    void invalidate_cache() const {
        cached_w_uk.reset();
        cached_w_uv_t.reset();
        cached_softmax_offset_f32.reset();
    }

    std::pair<Array, Array> decompose_kv_b(const Ernie55AttnConfig& cfg) const {
        if (cached_w_uk && cached_w_uv_t) {
            return {*cached_w_uk, *cached_w_uv_t};
        }
        Array kv_b = kv_b_proj.dequantize_f32();
        const int h = cfg.mla_num_attention_heads;
        const int nope = cfg.mla_qk_nope_head_dim;
        const int vdim = cfg.mla_v_head_dim;
        const int r_kv = cfg.mla_kv_lora_rank;
        if (kv_b.shape(0) != h * (nope + vdim) || kv_b.shape(1) != r_kv) {
            throw std::invalid_argument("kv_b_proj shape mismatch");
        }
        Array r = mx::reshape(kv_b, {h, nope + vdim, r_kv});
        Array w_uk = mx::contiguous(mx::slice(r, {0, 0, 0}, {h, nope, r_kv}));
        Array w_uv = mx::contiguous(mx::slice(r, {0, nope, 0}, {h, nope + vdim, r_kv}));
        Array w_uv_t = mx::contiguous(mx::transpose(w_uv, {0, 2, 1}));
        cached_w_uk = w_uk;
        cached_w_uv_t = w_uv_t;
        return {w_uk, w_uv_t};
    }

    Array softmax_offset_f32() const {
        if (!cached_softmax_offset_f32) {
            cached_softmax_offset_f32 = mx::contiguous(
                softmax_offset.dtype() == mx::float32
                    ? softmax_offset
                    : mx::astype(softmax_offset, mx::float32));
        }
        return *cached_softmax_offset_f32;
    }
};

// ---------------------------------------------------------------------------
// Fixed-page incremental BF16 pool and COW SWA ring
// ---------------------------------------------------------------------------

struct PagedBf16Page {
    Array rows;  // [capacity_rows, dim] BF16
    int capacity_rows = 0;

    PagedBf16Page(int cap_rows, int dim)
        : rows(mx::zeros({cap_rows, dim}, mx::bfloat16)), capacity_rows(cap_rows) {}

    PagedBf16Page(const PagedBf16Page& other)
        : rows(mx::copy(other.rows)), capacity_rows(other.capacity_rows) {}
};

struct PagedPoolMark {
    int length = 0;
    std::vector<std::shared_ptr<PagedBf16Page>> pages;
};

class PagedBf16Pool {
public:
    PagedBf16Pool() = default;
    PagedBf16Pool(int dim, int page_rows, int max_rows)
        : dim_(dim), page_rows_(page_rows), max_rows_(max_rows) {}

    int dim() const { return dim_; }
    int page_rows() const { return page_rows_; }
    int max_rows() const { return max_rows_; }
    int length() const { return length_; }
    size_t page_count() const { return pages_.size(); }

    int capacity_rows() const {
        int cap = 0;
        for (const auto& p : pages_) {
            cap += p->capacity_rows;
        }
        return cap;
    }

    size_t allocated_bytes() const {
        return static_cast<size_t>(capacity_rows()) * static_cast<size_t>(dim_) * sizeof(uint16_t);
    }

    const PagedBf16Page* page_ptr(size_t idx) const {
        return idx < pages_.size() ? pages_[idx].get() : nullptr;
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

    void ensure_capacity(int needed) {
        if (max_rows_ > 0 && needed > max_rows_) {
            throw std::length_error("paged pool append exceeds max_position_embeddings");
        }
        while (capacity_rows() < needed) {
            const int remaining = max_rows_ > 0 ? (max_rows_ - capacity_rows()) : page_rows_;
            const int alloc_rows = std::min(page_rows_, remaining);
            pages_.push_back(std::make_shared<PagedBf16Page>(alloc_rows, dim_));
        }
    }

    void append(const Array& src) {
        const int count = src.shape(0);
        if (count <= 0) {
            return;
        }
        if (src.ndim() != 2 || src.shape(1) != dim_) {
            throw std::invalid_argument("paged pool append shape mismatch");
        }
        const int end = length_ + count;
        ensure_capacity(end);

        Array src_bf16 = src.dtype() == mx::bfloat16 ? src : mx::astype(src, mx::bfloat16);
        int src_off = 0;
        int dst_pos = length_;
        while (src_off < count) {
            const int page_idx = dst_pos / page_rows_;
            const int page_off = dst_pos % page_rows_;
            auto& owner = pages_[static_cast<size_t>(page_idx)];
            if (owner.use_count() > 1) {
                owner = std::make_shared<PagedBf16Page>(*owner);
            }
            auto& page = *owner;
            const int take = std::min(count - src_off, page.capacity_rows - page_off);
            Array part = (src_off == 0 && take == count)
                             ? src_bf16
                             : mx::slice(src_bf16, {src_off, 0}, {src_off + take, dim_});
            page.rows = mx::slice_update(page.rows, part, {page_off, 0}, {page_off + take, dim_});
            src_off += take;
            dst_pos += take;
        }
        length_ = end;
    }

    void truncate(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("paged pool truncate past current length");
        }
        length_ = new_length;
    }

    PagedPoolMark capture_mark() const { return {length_, pages_}; }

    void restore_mark(const PagedPoolMark& mark) {
        if (mark.length < 0) {
            throw std::logic_error("invalid paged pool mark");
        }
        length_ = mark.length;
        pages_ = mark.pages;
    }

    void collect_roots(std::vector<Array>& out) const {
        for (const auto& p : pages_) {
            out.push_back(p->rows);
        }
    }

    // Materialize [0, count) on host/GPU for test verification only.
    Array read_prefix_eval(int count) const {
        if (count <= 0) {
            return mx::zeros({0, dim_}, mx::bfloat16);
        }
        if (count > length_) {
            throw std::out_of_range("paged pool read exceeds length");
        }
        std::vector<Array> parts;
        for (size_t i = 0; i < pages_.size(); ++i) {
            const int take = page_valid_rows(i, count);
            if (take <= 0) {
                break;
            }
            parts.push_back(mx::slice(pages_[i]->rows, {0, 0}, {take, dim_}));
        }
        Array out = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
        out = mx::contiguous(out);
        mx::eval(out);
        return out;
    }

    void reset() {
        pages_.clear();
        length_ = 0;
    }

private:
    int dim_ = 0;
    int page_rows_ = kDefaultMlaPageRows;
    int max_rows_ = 1048576;
    int length_ = 0;
    std::vector<std::shared_ptr<PagedBf16Page>> pages_;
};

struct HcaSwaPage {
    Array rows;  // [ring_size, head_dim] BF16
    int ring_size = 0;

    HcaSwaPage(int slots, int head_dim)
        : rows(mx::zeros({slots, head_dim}, mx::bfloat16)), ring_size(slots) {}
    HcaSwaPage(const HcaSwaPage& other)
        : rows(mx::copy(other.rows)), ring_size(other.ring_size) {}
};

struct HcaSwaMark {
    int length = 0;
    std::shared_ptr<HcaSwaPage> page;
};

class HcaSwaRing {
public:
    HcaSwaRing() = default;
    HcaSwaRing(int ring_size, int window_size, int head_dim)
        : ring_size_(ring_size),
          window_size_(window_size),
          head_dim_(head_dim),
          page_(std::make_shared<HcaSwaPage>(ring_size, head_dim)) {}

    int ring_size() const { return ring_size_; }
    int window_size() const { return window_size_; }
    int head_dim() const { return head_dim_; }
    int length() const { return length_; }

    Array ring_array() const {
        if (!page_) {
            return mx::zeros({1, head_dim_}, mx::bfloat16);
        }
        return page_->rows;
    }

    Array read_recent_chronological(int count) const {
        const int valid = std::min(count, std::min(length_, window_size_));
        if (valid <= 0 || !page_) {
            return mx::zeros({0, head_dim_}, mx::bfloat16);
        }
        const int start = length_ - valid;
        const int s0 = start % ring_size_;
        const Array& full = page_->rows;
        if (s0 + valid <= ring_size_) {
            return mx::slice(full, {s0, 0}, {s0 + valid, head_dim_});
        }
        return mx::concatenate({mx::slice(full, {s0, 0}, {ring_size_, head_dim_}),
                                mx::slice(full, {0, 0}, {s0 + valid - ring_size_, head_dim_})}, 0);
    }

    void write_rows(int start_pos, const Array& rows) {
        const int count = rows.shape(0);
        if (count <= 0) {
            return;
        }
        if (!page_) {
            page_ = std::make_shared<HcaSwaPage>(ring_size_, head_dim_);
        } else if (page_.use_count() > 1) {
            page_ = std::make_shared<HcaSwaPage>(*page_);
        }
        Array src = rows.dtype() == mx::bfloat16 ? rows : mx::astype(rows, mx::bfloat16);
        const int keep = std::min(count, ring_size_);
        const int src_base = count - keep;
        const int pos_base = start_pos + src_base;

        int written = 0;
        while (written < keep) {
            const int slot = (pos_base + written) % ring_size_;
            const int take = std::min(keep - written, ring_size_ - slot);
            Array chunk = (src_base + written == 0 && take == count)
                              ? src
                              : mx::slice(src, {src_base + written, 0},
                                          {src_base + written + take, head_dim_});
            page_->rows = mx::slice_update(page_->rows, chunk, {slot, 0}, {slot + take, head_dim_});
            written += take;
        }
        if (start_pos + count > length_) {
            length_ = start_pos + count;
        }
    }

    void truncate_zero_copy(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("SWA ring rollback past current length");
        }
        if (length_ - new_length > (ring_size_ - window_size_)) {
            throw std::logic_error("SWA ring zero-copy rollback exceeds slack");
        }
        length_ = new_length;
    }

    HcaSwaMark capture_mark() const { return {length_, page_}; }

    void restore_mark(const HcaSwaMark& mark) {
        if (mark.length < 0) {
            throw std::logic_error("invalid SWA ring mark");
        }
        length_ = mark.length;
        page_ = mark.page;
    }

    void collect_roots(std::vector<Array>& out) const {
        if (page_) {
            out.push_back(page_->rows);
        }
    }

    void reset() {
        length_ = 0;
        page_ = std::make_shared<HcaSwaPage>(ring_size_, head_dim_);
    }

private:
    int ring_size_ = 144;
    int window_size_ = 128;
    int head_dim_ = 512;
    int length_ = 0;
    std::shared_ptr<HcaSwaPage> page_;
};

// Two [compress_ratio, head_dim] FP32 staging windows (KV + gate).
struct HcaPendingBlock {
    Array kv_f32;
    Array gate_f32;
    int compress_ratio = 128;
    int head_dim = 512;

    HcaPendingBlock(int c_ratio, int d)
        : kv_f32(mx::zeros({c_ratio, d}, mx::float32)),
          gate_f32(mx::zeros({c_ratio, d}, mx::float32)),
          compress_ratio(c_ratio),
          head_dim(d) {}

    HcaPendingBlock(const HcaPendingBlock& other)
        : kv_f32(mx::copy(other.kv_f32)),
          gate_f32(mx::copy(other.gate_f32)),
          compress_ratio(other.compress_ratio),
          head_dim(other.head_dim) {}
};

struct Ernie55HcaMark {
    int total_tokens = 0;
    PagedPoolMark global_mark;
    HcaSwaMark swa_mark;
    std::shared_ptr<HcaPendingBlock> pending;
    std::shared_ptr<HcaPendingBlock> prev_completed;
};

struct Ernie55HcaState {
    int compress_ratio = 128;
    int head_dim = 512;
    int swa_slack = kDefaultSwaSlack;
    int total_tokens = 0;
    PagedBf16Pool global_pool;
    HcaSwaRing swa_ring;
    std::shared_ptr<HcaPendingBlock> pending;
    std::shared_ptr<HcaPendingBlock> prev_completed;

    Ernie55HcaState() = default;
    explicit Ernie55HcaState(const Ernie55AttnConfig& cfg)
        : compress_ratio(cfg.compress_ratio),
          head_dim(cfg.head_dim),
          swa_slack(cfg.hca_swa_ring_slack),
          global_pool(cfg.head_dim, cfg.hca_global_page_rows,
                      std::max(1, cfg.max_position_embeddings / cfg.compress_ratio)),
          swa_ring(cfg.hca_swa_ring_size(), cfg.sliding_window, cfg.head_dim),
          pending(std::make_shared<HcaPendingBlock>(cfg.compress_ratio, cfg.head_dim)) {}

    int pending_count() const { return total_tokens % compress_ratio; }
    int global_count() const { return total_tokens / compress_ratio; }

    size_t staging_bytes() const {
        size_t bytes = 0;
        if (pending) {
            bytes += static_cast<size_t>(compress_ratio) * static_cast<size_t>(head_dim) * 8u;
        }
        return bytes;
    }

    Ernie55HcaMark capture_mark() const {
        return {total_tokens, global_pool.capture_mark(), swa_ring.capture_mark(),
                pending, prev_completed};
    }

    void restore_mark(const Ernie55HcaMark& mark) {
        total_tokens = mark.total_tokens;
        global_pool.restore_mark(mark.global_mark);
        swa_ring.restore_mark(mark.swa_mark);
        pending = mark.pending;
        prev_completed = mark.prev_completed;
    }

    void truncate(int new_length) {
        if (new_length < 0 || new_length > total_tokens) {
            throw std::logic_error("HCA state truncate past current length");
        }
        if (new_length == total_tokens) {
            return;
        }
        const int new_global = new_length / compress_ratio;
        const int cur_global = total_tokens / compress_ratio;
        global_pool.truncate(new_global);
        swa_ring.truncate_zero_copy(new_length);

        if (new_global == cur_global) {
        } else if (new_length % compress_ratio == 0) {
            pending = std::make_shared<HcaPendingBlock>(compress_ratio, head_dim);
            prev_completed.reset();
        } else if (new_global == cur_global - 1 && prev_completed) {
            pending = prev_completed;
            prev_completed.reset();
        } else {
            throw std::logic_error("HCA rollback across completed blocks requires restore_mark");
        }
        total_tokens = new_length;
    }

    void collect_roots(std::vector<Array>& out) const {
        global_pool.collect_roots(out);
        swa_ring.collect_roots(out);
        if (pending) {
            out.push_back(pending->kv_f32);
            out.push_back(pending->gate_f32);
        }
        if (prev_completed) {
            out.push_back(prev_completed->kv_f32);
            out.push_back(prev_completed->gate_f32);
        }
    }

    void reset() {
        total_tokens = 0;
        global_pool.reset();
        swa_ring.reset();
        pending = std::make_shared<HcaPendingBlock>(compress_ratio, head_dim);
        prev_completed.reset();
    }
};

struct Ernie55MlaDsaMark {
    int total_tokens = 0;
    PagedPoolMark latent_mark;
    PagedPoolMark index_mark;
};

struct Ernie55MlaDsaState {
    int total_tokens = 0;
    PagedBf16Pool latent_pool;
    PagedBf16Pool index_k_pool;

    Ernie55MlaDsaState() = default;
    explicit Ernie55MlaDsaState(const Ernie55AttnConfig& cfg)
        : latent_pool(cfg.mla_latent_stride(), cfg.mla_page_rows, cfg.max_position_embeddings),
          index_k_pool(cfg.index_head_dim, cfg.mla_page_rows, cfg.max_position_embeddings) {}

    Ernie55MlaDsaMark capture_mark() const {
        return {total_tokens, latent_pool.capture_mark(), index_k_pool.capture_mark()};
    }

    void restore_mark(const Ernie55MlaDsaMark& mark) {
        total_tokens = mark.total_tokens;
        latent_pool.restore_mark(mark.latent_mark);
        index_k_pool.restore_mark(mark.index_mark);
    }

    void truncate(int new_length) {
        if (new_length < 0 || new_length > total_tokens) {
            throw std::logic_error("MLA-DSA state truncate past current length");
        }
        latent_pool.truncate(new_length);
        index_k_pool.truncate(new_length);
        total_tokens = new_length;
    }

    void collect_roots(std::vector<Array>& out) const {
        latent_pool.collect_roots(out);
        index_k_pool.collect_roots(out);
    }

    void reset() {
        total_tokens = 0;
        latent_pool.reset();
        index_k_pool.reset();
    }
};

// ---------------------------------------------------------------------------
// Shared Math, Normalization, RoPE, Hadamard, and VHA Operators
// ---------------------------------------------------------------------------

inline Array rms_norm(const Array& x, const std::optional<Array>& weight, float eps,
                      mx::Dtype out_dtype) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array var = mx::mean(mx::square(xf), -1, true);
    Array normed = mx::multiply(xf, mx::rsqrt(mx::add(var, Array(eps, mx::float32))));
    if (weight.has_value()) {
        Array wf = weight->dtype() == mx::float32 ? *weight : mx::astype(*weight, mx::float32);
        normed = mx::multiply(normed, wf);
    }
    return normed.dtype() == out_dtype ? normed : mx::astype(normed, out_dtype);
}

inline Array layer_norm(const Array& x, const Array& weight, const Array& bias, float eps,
                        mx::Dtype out_dtype) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array mean = mx::mean(xf, -1, true);
    Array diff = mx::subtract(xf, mean);
    Array var = mx::mean(mx::square(diff), -1, true);
    Array normed = mx::multiply(diff, mx::rsqrt(mx::add(var, Array(eps, mx::float32))));
    Array wf = weight.dtype() == mx::float32 ? weight : mx::astype(weight, mx::float32);
    Array bf = bias.dtype() == mx::float32 ? bias : mx::astype(bias, mx::float32);
    Array out = mx::add(mx::multiply(normed, wf), bf);
    return out.dtype() == out_dtype ? out : mx::astype(out, out_dtype);
}

inline Array row_exact_matmul(const Array& a, const Array& b, bool exact_rows) {
    if (!exact_rows) {
        return mx::matmul(a, b);
    }
    Array ac = a.flags().row_contiguous ? a : mx::contiguous(a);
    Array a4 = mx::expand_dims(ac, -2);
    Array b4 = b.ndim() == 2 ? b : mx::expand_dims(b, -3);
    return mx::squeeze(mx::matmul(a4, b4), -2);
}

namespace detail {

inline Array make_int32_array(const int32_t* data, const mx::Shape& shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    auto buf = mx::allocator::malloc(n * sizeof(int32_t));
    std::memcpy(buf.buffer().raw_ptr(), data, n * sizeof(int32_t));
    return Array(std::move(buf), shape, mx::int32);
}

inline Array make_float32_array(const float* data, const mx::Shape& shape) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    auto buf = mx::allocator::malloc(n * sizeof(float));
    std::memcpy(buf.buffer().raw_ptr(), data, n * sizeof(float));
    return Array(std::move(buf), shape, mx::float32);
}

inline Array yarn_inv_freqs_gpu(int rope_dim, float base, int original_max_pos,
                                 float factor, int beta_fast, int beta_slow) {
    const int half = rope_dim / 2;
    std::vector<float> freqs(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const double exp = static_cast<double>(2 * i) / static_cast<double>(rope_dim);
        freqs[static_cast<size_t>(i)] = static_cast<float>(1.0 / std::pow(static_cast<double>(base), exp));
    }
    if (factor > 1.0f && original_max_pos > 0) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        auto corr = [&](double rot) -> double {
            return static_cast<double>(rope_dim) *
                   std::log(static_cast<double>(original_max_pos) / (rot * kTwoPi)) /
                   (2.0 * std::log(static_cast<double>(base)));
        };
        const float low = std::max(std::floor(static_cast<float>(corr(beta_fast))), 0.0f);
        const float high = std::min(std::ceil(static_cast<float>(corr(beta_slow))),
                                    static_cast<float>(rope_dim - 1));
        const float span = std::max(high - low, 1e-3f);
        for (int i = 0; i < half; ++i) {
            const float ramp = std::clamp((static_cast<float>(i) - low) / span, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            const float f = freqs[static_cast<size_t>(i)];
            freqs[static_cast<size_t>(i)] = (f / factor) * (1.0f - smooth) + f * smooth;
        }
    }
    return make_float32_array(freqs.data(), {half});
}

inline Array plain_inv_freqs_gpu(int rope_dim, float base) {
    return yarn_inv_freqs_gpu(rope_dim, base, 0, 1.0f, 0, 0);
}

}  // namespace detail

// Partial RoPE (interleaved or NeoX split-half, forward or inverse) at explicit positions.
inline Array apply_partial_rope_positions(const Array& x,
                                          const Array& inv_freqs,
                                          const std::vector<int>& positions,
                                          int rope_offset,
                                          int rope_dim,
                                          bool interleaved,
                                          bool inverse = false) {
    if (x.shape(0) == 0) {
        return x;
    }
    const int ndim = x.ndim();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("apply_partial_rope_positions expects 2D or 3D array");
    }
    const int n = x.shape(0);
    if (static_cast<int>(positions.size()) != n) {
        throw std::invalid_argument("positions length mismatch in apply_partial_rope_positions");
    }
    const int heads = (ndim == 3) ? x.shape(1) : 1;
    const int dim = x.shape(-1);
    if ((dim % 2) != 0 || (rope_offset % 2) != 0 || (rope_dim % 2) != 0 ||
        rope_offset < 0 || rope_offset + rope_dim > dim) {
        throw std::invalid_argument("invalid RoPE slice bounds");
    }
    Array cont = mx::contiguous(x);
    const int total_pairs = n * heads * (dim / 2);
    const Array pos_arr = detail::make_int32_array(positions.data(), {n});
    const int flags = (inverse ? 1 : 0) | (interleaved ? 2 : 0);
    const std::array<int32_t, 4> pvals{total_pairs, rope_offset, rope_dim, flags};
    const Array params = detail::make_int32_array(pvals.data(), {4});

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_partial_rope",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        const uint pid = thread_position_in_grid.x;
        const uint total_pairs = uint(params[0]);
        if (pid >= total_pairs) return;
        const int rope_offset = params[1];
        const int rope_dim = params[2];
        const bool inverse = (params[3] & 1) != 0;
        const bool interleaved = (params[3] & 2) != 0;

        const uint half_dim = uint(DIM) / 2u;
        const uint pair_in_head = pid % half_dim;
        const uint tmp = pid / half_dim;
        const uint h = tmp % uint(HEADS);
        const uint t = tmp / uint(HEADS);
        const uint head_base = (t * uint(HEADS) + h) * uint(DIM);

        const uint start_pair = uint(rope_offset) / 2u;
        const uint end_pair = uint(rope_offset + rope_dim) / 2u;
        if (pair_in_head < start_pair || pair_in_head >= end_pair) {
            const uint elem = head_base + pair_in_head * 2u;
            out[elem] = x[elem];
            out[elem + 1u] = x[elem + 1u];
            return;
        }

        const uint rp = pair_in_head - start_pair;
        const uint e0 = interleaved ? (head_base + uint(rope_offset) + rp * 2u)
                                    : (head_base + uint(rope_offset) + rp);
        const uint e1 = interleaved ? (e0 + 1u)
                                    : (e0 + uint(rope_dim) / 2u);
        const float angle = float(positions[t]) * inv_freqs[rp];
        const float c = cos(angle);
        const float s = inverse ? -sin(angle) : sin(angle);
        const float re = float(x[e0]);
        const float im = float(x[e1]);
        out[e0] = static_cast<T>(re * c - im * s);
        out[e1] = static_cast<T>(re * s + im * c);
        )metal");

    Array flat = mx::reshape(cont, {n * heads * dim});
    Array out = kernel({flat, inv_freqs, pos_arr, params},
                       {{n * heads * dim}}, {cont.dtype()},
                       {((total_pairs + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                       {{"T", cont.dtype()}, {"DIM", dim}, {"HEADS", heads}},
                       std::nullopt, false, {})[0];
    return mx::reshape(std::move(out), cont.shape());
}

inline Array apply_partial_rope_range(const Array& x, const Array& inv_freqs,
                                      int start_pos, int pos_stride,
                                      int rope_offset, int rope_dim,
                                      bool interleaved, bool inverse = false) {
    const int n = x.shape(0);
    std::vector<int> positions(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        positions[static_cast<size_t>(i)] = start_pos + i * pos_stride;
    }
    return apply_partial_rope_positions(
        x, inv_freqs, positions, rope_offset, rope_dim, interleaved, inverse);
}

// Orthogonal Sylvester Walsh-Hadamard transform (H_B / sqrt(B)) along the last axis.
inline Array apply_orthogonal_hadamard(const Array& x) {
    if (x.ndim() != 2 && x.ndim() != 3) {
        throw std::invalid_argument("apply_orthogonal_hadamard expects 2D or 3D array");
    }
    const int b = x.shape(-1);
    if (b < 32 || (b & (b - 1)) != 0 || b > 1024) {
        throw std::invalid_argument("Hadamard dimension must be a power of 2 in [32, 1024]");
    }
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(b));
    if (rows == 0) {
        return x;
    }
    Array flat = mx::reshape(mx::contiguous(x), {rows, b});

    if (b == 32) {
        static const auto k32 = vf::metal_kernel(
            "vf_ernie55_fwht_32", {"x"}, {"out"}, R"metal(
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            constexpr float NORM = 0.17677669529663688f;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y;
            float v = float(x[size_t(row) * 32u + lane]);
            for (uint d = 1u; d < 32u; d <<= 1u) {
                const float mate = simd_shuffle_xor(v, ushort(d));
                v = (lane & d) == 0u ? (v + mate) : (mate - v);
            }
            out[size_t(row) * 32u + lane] = static_cast<T>(v * NORM);
            )metal");
        Array y = k32({flat}, {{rows, 32}}, {flat.dtype()}, {32, rows, 1}, {32, 1, 1},
                      {{"T", flat.dtype()}}, std::nullopt, false, {})[0];
        return mx::reshape(std::move(y), x.shape());
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_fwht", {"x"}, {"out"}, R"metal(
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        constexpr uint SG = B / 32u;
        const float norm = rsqrt(float(B));
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint tid = simd * 32u + lane;
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;

        float v = float(x[size_t(row) * uint(B) + col]);
        for (uint d = 1u; d < 32u; d <<= 1u) {
            const float mate = simd_shuffle_xor(v, ushort(d));
            v = (lane & d) == 0u ? (v + mate) : (mate - v);
        }
        threadgroup float lanes[B];
        lanes[(lane << LOG_SG) | simd] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float u = lanes[tid];
        for (uint d = 1u; d < SG; d <<= 1u) {
            const float mate = simd_shuffle_xor(u, ushort(d));
            u = (lane & d) == 0u ? (u + mate) : (mate - u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lanes[((tid & (SG - 1u)) << 5) | (tid >> LOG_SG)] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out[size_t(row) * uint(B) + col] = static_cast<T>(lanes[tid] * norm);
        )metal");

    int log_sg = 0;
    int sg = b / 32;
    while (sg > 1) {
        sg >>= 1;
        ++log_sg;
    }
    Array y = kernel({flat}, {{rows, b}}, {flat.dtype()}, {b, rows, 1}, {b, 1, 1},
                     {{"T", flat.dtype()}, {"B", b}, {"LOG_SG", log_sg}},
                     std::nullopt, false, {})[0];
    return mx::reshape(std::move(y), x.shape());
}

// Value-Head Attention (VHA) mixing across heads: O_mix = (I + V U^T) O.
// O: [T, H, D], U: [H, R], V: [H, R]. Row-exact across T.
inline Array apply_vha_postmix(const Array& o, const Array& u, const Array& v) {
    if (o.shape(0) == 0) {
        return o;
    }
    const int seq = o.shape(0);
    const int h = o.shape(1);
    const int d = o.shape(2);
    const int r = u.shape(1);
    if (u.shape(0) != h || v.shape(0) != h || v.shape(1) != r || h > 128 || r > 32) {
        throw std::invalid_argument("invalid VHA shapes");
    }
    Array oc = mx::contiguous(o);
    Array uc = mx::contiguous(u.dtype() == mx::float32 ? u : mx::astype(u, mx::float32));
    Array vc = mx::contiguous(v.dtype() == mx::float32 ? v : mx::astype(v, mx::float32));

    const int tg_threads = ((h + 31) / 32) * 32;
    const int sg_count = tg_threads / 32;
    const int col_tiles = (d + 7) / 8;

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_vha", {"o", "u", "v"}, {"out"}, R"metal(
        const uint d_base = threadgroup_position_in_grid.x * 8u;
        const uint t = threadgroup_position_in_grid.y;
        const uint h_idx = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const bool active = h_idx < uint(H);

        float u_reg[R_MAX];
        float v_reg[R_MAX];
        for (int r = 0; r < R_DIM; ++r) {
            u_reg[r] = active ? u[h_idx * uint(R_DIM) + uint(r)] : 0.0f;
            v_reg[r] = active ? v[h_idx * uint(R_DIM) + uint(r)] : 0.0f;
        }

        threadgroup float sg_acc[SG_COUNT][R_MAX];
        const size_t t_base = size_t(t) * uint(H) * uint(D_DIM);

        for (uint c = 0u; c < 8u; ++c) {
            const uint col = d_base + c;
            if (col >= uint(D_DIM)) break;
            const float o_val = active ? float(o[t_base + size_t(h_idx) * uint(D_DIM) + col]) : 0.0f;

            for (int r = 0; r < R_DIM; ++r) {
                const float part = simd_sum(u_reg[r] * o_val);
                if (lane == 0u) {
                    sg_acc[sg][r] = part;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                float mixed = o_val;
                for (int r = 0; r < R_DIM; ++r) {
                    float dot_r = 0.0f;
                    for (uint s = 0u; s < uint(SG_COUNT); ++s) {
                        dot_r += sg_acc[s][r];
                    }
                    mixed += v_reg[r] * dot_r;
                }
                out[t_base + size_t(h_idx) * uint(D_DIM) + col] = static_cast<T>(mixed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal");

    return kernel({oc, uc, vc}, {{seq, h, d}}, {oc.dtype()},
                  {col_tiles * tg_threads, seq, 1}, {tg_threads, 1, 1},
                  {{"T", oc.dtype()}, {"H", h}, {"D_DIM", d}, {"R_DIM", r},
                   {"R_MAX", 32}, {"SG_COUNT", sg_count}},
                  std::nullopt, false, {})[0];
}

// ---------------------------------------------------------------------------
// HCA-C128 Compressor & Attention Kernels
// ---------------------------------------------------------------------------

namespace detail {

inline Array run_hca_global_batch(const Array& q, const Array& sink, const Array& positions,
                                  const std::vector<const PagedBf16Page*>& pages,
                                  size_t page_offset, int batch_rows, int batch_start_row,
                                  int compress_ratio, int head_dim,
                                  const Array* m_in, const Array* l_in, const Array* acc_in,
                                  std::optional<Array>& m_out, std::optional<Array>& l_out,
                                  std::optional<Array>& acc_out) {
    constexpr int kMaxBatchPages = 16;
    const int seq = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_groups = (num_heads + 7) / 8;
    const bool first_batch = (m_in == nullptr);

    const size_t n_pages = std::min<size_t>(kMaxBatchPages, pages.size() - page_offset);
    const int page_rows = pages[page_offset]->capacity_rows;
    const int32_t pvals[5] = {seq, num_heads, batch_rows, batch_start_row, compress_ratio};
    Array params = make_int32_array(pvals, {5});

    static const auto make_kernel = [](bool first) {
        std::vector<std::string> inputs{"q", "sink", "positions", "params", "m_in", "l_in", "acc_in"};
        for (int i = 0; i < kMaxBatchPages; ++i) {
            inputs.push_back("page" + std::to_string(i));
        }
        return vf::metal_kernel(
            first ? "vf_ernie55_hca_global_first" : "vf_ernie55_hca_global_next",
            inputs, {"m_out", "l_out", "acc_out"},
            R"metal(
            constexpr int EPT = HEAD_DIM / 32;
            const uint t = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint h = hg * 8u + sg;

            const int seq = params[0];
            const int num_heads = params[1];
            const int batch_rows = params[2];
            const int batch_start_row = params[3];
            const int compress_ratio = params[4];
            if (int(t) >= seq) return;

            const int pos = positions[t];
            const int n_global = (pos + 1) / compress_ratio;
            const int vis_end = min(batch_rows, max(0, n_global - batch_start_row));
            const float sm_scale = rsqrt(float(HEAD_DIM));
            const size_t state_idx = size_t(t) * uint(num_heads) + h;

            float q_reg[EPT];
            float acc[EPT];
            float m_run = -INFINITY;
            float l_run = 0.0f;

            if (int(h) < num_heads) {
                const device T* q_ptr = q + (size_t(t) * uint(num_heads) + h) * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) {
                    q_reg[j] = float(q_ptr[j]);
                }
                if (FIRST_BATCH) {
                    m_run = sink[h];
                    l_run = 1.0f;
                    for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
                } else {
                    m_run = m_in[state_idx];
                    l_run = l_in[state_idx];
                    const size_t a_base = state_idx * uint(HEAD_DIM) + lane * uint(EPT);
                    for (int j = 0; j < EPT; ++j) acc[j] = acc_in[a_base + uint(j)];
                }
            }

            threadgroup bfloat kv_tile[8][HEAD_DIM];
            const device bfloat* page_ptrs[16] = {
                page0, page1, page2, page3, page4, page5, page6, page7,
                page8, page9, page10, page11, page12, page13, page14, page15
            };

            for (int base = 0; base < vis_end; base += 8) {
                const int take = min(8, vis_end - base);
                const int total_elems = take * HEAD_DIM;
                for (int idx = int(tid); idx < total_elems; idx += 256) {
                    const int r = idx / HEAD_DIM;
                    const int d = idx % HEAD_DIM;
                    const int row_in_batch = base + r;
                    const int pg = row_in_batch / PAGE_ROWS;
                    const int row = row_in_batch % PAGE_ROWS;
                    kv_tile[r][d] = bfloat(page_ptrs[pg][size_t(row) * uint(HEAD_DIM) + uint(d)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (int(h) < num_heads) {
                    for (int r = 0; r < take; ++r) {
                        float dot = 0.0f;
                        const threadgroup bfloat* kv_ptr = &kv_tile[r][lane * uint(EPT)];
                        for (int j = 0; j < EPT; ++j) {
                            dot += q_reg[j] * float(kv_ptr[j]);
                        }
                        const float score = simd_sum(dot) * sm_scale;
                        const float m_next = max(m_run, score);
                        const float keep = exp(m_run - m_next);
                        const float w = exp(score - m_next);
                        m_run = m_next;
                        l_run = l_run * keep + w;
                        for (int j = 0; j < EPT; ++j) {
                            acc[j] = acc[j] * keep + w * float(kv_ptr[j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (int(h) < num_heads) {
                if (lane == 0u) {
                    m_out[state_idx] = m_run;
                    l_out[state_idx] = l_run;
                }
                device float* dst = acc_out + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) {
                    dst[j] = acc[j];
                }
            }
            )metal");
    };
    static const auto k_first = make_kernel(true);
    static const auto k_next = make_kernel(false);

    Array dummy_f32 = mx::zeros({64}, mx::float32);
    std::vector<Array> args;
    args.reserve(7 + kMaxBatchPages);
    args.push_back(mx::contiguous(q));
    args.push_back(mx::contiguous(sink));
    args.push_back(positions);
    args.push_back(params);
    args.push_back(first_batch ? dummy_f32 : *m_in);
    args.push_back(first_batch ? dummy_f32 : *l_in);
    args.push_back(first_batch ? dummy_f32 : *acc_in);
    for (size_t i = 0; i < kMaxBatchPages; ++i) {
        const size_t idx = (i < n_pages) ? (page_offset + i) : page_offset;
        args.push_back(pages[idx]->rows);
    }

    auto res = (first_batch ? k_first : k_next)(
        args,
        {{seq, num_heads}, {seq, num_heads}, {seq, num_heads, head_dim}},
        {mx::float32, mx::float32, mx::float32},
        {seq * 256, head_groups, 1}, {256, 1, 1},
        {{"T", q.dtype()}, {"HEAD_DIM", head_dim}, {"PAGE_ROWS", page_rows},
         {"FIRST_BATCH", first_batch}},
        std::nullopt, false, {});
    m_out = std::move(res[0]);
    l_out = std::move(res[1]);
    acc_out = std::move(res[2]);
    return *acc_out;
}

inline Array run_hca_swa_finalize(const Array& q, const Array& swa_src, const Array& sink,
                                  const Array& positions, int sliding_window, int ring_size,
                                  bool use_ring, int swa_base, int head_dim,
                                  const Array* m_in, const Array* l_in, const Array* acc_in) {
    const int seq = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_groups = (num_heads + 7) / 8;
    const bool has_accum = (m_in != nullptr);
    const int32_t pvals[6] = {seq, num_heads, sliding_window, ring_size,
                              use_ring ? 1 : 0, swa_base};
    Array params = make_int32_array(pvals, {6});

    static const auto make_kernel = [](bool accum) {
        return vf::metal_kernel(
            accum ? "vf_ernie55_hca_swa_accum" : "vf_ernie55_hca_swa_init",
            {"q", "swa_ring", "sink", "positions", "params", "m_in", "l_in", "acc_in"},
            {"out"},
            R"metal(
            constexpr int EPT = HEAD_DIM / 32;
            const uint t = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint h = hg * 8u + sg;

            const int seq = params[0];
            const int num_heads = params[1];
            const int swa_window = params[2];
            const int ring_size = params[3];
            const bool use_ring = params[4] != 0;
            const int swa_base = params[5];
            if (int(t) >= seq) return;

            const int pos = positions[t];
            const int k_begin = max(0, pos - swa_window + 1);
            const int k_count = pos - k_begin + 1;
            const float sm_scale = rsqrt(float(HEAD_DIM));
            const size_t state_idx = size_t(t) * uint(num_heads) + h;

            float q_reg[EPT];
            float acc[EPT];
            float m_run = -INFINITY;
            float l_run = 0.0f;

            if (int(h) < num_heads) {
                const device T* q_ptr = q + (size_t(t) * uint(num_heads) + h) * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) {
                    q_reg[j] = float(q_ptr[j]);
                }
                if (HAS_ACCUM) {
                    m_run = m_in[state_idx];
                    l_run = l_in[state_idx];
                    const size_t a_base = state_idx * uint(HEAD_DIM) + lane * uint(EPT);
                    for (int j = 0; j < EPT; ++j) acc[j] = acc_in[a_base + uint(j)];
                } else {
                    m_run = sink[h];
                    l_run = 1.0f;
                    for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
                }
            }

            threadgroup bfloat kv_tile[8][HEAD_DIM];
            for (int base = 0; base < k_count; base += 8) {
                const int take = min(8, k_count - base);
                const int total_elems = take * HEAD_DIM;
                for (int idx = int(tid); idx < total_elems; idx += 256) {
                    const int r = idx / HEAD_DIM;
                    const int d = idx % HEAD_DIM;
                    const int kp = k_begin + base + r;
                    const int slot = use_ring ? (kp % ring_size) : (kp - swa_base);
                    kv_tile[r][d] = bfloat(swa_ring[size_t(slot) * uint(HEAD_DIM) + uint(d)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (int(h) < num_heads) {
                    for (int r = 0; r < take; ++r) {
                        float dot = 0.0f;
                        const threadgroup bfloat* kv_ptr = &kv_tile[r][lane * uint(EPT)];
                        for (int j = 0; j < EPT; ++j) {
                            dot += q_reg[j] * float(kv_ptr[j]);
                        }
                        const float score = simd_sum(dot) * sm_scale;
                        const float m_next = max(m_run, score);
                        const float keep = exp(m_run - m_next);
                        const float w = exp(score - m_next);
                        m_run = m_next;
                        l_run = l_run * keep + w;
                        for (int j = 0; j < EPT; ++j) {
                            acc[j] = acc[j] * keep + w * float(kv_ptr[j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (int(h) < num_heads) {
                device T* out_ptr = out + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
                const float inv_l = 1.0f / l_run;
                for (int j = 0; j < EPT; ++j) {
                    out_ptr[j] = static_cast<T>(acc[j] * inv_l);
                }
            }
            )metal");
    };
    static const auto k_accum = make_kernel(true);
    static const auto k_init = make_kernel(false);

    Array dummy_f32 = mx::zeros({64}, mx::float32);
    return (has_accum ? k_accum : k_init)(
        {mx::contiguous(q), mx::contiguous(swa_src), mx::contiguous(sink), positions, params,
         has_accum ? *m_in : dummy_f32, has_accum ? *l_in : dummy_f32,
         has_accum ? *acc_in : dummy_f32},
        {{seq, num_heads, head_dim}}, {q.dtype()},
        {seq * 256, head_groups, 1}, {256, 1, 1},
        {{"T", q.dtype()}, {"HEAD_DIM", head_dim}, {"HAS_ACCUM", has_accum}},
        std::nullopt, false, {})[0];
}

}  // namespace detail

// Compress x [T, hidden_size] into HCA state, update SWA ring, and return [T, H, D] after
// attention, VHA post-mixing, and inverse RoPE.
inline Array hca_core_attention(const Ernie55AttnConfig& cfg,
                                const Ernie55HcaWeights& w,
                                Ernie55HcaState& state,
                                const Array& x,
                                const Array& q_rot,
                                int start_pos,
                                bool exact_lanes = true) {
    const int seq = x.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.num_attention_heads, cfg.head_dim}, x.dtype());
    }
    if (start_pos != state.total_tokens) {
        throw std::logic_error("HCA start_pos must match state.total_tokens");
    }
    if (start_pos + seq > cfg.max_position_embeddings) {
        throw std::length_error("HCA sequence exceeds max_position_embeddings");
    }

    // 1. Block compressor: g_t = W_wgate x_t + ape[t % C], v_t = W_wkv x_t.
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array v_new = ernie55_linear(x_bf16, w.compressor_linear_wkv, exact_lanes, mx::float32);
    Array g_proj = ernie55_linear(x_bf16, w.compressor_linear_wgate, exact_lanes, mx::float32);
    std::vector<int> ape_indices(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        ape_indices[static_cast<size_t>(i)] = (start_pos + i) % cfg.compress_ratio;
    }
    Array ape_rows = mx::take(
        w.compressor_ape.dtype() == mx::float32 ? w.compressor_ape
                                                : mx::astype(w.compressor_ape, mx::float32),
        detail::make_int32_array(ape_indices.data(), {seq}), 0);
    Array g_new = mx::add(g_proj, ape_rows);

    std::vector<Array> comp_kv_blocks;
    std::vector<Array> comp_gate_blocks;
    std::vector<int> comp_positions;

    int src_off = 0;
    int cur_pos = start_pos;
    while (src_off < seq) {
        const int slot = cur_pos % cfg.compress_ratio;
        const int take = std::min(seq - src_off, cfg.compress_ratio - slot);
        if (!state.pending) {
            state.pending = std::make_shared<HcaPendingBlock>(cfg.compress_ratio, cfg.head_dim);
        } else if (state.pending.use_count() > 1) {
            state.pending = std::make_shared<HcaPendingBlock>(*state.pending);
        }
        Array vp = (src_off == 0 && take == seq)
                       ? v_new
                       : mx::slice(v_new, {src_off, 0}, {src_off + take, cfg.head_dim});
        Array gp = (src_off == 0 && take == seq)
                       ? g_new
                       : mx::slice(g_new, {src_off, 0}, {src_off + take, cfg.head_dim});
        state.pending->kv_f32 = mx::slice_update(
            state.pending->kv_f32, vp, {slot, 0}, {slot + take, cfg.head_dim});
        state.pending->gate_f32 = mx::slice_update(
            state.pending->gate_f32, gp, {slot, 0}, {slot + take, cfg.head_dim});
        src_off += take;
        cur_pos += take;

        if (slot + take == cfg.compress_ratio) {
            const int block_idx = (cur_pos / cfg.compress_ratio) - 1;
            state.prev_completed = state.pending;
            comp_kv_blocks.push_back(state.pending->kv_f32);
            comp_gate_blocks.push_back(state.pending->gate_f32);
            comp_positions.push_back(block_idx * cfg.compress_ratio);
            state.pending = std::make_shared<HcaPendingBlock>(cfg.compress_ratio, cfg.head_dim);
        } else if ((cur_pos % cfg.compress_ratio) > state.swa_slack) {
            state.prev_completed.reset();
        }
    }

    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);

    if (!comp_kv_blocks.empty()) {
        Array kv_blk = mx::stack(comp_kv_blocks, 0);      // [B, C, D] F32
        Array gate_blk = mx::stack(comp_gate_blocks, 0);  // [B, C, D] F32
        Array weights = mx::softmax(gate_blk, 1, true);
        Array pooled = mx::sum(mx::multiply(weights, kv_blk), 1);  // [B, D] F32
        Array normed = rms_norm(pooled, w.compressor_norm, cfg.rms_norm_eps, mx::bfloat16);
        Array compressed = apply_partial_rope_positions(
            normed, yarn_freqs, comp_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
        state.global_pool.append(compressed);
    }

    // 2. Shared raw KV for SWA-128.
    Array raw_kv_proj = ernie55_linear(x_bf16, w.linear_kv_proj, exact_lanes, mx::bfloat16);
    Array raw_kv = rms_norm(raw_kv_proj, w.kv_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array swa_kv = apply_partial_rope_range(
        raw_kv, yarn_freqs, start_pos, 1,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
    const bool use_swa_ring = (seq <= state.swa_slack);
    Array swa_src(0.0f);
    int swa_base = 0;
    if (use_swa_ring) {
        state.swa_ring.write_rows(start_pos, swa_kv);
        swa_src = state.swa_ring.ring_array();
    } else {
        Array hist = state.swa_ring.read_recent_chronological(cfg.sliding_window - 1);
        const int hist_len = hist.shape(0);
        swa_base = start_pos - hist_len;
        swa_src = (hist_len > 0) ? mx::concatenate({hist, swa_kv}, 0) : swa_kv;
        state.swa_ring.write_rows(start_pos, swa_kv);
    }
    state.total_tokens = start_pos + seq;

    // 3. Attention over completed global compressed rows + SWA-128 + attn_sink.
    std::vector<int> q_positions(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        q_positions[static_cast<size_t>(i)] = start_pos + i;
    }
    Array pos_arr = detail::make_int32_array(q_positions.data(), {seq});
    Array sink_f32 = w.attn_sink.dtype() == mx::float32
                         ? w.attn_sink
                         : mx::astype(w.attn_sink, mx::float32);

    const int max_global = (start_pos + seq) / cfg.compress_ratio;
    std::optional<Array> m_run;
    std::optional<Array> l_run;
    std::optional<Array> acc_run;

    if (max_global > 0) {
        std::vector<const PagedBf16Page*> pages;
        const size_t n_pages = state.global_pool.page_count();
        pages.reserve(n_pages);
        for (size_t p = 0; p < n_pages; ++p) {
            if (state.global_pool.page_valid_rows(p, max_global) <= 0) {
                break;
            }
            pages.push_back(state.global_pool.page_ptr(p));
        }

        const int page_rows = state.global_pool.page_rows();
        constexpr size_t kMaxBatchPages = 16;
        for (size_t p0 = 0; p0 < pages.size(); p0 += kMaxBatchPages) {
            const int batch_start_row = static_cast<int>(p0) * page_rows;
            int batch_rows = 0;
            const size_t p_end = std::min(pages.size(), p0 + kMaxBatchPages);
            for (size_t p = p0; p < p_end; ++p) {
                batch_rows += state.global_pool.page_valid_rows(p, max_global);
            }
            if (batch_rows <= 0) {
                break;
            }
            std::optional<Array> m_next, l_next, acc_next;
            detail::run_hca_global_batch(
                q_rot, sink_f32, pos_arr, pages, p0, batch_rows, batch_start_row,
                cfg.compress_ratio, cfg.head_dim,
                m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
                acc_run ? &*acc_run : nullptr, m_next, l_next, acc_next);
            m_run = std::move(m_next);
            l_run = std::move(l_next);
            acc_run = std::move(acc_next);
        }
    }

    Array attn_out = detail::run_hca_swa_finalize(
        q_rot, swa_src, sink_f32, pos_arr,
        cfg.sliding_window, state.swa_ring.ring_size(), use_swa_ring, swa_base,
        cfg.head_dim, m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
        acc_run ? &*acc_run : nullptr);

    // 4. VHA post-mix + inverse RoPE at current query positions.
    Array mixed = apply_vha_postmix(attn_out, w.vha_postmix_U, w.vha_postmix_V);
    return apply_partial_rope_range(
        mixed, yarn_freqs, start_pos, 1,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);
}

inline Array hca_output_from_mixed(const Ernie55AttnConfig& cfg,
                                   const Ernie55HcaWeights& w,
                                   const Array& o_mixed,
                                   const Array& qr,
                                   bool exact_lanes = true) {
    const int seq = o_mixed.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.hidden_size}, o_mixed.dtype());
    }
    const auto& groups = w.o_group_weights(cfg);
    const int g_in = cfg.hca_o_group_in_dim();
    Array grouped = mx::reshape(o_mixed, {seq, cfg.o_groups, g_in});
    std::vector<Array> group_outs;
    group_outs.reserve(static_cast<size_t>(cfg.o_groups));
    for (int g = 0; g < cfg.o_groups; ++g) {
        Array in_g = mx::squeeze(mx::slice(grouped, {0, g, 0}, {seq, g + 1, g_in}), 1);
        group_outs.push_back(ernie55_linear(in_g, groups[static_cast<size_t>(g)],
                                            exact_lanes, mx::bfloat16));
    }
    Array wo_a = mx::concatenate(group_outs, -1);  // [T, o_groups * o_lora_rank]
    Array gate_logits = ernie55_linear(qr, w.gate_proj, exact_lanes, mx::float32);
    Array gate = mx::astype(mx::sigmoid(gate_logits), mx::bfloat16);
    Array gated = mx::multiply(wo_a, gate);
    return ernie55_linear(gated, w.o_proj, exact_lanes, mx::bfloat16);
}

inline Array hca_forward(const Ernie55AttnConfig& cfg,
                         const Ernie55HcaWeights& w,
                         Ernie55HcaState& state,
                         const Array& x,
                         int start_pos,
                         bool exact_lanes = true) {
    const int seq = x.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    }
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array q_down = ernie55_linear(x_bf16, w.linear_q_down_proj, exact_lanes, mx::bfloat16);
    Array qr = rms_norm(q_down, w.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array q_up = ernie55_linear(qr, w.linear_q_up_proj, exact_lanes, mx::bfloat16);
    Array q_heads = mx::reshape(q_up, {seq, cfg.num_attention_heads, cfg.head_dim});
    Array q_norm = rms_norm(q_heads, std::nullopt, cfg.rms_norm_eps, mx::bfloat16);

    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    Array q_rot = apply_partial_rope_range(
        q_norm, yarn_freqs, start_pos, 1,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);

    Array o_mixed = hca_core_attention(cfg, w, state, x_bf16, q_rot, start_pos, exact_lanes);
    return hca_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array hca_forward_cohort(const Ernie55AttnConfig& cfg,
                               const Ernie55HcaWeights& w,
                               const std::vector<Ernie55HcaState*>& states,
                               const Array& x,
                               std::span<const int> start_positions,
                               std::span<const int> row_counts,
                               bool exact_lanes = true) {
    const int width = static_cast<int>(states.size());
    if (width == 0) {
        return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    }
    const int rows = x.shape(0);
    if (start_positions.size() != states.size() || row_counts.size() != states.size() ||
        std::any_of(row_counts.begin(), row_counts.end(), [](int count) { return count <= 0; })) {
        throw std::invalid_argument("HCA batch size mismatch");
    }
    std::vector<int> positions;
    positions.reserve(rows);
    for (int lane = 0; lane < width; ++lane) {
        const int start = start_positions[lane];
        for (int row = 0; row < row_counts[lane]; ++row) positions.push_back(start + row);
    }
    if (positions.size() != static_cast<size_t>(rows)) {
        throw std::invalid_argument("ERNIE 5.5 attention cohort row count mismatch");
    }
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array q_down = ernie55_linear(x_bf16, w.linear_q_down_proj, exact_lanes, mx::bfloat16);
    Array qr = rms_norm(q_down, w.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array q_up = ernie55_linear(qr, w.linear_q_up_proj, exact_lanes, mx::bfloat16);
    Array q_heads = mx::reshape(q_up, {rows, cfg.num_attention_heads, cfg.head_dim});
    Array q_norm = rms_norm(q_heads, std::nullopt, cfg.rms_norm_eps, mx::bfloat16);

    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    Array q_rot = apply_partial_rope_positions(
        q_norm, yarn_freqs, positions,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);

    std::vector<Array> lane_outs;
    lane_outs.reserve(static_cast<size_t>(width));
    int begin = 0;
    for (int lane = 0; lane < width; ++lane) {
        const int end = begin + row_counts[lane];
        Array x_l = mx::slice(x_bf16, {begin, 0}, {end, cfg.hidden_size});
        Array q_l = mx::slice(q_rot, {begin, 0, 0}, {end, cfg.num_attention_heads, cfg.head_dim});
        lane_outs.push_back(hca_core_attention(
            cfg, w, *states[static_cast<size_t>(lane)], x_l, q_l,
            start_positions[static_cast<size_t>(lane)], exact_lanes));
        begin = end;
    }
    Array o_mixed = lane_outs.size() == 1 ? lane_outs[0] : mx::concatenate(lane_outs, 0);
    return hca_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array hca_forward_batch(const Ernie55AttnConfig& cfg,
                               const Ernie55HcaWeights& w,
                               const std::vector<Ernie55HcaState*>& states,
                               const Array& x,
                               const std::vector<int>& start_positions,
                               bool exact_lanes = true) {
    const std::vector<int> row_counts(states.size(), 1);
    return hca_forward_cohort(cfg, w, states, x, start_positions, row_counts, exact_lanes);
}

// ---------------------------------------------------------------------------
// MLA-DSA + Lightning Indexer Kernels
// ---------------------------------------------------------------------------

namespace detail {

inline Array indexer_page_keys(const Array& iq,
                               const Array& u,
                               const Array& page_k,
                               const Array& old_counts,
                               int page_base_idx) {
    const int q_len = iq.shape(0);
    const int h_idx = iq.shape(1);
    const int d_idx = iq.shape(2);
    const int rows_p = page_k.shape(0);

    const std::array<int32_t, 3> pvals{q_len, rows_p, page_base_idx};
    Array params = make_int32_array(pvals.data(), {3});

    if ((h_idx % 8) == 0 && (d_idx % 8) == 0) {
        static const auto simd_kernel = vf::metal_kernel(
            "vf_ernie55_indexer_page_simd",
            {"iq", "u", "page_k", "old_counts", "params"},
            {"keys"},
            R"metal(
            #include <metal_simdgroup_matrix>
            const int k_tile = int(threadgroup_position_in_grid.x) * 8;
            const int t = int(threadgroup_position_in_grid.y);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;

            const int q_len = params[0];
            const int rows_p = params[1];
            const int page_base = params[2];
            if (t >= q_len || k_tile >= rows_p) return;

            const int old_cnt = old_counts[t];
            if (page_base + k_tile >= old_cnt) {
                if (tid < 8u) {
                    const int col = k_tile + int(tid);
                    if (col < rows_p) {
                        const size_t idx = size_t(t) * uint(rows_p) + uint(col);
                        keys[idx] = 0xFFFFFFFFFFFFFFFFULL;
                    }
                }
                return;
            }

            constexpr int K_TILES = D_IDX / 8;
            const uint frag_row = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
            const uint frag_col = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;

            simdgroup_matrix<float, 8, 8> k_mats[K_TILES];
            for (int tile = 0; tile < K_TILES; ++tile) {
                float2 kvals(0.0f);
                const int k_dim = tile * 8 + int(frag_row);
                for (int c = 0; c < 2; ++c) {
                    const int row_k = k_tile + int(frag_col) + c;
                    if (row_k < rows_p) {
                        kvals[c] = float(page_k[size_t(row_k) * uint(D_IDX) + uint(k_dim)]);
                    }
                }
                reinterpret_cast<thread float2&>(k_mats[tile].thread_elements()) = kvals;
            }

            threadgroup float head_weighted[H_IDX][8];
            for (int h_base = int(sg) * 8; h_base < H_IDX; h_base += 64) {
                simdgroup_matrix<float, 8, 8> acc(0.0f);
                const int h = h_base + int(frag_row);
                const device T* iq_row = iq + (size_t(t) * uint(H_IDX) + uint(h)) * uint(D_IDX);
                for (int tile = 0; tile < K_TILES; ++tile) {
                    const int k_dim = tile * 8 + int(frag_col);
                    const float2 qvals = float2(float(iq_row[k_dim]), float(iq_row[k_dim + 1]));
                    simdgroup_matrix<float, 8, 8> q_mat;
                    reinterpret_cast<thread float2&>(q_mat.thread_elements()) = qvals;
                    simdgroup_multiply_accumulate(acc, q_mat, k_mats[tile], acc);
                }
                const float2 dots = reinterpret_cast<thread float2&>(acc.thread_elements());
                const float uw = u[size_t(t) * uint(H_IDX) + uint(h)];
                head_weighted[h][frag_col] = max(0.0f, dots[0]) * uw;
                head_weighted[h][frag_col + 1u] = max(0.0f, dots[1]) * uw;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 8u) {
                const int col = k_tile + int(tid);
                if (col < rows_p) {
                    const size_t out_idx = size_t(t) * uint(rows_p) + uint(col);
                    const int j_global = page_base + col;
                    if (j_global >= old_cnt) {
                        keys[out_idx] = 0xFFFFFFFFFFFFFFFFULL;
                    } else {
                        float sum = 0.0f;
                        for (int h = 0; h < H_IDX; ++h) {
                            sum += head_weighted[h][tid];
                        }
                        if (metal::isnan(sum)) {
                            keys[out_idx] = 0xFFFFFFFFFFFFFFFFULL;
                        } else {
                            if (sum == 0.0f) sum = 0.0f;
                            const uint bits = as_type<uint>(sum);
                            const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                            keys[out_idx] = (ulong(~ord) << 32) | ulong(uint(j_global));
                        }
                    }
                }
            }
            )metal");

        const int gx = ((rows_p + 7) / 8) * 256;
        auto res = simd_kernel(
            {mx::contiguous(iq), mx::contiguous(u), page_k, old_counts, params},
            {{q_len, rows_p}}, {mx::uint64},
            {gx, q_len, 1}, {256, 1, 1},
            {{"T", iq.dtype()}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
            std::nullopt, false, {});
        return std::move(res[0]);
    }

    static const auto fallback_kernel = vf::metal_kernel(
        "vf_ernie55_indexer_page_scalar",
        {"iq", "u", "page_k", "old_counts", "params"},
        {"keys"},
        R"metal(
        const int col = int(thread_position_in_grid.x);
        const int t = int(thread_position_in_grid.y);
        const int q_len = params[0];
        const int rows_p = params[1];
        const int page_base = params[2];
        if (col >= rows_p || t >= q_len) return;

        const size_t out_idx = size_t(t) * uint(rows_p) + uint(col);
        const int j_global = page_base + col;
        if (j_global >= old_counts[t]) {
            keys[out_idx] = 0xFFFFFFFFFFFFFFFFULL;
            return;
        }
        const device T* k_row = page_k + size_t(col) * uint(D_IDX);
        float sum = 0.0f;
        for (int h = 0; h < H_IDX; ++h) {
            const device T* q_row = iq + (size_t(t) * uint(H_IDX) + uint(h)) * uint(D_IDX);
            float dot = 0.0f;
            for (int d = 0; d < D_IDX; ++d) {
                dot += float(q_row[d]) * float(k_row[d]);
            }
            const float relu_d = dot > 0.0f ? dot : 0.0f;
            sum += relu_d * u[size_t(t) * uint(H_IDX) + uint(h)];
        }
        if (metal::isnan(sum)) {
            keys[out_idx] = 0xFFFFFFFFFFFFFFFFULL;
        } else {
            if (sum == 0.0f) sum = 0.0f;
            const uint bits = as_type<uint>(sum);
            const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            keys[out_idx] = (ulong(~ord) << 32) | ulong(uint(j_global));
        }
        )metal");

    const int gx = ((rows_p + 63) / 64) * 64;
    auto res = fallback_kernel(
        {mx::contiguous(iq), mx::contiguous(u), page_k, old_counts, params},
        {{q_len, rows_p}}, {mx::uint64},
        {gx, q_len, 1}, {64, 1, 1},
        {{"T", iq.dtype()}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
        std::nullopt, false, {});
    return std::move(res[0]);
}

inline Array run_mla_sparse_batch(const Array& q_abs, const Array& q_rope,
                                  const Array& sink_f32, const Array& selected_ids,
                                  const Array& positions,
                                  const std::vector<const PagedBf16Page*>& pages,
                                  size_t page_offset, int batch_rows, int batch_start_row,
                                  int r_kv, int rope_dim, float sm_scale,
                                  bool dense_causal, bool first_batch, bool last_batch,
                                  const Array* m_in, const Array* l_in, const Array* acc_in,
                                  std::optional<Array>& m_out, std::optional<Array>& l_out,
                                  std::optional<Array>& acc_out) {
    constexpr int kMaxBatchPages = 16;
    const int seq = q_abs.shape(0);
    const int num_heads = q_abs.shape(1);
    const int m_sel = dense_causal ? 0 : selected_ids.shape(1);
    const int head_groups = (num_heads + 7) / 8;
    const int page_rows = pages[page_offset]->capacity_rows;

    const int32_t pvals[5] = {seq, num_heads, batch_rows, batch_start_row, m_sel};
    Array params = make_int32_array(pvals, {5});
    Array scale_arr = make_float32_array(&sm_scale, {1});

    static const auto make_kernel = [](bool dense, bool first, bool last) {
        std::vector<std::string> inputs{"q_abs", "q_rope", "sink", "selected_ids",
                                        "positions", "params", "scale", "m_in", "l_in", "acc_in"};
        for (int i = 0; i < kMaxBatchPages; ++i) {
            inputs.push_back("page" + std::to_string(i));
        }
        const std::vector<std::string> outputs =
            last ? std::vector<std::string>{"out"}
                 : std::vector<std::string>{"m_out", "l_out", "acc_out"};
        const std::string name = std::string("vf_ernie55_mla_") +
                                 (dense ? "dense_" : "sparse_") +
                                 (first ? "f_" : "n_") +
                                 (last ? "last" : "cont");
        const std::string body = R"metal(
            constexpr int EPT_KV = R_KV / 32;
            constexpr int EPT_ROPE = ROPE_DIM / 32;
            constexpr int STRIDE = R_KV + ROPE_DIM;
            const uint t = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint h = hg * 8u + sg;

            const int seq = params[0];
            const int num_heads = params[1];
            const int batch_rows = params[2];
            const int batch_start_row = params[3];
            const int m_sel = params[4];
            if (int(t) >= seq) return;

            const int pos = positions[t];
            const float sm_scale = scale[0];
            const size_t state_idx = size_t(t) * uint(num_heads) + h;

            float qa_reg[EPT_KV];
            float qr_reg[EPT_ROPE];
            float acc[EPT_KV];
            float m_run = -INFINITY;
            float l_run = 0.0f;

            if (int(h) < num_heads) {
                const device T* qa_ptr = q_abs + (size_t(t) * uint(num_heads) + h) * uint(R_KV) + lane * uint(EPT_KV);
                const device T* qr_ptr = q_rope + (size_t(t) * uint(num_heads) + h) * uint(ROPE_DIM) + lane * uint(EPT_ROPE);
                for (int j = 0; j < EPT_KV; ++j) qa_reg[j] = float(qa_ptr[j]);
                for (int j = 0; j < EPT_ROPE; ++j) qr_reg[j] = float(qr_ptr[j]);
                if (FIRST_BATCH) {
                    m_run = sink[h];
                    l_run = 1.0f;
                    for (int j = 0; j < EPT_KV; ++j) acc[j] = 0.0f;
                } else {
                    m_run = m_in[state_idx];
                    l_run = l_in[state_idx];
                    const size_t a_base = state_idx * uint(R_KV) + lane * uint(EPT_KV);
                    for (int j = 0; j < EPT_KV; ++j) acc[j] = acc_in[a_base + uint(j)];
                }
            }

            threadgroup bfloat kv_tile[8][STRIDE];
            threadgroup int slot_loc[8];
            threadgroup uchar slot_ok[8];
            const device bfloat* page_ptrs[16] = {
                page0, page1, page2, page3, page4, page5, page6, page7,
                page8, page9, page10, page11, page12, page13, page14, page15
            };

            if (DENSE_CAUSAL) {
                const int vis_end = min(batch_rows, max(0, (pos + 1) - batch_start_row));
                for (int base = 0; base < vis_end; base += 8) {
                    const int take = min(8, vis_end - base);
                    const int total_elems = take * STRIDE;
                    for (int idx = int(tid); idx < total_elems; idx += 256) {
                        const int r = idx / STRIDE;
                        const int d = idx % STRIDE;
                        const int row_in_batch = base + r;
                        const int pg = row_in_batch / PAGE_ROWS;
                        const int row = row_in_batch % PAGE_ROWS;
                        kv_tile[r][d] = bfloat(page_ptrs[pg][size_t(row) * uint(STRIDE) + uint(d)]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (int(h) < num_heads) {
                        for (int r = 0; r < take; ++r) {
                            float dot = 0.0f;
                            const threadgroup bfloat* c_ptr = &kv_tile[r][lane * uint(EPT_KV)];
                            const threadgroup bfloat* k_ptr = &kv_tile[r][uint(R_KV) + lane * uint(EPT_ROPE)];
                            for (int j = 0; j < EPT_KV; ++j) dot += qa_reg[j] * float(c_ptr[j]);
                            for (int j = 0; j < EPT_ROPE; ++j) dot += qr_reg[j] * float(k_ptr[j]);
                            const float score = simd_sum(dot) * sm_scale;
                            const float m_next = max(m_run, score);
                            const float keep = exp(m_run - m_next);
                            const float w = exp(score - m_next);
                            m_run = m_next;
                            l_run = l_run * keep + w;
                            for (int j = 0; j < EPT_KV; ++j) {
                                acc[j] = acc[j] * keep + w * float(c_ptr[j]);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                const size_t row_ids_base = size_t(t) * uint(m_sel);
                const int batch_end_row = batch_start_row + batch_rows;
                for (int base = 0; base < m_sel; base += 8) {
                    if (tid < 8u) {
                        const int s = base + int(tid);
                        int loc = -1;
                        uchar ok = 0u;
                        if (s < m_sel) {
                            const int gid = selected_ids[row_ids_base + uint(s)];
                            if (gid >= batch_start_row && gid < batch_end_row && gid <= pos) {
                                loc = gid - batch_start_row;
                                ok = 1u;
                            }
                        }
                        slot_loc[tid] = loc;
                        slot_ok[tid] = ok;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    bool any_ok = false;
                    for (int r = 0; r < 8; ++r) {
                        if (slot_ok[r] != 0u) {
                            any_ok = true;
                            break;
                        }
                    }
                    if (!any_ok) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        continue;
                    }

                    for (int idx = int(tid); idx < 8 * STRIDE; idx += 256) {
                        const int r = idx / STRIDE;
                        if (slot_ok[r] == 0u) continue;
                        const int d = idx % STRIDE;
                        const int row_in_batch = slot_loc[r];
                        const int pg = row_in_batch / PAGE_ROWS;
                        const int row = row_in_batch % PAGE_ROWS;
                        kv_tile[r][d] = bfloat(page_ptrs[pg][size_t(row) * uint(STRIDE) + uint(d)]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (int(h) < num_heads) {
                        for (int r = 0; r < 8; ++r) {
                            if (slot_ok[r] == 0u) continue;
                            float dot = 0.0f;
                            const threadgroup bfloat* c_ptr = &kv_tile[r][lane * uint(EPT_KV)];
                            const threadgroup bfloat* k_ptr = &kv_tile[r][uint(R_KV) + lane * uint(EPT_ROPE)];
                            for (int j = 0; j < EPT_KV; ++j) dot += qa_reg[j] * float(c_ptr[j]);
                            for (int j = 0; j < EPT_ROPE; ++j) dot += qr_reg[j] * float(k_ptr[j]);
                            const float score = simd_sum(dot) * sm_scale;
                            const float m_next = max(m_run, score);
                            const float keep = exp(m_run - m_next);
                            const float w = exp(score - m_next);
                            m_run = m_next;
                            l_run = l_run * keep + w;
                            for (int j = 0; j < EPT_KV; ++j) {
                                acc[j] = acc[j] * keep + w * float(c_ptr[j]);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            )metal";
        const std::string epilogue_last = R"metal(
            if (int(h) < num_heads) {
                device T* out_ptr = out + state_idx * uint(R_KV) + lane * uint(EPT_KV);
                const float inv_l = 1.0f / l_run;
                for (int j = 0; j < EPT_KV; ++j) {
                    out_ptr[j] = static_cast<T>(acc[j] * inv_l);
                }
            }
            )metal";
        const std::string epilogue_cont = R"metal(
            if (int(h) < num_heads) {
                if (lane == 0u) {
                    m_out[state_idx] = m_run;
                    l_out[state_idx] = l_run;
                }
                device float* dst = acc_out + state_idx * uint(R_KV) + lane * uint(EPT_KV);
                for (int j = 0; j < EPT_KV; ++j) {
                    dst[j] = acc[j];
                }
            }
            )metal";
        return vf::metal_kernel(
            name, inputs, outputs,
            body + (last ? epilogue_last : epilogue_cont));
    };

    static const auto k_df_l = make_kernel(true, true, true);
    static const auto k_df_c = make_kernel(true, true, false);
    static const auto k_dn_l = make_kernel(true, false, true);
    static const auto k_dn_c = make_kernel(true, false, false);
    static const auto k_sf_l = make_kernel(false, true, true);
    static const auto k_sf_c = make_kernel(false, true, false);
    static const auto k_sn_l = make_kernel(false, false, true);
    static const auto k_sn_c = make_kernel(false, false, false);

    const auto& k = dense_causal
                        ? (first_batch ? (last_batch ? k_df_l : k_df_c)
                                       : (last_batch ? k_dn_l : k_dn_c))
                        : (first_batch ? (last_batch ? k_sf_l : k_sf_c)
                                       : (last_batch ? k_sn_l : k_sn_c));

    Array dummy_f32 = mx::zeros({64}, mx::float32);
    Array dummy_i32 = mx::zeros({64, 1}, mx::int32);
    const size_t n_pages = std::min<size_t>(kMaxBatchPages, pages.size() - page_offset);
    std::vector<Array> args;
    args.reserve(10 + kMaxBatchPages);
    args.push_back(mx::contiguous(q_abs));
    args.push_back(mx::contiguous(q_rope));
    args.push_back(mx::contiguous(sink_f32));
    args.push_back(dense_causal ? dummy_i32 : mx::contiguous(selected_ids));
    args.push_back(positions);
    args.push_back(params);
    args.push_back(scale_arr);
    args.push_back(first_batch ? dummy_f32 : *m_in);
    args.push_back(first_batch ? dummy_f32 : *l_in);
    args.push_back(first_batch ? dummy_f32 : *acc_in);
    for (size_t i = 0; i < kMaxBatchPages; ++i) {
        const size_t idx = (i < n_pages) ? (page_offset + i) : page_offset;
        args.push_back(pages[idx]->rows);
    }

    const std::vector<mx::Shape> out_shapes =
        last_batch ? std::vector<mx::Shape>{{seq, num_heads, r_kv}}
                   : std::vector<mx::Shape>{{seq, num_heads}, {seq, num_heads}, {seq, num_heads, r_kv}};
    const std::vector<mx::Dtype> out_dtypes =
        last_batch ? std::vector<mx::Dtype>{q_abs.dtype()}
                   : std::vector<mx::Dtype>{mx::float32, mx::float32, mx::float32};

    auto res = k(args, out_shapes, out_dtypes,
                 {seq * 256, head_groups, 1}, {256, 1, 1},
                 {{"T", q_abs.dtype()}, {"R_KV", r_kv}, {"ROPE_DIM", rope_dim},
                  {"PAGE_ROWS", page_rows}, {"DENSE_CAUSAL", dense_causal},
                  {"FIRST_BATCH", first_batch}, {"LAST_BATCH", last_batch}},
                 std::nullopt, false, {});
    if (last_batch) {
        return res[0];
    }
    m_out = std::move(res[0]);
    l_out = std::move(res[1]);
    acc_out = std::move(res[2]);
    return *acc_out;
}

}  // namespace detail

// Select top-K older indices in [0, max(0, pos+1-window)) and append unique recent window
// [max(0, pos+1-window), pos] without duplicates. Returns [T, <= topk + window] int32
// padded with -1 for shorter queries.
inline Array select_mla_dsa_indices(const Ernie55AttnConfig& cfg,
                                    const Array& iq,
                                    const Array& u,
                                    const PagedBf16Pool& index_k_pool,
                                    const std::vector<int>& query_positions) {
    const int seq = iq.shape(0);
    if (seq == 0) {
        return mx::zeros({0, 1}, mx::int32);
    }
    if (static_cast<int>(query_positions.size()) != seq) {
        throw std::invalid_argument("query_positions length mismatch in select_mla_dsa_indices");
    }
    int max_old = 0;
    int max_pos = 0;
    std::vector<int32_t> old_counts(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        const int p = query_positions[static_cast<size_t>(i)];
        const int old_cnt = std::max(0, p + 1 - cfg.mla_sliding_window);
        old_counts[static_cast<size_t>(i)] = old_cnt;
        max_old = std::max(max_old, old_cnt);
        max_pos = std::max(max_pos, p);
    }
    if (max_old > index_k_pool.length()) {
        throw std::out_of_range("MLA-DSA indexer query exceeds index_k_pool length");
    }

    const int topk = cfg.index_topk;
    const int win = cfg.mla_sliding_window;
    const int q_chunk = 16;
    const int page_rows = index_k_pool.page_rows();

    // 1. Streaming paged top-K selection over [0, old_count) in bounded query chunks.
    Array topk_ids = mx::full({seq, 0}, -1, mx::int32);
    if (max_old > 0) {
        std::vector<Array> chunk_topk;
        for (int q0 = 0; q0 < seq; q0 += q_chunk) {
            const int qn = std::min(q_chunk, seq - q0);
            Array iq_sub = (q0 == 0 && qn == seq)
                               ? iq
                               : mx::slice(iq, {q0, 0, 0}, {q0 + qn, cfg.index_n_heads, cfg.index_head_dim});
            Array u_sub = (q0 == 0 && qn == seq)
                              ? u
                              : mx::slice(u, {q0, 0}, {q0 + qn, cfg.index_n_heads});
            int chunk_max_old = 0;
            for (int i = 0; i < qn; ++i) {
                chunk_max_old = std::max(chunk_max_old, old_counts[static_cast<size_t>(q0 + i)]);
            }
            if (chunk_max_old <= 0) {
                chunk_topk.push_back(mx::full({qn, std::min(topk, max_old)}, -1, mx::int32));
                continue;
            }
            Array old_arr = detail::make_int32_array(old_counts.data() + q0, {qn});

            std::optional<Array> best_keys;
            std::optional<Array> best_ids;
            size_t pages_since_eval = 0;
            for (size_t p = 0; p < index_k_pool.page_count(); ++p) {
                const int rows_p = index_k_pool.page_valid_rows(p, chunk_max_old);
                if (rows_p <= 0) {
                    break;
                }
                const int page_base = static_cast<int>(p) * page_rows;
                Array page_k = mx::slice(index_k_pool.page_ptr(p)->rows,
                                         {0, 0}, {rows_p, cfg.index_head_dim});
                Array key_p = detail::indexer_page_keys(
                    iq_sub, u_sub, page_k, old_arr, page_base);
                Array id_base = mx::broadcast_to(
                    mx::expand_dims(mx::arange(page_base, page_base + rows_p, mx::int32), 0),
                    {qn, rows_p});
                Array id_p = mx::where(
                    mx::less(id_base, mx::expand_dims(old_arr, 1)), id_base, Array(-1, mx::int32));

                if (!best_keys) {
                    if (rows_p <= topk) {
                        best_keys = std::move(key_p);
                        best_ids = std::move(id_p);
                    } else {
                        Array part = mx::argpartition(key_p, topk, -1);
                        Array top_loc = mx::astype(mx::slice(part, {0, 0}, {qn, topk}), mx::int32);
                        best_keys = mx::take_along_axis(key_p, top_loc, -1);
                        best_ids = mx::take_along_axis(id_p, top_loc, -1);
                    }
                } else {
                    Array merged_keys = mx::concatenate({*best_keys, key_p}, -1);
                    Array merged_ids = mx::concatenate({*best_ids, id_p}, -1);
                    const int width = merged_keys.shape(1);
                    if (width <= topk) {
                        best_keys = std::move(merged_keys);
                        best_ids = std::move(merged_ids);
                    } else {
                        Array part = mx::argpartition(merged_keys, topk, -1);
                        Array top_loc = mx::astype(mx::slice(part, {0, 0}, {qn, topk}), mx::int32);
                        best_keys = mx::take_along_axis(merged_keys, top_loc, -1);
                        best_ids = mx::take_along_axis(merged_ids, top_loc, -1);
                    }
                }
                if (++pages_since_eval == 16) {
                    mx::eval({*best_keys, *best_ids});
                    pages_since_eval = 0;
                }
            }

            // Sort ascending while pushing -1 sentinel to the end.
            const int inf_i32 = std::numeric_limits<int32_t>::max();
            Array sort_in = mx::where(mx::greater_equal(*best_ids, Array(0, mx::int32)),
                                      *best_ids, Array(inf_i32, mx::int32));
            Array sorted = mx::sort(sort_in, -1);
            Array clean = mx::where(mx::less(sorted, Array(inf_i32, mx::int32)),
                                    sorted, Array(-1, mx::int32));
            const int cur_w = clean.shape(1);
            const int target_w = std::min(topk, max_old);
            if (cur_w < target_w) {
                clean = mx::concatenate(
                    {clean, mx::full({qn, target_w - cur_w}, -1, mx::int32)}, -1);
            }
            mx::async_eval(clean);
            chunk_topk.push_back(std::move(clean));
        }
        topk_ids = chunk_topk.size() == 1 ? chunk_topk[0] : mx::concatenate(chunk_topk, 0);
    }

    // 2. Append disjoint recent window [old_count, pos] (up to mla_sliding_window tokens).
    const int near_width = std::min(win, max_pos + 1);
    std::vector<int32_t> near_buf(static_cast<size_t>(seq) * static_cast<size_t>(near_width), -1);
    for (int i = 0; i < seq; ++i) {
        const int p = query_positions[static_cast<size_t>(i)];
        const int old_cnt = old_counts[static_cast<size_t>(i)];
        const int near_cnt = p + 1 - old_cnt;
        for (int j = 0; j < near_cnt; ++j) {
            near_buf[static_cast<size_t>(i) * static_cast<size_t>(near_width) +
                     static_cast<size_t>(j)] = old_cnt + j;
        }
    }
    Array near_arr = detail::make_int32_array(near_buf.data(), {seq, near_width});
    return topk_ids.shape(1) == 0 ? near_arr : mx::concatenate({topk_ids, near_arr}, -1);
}

// Execute MLA-DSA core attention (appending latent + index K to state, selecting sparse or
// dense prefix, running absorbed MLA with softmax_offset, unembedding via W_V, and applying VHA).
// Returns [T, mla_num_attention_heads, mla_v_head_dim] BF16.
inline Array mla_dsa_core_attention(const Ernie55AttnConfig& cfg,
                                    const Ernie55MlaDsaWeights& w,
                                    Ernie55MlaDsaState& state,
                                    const Array& x,
                                    const Array& qr,
                                    const Array& q_nope,
                                    const Array& q_rope_rot,
                                    int start_pos,
                                    bool exact_lanes = true) {
    const int seq = x.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.mla_num_attention_heads, cfg.mla_v_head_dim}, mx::bfloat16);
    }
    if (start_pos != state.total_tokens) {
        throw std::logic_error("MLA-DSA start_pos must match state.total_tokens");
    }
    if (start_pos + seq > cfg.max_position_embeddings) {
        throw std::length_error("MLA-DSA sequence exceeds max_position_embeddings");
    }

    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.mla_qk_rope_head_dim, cfg.mla_rope_theta);

    // 1. Append [c_kv, k_rope] to paged latent pool.
    Array kv_a = ernie55_linear(x_bf16, w.kv_a_proj_with_mqa, exact_lanes, mx::bfloat16);
    Array c_kv_raw = mx::slice(kv_a, {0, 0}, {seq, cfg.mla_kv_lora_rank});
    Array k_rope_raw = mx::slice(kv_a, {0, cfg.mla_kv_lora_rank},
                                 {seq, cfg.mla_kv_lora_rank + cfg.mla_qk_rope_head_dim});
    Array c_kv = rms_norm(c_kv_raw, w.kv_a_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array k_rope = apply_partial_rope_range(
        k_rope_raw, plain_freqs, start_pos, 1, 0, cfg.mla_qk_rope_head_dim, true, false);
    state.latent_pool.append(mx::concatenate({c_kv, k_rope}, -1));

    // 2. Append indexer K (LayerNorm -> NeoX RoPE on first 64 dims -> orthogonal Hadamard).
    Array ik_raw = ernie55_linear(x_bf16, w.indexer_wk, exact_lanes, mx::bfloat16);
    Array ik_norm = layer_norm(
        ik_raw, w.indexer_k_norm_weight, w.indexer_k_norm_bias, cfg.index_layer_norm_eps, mx::bfloat16);
    const Array idx_freqs = detail::plain_inv_freqs_gpu(cfg.index_rope_dim, cfg.mla_rope_theta);
    Array ik_rope = apply_partial_rope_range(
        ik_norm, idx_freqs, start_pos, 1, 0, cfg.index_rope_dim, false, false);
    Array ik_had = apply_orthogonal_hadamard(ik_rope);
    state.index_k_pool.append(ik_had);
    state.total_tokens = start_pos + seq;

    // 3. Split batch if it straddles the bypass boundary (index_topk + mla_sliding_window).
    const int bypass_limit = cfg.mla_max_selected();
    if (start_pos < bypass_limit && start_pos + seq > bypass_limit) {
        const int split = bypass_limit - start_pos;
        auto [w_uk, w_uv_t] = w.decompose_kv_b(cfg);
        (void)w_uk;
        (void)w_uv_t;
        auto run_segment = [&](int s0, int s1, bool dense_bypass) -> Array {
            const int seg_len = s1 - s0;
            Array qn_s = mx::slice(q_nope, {s0, 0, 0},
                                   {s1, cfg.mla_num_attention_heads, cfg.mla_qk_nope_head_dim});
            Array qr_rot_s = mx::slice(q_rope_rot, {s0, 0, 0},
                                       {s1, cfg.mla_num_attention_heads, cfg.mla_qk_rope_head_dim});
            Array qr_s = mx::slice(qr, {s0, 0}, {s1, cfg.mla_q_lora_rank});
            Array x_s = mx::slice(x_bf16, {s0, 0}, {s1, cfg.hidden_size});

            auto [w_uk_l, w_uv_t_l] = w.decompose_kv_b(cfg);
            Array qn_h = mx::transpose(mx::astype(qn_s, mx::float32), {1, 0, 2});
            Array q_abs = mx::astype(
                mx::transpose(row_exact_matmul(qn_h, w_uk_l, exact_lanes), {1, 0, 2}),
                mx::bfloat16);

            Array selected = mx::zeros({1, 1}, mx::int32);
            std::vector<int> seg_pos(static_cast<size_t>(seg_len));
            for (int i = 0; i < seg_len; ++i) {
                seg_pos[static_cast<size_t>(i)] = start_pos + s0 + i;
            }
            if (!dense_bypass) {
                Array iq_raw = mx::reshape(
                    ernie55_linear(qr_s, w.indexer_wq_b, exact_lanes, mx::bfloat16),
                    {seg_len, cfg.index_n_heads, cfg.index_head_dim});
                Array iq_rope = apply_partial_rope_range(
                    iq_raw, idx_freqs, start_pos + s0, 1, 0, cfg.index_rope_dim, false, false);
                Array iq_had = apply_orthogonal_hadamard(iq_rope);
                const float iw_scale = 1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim * cfg.index_n_heads));
                Array u = ernie55_linear(x_s, w.indexer_weights_proj, exact_lanes, mx::float32) *
                          Array(iw_scale, mx::float32);
                selected = select_mla_dsa_indices(cfg, iq_had, u, state.index_k_pool, seg_pos);
            }

            Array pos_arr = detail::make_int32_array(seg_pos.data(), {seg_len});
            Array sink_f32 = w.softmax_offset_f32();
            const int max_vis = start_pos + s1;
            std::vector<const PagedBf16Page*> pages;
            for (size_t p = 0; p < state.latent_pool.page_count(); ++p) {
                if (state.latent_pool.page_valid_rows(p, max_vis) <= 0) break;
                pages.push_back(state.latent_pool.page_ptr(p));
            }
            const int page_rows = state.latent_pool.page_rows();
            const float sm_scale = 1.0f / std::sqrt(static_cast<float>(
                cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim));
            constexpr size_t kMaxBatchPages = 16;
            std::optional<Array> m_run, l_run, acc_run;
            Array o_lat(0.0f);
            for (size_t p0 = 0; p0 < pages.size(); p0 += kMaxBatchPages) {
                const bool first_b = (p0 == 0);
                const bool last_b = (p0 + kMaxBatchPages >= pages.size());
                const int b_start = static_cast<int>(p0) * page_rows;
                int b_rows = 0;
                const size_t p_end = std::min(pages.size(), p0 + kMaxBatchPages);
                for (size_t p = p0; p < p_end; ++p) {
                    b_rows += state.latent_pool.page_valid_rows(p, max_vis);
                }
                std::optional<Array> m_next, l_next, acc_next;
                Array res = detail::run_mla_sparse_batch(
                    q_abs, qr_rot_s, sink_f32, selected, pos_arr, pages, p0, b_rows, b_start,
                    cfg.mla_kv_lora_rank, cfg.mla_qk_rope_head_dim, sm_scale,
                    dense_bypass, first_b, last_b,
                    m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
                    acc_run ? &*acc_run : nullptr, m_next, l_next, acc_next);
                if (last_b) {
                    o_lat = std::move(res);
                } else {
                    m_run = std::move(m_next);
                    l_run = std::move(l_next);
                    acc_run = std::move(acc_next);
                }
            }
            Array o_lat_h = mx::transpose(mx::astype(o_lat, mx::float32), {1, 0, 2});
            Array o_exp = mx::astype(
                mx::transpose(row_exact_matmul(o_lat_h, w_uv_t_l, exact_lanes), {1, 0, 2}),
                mx::bfloat16);
            return apply_vha_postmix(o_exp, w.vha_postmix_U, w.vha_postmix_V);
        };
        return mx::concatenate({run_segment(0, split, true), run_segment(split, seq, false)}, 0);
    }

    const bool dense_bypass = (start_pos + seq <= bypass_limit);
    auto [w_uk, w_uv_t] = w.decompose_kv_b(cfg);
    Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
    Array q_abs = mx::astype(
        mx::transpose(row_exact_matmul(qn_h, w_uk, exact_lanes), {1, 0, 2}),
        mx::bfloat16);

    std::vector<int> q_positions(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        q_positions[static_cast<size_t>(i)] = start_pos + i;
    }

    Array selected = mx::zeros({1, 1}, mx::int32);
    if (!dense_bypass) {
        Array iq_raw = mx::reshape(
            ernie55_linear(qr, w.indexer_wq_b, exact_lanes, mx::bfloat16),
            {seq, cfg.index_n_heads, cfg.index_head_dim});
        Array iq_rope = apply_partial_rope_range(
            iq_raw, idx_freqs, start_pos, 1, 0, cfg.index_rope_dim, false, false);
        Array iq_had = apply_orthogonal_hadamard(iq_rope);
        const float iw_scale = 1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim * cfg.index_n_heads));
        Array u = ernie55_linear(x_bf16, w.indexer_weights_proj, exact_lanes, mx::float32) *
                  Array(iw_scale, mx::float32);
        selected = select_mla_dsa_indices(cfg, iq_had, u, state.index_k_pool, q_positions);
    }

    Array pos_arr = detail::make_int32_array(q_positions.data(), {seq});
    Array sink_f32 = w.softmax_offset_f32();
    const int max_vis = start_pos + seq;
    std::vector<const PagedBf16Page*> pages;
    for (size_t p = 0; p < state.latent_pool.page_count(); ++p) {
        if (state.latent_pool.page_valid_rows(p, max_vis) <= 0) {
            break;
        }
        pages.push_back(state.latent_pool.page_ptr(p));
    }

    const int page_rows = state.latent_pool.page_rows();
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(
        cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim));
    constexpr size_t kMaxBatchPages = 16;
    std::optional<Array> m_run, l_run, acc_run;
    Array o_lat(0.0f);

    for (size_t p0 = 0; p0 < pages.size(); p0 += kMaxBatchPages) {
        const bool first_b = (p0 == 0);
        const bool last_b = (p0 + kMaxBatchPages >= pages.size());
        const int b_start = static_cast<int>(p0) * page_rows;
        int b_rows = 0;
        const size_t p_end = std::min(pages.size(), p0 + kMaxBatchPages);
        for (size_t p = p0; p < p_end; ++p) {
            b_rows += state.latent_pool.page_valid_rows(p, max_vis);
        }
        std::optional<Array> m_next, l_next, acc_next;
        Array res = detail::run_mla_sparse_batch(
            q_abs, q_rope_rot, sink_f32, selected, pos_arr, pages, p0, b_rows, b_start,
            cfg.mla_kv_lora_rank, cfg.mla_qk_rope_head_dim, sm_scale,
            dense_bypass, first_b, last_b,
            m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
            acc_run ? &*acc_run : nullptr, m_next, l_next, acc_next);
        if (last_b) {
            o_lat = std::move(res);
        } else {
            m_run = std::move(m_next);
            l_run = std::move(l_next);
            acc_run = std::move(acc_next);
        }
    }

    Array o_lat_h = mx::transpose(mx::astype(o_lat, mx::float32), {1, 0, 2});
    Array o_exp = mx::astype(
        mx::transpose(row_exact_matmul(o_lat_h, w_uv_t, exact_lanes), {1, 0, 2}),
        mx::bfloat16);
    return apply_vha_postmix(o_exp, w.vha_postmix_U, w.vha_postmix_V);
}

inline Array mla_dsa_output_from_mixed(const Ernie55AttnConfig& cfg,
                                       const Ernie55MlaDsaWeights& w,
                                       const Array& o_mixed,
                                       const Array& qr,
                                       bool exact_lanes = true) {
    const int seq = o_mixed.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    }
    const int out_w = cfg.mla_num_attention_heads * cfg.mla_v_head_dim;
    Array o_flat = mx::reshape(o_mixed, {seq, out_w});
    Array gate_logits = ernie55_linear(qr, w.gate_proj, exact_lanes, mx::float32);
    Array gate = mx::astype(mx::sigmoid(gate_logits), mx::bfloat16);
    Array gated = mx::multiply(o_flat, gate);
    return ernie55_linear(gated, w.o_proj, exact_lanes, mx::bfloat16);
}

inline Array mla_dsa_forward(const Ernie55AttnConfig& cfg,
                             const Ernie55MlaDsaWeights& w,
                             Ernie55MlaDsaState& state,
                             const Array& x,
                             int start_pos,
                             bool exact_lanes = true) {
    const int seq = x.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    }
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array q_a = ernie55_linear(x_bf16, w.q_a_proj, exact_lanes, mx::bfloat16);
    Array qr = rms_norm(q_a, w.q_a_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array q_b = ernie55_linear(qr, w.q_b_proj, exact_lanes, mx::bfloat16);
    const int q_head_dim = cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim;
    Array q_heads = mx::reshape(q_b, {seq, cfg.mla_num_attention_heads, q_head_dim});
    Array q_nope = mx::slice(q_heads, {0, 0, 0},
                             {seq, cfg.mla_num_attention_heads, cfg.mla_qk_nope_head_dim});
    Array q_rope_raw = mx::slice(q_heads, {0, 0, cfg.mla_qk_nope_head_dim},
                                 {seq, cfg.mla_num_attention_heads, q_head_dim});
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.mla_qk_rope_head_dim, cfg.mla_rope_theta);
    Array q_rope_rot = apply_partial_rope_range(
        q_rope_raw, plain_freqs, start_pos, 1, 0, cfg.mla_qk_rope_head_dim, true, false);

    Array o_mixed = mla_dsa_core_attention(
        cfg, w, state, x_bf16, qr, q_nope, q_rope_rot, start_pos, exact_lanes);
    return mla_dsa_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array mla_dsa_forward_cohort(const Ernie55AttnConfig& cfg,
                                   const Ernie55MlaDsaWeights& w,
                                   const std::vector<Ernie55MlaDsaState*>& states,
                                   const Array& x,
                                       std::span<const int> start_positions,
                                   std::span<const int> row_counts,
                                   bool exact_lanes = true) {
    const int width = static_cast<int>(states.size());
    if (width == 0) {
        return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    }
    const int rows = x.shape(0);
    if (start_positions.size() != states.size() || row_counts.size() != states.size() ||
        std::any_of(row_counts.begin(), row_counts.end(), [](int count) { return count <= 0; })) {
        throw std::invalid_argument("MLA-DSA batch size mismatch");
    }
    std::vector<int> positions;
    positions.reserve(rows);
    for (int lane = 0; lane < width; ++lane) {
        const int start = start_positions[lane];
        for (int row = 0; row < row_counts[lane]; ++row) positions.push_back(start + row);
    }
    if (positions.size() != static_cast<size_t>(rows)) {
        throw std::invalid_argument("ERNIE 5.5 attention cohort row count mismatch");
    }
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array q_a = ernie55_linear(x_bf16, w.q_a_proj, exact_lanes, mx::bfloat16);
    Array qr = rms_norm(q_a, w.q_a_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array q_b = ernie55_linear(qr, w.q_b_proj, exact_lanes, mx::bfloat16);
    const int q_head_dim = cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim;
    Array q_heads = mx::reshape(q_b, {rows, cfg.mla_num_attention_heads, q_head_dim});
    Array q_nope = mx::slice(q_heads, {0, 0, 0},
                             {rows, cfg.mla_num_attention_heads, cfg.mla_qk_nope_head_dim});
    Array q_rope_raw = mx::slice(q_heads, {0, 0, cfg.mla_qk_nope_head_dim},
                                 {rows, cfg.mla_num_attention_heads, q_head_dim});
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.mla_qk_rope_head_dim, cfg.mla_rope_theta);
    Array q_rope_rot = apply_partial_rope_positions(
        q_rope_raw, plain_freqs, positions, 0, cfg.mla_qk_rope_head_dim, true, false);

    std::vector<Array> lane_outs;
    lane_outs.reserve(static_cast<size_t>(width));
    int begin = 0;
    for (int lane = 0; lane < width; ++lane) {
        const int end = begin + row_counts[lane];
        Array x_l = mx::slice(x_bf16, {begin, 0}, {end, cfg.hidden_size});
        Array qr_l = mx::slice(qr, {begin, 0}, {end, cfg.mla_q_lora_rank});
        Array qn_l = mx::slice(q_nope, {begin, 0, 0},
                               {end, cfg.mla_num_attention_heads, cfg.mla_qk_nope_head_dim});
        Array qrr_l = mx::slice(q_rope_rot, {begin, 0, 0},
                                {end, cfg.mla_num_attention_heads, cfg.mla_qk_rope_head_dim});
        lane_outs.push_back(mla_dsa_core_attention(
            cfg, w, *states[static_cast<size_t>(lane)], x_l, qr_l, qn_l, qrr_l,
            start_positions[static_cast<size_t>(lane)], exact_lanes));
        begin = end;
    }
    Array o_mixed = lane_outs.size() == 1 ? lane_outs[0] : mx::concatenate(lane_outs, 0);
    return mla_dsa_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array mla_dsa_forward_batch(const Ernie55AttnConfig& cfg,
                                   const Ernie55MlaDsaWeights& w,
                                   const std::vector<Ernie55MlaDsaState*>& states,
                                   const Array& x,
                                   const std::vector<int>& start_positions,
                                   bool exact_lanes = true) {
    const std::vector<int> row_counts(states.size(), 1);
    return mla_dsa_forward_cohort(cfg, w, states, x, start_positions, row_counts, exact_lanes);
}

}  // namespace vf::ernie55
