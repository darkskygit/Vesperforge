#pragma once

// ERNIE 5.5 Flash Preview native attention:
//   - 37-layer HCA-C128 (16x YaRN interleaved RoPE, FP32 block-128 compressor,
//     paged global compressed KV pool, COW SWA-128 ring, attn_sink, VHA, inv_rope)
//   - 6-layer MLA-DSA (interleaved plain RoPE, paged latent pool, NeoX+Hadamard
//     Lightning Indexer with chunked top-2048 + near-128 dedup, absorbed sparse MLA,
//     softmax_offset sink, VHA)
//   - Exact prefix commit and rollback across block and window boundaries

#include "stream_sync.hpp"
#include "ernie55_blocks.hpp"
#include "ernie55_types.hpp"
#include "ernie55_indexer.hpp"
#include "ernie55_prefill_attn.hpp"
#include "bailing_quant.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"

#include <span>
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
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

// Set VESPERFORGE_ERNIE55_PACK_DENSE_COMPRESSOR=0 to keep separate BF16 projections.
inline bool ernie55_pack_dense_compressor_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_PACK_DENSE_COMPRESSOR");
    return !value || std::string_view(value) != "0";
}

struct Ernie55HcaWeights {
    LinearWeight packed_qkv;
    LinearWeight packed_compressor;
    LinearWeight packed_dense_compressor;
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

    void pack_dense_compressor() {
        auto& kv = compressor_linear_wkv;
        auto& gate = compressor_linear_wgate;
        if (packed_dense_compressor.out_dim != 0 || !ernie55_pack_dense_compressor_enabled() ||
            mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
            kv.format != vf::bailing::WeightFormat::dense ||
            gate.format != vf::bailing::WeightFormat::dense ||
            kv.weight.shape() != mx::Shape{512, 4096} || gate.weight.shape() != kv.weight.shape() ||
            kv.weight.dtype() != mx::bfloat16 || gate.weight.dtype() != mx::bfloat16) {
            return;
        }

        Array joined = mx::concatenate({kv.weight, gate.weight}, 0);
        Array kv_view = mx::slice(joined, {0, 0}, {512, 4096});
        Array gate_view = mx::slice(joined, {512, 0}, {1024, 4096});
        mx::eval(joined, kv_view, gate_view);
        mx::synchronize();
        packed_dense_compressor = LinearWeight::make_dense(joined);
        kv = LinearWeight::make_dense(kv_view);
        gate = LinearWeight::make_dense(gate_view);
    }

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
    LinearWeight packed_qkv;
    LinearWeight packed_q_b_idx;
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

// Set VESPERFORGE_ERNIE55_FUSED_PAGE_INIT=0 to initialize new paged BF16 pages with stock zeros + slice_update.
inline bool ernie55_fused_page_init_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_PAGE_INIT");
    return !value || std::string_view(value) != "0";
}

inline thread_local uint64_t paged_bf16_init_dispatches = 0;

// Initialize a [alloc_rows, dim] BF16 page in one GPU pass.
// Rows [0, take) copy raw uint16 bits from src, and rows [take, alloc_rows)
// are zeroed to 0x0000 to uphold the NAX zero-tail invariant.
inline Array init_paged_bf16_page(const Array& src, int alloc_rows) {
    const int take = src.shape(0);
    const int dim = src.shape(1);
    if (take == alloc_rows && src.ndim() == 2 && src.dtype() == mx::bfloat16) {
        return vf::is_known_row_contiguous(src) ? src : mx::contiguous(src);
    }
    if (ernie55_fused_page_init_enabled() && mx::default_device() == mx::Device::gpu &&
        src.ndim() == 2 && src.dtype() == mx::bfloat16 &&
        take > 0 && alloc_rows > take && dim > 0 && src.size() >= 8) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_init_bf16_page", {"src", "params"}, {"out"}, R"metal(
            const size_t tid = size_t(thread_position_in_grid.x);
            const uint take = uint(params[0]);
            const uint alloc_rows = uint(params[1]);
            const uint dim = uint(params[2]);
            const uint cols8 = (dim + 7u) >> 3u;
            const size_t total = size_t(alloc_rows) * size_t(cols8);
            const size_t base = tid * 4u;
            if (base >= total) return;

            if ((dim & 7u) == 0u && base >= size_t(take) * size_t(cols8)) {
                device uint4* dst4 = reinterpret_cast<device uint4*>(out) + base;
                if (base + 4u <= total) {
                    dst4[0] = uint4(0u);
                    dst4[1] = uint4(0u);
                    dst4[2] = uint4(0u);
                    dst4[3] = uint4(0u);
                } else {
                    const size_t rem = total - base;
                    for (size_t k = 0u; k < rem; ++k) {
                        dst4[k] = uint4(0u);
                    }
                }
                return;
            }

            const long s0 = src_strides[0];
            const long s1 = src_strides[1];
            const device uint16_t* src_base = reinterpret_cast<const device uint16_t*>(src);
            device uint16_t* out_base = reinterpret_cast<device uint16_t*>(out);
            for (size_t k = 0u; k < 4u; ++k) {
                const size_t elem = base + k;
                if (elem >= total) break;
                const size_t row = elem / size_t(cols8);
                const uint col = uint(elem - row * size_t(cols8)) * 8u;
                device uint16_t* dst = out_base + row * size_t(dim) + size_t(col);
                const bool full8 = (col + 8u <= dim);
                if (row >= size_t(take)) {
                    if (full8) {
                        *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(0u, 0u, 0u, 0u);
                    } else {
                        for (uint i = 0u; col + i < dim; ++i) {
                            dst[i] = uint16_t(0u);
                        }
                    }
                    continue;
                }

                const device uint16_t* src_u16 = src_base + long(row) * s0 + long(col) * s1;
                if (full8) {
                    if (s1 == 1 && (reinterpret_cast<uintptr_t>(src_u16) & 7u) == 0u) {
                        const ushort4 v0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src_u16));
                        const ushort4 v1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src_u16 + 4u));
                        *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                        *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                    } else {
                        const ushort4 v0(src_u16[0], src_u16[s1], src_u16[2 * s1], src_u16[3 * s1]);
                        const ushort4 v1(src_u16[4 * s1], src_u16[5 * s1], src_u16[6 * s1], src_u16[7 * s1]);
                        *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                        *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                    }
                } else {
                    for (uint i = 0u; col + i < dim; ++i) {
                        dst[i] = src_u16[long(i) * s1];
                    }
                }
            }
            )metal",
            "", /*ensure_row_contiguous=*/false);
        struct ParamsCache {
            struct Entry {
                int take = 0;
                int alloc_rows = 0;
                int dim = 0;
                std::optional<Array> arr;
            };
            std::array<Entry, 16> entries{};
            size_t next_slot = 0;
            Array get(int t, int a, int d) {
                for (const auto& e : entries) {
                    if (e.arr.has_value() && e.take == t && e.alloc_rows == a && e.dim == d) {
                        return *e.arr;
                    }
                }
                const std::array<int32_t, 8> meta{t, a, d, 0, 0, 0, 0, 0};
                Array arr(meta.data(), {8}, mx::int32);
                auto& slot = entries[next_slot];
                slot.take = t;
                slot.alloc_rows = a;
                slot.dim = d;
                slot.arr = arr;
                next_slot = (next_slot + 1) % entries.size();
                return arr;
            }
        };
        thread_local ParamsCache params_cache;
        const size_t cols8 = static_cast<size_t>((dim + 7) / 8);
        const size_t total_vec8 = static_cast<size_t>(alloc_rows) * cols8;
        const size_t total_threads = (total_vec8 + 3u) / 4u;
        if (total_threads <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            const int grid_x = static_cast<int>(total_threads);
            const int tg_x = std::min(grid_x, 256);
            ++paged_bf16_init_dispatches;
            return kernel({src, params_cache.get(take, alloc_rows, dim)},
                          {{alloc_rows, dim}}, {mx::bfloat16},
                          {grid_x, 1, 1}, {tg_x, 1, 1}, {},
                          std::nullopt, false, {})[0];
        }
    }

    Array page = mx::zeros({alloc_rows, dim}, mx::bfloat16);
    return mx::slice_update(page, src, {0, 0}, {take, dim});
}

struct PagedBf16Page {
    Array rows;  // [capacity_rows, dim] BF16
    int capacity_rows = 0;

    PagedBf16Page(int cap_rows, int dim)
        : rows(mx::zeros({cap_rows, dim}, mx::bfloat16)), capacity_rows(cap_rows) {}

    PagedBf16Page(int cap_rows, Array data)
        : rows(std::move(data)), capacity_rows(cap_rows) {}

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
        if (max_rows_ > 0 && end > max_rows_) {
            throw std::length_error("paged pool append exceeds max_position_embeddings");
        }
        const bool fused_init = ernie55_fused_page_init_enabled();
        if (!fused_init) {
            ensure_capacity(end);
        }

        Array src_bf16 = src.dtype() == mx::bfloat16 ? src : mx::astype(src, mx::bfloat16);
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
                Array part = (src_off == 0 && take == count)
                                 ? src_bf16
                                 : mx::slice(src_bf16, {src_off, 0}, {src_off + take, dim_});
                auto new_page = std::make_shared<PagedBf16Page>(
                    alloc_rows, init_paged_bf16_page(part, alloc_rows));
                if (exists) {
                    pages_[static_cast<size_t>(page_idx)] = std::move(new_page);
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

    void copy_raw_rows_into(int start, int count, auto& writer) const {
        if (count == 0) return;
        const auto rows = read_rows(start, count);
        writer.bytes(rows.data<uint8_t>(), rows.nbytes());
    }

    // The importer owns these pages until it installs the restored state.
    void append_raw_bf16(int count, const uint8_t* bytes) {
        if (count < 0 || count > max_rows_ - length_) throw std::out_of_range("invalid snapshot row count");
        const size_t stride = size_t(dim_) * sizeof(uint16_t);
        for (int end = length_ + count; length_ < end;) {
            const int offset = length_ % page_rows_;
            if (offset == 0) {
                const int capacity = std::min(page_rows_, max_rows_ - length_);
                auto buffer = mx::allocator::malloc(capacity * stride);
                std::memset(buffer.buffer().raw_ptr(), 0, capacity * stride);
                pages_.push_back(std::make_shared<PagedBf16Page>(
                    capacity, Array(std::move(buffer), {capacity, dim_}, mx::bfloat16)));
            }
            auto& page = *pages_.back();
            const int take = std::min(end - length_, page.capacity_rows - offset);
            std::memcpy(page.rows.data<uint8_t>() + offset * stride, bytes, take * stride);
            bytes += take * stride;
            length_ += take;
        }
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

    Array read_prefix_eval(int count) const { return read_rows(0, count); }

    Array read_rows(int start, int count) const {
        if (start < 0 || count < 0 || count > length_ - start) throw std::out_of_range("invalid paged pool rows");
        if (count == 0) return mx::zeros({0, dim_}, mx::bfloat16);
        std::vector<Array> parts;
        for (int end = start + count; start < end;) {
            const auto& page = *pages_[start / page_rows_];
            const int offset = start % page_rows_, take = std::min(end - start, page.capacity_rows - offset);
            parts.push_back(mx::slice(page.rows, {offset, 0}, {offset + take, dim_}));
            start += take;
        }
        Array out = mx::contiguous(parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0));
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

    const Array& raw_rows() const { return page_->rows; }
    void restore_raw(Array rows, int length) {
        page_->rows = std::move(rows);
        length_ = length;
    }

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

    HcaPendingBlock(Array kv, Array gate, int c_ratio, int d)
        : kv_f32(std::move(kv)),
          gate_f32(std::move(gate)),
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
            pending.reset();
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

inline thread_local uint64_t hca_q_rms_norm_dispatches = 0;

// Fuse unweighted BF16 HCA Q RMSNorm for last dimension 512 into one Metal pass.
// Matches MLX row_reduce_simple (32 threads, 4 reads, 4 blocks) and precise rsqrt
// so the output matches the FP32 stock graph bitwise without FP32 temporaries.
inline Array rms_norm_hca_q_512(const Array& x, float eps) {
    if (mx::default_device() == mx::Device::gpu &&
        x.dtype() == mx::bfloat16 &&
        x.ndim() >= 2 &&
        x.shape(-1) == 512 &&
        x.size() > 0 &&
        x.size() / 512 <= static_cast<size_t>(INT32_MAX / 32) &&
        (x.has_primitive() || x.strides().back() == 1)) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_hca_q_rms_norm_512", {"x", "eps_arr"}, {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t row = size_t(threadgroup_position_in_grid.x);
            const size_t lid = size_t(thread_position_in_threadgroup.x);
            const size_t base = row * 512u + lid * 4u;
            float4 cached[4];
            float total = 0.0f;
            for (uint b = 0; b < 4u; ++b) {
                const size_t off = base + size_t(b) * 128u;
                const float4 v = float4(float(x[off]), float(x[off + 1u]),
                                        float(x[off + 2u]), float(x[off + 3u]));
                cached[b] = v;
                total += v.x * v.x;
                total += v.y * v.y;
                total += v.z * v.z;
                total += v.w * v.w;
            }
            total = simd_sum(total);
            const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps_arr[0]);
            for (uint b = 0; b < 4u; ++b) {
                const size_t off = base + size_t(b) * 128u;
                const float4 y = cached[b] * inv;
                const ushort4 ow(
                    as_type<ushort>(static_cast<bfloat16_t>(y.x)),
                    as_type<ushort>(static_cast<bfloat16_t>(y.y)),
                    as_type<ushort>(static_cast<bfloat16_t>(y.z)),
                    as_type<ushort>(static_cast<bfloat16_t>(y.w)));
                *reinterpret_cast<device packed_ushort4*>(out + off) = ow;
            }
            )metal", "", true);
        const int rows = static_cast<int>(x.size() / 512);
        auto output = kernel({x, mx::reshape(Array(eps, mx::float32), {1})},
                             {x.shape()}, {mx::bfloat16},
                             {rows * 32, 1, 1}, {32, 1, 1},
                             {}, std::nullopt, false, {});
        ++hca_q_rms_norm_dispatches;
        return output[0];
    }
    return rms_norm(x, std::nullopt, eps, mx::bfloat16);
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

struct RopeFreqKey {
    int rope_dim; uint32_t base_bits; int original_max_pos; uint32_t factor_bits; int beta_fast; int beta_slow;
    bool operator==(const RopeFreqKey&) const = default;
};

inline Array yarn_inv_freqs_gpu(int rope_dim, float base, int original_max_pos,
                                 float factor, int beta_fast, int beta_slow) {
    uint32_t base_bits = 0, factor_bits = 0;
    std::memcpy(&base_bits, &base, sizeof(base));
    std::memcpy(&factor_bits, &factor, sizeof(factor));
    const RopeFreqKey key{rope_dim, base_bits, original_max_pos, factor_bits, beta_fast, beta_slow};
    static std::mutex cache_mu;
    static std::vector<std::pair<RopeFreqKey, Array>> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        for (const auto& e : cache) if (e.first == key) return e.second;
    }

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
    Array out = make_float32_array(freqs.data(), {half});
    mx::eval(out);
    std::lock_guard<std::mutex> lock(cache_mu);
    for (const auto& e : cache) if (e.first == key) return e.second;
    cache.emplace_back(key, out);
    return out;
}

inline Array plain_inv_freqs_gpu(int rope_dim, float base) {
    return yarn_inv_freqs_gpu(rope_dim, base, 0, 1.0f, 0, 0);
}

}  // namespace detail

inline std::atomic<uint64_t>& partial_rope_strided_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t partial_rope_strided_dispatch_count() {
    return partial_rope_strided_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_STRIDED_ROPE=0 to select the contiguous-copy partial RoPE path.
inline bool partial_rope_strided_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_ERNIE55_STRIDED_ROPE");
    return !value || std::string_view(value) != "0";
}

inline std::vector<int64_t> partial_rope_make_row_contig_strides(const mx::Shape& shape) {
    std::vector<int64_t> out(shape.size(), 1);
    int64_t running = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        out[i] = running;
        running *= static_cast<int64_t>(shape[i]);
    }
    return out;
}

inline bool partial_rope_is_row_contiguous(const mx::Shape& shape,
                                           const std::vector<int64_t>& strides) {
    if (shape.size() != strides.size()) {
        return false;
    }
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 1) {
            continue;
        }
        if (strides[i] != expected) {
            return false;
        }
        expected *= static_cast<int64_t>(shape[i]);
    }
    return true;
}

inline bool partial_rope_synthesize_strides(const Array& a,
                                            std::vector<int64_t>& out_strides,
                                            int depth) {
    if (depth > 4) {
        return false;
    }
    if (a.is_available()) {
        const auto& strides = a.strides();
        if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty()) {
            return false;
        }
        for (int64_t s : strides) {
            if (s < 0) {
                return false;
            }
        }
        out_strides.assign(strides.begin(), strides.end());
        return true;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Slice") {
        if (a.inputs().size() != 1) {
            return false;
        }
        const auto* sl = static_cast<const mx::Slice*>(&a.primitive());
        const auto [starts, ends, step] = sl->state();
        (void)starts;
        (void)ends;
        if (step.size() != static_cast<size_t>(a.ndim()) || step.empty()) {
            return false;
        }
        for (int st : step) {
            if (st <= 0) {
                return false;
            }
        }
        std::vector<int64_t> base_strides;
        if (!partial_rope_synthesize_strides(a.inputs()[0], base_strides, depth + 1) ||
            base_strides.size() != step.size()) {
            return false;
        }
        out_strides.resize(step.size());
        for (size_t i = 0; i < step.size(); ++i) {
            out_strides[i] = base_strides[i] * static_cast<int64_t>(step[i]);
        }
        return true;
    }
    if (op == "Transpose" && a.inputs().size() == 1) {
        const auto* tr = static_cast<const mx::Transpose*>(&a.primitive());
        const auto& axes = tr->state();
        if (axes.size() != static_cast<size_t>(a.ndim())) {
            return false;
        }
        std::vector<int64_t> base_strides;
        if (!partial_rope_synthesize_strides(a.inputs()[0], base_strides, depth + 1) ||
            base_strides.size() != axes.size()) {
            return false;
        }
        out_strides.resize(axes.size());
        for (size_t i = 0; i < axes.size(); ++i) {
            if (axes[i] < 0 || static_cast<size_t>(axes[i]) >= base_strides.size()) {
                return false;
            }
            out_strides[i] = base_strides[static_cast<size_t>(axes[i])];
        }
        return true;
    }
    if (op == "Broadcast" && a.inputs().size() == 1) {
        const Array& base = a.inputs()[0];
        std::vector<int64_t> base_strides;
        if (!partial_rope_synthesize_strides(base, base_strides, depth + 1)) {
            return false;
        }
        const size_t out_nd = static_cast<size_t>(a.ndim());
        const size_t in_nd = base_strides.size();
        if (in_nd > out_nd || out_nd == 0) {
            return false;
        }
        out_strides.assign(out_nd, 0);
        const size_t pad = out_nd - in_nd;
        for (size_t i = 0; i < in_nd; ++i) {
            const int in_dim = base.shape(static_cast<int>(i));
            const int out_dim = a.shape(static_cast<int>(pad + i));
            if (in_dim == 1 && out_dim > 1) {
                out_strides[pad + i] = 0;
            } else if (in_dim == out_dim) {
                out_strides[pad + i] = base_strides[i];
            } else {
                return false;
            }
        }
        return true;
    }
    if (vf::is_known_row_contiguous(a, depth)) {
        out_strides = partial_rope_make_row_contig_strides(a.shape());
        return true;
    }
    return false;
}

inline bool partial_rope_strided_eligible(const Array& x) {
    if ((x.ndim() != 2 && x.ndim() != 3) || x.size() < 8) {
        return false;
    }
    std::vector<int64_t> strides;
    if (!partial_rope_synthesize_strides(x, strides, 0)) {
        return false;
    }
    if (strides.size() != static_cast<size_t>(x.ndim())) {
        return false;
    }
    for (int64_t s : strides) {
        if (s < 0) {
            return false;
        }
    }
    return !partial_rope_is_row_contiguous(x.shape(), strides);
}

// Partial RoPE (interleaved or NeoX split-half, forward or inverse) at explicit positions.
inline Array apply_partial_rope_positions(const Array& x,
                                          const Array& inv_freqs,
                                          const std::vector<int>& positions,
                                          int rope_offset,
                                          int rope_dim,
                                          bool interleaved,
                                          bool inverse = false) {
    if (x.shape(0) == 0 || x.size() == 0) {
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
        rope_offset < 0 || rope_dim < 0 || rope_dim > dim || rope_offset > dim - rope_dim) {
        throw std::invalid_argument("invalid RoPE slice bounds");
    }
    if (inv_freqs.size() < static_cast<size_t>(rope_dim / 2)) {
        throw std::invalid_argument("inv_freqs too short in apply_partial_rope_positions");
    }
    if (rope_dim == 0) {
        return x;
    }
    const int half_dim = dim / 2;
    const int grid_x = ((half_dim + 127) / 128) * 128;
    const Array pos_arr = detail::make_int32_array(positions.data(), {n});
    const int flags = (inverse ? 1 : 0) | (interleaved ? 2 : 0);
    const std::array<int32_t, 4> pvals{n, rope_offset, rope_dim, flags};
    const Array params = detail::make_int32_array(pvals.data(), {4});
    const Array inv_c = mx::contiguous(inv_freqs);

    if (partial_rope_strided_enabled() && partial_rope_strided_eligible(x)) {
        static const auto strided_kernel = vf::metal_kernel(
            "vf_ernie55_partial_rope_strided",
            {"x", "inv_freqs", "positions", "params"},
            {"out"},
            R"metal(
            #pragma clang fp contract(off)
            const uint pair_in_head = thread_position_in_grid.x;
            const uint h = threadgroup_position_in_grid.y;
            const uint t = threadgroup_position_in_grid.z;
            const uint half_dim = uint(DIM) / 2u;
            if (pair_in_head >= half_dim || h >= uint(HEADS) || t >= uint(params[0])) return;
            const int rope_offset = params[1];
            const int rope_dim = params[2];
            const bool inverse = (params[3] & 1) != 0;
            const bool interleaved = (params[3] & 2) != 0;

            const size_t dst_head_base = (size_t(t) * size_t(HEADS) + size_t(h)) * size_t(DIM);
            const int64_t s_t = int64_t(x_strides[0]);
            const int64_t s_h = (NDIM == 3) ? int64_t(x_strides[1]) : 0;
            const int64_t s_d = (NDIM == 3) ? int64_t(x_strides[2]) : int64_t(x_strides[1]);
            const int64_t src_head_base = int64_t(t) * s_t + int64_t(h) * s_h;

            const uint start_pair = uint(rope_offset) / 2u;
            const uint end_pair = uint(rope_offset + rope_dim) / 2u;
            if (pair_in_head < start_pair || pair_in_head >= end_pair) {
                const uint c0 = pair_in_head * 2u;
                out[dst_head_base + size_t(c0)] = x[src_head_base + int64_t(c0) * s_d];
                out[dst_head_base + size_t(c0 + 1u)] = x[src_head_base + int64_t(c0 + 1u) * s_d];
                return;
            }

            const uint rp = pair_in_head - start_pair;
            const uint c0 = interleaved ? (uint(rope_offset) + rp * 2u)
                                        : (uint(rope_offset) + rp);
            const uint c1 = interleaved ? (c0 + 1u)
                                        : (c0 + uint(rope_dim) / 2u);
            const float angle = float(positions[t]) * inv_freqs[rp];
            const float c = cos(angle);
            const float s = inverse ? -sin(angle) : sin(angle);
            const float re = float(x[src_head_base + int64_t(c0) * s_d]);
            const float im = float(x[src_head_base + int64_t(c1) * s_d]);
            out[dst_head_base + size_t(c0)] = static_cast<T>(metal::fma(re, c, -(im * s)));
            out[dst_head_base + size_t(c1)] = static_cast<T>(metal::fma(re, s, im * c));
            )metal", "", false);

        partial_rope_strided_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return strided_kernel({x, inv_c, pos_arr, params},
                              {x.shape()}, {x.dtype()},
                              {grid_x, heads, n}, {128, 1, 1},
                              {{"T", x.dtype()}, {"DIM", dim}, {"HEADS", heads}, {"NDIM", ndim}},
                              std::nullopt, false, {})[0];
    }

    Array cont = mx::contiguous(x);

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_partial_rope",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint pair_in_head = thread_position_in_grid.x;
        const uint h = threadgroup_position_in_grid.y;
        const uint t = threadgroup_position_in_grid.z;
        const uint half_dim = uint(DIM) / 2u;
        if (pair_in_head >= half_dim || h >= uint(HEADS) || t >= uint(params[0])) return;
        const int rope_offset = params[1];
        const int rope_dim = params[2];
        const bool inverse = (params[3] & 1) != 0;
        const bool interleaved = (params[3] & 2) != 0;

        const size_t head_base = (size_t(t) * size_t(HEADS) + size_t(h)) * size_t(DIM);

        const uint start_pair = uint(rope_offset) / 2u;
        const uint end_pair = uint(rope_offset + rope_dim) / 2u;
        if (pair_in_head < start_pair || pair_in_head >= end_pair) {
            const size_t elem = head_base + size_t(pair_in_head) * 2u;
            out[elem] = x[elem];
            out[elem + 1u] = x[elem + 1u];
            return;
        }

        const uint rp = pair_in_head - start_pair;
        const size_t e0 = interleaved ? (head_base + size_t(rope_offset) + size_t(rp) * 2u)
                                      : (head_base + size_t(rope_offset) + size_t(rp));
        const size_t e1 = interleaved ? (e0 + 1u)
                                      : (e0 + size_t(rope_dim) / 2u);
        const float angle = float(positions[t]) * inv_freqs[rp];
        const float c = cos(angle);
        const float s = inverse ? -sin(angle) : sin(angle);
        const float re = float(x[e0]);
        const float im = float(x[e1]);
        out[e0] = static_cast<T>(metal::fma(re, c, -(im * s)));
        out[e1] = static_cast<T>(metal::fma(re, s, im * c));
        )metal");

    return kernel({cont, inv_c, pos_arr, params},
                  {cont.shape()}, {cont.dtype()},
                  {grid_x, heads, n}, {128, 1, 1},
                  {{"T", cont.dtype()}, {"DIM", dim}, {"HEADS", heads}},
                  std::nullopt, false, {})[0];
}

inline thread_local uint64_t hca_q_rms_rope_dispatches = 0;

// Fuse unweighted BF16 HCA Q RMSNorm (width 512) and forward partial interleaved RoPE
// (offset 448, dim 64) into one Metal pass at 0 ULP vs rms_norm_hca_q_512 + apply_partial_rope_positions.
inline Array rms_norm_hca_q_512_rope(const Array& x,
                                     const Array& inv_freqs,
                                     const std::vector<int>& positions,
                                     int rope_offset,
                                     int rope_dim,
                                     bool interleaved,
                                     bool inverse,
                                     float eps) {
    auto fallback = [&]() -> Array {
        Array q_norm = rms_norm_hca_q_512(x, eps);
        return apply_partial_rope_positions(
            q_norm, inv_freqs, positions, rope_offset, rope_dim, interleaved, inverse);
    };
    if (!ernie55_fused_ops_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.ndim() != 3 ||
        x.dtype() != mx::bfloat16 ||
        x.shape(0) <= 0 ||
        x.shape(1) <= 0 ||
        x.shape(2) != 512 ||
        static_cast<int>(positions.size()) != x.shape(0) ||
        rope_offset != 448 ||
        rope_dim != 64 ||
        !interleaved ||
        inverse ||
        inv_freqs.ndim() != 1 ||
        inv_freqs.dtype() != mx::float32 ||
        inv_freqs.shape(0) != 32 ||
        x.size() / 512 > static_cast<size_t>(INT32_MAX / 32) ||
        (!x.has_primitive() && x.strides().back() != 1)) {
        return fallback();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_hca_q_rms_rope_512",
        {"x", "inv_freqs", "positions", "eps_arr"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.x);
        const size_t lid = size_t(thread_position_in_threadgroup.x);
        const size_t base = row * 512u + lid * 4u;
        float4 cached[4];
        float total = 0.0f;
        for (uint b = 0u; b < 4u; ++b) {
            const size_t off = base + size_t(b) * 128u;
            const float4 v = float4(float(x[off]), float(x[off + 1u]),
                                    float(x[off + 2u]), float(x[off + 3u]));
            cached[b] = v;
            total += v.x * v.x;
            total += v.y * v.y;
            total += v.z * v.z;
            total += v.w * v.w;
        }
        total = simd_sum(total);
        const float inv = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps_arr[0]);

        for (uint b = 0u; b < 3u; ++b) {
            const size_t off = base + size_t(b) * 128u;
            const float4 y = cached[b] * inv;
            const ushort4 ow(
                as_type<ushort>(static_cast<bfloat16_t>(y.x)),
                as_type<ushort>(static_cast<bfloat16_t>(y.y)),
                as_type<ushort>(static_cast<bfloat16_t>(y.z)),
                as_type<ushort>(static_cast<bfloat16_t>(y.w)));
            *reinterpret_cast<device packed_ushort4*>(out + off) = ow;
        }

        const size_t off3 = base + 384u;
        const float4 y3 = cached[3] * inv;
        const bfloat16_t b0 = static_cast<bfloat16_t>(y3.x);
        const bfloat16_t b1 = static_cast<bfloat16_t>(y3.y);
        const bfloat16_t b2 = static_cast<bfloat16_t>(y3.z);
        const bfloat16_t b3 = static_cast<bfloat16_t>(y3.w);
        if (lid < 16u) {
            *reinterpret_cast<device packed_ushort4*>(out + off3) = ushort4(
                as_type<ushort>(b0), as_type<ushort>(b1), as_type<ushort>(b2), as_type<ushort>(b3));
        } else {
            const size_t t = row / size_t(HEADS);
            const float pos_f = float(positions[t]);
            const uint rp0 = (uint(lid) - 16u) * 2u;
            const float a0 = pos_f * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = sin(a0);
            const float r0 = float(b0);
            const float i0 = float(b1);
            const bfloat16_t o0 = static_cast<bfloat16_t>(metal::fma(r0, c0, -(i0 * s0)));
            const bfloat16_t o1 = static_cast<bfloat16_t>(metal::fma(r0, s0, i0 * c0));

            const float a1 = pos_f * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = sin(a1);
            const float r1 = float(b2);
            const float i1 = float(b3);
            const bfloat16_t o2 = static_cast<bfloat16_t>(metal::fma(r1, c1, -(i1 * s1)));
            const bfloat16_t o3 = static_cast<bfloat16_t>(metal::fma(r1, s1, i1 * c1));

            *reinterpret_cast<device packed_ushort4*>(out + off3) = ushort4(
                as_type<ushort>(o0), as_type<ushort>(o1), as_type<ushort>(o2), as_type<ushort>(o3));
        }
        )metal", "", true);

    const int n = x.shape(0);
    const int heads = x.shape(1);
    const int rows = static_cast<int>(x.size() / 512);
    const Array pos_arr = detail::make_int32_array(positions.data(), {n});
    Array out = kernel(
        {x, mx::contiguous(inv_freqs), pos_arr, mx::reshape(Array(eps, mx::float32), {1})},
        {x.shape()}, {mx::bfloat16},
        {rows * 32, 1, 1}, {32, 1, 1},
        {{"HEADS", heads}}, std::nullopt, false, {})[0];
    ++hca_q_rms_rope_dispatches;
    return out;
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

inline std::atomic<uint64_t>& mla_kv_latent_prep_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t mla_kv_latent_prep_dispatch_count() {
    return mla_kv_latent_prep_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_FUSED_MLA_KV_PREP=0 to select the stock MLA latent norm, RoPE, and concat path.
inline bool mla_kv_latent_prep_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_MLA_KV_PREP");
    return !value || std::string_view(value) != "0";
}

inline Array mla_kv_latent_prep_stock(const Array& kv_a,
                                      const Array& kv_norm_w,
                                      const Array& inv_freqs,
                                      const std::vector<int>& positions,
                                      int r_kv,
                                      int rope_dim,
                                      float eps) {
    const int seq = kv_a.shape(0);
    Array c_kv = rms_norm(mx::slice(kv_a, {0, 0}, {seq, r_kv}), kv_norm_w, eps, mx::bfloat16);
    Array k_rope = apply_partial_rope_positions(
        mx::slice(kv_a, {0, r_kv}, {seq, r_kv + rope_dim}),
        inv_freqs, positions, 0, rope_dim, true, false);
    return mx::concatenate({c_kv, k_rope}, -1);
}

inline Array mla_kv_latent_prep_bf16_launch(const Array& kv_a,
                                            const Array& kv_norm_w,
                                            const Array& inv_freqs,
                                            const std::vector<int>& positions,
                                            float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mla_kv_latent_prep_bf16",
        {"kv_a", "w", "inv_freqs", "positions", "params", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint seq = uint(params[0]);
        if (row >= seq) return;

        const size_t row_base = size_t(row) * 576u;
        float4 cached[4];
        float total = 0.0f;
        for (uint b = 0u; b < 4u; ++b) {
            const size_t col = size_t(b) * 128u + size_t(lid) * 4u;
            const float4 v = float4(*(const device packed_bfloat4*)(kv_a + row_base + col));
            cached[b] = v;
            total += v.x * v.x;
            total += v.y * v.y;
            total += v.z * v.z;
            total += v.w * v.w;
        }
        total = simd_sum(total);
        const float inv = metal::precise::rsqrt(total / float(512u) + eps_buf[0]);

        for (uint b = 0u; b < 4u; ++b) {
            const size_t col = size_t(b) * 128u + size_t(lid) * 4u;
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 y = wv * (cached[b] * inv);
            *(device packed_bfloat4*)(out + row_base + col) = packed_bfloat4(
                bfloat16_t(y.x), bfloat16_t(y.y), bfloat16_t(y.z), bfloat16_t(y.w));
        }

        const size_t roff = row_base + 512u + size_t(lid) * 2u;
        const float angle = float(positions[row]) * inv_freqs[lid];
        const float c = cos(angle);
        const float s = sin(angle);
        const float re = float(kv_a[roff]);
        const float im = float(kv_a[roff + 1u]);
        out[roff] = bfloat16_t(metal::fma(re, c, -(im * s)));
        out[roff + 1u] = bfloat16_t(metal::fma(re, s, im * c));
        )metal", "", true);

    const int seq = kv_a.shape(0);
    const int32_t params[8] = {seq, 0, 0, 0, 0, 0, 0, 0};
    const float eps_buf[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array kv_c = mx::contiguous(kv_a);
    Array w_c = mx::contiguous(kv_norm_w);
    Array freq_c = mx::contiguous(inv_freqs);
    Array pos_arr = detail::make_int32_array(positions.data(), {seq});
    return kernel({kv_c, w_c, freq_c, pos_arr,
                   detail::make_int32_array(params, {8}),
                   detail::make_float32_array(eps_buf, {8})},
                  {{seq, 576}}, {mx::bfloat16},
                  {seq * 32, 1, 1}, {32, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array mla_kv_latent_prep(const Array& kv_a,
                                const Array& kv_norm_w,
                                const Array& inv_freqs,
                                const std::vector<int>& positions,
                                int r_kv,
                                int rope_dim,
                                float eps) {
    const int seq = kv_a.ndim() == 2 ? kv_a.shape(0) : 0;
    const bool shape_ok = seq >= 1 &&
        static_cast<size_t>(seq) <= static_cast<size_t>(std::numeric_limits<int>::max()) / 32u &&
        r_kv == 512 && rope_dim == 64 &&
        kv_a.ndim() == 2 && kv_a.shape(1) == 576 && kv_a.dtype() == mx::bfloat16 &&
        kv_norm_w.ndim() == 1 && kv_norm_w.shape(0) == 512 && kv_norm_w.dtype() == mx::bfloat16 &&
        inv_freqs.ndim() == 1 && inv_freqs.shape(0) == 32 && inv_freqs.dtype() == mx::float32 &&
        static_cast<int>(positions.size()) == seq;
    if (shape_ok && mla_kv_latent_prep_enabled()) {
        mla_kv_latent_prep_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return mla_kv_latent_prep_bf16_launch(kv_a, kv_norm_w, inv_freqs, positions, eps);
    }
    return mla_kv_latent_prep_stock(kv_a, kv_norm_w, inv_freqs, positions, r_kv, rope_dim, eps);
}

inline std::atomic<uint64_t>& hca_kv_rms_norm_rope_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t hca_kv_rms_norm_rope_dispatch_count() {
    return hca_kv_rms_norm_rope_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_FUSED_HCA_KV_ROPE=0 to select the stock HCA KV norm and RoPE path.
inline bool hca_kv_rms_norm_rope_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_HCA_KV_ROPE");
    return !value || std::string_view(value) != "0";
}

inline Array hca_kv_rms_norm_rope_stock(const Array& kv,
                                        const Array& kv_norm_w,
                                        const Array& inv_freqs,
                                        const std::vector<int>& positions,
                                        int rope_offset,
                                        int rope_dim,
                                        bool interleaved,
                                        float eps) {
    Array raw_kv = rms_norm(kv, kv_norm_w, eps, mx::bfloat16);
    return apply_partial_rope_positions(
        raw_kv, inv_freqs, positions, rope_offset, rope_dim, interleaved, false);
}

inline Array hca_kv_rms_norm_rope_bf16_launch(const Array& kv,
                                              const Array& kv_norm_w,
                                              const Array& inv_freqs,
                                              const std::vector<int>& positions,
                                              float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_hca_kv_rms_norm_rope_bf16",
        {"kv", "w", "inv_freqs", "positions", "params", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint lid = thread_position_in_threadgroup.x;
        const uint seq = uint(params[0]);
        if (row >= seq) return;

        const size_t row_base = size_t(row) * 512u;
        float4 cached[4];
        float total = 0.0f;
        for (uint b = 0u; b < 4u; ++b) {
            const size_t col = size_t(b) * 128u + size_t(lid) * 4u;
            const float4 v = float4(*(const device packed_bfloat4*)(kv + row_base + col));
            cached[b] = v;
            total += v.x * v.x;
            total += v.y * v.y;
            total += v.z * v.z;
            total += v.w * v.w;
        }
        total = simd_sum(total);
        const float inv = metal::precise::rsqrt(total / float(512u) + eps_buf[0]);

        const float pos_f = float(positions[row]);
        for (uint b = 0u; b < 4u; ++b) {
            const uint col = b * 128u + lid * 4u;
            const float4 wv = float4(*(const device packed_bfloat4*)(w + size_t(col)));
            const float4 y = wv * (cached[b] * inv);
            const bfloat16_t b0 = bfloat16_t(y.x);
            const bfloat16_t b1 = bfloat16_t(y.y);
            const bfloat16_t b2 = bfloat16_t(y.z);
            const bfloat16_t b3 = bfloat16_t(y.w);
            if (col >= 448u) {
                const uint rp0 = (col - 448u) / 2u;
                const uint rp1 = rp0 + 1u;
                const float a0 = pos_f * inv_freqs[rp0];
                const float c0 = cos(a0);
                const float s0 = sin(a0);
                const float re0 = float(b0);
                const float im0 = float(b1);
                const float a1 = pos_f * inv_freqs[rp1];
                const float c1 = cos(a1);
                const float s1 = sin(a1);
                const float re1 = float(b2);
                const float im1 = float(b3);
                *(device packed_bfloat4*)(out + row_base + size_t(col)) = packed_bfloat4(
                    bfloat16_t(metal::fma(re0, c0, -(im0 * s0))),
                    bfloat16_t(metal::fma(re0, s0, im0 * c0)),
                    bfloat16_t(metal::fma(re1, c1, -(im1 * s1))),
                    bfloat16_t(metal::fma(re1, s1, im1 * c1)));
            } else {
                *(device packed_bfloat4*)(out + row_base + size_t(col)) =
                    packed_bfloat4(b0, b1, b2, b3);
            }
        }
        )metal", "", true);

    const int seq = kv.shape(0);
    const int32_t params[8] = {seq, 0, 0, 0, 0, 0, 0, 0};
    const float eps_buf[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array kv_c = mx::contiguous(kv);
    Array w_c = mx::contiguous(kv_norm_w);
    Array freq_c = mx::contiguous(inv_freqs);
    Array pos_arr = detail::make_int32_array(positions.data(), {seq});
    return kernel({kv_c, w_c, freq_c, pos_arr,
                   detail::make_int32_array(params, {8}),
                   detail::make_float32_array(eps_buf, {8})},
                  {{seq, 512}}, {mx::bfloat16},
                  {seq * 32, 1, 1}, {32, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array hca_kv_rms_norm_rope(const Array& kv,
                                  const Array& kv_norm_w,
                                  const Array& inv_freqs,
                                  const std::vector<int>& positions,
                                  int rope_offset,
                                  int rope_dim,
                                  bool interleaved,
                                  float eps) {
    const int seq = kv.ndim() == 2 ? kv.shape(0) : 0;
    const bool shape_ok = seq >= 1 &&
        static_cast<size_t>(seq) <= static_cast<size_t>(std::numeric_limits<int>::max()) / 32u &&
        rope_offset == 448 && rope_dim == 64 && interleaved &&
        kv.ndim() == 2 && kv.shape(1) == 512 && kv.dtype() == mx::bfloat16 &&
        kv_norm_w.ndim() == 1 && kv_norm_w.shape(0) == 512 && kv_norm_w.dtype() == mx::bfloat16 &&
        inv_freqs.ndim() == 1 && inv_freqs.shape(0) == 32 && inv_freqs.dtype() == mx::float32 &&
        static_cast<int>(positions.size()) == seq;
    if (shape_ok && hca_kv_rms_norm_rope_enabled()) {
        hca_kv_rms_norm_rope_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return hca_kv_rms_norm_rope_bf16_launch(kv, kv_norm_w, inv_freqs, positions, eps);
    }
    return hca_kv_rms_norm_rope_stock(
        kv, kv_norm_w, inv_freqs, positions, rope_offset, rope_dim, interleaved, eps);
}

inline std::atomic<uint64_t>& indexer_k_ln_rope_hadamard_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t indexer_k_ln_rope_hadamard_dispatch_count() {
    return indexer_k_ln_rope_hadamard_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_FUSED_IK_PREP=0 to select the stock indexer K LayerNorm, RoPE, and Hadamard path.
inline bool indexer_k_ln_rope_hadamard_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_IK_PREP");
    return !value || std::string_view(value) != "0";
}

inline Array indexer_k_ln_rope_hadamard_stock(const Array& ik_raw,
                                              const Array& ln_w,
                                              const Array& ln_b,
                                              const Array& inv_freqs,
                                              const std::vector<int>& positions,
                                              int rope_dim,
                                              float eps) {
    Array ik_norm = layer_norm(ik_raw, ln_w, ln_b, eps, mx::bfloat16);
    return apply_orthogonal_hadamard(
        apply_partial_rope_positions(ik_norm, inv_freqs, positions, 0, rope_dim, false, false));
}

inline Array indexer_k_ln_rope_hadamard_bf16_launch(const Array& ik_raw,
                                                    const Array& ln_w,
                                                    const Array& ln_b,
                                                    const Array& inv_freqs,
                                                    const std::vector<int>& positions,
                                                    float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_indexer_k_ln_rope_hadamard_128_bf16",
        {"x", "w", "b", "inv_freqs", "positions", "params", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        constexpr uint B = 128u, SG = 4u, LOG_SG = 2u;
        const float norm = rsqrt(float(B));
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint tid = simd * 32u + lane;
        const uint row = threadgroup_position_in_grid.y;
        const uint seq = uint(params[0]);
        if (row >= seq) return;
        const size_t base = size_t(row) * B;

        threadgroup float lanes[B];
        threadgroup float stats[2];
        if (simd == 0u) {
            const float4 v4 = float4(*(const device packed_bfloat4*)(x + base + size_t(lane) * 4u));
            float s = 0.0f;
            s += v4.x;
            s += v4.y;
            s += v4.z;
            s += v4.w;
            const float mean = simd_sum(s) / float(B);
            const float4 d4 = v4 - mean;
            float sq = 0.0f;
            sq += d4.x * d4.x;
            sq += d4.y * d4.y;
            sq += d4.z * d4.z;
            sq += d4.w * d4.w;
            const float inv = metal::precise::rsqrt(simd_sum(sq) / float(B) + eps_buf[0]);
            if (lane == 0u) {
                stats[0] = mean;
                stats[1] = inv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float x_f = float(x[base + tid]);
        const float ln_f = float(w[tid]) * ((x_f - stats[0]) * stats[1]) + float(b[tid]);
        float v = float(bfloat16_t(ln_f));

        if (tid < 64u) {
            lanes[tid] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const uint rp = tid & 31u;
            const float angle = float(positions[row]) * inv_freqs[rp];
            const float c = cos(angle);
            const float s = sin(angle);
            const float re = lanes[rp];
            const float im = lanes[rp + 32u];
            const bfloat16_t r_bf = (tid < 32u) ? bfloat16_t(metal::fma(re, c, -(im * s)))
                                                : bfloat16_t(metal::fma(re, s, im * c));
            v = float(r_bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = 1u; d < 32u; d <<= 1u) {
            const float mate = simd_shuffle_xor(v, ushort(d));
            v = (lane & d) == 0u ? (v + mate) : (mate - v);
        }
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
        out[base + tid] = static_cast<bfloat16_t>(lanes[tid] * norm);
        )metal", "", true);

    const int seq = ik_raw.shape(0);
    const int32_t params[8] = {seq, 0, 0, 0, 0, 0, 0, 0};
    const float eps_buf[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array x_c = mx::contiguous(ik_raw);
    Array w_c = mx::contiguous(ln_w);
    Array b_c = mx::contiguous(ln_b);
    Array freq_c = mx::contiguous(inv_freqs);
    Array pos_arr = detail::make_int32_array(positions.data(), {seq});
    return kernel({x_c, w_c, b_c, freq_c, pos_arr,
                   detail::make_int32_array(params, {8}),
                   detail::make_float32_array(eps_buf, {8})},
                  {{seq, 128}}, {mx::bfloat16},
                  {128, seq, 1}, {128, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array indexer_k_ln_rope_hadamard(const Array& ik_raw,
                                        const Array& ln_w,
                                        const Array& ln_b,
                                        const Array& inv_freqs,
                                        const std::vector<int>& positions,
                                        int rope_dim,
                                        float eps) {
    const int seq = ik_raw.ndim() == 2 ? ik_raw.shape(0) : 0;
    const bool shape_ok = seq >= 1 &&
        rope_dim == 64 &&
        ik_raw.ndim() == 2 && ik_raw.shape(1) == 128 && ik_raw.dtype() == mx::bfloat16 &&
        ln_w.ndim() == 1 && ln_w.shape(0) == 128 && ln_w.dtype() == mx::bfloat16 &&
        ln_b.ndim() == 1 && ln_b.shape(0) == 128 && ln_b.dtype() == mx::bfloat16 &&
        inv_freqs.ndim() == 1 && inv_freqs.shape(0) == 32 && inv_freqs.dtype() == mx::float32 &&
        static_cast<int>(positions.size()) == seq;
    if (shape_ok && indexer_k_ln_rope_hadamard_enabled()) {
        indexer_k_ln_rope_hadamard_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return indexer_k_ln_rope_hadamard_bf16_launch(ik_raw, ln_w, ln_b, inv_freqs, positions, eps);
    }
    return indexer_k_ln_rope_hadamard_stock(ik_raw, ln_w, ln_b, inv_freqs, positions, rope_dim, eps);
}

inline std::atomic<uint64_t>& indexer_q_rope_hadamard_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t indexer_q_rope_hadamard_dispatch_count() {
    return indexer_q_rope_hadamard_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD=0 to select the stock indexer Q RoPE and Hadamard path.
inline bool indexer_q_rope_hadamard_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_IQ_ROPE_HAD");
    return !value || std::string_view(value) != "0";
}

inline Array indexer_q_rope_hadamard_stock(const Array& iq_raw,
                                           const Array& inv_freqs,
                                           const std::vector<int>& positions,
                                           int rope_dim) {
    return apply_orthogonal_hadamard(
        apply_partial_rope_positions(iq_raw, inv_freqs, positions, 0, rope_dim, false, false));
}

inline Array indexer_q_rope_hadamard_bf16_launch(const Array& iq_raw,
                                                 const Array& inv_freqs,
                                                 const std::vector<int>& positions) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_indexer_q_rope_hadamard_128_bf16",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        constexpr uint B = 128u, SG = 4u, LOG_SG = 2u;
        const float norm = rsqrt(float(B));
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint tid = simd * 32u + lane;
        const uint head = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const uint seq = uint(params[0]);
        const uint heads = uint(params[1]);
        if (row >= seq || head >= heads) return;
        const size_t base = (size_t(row) * size_t(heads) + size_t(head)) * B;

        float v;
        if (simd < 2u) {
            const float angle = float(positions[row]) * inv_freqs[lane];
            const float c = cos(angle);
            const float s = sin(angle);
            const float re = float(x[base + lane]);
            const float im = float(x[base + lane + 32u]);
            const bfloat16_t r_bf = (simd == 0u) ? bfloat16_t(metal::fma(re, c, -(im * s)))
                                                 : bfloat16_t(metal::fma(re, s, im * c));
            v = float(r_bf);
        } else {
            v = float(x[base + tid]);
        }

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
        out[base + tid] = static_cast<bfloat16_t>(lanes[tid] * norm);
        )metal", "", true);

    const int seq = iq_raw.shape(0);
    const int heads = iq_raw.shape(1);
    const int32_t params[2] = {seq, heads};
    Array x_c = mx::contiguous(iq_raw);
    Array freq_c = mx::contiguous(inv_freqs);
    Array pos_arr = detail::make_int32_array(positions.data(), {seq});
    return kernel({x_c, freq_c, pos_arr, detail::make_int32_array(params, {2})},
                  {{seq, heads, 128}}, {mx::bfloat16},
                  {128, heads, seq}, {128, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array indexer_q_rope_hadamard(const Array& iq_raw,
                                     const Array& inv_freqs,
                                     const std::vector<int>& positions,
                                     int rope_dim) {
    const int seq = iq_raw.ndim() == 3 ? iq_raw.shape(0) : 0;
    const int heads = iq_raw.ndim() == 3 ? iq_raw.shape(1) : 0;
    const bool shape_ok = seq >= 1 && heads >= 1 &&
        rope_dim == 64 &&
        iq_raw.ndim() == 3 && iq_raw.shape(2) == 128 && iq_raw.dtype() == mx::bfloat16 &&
        inv_freqs.ndim() == 1 && inv_freqs.shape(0) == 32 && inv_freqs.dtype() == mx::float32 &&
        static_cast<int>(positions.size()) == seq;
    if (shape_ok && indexer_q_rope_hadamard_enabled()) {
        indexer_q_rope_hadamard_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return indexer_q_rope_hadamard_bf16_launch(iq_raw, inv_freqs, positions);
    }
    return indexer_q_rope_hadamard_stock(iq_raw, inv_freqs, positions, rope_dim);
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

inline thread_local uint64_t vha_fused_dispatches = 0;

// Coalesced [64, 16] threadgroup-staged VHA postmix with optional fused interleaved partial RoPE.
// Matches apply_vha_postmix (and optional apply_partial_rope_positions) at 0 ULP.
inline Array apply_vha_coalesced_opt_rope(const Array& o,
                                          const Array& u,
                                          const Array& v,
                                          const Array* inv_freqs = nullptr,
                                          const std::vector<int>* positions = nullptr,
                                          int rope_offset = 0,
                                          int rope_dim = 0,
                                          bool interleaved = true,
                                          bool inverse = true,
                                          bool head_major = false) {
    if (inv_freqs != nullptr && positions != nullptr && rope_dim < 0) {
        throw std::invalid_argument("invalid RoPE slice bounds");
    }
    if (o.ndim() == 3 && (head_major ? o.shape(1) == 0 : o.shape(0) == 0)) {
        return head_major ? mx::transpose(o, {1, 0, 2}) : o;
    }
    auto fallback = [&]() -> Array {
        Array o_tm = head_major ? mx::transpose(o, {1, 0, 2}) : o;
        Array mixed = apply_vha_postmix(o_tm, u, v);
        if (inv_freqs != nullptr && positions != nullptr && rope_dim > 0) {
            return apply_partial_rope_positions(
                mixed, *inv_freqs, *positions, rope_offset, rope_dim, interleaved, inverse);
        }
        return mixed;
    };
    const bool fuse_rope = (inv_freqs != nullptr && positions != nullptr && rope_dim > 0);
    if (!ernie55_fused_ops_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        o.ndim() != 3 || u.ndim() != 2 || v.ndim() != 2 ||
        o.dtype() != mx::bfloat16) {
        return fallback();
    }
    const int seq = head_major ? o.shape(1) : o.shape(0);
    const int h = head_major ? o.shape(0) : o.shape(1);
    const int d = o.shape(2);
    const int r = u.shape(1);
    if (seq <= 0 || h != 64 || d < 16 || (d % 16) != 0 ||
        r <= 0 || r > 32 ||
        u.shape(0) != h || v.shape(0) != h || v.shape(1) != r ||
        (d / 16) > INT32_MAX / 64) {
        return fallback();
    }
    if (fuse_rope) {
        if (!interleaved ||
            static_cast<int>(positions->size()) != seq ||
            inv_freqs->ndim() != 1 ||
            inv_freqs->dtype() != mx::float32 ||
            (rope_offset % 16) != 0 ||
            (rope_dim % 16) != 0 ||
            rope_offset < 0 ||
            rope_dim > d ||
            rope_offset > d - rope_dim ||
            inv_freqs->shape(0) != rope_dim / 2) {
            return fallback();
        }
    }

    Array oc = vf::is_known_row_contiguous(o) ? o : mx::contiguous(o);
    Array uc = mx::contiguous(u.dtype() == mx::float32 ? u : mx::astype(u, mx::float32));
    Array vc = mx::contiguous(v.dtype() == mx::float32 ? v : mx::astype(v, mx::float32));

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_vha_coalesced_rope",
        {"o", "u", "v", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d_base = threadgroup_position_in_grid.x * 16u;
        const size_t t = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const bool head_major = params[3] != 0;
        const size_t lane_seq = size_t(params[4]);
        const size_t t_base = t * 64u * size_t(D_DIM);
        threadgroup ushort tile[64][16];

        const uint load_row_base = tid >> 2;
        const uint load_vec = tid & 3u;
        for (uint rb = 0u; rb < 64u; rb += 16u) {
            const uint hr = rb + load_row_base;
            const size_t src_off = head_major
                ? (size_t(hr) * lane_seq + t) * size_t(D_DIM)
                : t_base + size_t(hr) * size_t(D_DIM);
            const device packed_ushort4* src = reinterpret_cast<const device packed_ushort4*>(
                o + src_off + size_t(d_base) + size_t(load_vec) * 4u);
            const ushort4 w = ushort4(*src);
            tile[hr][load_vec * 4u + 0u] = w.x;
            tile[hr][load_vec * 4u + 1u] = w.y;
            tile[hr][load_vec * 4u + 2u] = w.z;
            tile[hr][load_vec * 4u + 3u] = w.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u_reg[R_DIM];
        float v_reg[R_DIM];
        for (int ri = 0; ri < R_DIM; ++ri) {
            u_reg[ri] = u[size_t(tid) * size_t(R_DIM) + size_t(ri)];
            v_reg[ri] = v[size_t(tid) * size_t(R_DIM) + size_t(ri)];
        }

        threadgroup float sg_acc[2][2][R_DIM];
        const int rope_off = params[0];
        const int rope_dim = params[1];
        const bool inv_flag = params[2] != 0;
        const bool in_rope = FUSE_ROPE && (int(d_base) >= rope_off) && (int(d_base) < rope_off + rope_dim);
        const float pos_f = in_rope ? float(positions[t]) : 0.0f;

        for (uint p = 0u; p < 8u; ++p) {
            const uint c0 = p * 2u;
            const uint c1 = c0 + 1u;
            const float o0 = as_type<float>(uint(tile[tid][c0]) << 16);
            const float o1 = as_type<float>(uint(tile[tid][c1]) << 16);

            for (int ri = 0; ri < R_DIM; ++ri) {
                const float p0 = simd_sum(u_reg[ri] * o0);
                const float p1 = simd_sum(u_reg[ri] * o1);
                if (lane == 0u) {
                    sg_acc[sg][0][ri] = p0;
                    sg_acc[sg][1][ri] = p1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m0 = o0;
            float m1 = o1;
            for (int ri = 0; ri < R_DIM; ++ri) {
                float dot0 = 0.0f;
                dot0 += sg_acc[0][0][ri];
                dot0 += sg_acc[1][0][ri];
                m0 = metal::fma(v_reg[ri], dot0, m0);

                float dot1 = 0.0f;
                dot1 += sg_acc[0][1][ri];
                dot1 += sg_acc[1][1][ri];
                m1 = metal::fma(v_reg[ri], dot1, m1);
            }
            const bfloat16_t b0 = static_cast<bfloat16_t>(m0);
            const bfloat16_t b1 = static_cast<bfloat16_t>(m1);
            if (in_rope) {
                const uint rp = (d_base + c0 - uint(rope_off)) / 2u;
                const float angle = pos_f * inv_freqs[rp];
                const float c = cos(angle);
                const float s = inv_flag ? -sin(angle) : sin(angle);
                const float re = float(b0);
                const float im = float(b1);
                tile[tid][c0] = as_type<ushort>(static_cast<bfloat16_t>(metal::fma(re, c, -(im * s))));
                tile[tid][c1] = as_type<ushort>(static_cast<bfloat16_t>(metal::fma(re, s, im * c)));
            } else {
                tile[tid][c0] = as_type<ushort>(b0);
                tile[tid][c1] = as_type<ushort>(b1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint rb = 0u; rb < 64u; rb += 16u) {
            const uint hr = rb + load_row_base;
            const ushort4 w(tile[hr][load_vec * 4u + 0u],
                            tile[hr][load_vec * 4u + 1u],
                            tile[hr][load_vec * 4u + 2u],
                            tile[hr][load_vec * 4u + 3u]);
            *reinterpret_cast<device packed_ushort4*>(
                out + t_base + size_t(hr) * size_t(D_DIM) + size_t(d_base) + size_t(load_vec) * 4u) = w;
        }
        )metal", "", true);

    Array dummy_f = mx::zeros({8}, mx::float32);
    Array dummy_i = mx::zeros({8}, mx::int32);
    Array pos_arr = dummy_i;
    if (fuse_rope) {
        if (seq >= 8) {
            pos_arr = detail::make_int32_array(positions->data(), {seq});
        } else {
            int32_t padded[8] = {};
            for (int i = 0; i < seq; ++i) {
                padded[i] = static_cast<int32_t>((*positions)[static_cast<size_t>(i)]);
            }
            pos_arr = detail::make_int32_array(padded, {8});
        }
    }
    const int32_t pvals[8] = {
        rope_offset, rope_dim, inverse ? 1 : 0,
        head_major ? 1 : 0, seq, 0, 0, 0
    };
    Array out = kernel(
        {oc, uc, vc, fuse_rope ? mx::contiguous(*inv_freqs) : dummy_f, pos_arr,
         detail::make_int32_array(pvals, {8})},
        {{seq, h, d}}, {mx::bfloat16},
        {(d / 16) * 64, seq, 1}, {64, 1, 1},
        {{"D_DIM", d}, {"R_DIM", r}, {"FUSE_ROPE", fuse_rope}},
        std::nullopt, false, {})[0];
    ++vha_fused_dispatches;
    return out;
}

// Set VESPERFORGE_ERNIE55_VHA_LANES=0 to fall back to concatenate + apply_vha_coalesced_opt_rope.
inline bool vha_lanes_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_VHA_LANES");
    return !(env && std::string_view(env) == "0");
}

inline thread_local uint64_t vha_lanes_dispatches = 0;

inline bool& vha_lanes_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

struct PauseVhaLanesDispatchCounter {
    bool saved = vha_lanes_dispatch_counter_paused();
    PauseVhaLanesDispatchCounter() noexcept {
        vha_lanes_dispatch_counter_paused() = true;
    }
    ~PauseVhaLanesDispatchCounter() noexcept {
        vha_lanes_dispatch_counter_paused() = saved;
    }
};

// Multi-lane (W in 2..4) direct-bound VHA postmix with optional fused interleaved partial RoPE.
// Reads lane outputs directly without allocating or copying a concatenated buffer at 0 ULP.
inline Array apply_vha_coalesced_opt_rope_lanes(const std::vector<Array>& lane_outs,
                                                const Array& u,
                                                const Array& v,
                                                const Array* inv_freqs = nullptr,
                                                const std::vector<int>* positions = nullptr,
                                                int rope_offset = 0,
                                                int rope_dim = 0,
                                                bool interleaved = true,
                                                bool inverse = true,
                                                bool head_major = false) {
    if (inv_freqs != nullptr && positions != nullptr && rope_dim < 0) {
        throw std::invalid_argument("invalid RoPE slice bounds");
    }
    if (lane_outs.empty()) {
        return mx::zeros({0, u.ndim() == 2 ? u.shape(0) : 0, 0}, mx::bfloat16);
    }
    auto fallback = [&]() -> Array {
        if (head_major) {
            Array cat = lane_outs.size() == 1 ? lane_outs[0] : mx::concatenate(lane_outs, 1);
            return apply_vha_coalesced_opt_rope(
                cat, u, v, inv_freqs, positions, rope_offset, rope_dim, interleaved, inverse, true);
        }
        Array cat = lane_outs.size() == 1 ? lane_outs[0] : mx::concatenate(lane_outs, 0);
        return apply_vha_coalesced_opt_rope(
            cat, u, v, inv_freqs, positions, rope_offset, rope_dim, interleaved, inverse, false);
    };
    const int width = static_cast<int>(lane_outs.size());
    const bool fuse_rope = (inv_freqs != nullptr && positions != nullptr && rope_dim > 0);
    if (width < 2 || width > 4 ||
        !vha_lanes_enabled() ||
        !ernie55_fused_ops_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        u.ndim() != 2 || v.ndim() != 2) {
        return fallback();
    }
    const int h = 64;
    const int r = u.shape(1);
    if (r <= 0 || r > 32 || u.shape(0) != h || v.shape(0) != h || v.shape(1) != r) {
        return fallback();
    }
    int d = -1;
    int seq = 0;
    int32_t lane_ends[4] = {0, 0, 0, 0};
    for (int i = 0; i < width; ++i) {
        const Array& o = lane_outs[static_cast<size_t>(i)];
        const int lane_rows = o.ndim() == 3 ? (head_major ? o.shape(1) : o.shape(0)) : 0;
        const int lane_h = o.ndim() == 3 ? (head_major ? o.shape(0) : o.shape(1)) : 0;
        if (o.ndim() != 3 || o.dtype() != mx::bfloat16 ||
            lane_rows <= 0 || lane_h != h ||
            o.shape(2) < 16 || (o.shape(2) % 16) != 0) {
            return fallback();
        }
        if (d < 0) {
            d = o.shape(2);
        } else if (o.shape(2) != d) {
            return fallback();
        }
        if (seq > INT32_MAX - lane_rows) {
            return fallback();
        }
        seq += lane_rows;
        lane_ends[i] = static_cast<int32_t>(seq);
    }
    for (int i = width; i < 4; ++i) {
        lane_ends[i] = static_cast<int32_t>(seq);
    }
    if (seq <= 0 || d < 16 || (d / 16) > INT32_MAX / 64) {
        return fallback();
    }
    if (fuse_rope) {
        if (!interleaved ||
            static_cast<int>(positions->size()) != seq ||
            inv_freqs->ndim() != 1 ||
            inv_freqs->dtype() != mx::float32 ||
            (rope_offset % 16) != 0 ||
            (rope_dim % 16) != 0 ||
            rope_offset < 0 ||
            rope_dim > d ||
            rope_offset > d - rope_dim ||
            inv_freqs->shape(0) != rope_dim / 2) {
            return fallback();
        }
    }

    auto make_lane_input = [](const Array& a) -> Array {
        return vf::is_known_row_contiguous(a) ? a : mx::contiguous(a);
    };
    Array o0 = make_lane_input(lane_outs[0]);
    Array o1 = make_lane_input(lane_outs[1]);
    Array o2 = width >= 3 ? make_lane_input(lane_outs[2]) : o0;
    Array o3 = width >= 4 ? make_lane_input(lane_outs[3]) : o0;
    Array uc = mx::contiguous(u.dtype() == mx::float32 ? u : mx::astype(u, mx::float32));
    Array vc = mx::contiguous(v.dtype() == mx::float32 ? v : mx::astype(v, mx::float32));

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_vha_coalesced_rope_lanes",
        {"o0", "o1", "o2", "o3", "u", "v", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d_base = threadgroup_position_in_grid.x * 16u;
        const size_t t = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const size_t e0 = size_t(params[3]);
        const size_t e1 = size_t(params[4]);
        const size_t e2 = size_t(params[5]);
        const size_t e3 = size_t(params[6]);
        const bool head_major = params[7] != 0;
        const device bfloat* o_src;
        size_t local_t;
        size_t lane_seq;
        if (t < e0) {
            o_src = o0;
            local_t = t;
            lane_seq = e0;
        } else if (t < e1) {
            o_src = o1;
            local_t = t - e0;
            lane_seq = e1 - e0;
        } else if (t < e2) {
            o_src = o2;
            local_t = t - e1;
            lane_seq = e2 - e1;
        } else {
            o_src = o3;
            local_t = t - e2;
            lane_seq = e3 - e2;
        }

        const size_t src_t_base = local_t * 64u * size_t(D_DIM);
        const size_t dst_t_base = t * 64u * size_t(D_DIM);
        threadgroup ushort tile[64][18];
        threadgroup float sg_acc[2][2][2][R_DIM];

        const uint load_row_base = tid >> 2;
        const uint load_vec = tid & 3u;
        for (uint rb = 0u; rb < 64u; rb += 16u) {
            const uint hr = rb + load_row_base;
            const size_t src_off = head_major
                ? (size_t(hr) * lane_seq + local_t) * size_t(D_DIM)
                : src_t_base + size_t(hr) * size_t(D_DIM);
            const device packed_ushort4* src = reinterpret_cast<const device packed_ushort4*>(
                o_src + src_off + size_t(d_base) + size_t(load_vec) * 4u);
            const ushort4 w = ushort4(*src);
            tile[hr][load_vec * 4u + 0u] = w.x;
            tile[hr][load_vec * 4u + 1u] = w.y;
            tile[hr][load_vec * 4u + 2u] = w.z;
            tile[hr][load_vec * 4u + 3u] = w.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u_reg[R_DIM];
        float v_reg[R_DIM];
        for (int ri = 0; ri < R_DIM; ++ri) {
            u_reg[ri] = u[size_t(tid) * size_t(R_DIM) + size_t(ri)];
            v_reg[ri] = v[size_t(tid) * size_t(R_DIM) + size_t(ri)];
        }

        const int rope_off = params[0];
        const int rope_dim = params[1];
        const bool inv_flag = params[2] != 0;
        const bool in_rope = FUSE_ROPE && (int(d_base) >= rope_off) && (int(d_base) < rope_off + rope_dim);
        const float pos_f = in_rope ? float(positions[t]) : 0.0f;

        for (uint p = 0u; p < 8u; ++p) {
            const uint buf = p & 1u;
            const uint c0 = p * 2u;
            const uint c1 = c0 + 1u;
            const float o0v = as_type<float>(uint(tile[tid][c0]) << 16);
            const float o1v = as_type<float>(uint(tile[tid][c1]) << 16);

            for (int ri = 0; ri < R_DIM; ++ri) {
                const float ur = u_reg[ri];
                const float p0 = simd_sum(ur * o0v);
                const float p1 = simd_sum(ur * o1v);
                if (lane == 0u) {
                    sg_acc[buf][sg][0][ri] = p0;
                    sg_acc[buf][sg][1][ri] = p1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m0 = o0v;
            float m1 = o1v;
            for (int ri = 0; ri < R_DIM; ++ri) {
                const float vr = v_reg[ri];
                float dot0 = 0.0f;
                dot0 += sg_acc[buf][0][0][ri];
                dot0 += sg_acc[buf][1][0][ri];
                m0 = metal::fma(vr, dot0, m0);

                float dot1 = 0.0f;
                dot1 += sg_acc[buf][0][1][ri];
                dot1 += sg_acc[buf][1][1][ri];
                m1 = metal::fma(vr, dot1, m1);
            }
            const bfloat16_t b0 = static_cast<bfloat16_t>(m0);
            const bfloat16_t b1 = static_cast<bfloat16_t>(m1);
            if (in_rope) {
                const uint rp = (d_base + c0 - uint(rope_off)) / 2u;
                const float angle = pos_f * inv_freqs[rp];
                const float c = cos(angle);
                const float s = inv_flag ? -sin(angle) : sin(angle);
                const float re = float(b0);
                const float im = float(b1);
                tile[tid][c0] = as_type<ushort>(static_cast<bfloat16_t>(metal::fma(re, c, -(im * s))));
                tile[tid][c1] = as_type<ushort>(static_cast<bfloat16_t>(metal::fma(re, s, im * c)));
            } else {
                tile[tid][c0] = as_type<ushort>(b0);
                tile[tid][c1] = as_type<ushort>(b1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rb = 0u; rb < 64u; rb += 16u) {
            const uint hr = rb + load_row_base;
            const ushort4 w(tile[hr][load_vec * 4u + 0u],
                            tile[hr][load_vec * 4u + 1u],
                            tile[hr][load_vec * 4u + 2u],
                            tile[hr][load_vec * 4u + 3u]);
            *reinterpret_cast<device packed_ushort4*>(
                out + dst_t_base + size_t(hr) * size_t(D_DIM) + size_t(d_base) + size_t(load_vec) * 4u) = w;
        }
        )metal", "", true);

    Array dummy_f = mx::zeros({8}, mx::float32);
    Array dummy_i = mx::zeros({8}, mx::int32);
    Array pos_arr = dummy_i;
    if (fuse_rope) {
        if (seq >= 8) {
            pos_arr = detail::make_int32_array(positions->data(), {seq});
        } else {
            int32_t padded[8] = {};
            for (int i = 0; i < seq; ++i) {
                padded[i] = static_cast<int32_t>((*positions)[static_cast<size_t>(i)]);
            }
            pos_arr = detail::make_int32_array(padded, {8});
        }
    }
    const int32_t pvals[8] = {
        rope_offset, rope_dim, inverse ? 1 : 0,
        lane_ends[0], lane_ends[1], lane_ends[2], lane_ends[3], head_major ? 1 : 0
    };
    Array out = kernel(
        {o0, o1, o2, o3, uc, vc, fuse_rope ? mx::contiguous(*inv_freqs) : dummy_f, pos_arr,
         detail::make_int32_array(pvals, {8})},
        {{seq, h, d}}, {mx::bfloat16},
        {(d / 16) * 64, seq, 1}, {64, 1, 1},
        {{"D_DIM", d}, {"R_DIM", r}, {"FUSE_ROPE", fuse_rope}},
        std::nullopt, false, {})[0];
    if (!vha_lanes_dispatch_counter_paused()) {
        ++vha_lanes_dispatches;
    }
    return out;
}

inline thread_local uint64_t gate_sigmoid_mul_dispatches = 0;

// Fuse wo_a * bf16(sigmoid(gate_logits)) into one Metal pass at 0 ULP.
inline Array gate_sigmoid_bf16_mul(const Array& wo_a, const Array& gate_logits) {
    auto fallback = [&]() -> Array {
        Array gate = mx::astype(mx::sigmoid(gate_logits), mx::bfloat16);
        return mx::multiply(wo_a, gate);
    };
    const size_t total = wo_a.size();
    if (!ernie55_fused_ops_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        wo_a.shape() != gate_logits.shape() ||
        wo_a.dtype() != mx::bfloat16 ||
        gate_logits.dtype() != mx::float32 ||
        total < 8 ||
        total > static_cast<size_t>(INT32_MAX)) {
        return fallback();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_gate_sig_bf16_mul",
        {"wo", "gl", "n_elems"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t idx = size_t(thread_position_in_grid.x) * 4u;
        const size_t n = size_t(n_elems[0]);
        if (idx >= n) return;
        if (idx + 4u <= n) {
            const ushort4 w = ushort4(*reinterpret_cast<const device packed_ushort4*>(wo + idx));
            const float4 gf = float4(*reinterpret_cast<const device packed_float4*>(gl + idx));
            const bfloat16_t g0 = static_cast<bfloat16_t>(vf_bailing_sigmoid_f32(gf.x));
            const bfloat16_t g1 = static_cast<bfloat16_t>(vf_bailing_sigmoid_f32(gf.y));
            const bfloat16_t g2 = static_cast<bfloat16_t>(vf_bailing_sigmoid_f32(gf.z));
            const bfloat16_t g3 = static_cast<bfloat16_t>(vf_bailing_sigmoid_f32(gf.w));
            const bfloat16_t y0 = as_type<bfloat16_t>(w.x) * g0;
            const bfloat16_t y1 = as_type<bfloat16_t>(w.y) * g1;
            const bfloat16_t y2 = as_type<bfloat16_t>(w.z) * g2;
            const bfloat16_t y3 = as_type<bfloat16_t>(w.w) * g3;
            *reinterpret_cast<device packed_ushort4*>(out + idx) = ushort4(
                as_type<ushort>(y0), as_type<ushort>(y1), as_type<ushort>(y2), as_type<ushort>(y3));
        } else {
            for (size_t k = idx; k < n; ++k) {
                const bfloat16_t g = static_cast<bfloat16_t>(vf_bailing_sigmoid_f32(gl[k]));
                out[k] = wo[k] * g;
            }
        }
        )metal",
        vf::bailing::bailing_sigmoid_source, true);

    const int32_t n = static_cast<int32_t>(total);
    const uint32_t quads = (static_cast<uint32_t>(n) + 3u) / 4u;
    const uint32_t gx = ((quads + 255u) / 256u) * 256u;
    Array flat = kernel(
        {mx::contiguous(wo_a), mx::contiguous(gate_logits), Array(&n, {1}, mx::int32)},
        {{n}}, {mx::bfloat16}, {gx, 1u, 1u}, {256u, 1u, 1u},
        {}, std::nullopt, false, {})[0];
    ++gate_sigmoid_mul_dispatches;
    return mx::reshape(std::move(flat), wo_a.shape());
}

// ---------------------------------------------------------------------------
// HCA-C128 Compressor & Attention Kernels
// ---------------------------------------------------------------------------

namespace detail {

inline thread_local uint64_t hca_global_vec_dispatches = 0;
inline thread_local uint64_t hca_swa_vec_dispatches = 0;
inline thread_local uint64_t mla_sparse_vec_dispatches = 0;
inline thread_local uint64_t hca_global_vec8_dispatches = 0;
inline thread_local uint64_t hca_swa_vec8_dispatches = 0;
inline thread_local uint64_t mla_sparse_vec8_dispatches = 0;
inline thread_local uint64_t hca_splitk_pipe_fences = 0;
inline thread_local uint64_t mla_splitk_pipe_fences = 0;
inline thread_local uint64_t mla_splitk_reduce_dispatches = 0;

inline bool& decode_attn_dispatch_counters_paused() noexcept {
    thread_local bool paused = false;
    return paused;
}

struct PauseDecodeAttnDispatchCounters {
    bool saved = decode_attn_dispatch_counters_paused();
    PauseDecodeAttnDispatchCounters() noexcept {
        decode_attn_dispatch_counters_paused() = true;
    }
    ~PauseDecodeAttnDispatchCounters() noexcept {
        decode_attn_dispatch_counters_paused() = saved;
    }
};

// Set VESPERFORGE_ERNIE55_DECODE_FAST=0 to select the stock vec4 + scalar TG-read
// HCA and MLA decode attention path for A/B comparison.
inline bool decode_fast_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_DECODE_FAST");
    return value == nullptr || std::string_view(value) != "0";
}

// Set VESPERFORGE_ERNIE55_SPLITK_PIPE=0 to disable one-lag pipelined eval
// or =1 to force the 48 MiB threshold for A/B comparison. Unset uses the
// working-set default (48 MiB below 36 GiB, 128 MiB HCA / 256 MiB MLA for
// 36 to 64 GiB, and 384 MiB at 64 GiB and above).
inline int splitk_pipe_mode() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_SPLITK_PIPE");
    if (value == nullptr || value[0] == '\0') {
        return -1;
    }
    const std::string_view view(value);
    if (view == "0") {
        return 0;
    }
    if (view == "1") {
        return 1;
    }
    return -1;
}

inline bool splitk_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    return splitk_pipe_mode() != 0;
}

inline size_t splitk_working_set_bytes() {
    return static_cast<size_t>(vf::gpu_working_set_bytes());
}

inline constexpr size_t splitk_pipe_min_bytes(int mode, size_t working_set_bytes, bool is_hca = false) {
    constexpr size_t kLowBytes = 48ull * 1024 * 1024;
    constexpr size_t kMidHcaBytes = 128ull * 1024 * 1024;
    constexpr size_t kMidMlaBytes = 256ull * 1024 * 1024;
    constexpr size_t kHighBytes = 384ull * 1024 * 1024;
    constexpr size_t kTightWorkingSetBytes = 36ull * 1024 * 1024 * 1024;
    constexpr size_t kLargeWorkingSetBytes = 64ull * 1024 * 1024 * 1024;
    if (mode == 1) {
        return kLowBytes;
    }
    if (mode < 0 && working_set_bytes > 0) {
        if (working_set_bytes < kTightWorkingSetBytes) {
            return kLowBytes;
        }
        if (working_set_bytes < kLargeWorkingSetBytes) {
            return is_hca ? kMidHcaBytes : kMidMlaBytes;
        }
    }
    return kHighBytes;
}

inline bool splitk_pipe_should_fence(size_t partial_bytes,
                                     bool is_hca = false,
                                     size_t working_set_bytes = splitk_working_set_bytes()) {
    if (!splitk_pipe_enabled()) {
        return false;
    }
    return partial_bytes >= splitk_pipe_min_bytes(splitk_pipe_mode(), working_set_bytes, is_hca);
}

inline bool is_vec8_aligned_2d(const Array& a, int cols, int depth = 0) {
    if (depth > 8 || a.itemsize() != 2 || a.ndim() != 2 || a.shape(0) <= 0 || cols <= 0 ||
        a.shape(1) != cols || (cols % 8) != 0) {
        return false;
    }
    if (a.status() != Array::Status::unscheduled && a.data_shared_ptr() != nullptr) {
        return a.flags().row_contiguous && a.strides(1) == 1 &&
               (a.shape(0) == 1 || a.strides(0) == cols) &&
               (reinterpret_cast<uintptr_t>(a.data<void>()) & 15u) == 0u;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Concatenate" || op == "CustomKernel") {
        return true;
    }
    if (a.inputs().empty()) {
        return false;
    }
    const Array& in = a.inputs()[0];
    if (op == "Full" && is_single_element_fill(in)) {
        return true;
    }
    if (op == "AsType" && in.itemsize() != a.itemsize()) {
        return is_known_row_contiguous(in);
    }
    return (op == "AsType" || op == "Full" || op == "SliceUpdate" || op == "Contiguous" || op == "Copy") &&
           is_vec8_aligned_2d(in, cols, depth + 1);
}

inline bool is_bf16_vec8_aligned_2d(const Array& a, int expected_cols) {
    return a.dtype() == mx::bfloat16 && is_vec8_aligned_2d(a, expected_cols);
}

inline bool all_bf16_vec4_aligned_2d(const std::vector<Array>& arrays, int expected_cols, int min_rows = 1) {
    if (arrays.empty()) return false;
    for (const Array& a : arrays) {
        if (!indexer_detail::is_bf16_vec4_aligned_2d(a, expected_cols) || a.shape(0) < min_rows) {
            return false;
        }
    }
    return true;
}

inline bool all_bf16_vec8_aligned_2d(const std::vector<Array>& arrays, int expected_cols, int min_rows = 1) {
    if (arrays.empty()) return false;
    for (const Array& a : arrays) {
        if (!is_bf16_vec8_aligned_2d(a, expected_cols) || a.shape(0) < min_rows) {
            return false;
        }
    }
    return true;
}

inline Array run_hca_global_splitk(const Array& q, const Array& sink, const Array& positions,
                                   const Array& lane_of_q, const Array& lane_page_off,
                                   const std::vector<Array>& page_arrays,
                                   int page_rows, int compress_ratio, int head_dim, int n_splits,
                                   int row_offset, int row_limit,
                                   const Array* m_in, const Array* l_in, const Array* acc_in,
                                   Array& m_out, Array& l_out) {
    constexpr int kMaxSplitPages = 12;
    const int seq = q.shape(0), num_heads = q.shape(1), head_groups = (num_heads + 7) / 8;
    const bool has_prev = (m_in != nullptr);
    const int32_t pvals[8] = {seq, num_heads, compress_ratio, page_rows, n_splits, row_offset, row_limit, 0};
    const bool use_vec = ernie55_vec_decode_enabled() &&
                         mx::default_device() == mx::Device::gpu &&
                         seq > 0 && num_heads > 0 && n_splits > 0 &&
                         page_rows > 0 && compress_ratio > 0 &&
                         head_dim > 0 && (head_dim % 32) == 0 &&
                         all_bf16_vec4_aligned_2d(page_arrays, head_dim, page_rows);
    const bool use_fast = use_vec && decode_fast_enabled();
    const bool use_vec8 = use_fast && all_bf16_vec8_aligned_2d(page_arrays, head_dim, page_rows);
    static const auto vec_kernel = vf::metal_kernel(
        "vf_ernie55_hca_global_splitk_vec",
        indexer_detail::paged_inputs("page", 9,
            {"q", "sink", "positions", "lane_of_q", "lane_page_off", "params", "m_in", "l_in", "acc_in"},
            kMaxSplitPages),
        {"m_out", "l_out", "acc_out"},
        R"metal(
        constexpr int EPT = HEAD_DIM / 32, BK = 128, HD4 = HEAD_DIM / 4, HD8 = HEAD_DIM / 8;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y, s = threadgroup_position_in_grid.z;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], compress_ratio = params[2];
        const int page_rows = params[3], n_splits = params[4], row_off = params[5], row_lim = params[6];
        if (int(t) >= seq || int(s) >= n_splits) return;
        const int n_global = min((positions[t] + 1) / compress_ratio, row_lim);
        const int r0 = HAS_PREV ? row_off : (row_off + int(s) * BK);
        const int r1 = HAS_PREV ? n_global : min(r0 + BK, n_global);
        const float sm_scale = rsqrt(float(HEAD_DIM));
        const size_t part_idx = (size_t(t) * uint(num_heads) + h) * uint(n_splits) + s;

        float q_reg[EPT], acc[EPT], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            if (HAS_PREV) {
                const size_t si = size_t(t) * uint(num_heads) + h;
                m_run = m_in[si]; l_run = l_in[si];
                const device float* ap = acc_in + si * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) acc[j] = ap[j];
            } else {
                for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
            }
            if (r0 < r1) {
                const device T* qp = q + (size_t(t) * uint(num_heads) + h) * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) q_reg[j] = float(qp[j]);
            }
        }
        if (r0 < r1) {
            const int pg_base = lane_page_off[lane_of_q[t]];
            const device bfloat* pp[12] = { page0, page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11 };
            threadgroup uint4 kv_tile_u4[8][HD8];
            threadgroup bfloat* kv_tile_base = reinterpret_cast<threadgroup bfloat*>(kv_tile_u4);
            bool runtime_vec8 = false;
            if constexpr (FAST && VEC8 && (HEAD_DIM % 8) == 0) {
                uintptr_t ptr_mask = 0ul;
                #pragma unroll
                for (int p = 0; p < 12; ++p) ptr_mask |= uintptr_t(pp[p]);
                runtime_vec8 = ((ptr_mask & 15ul) == 0ul);
            }
            for (int base = r0; base < r1; base += 8) {
                const int take = min(8, r1 - base);
                if constexpr (FAST && VEC8 && (HEAD_DIM % 8) == 0) {
                    if (runtime_vec8) {
                        for (int idx = int(tid); idx < take * HD8; idx += 256) {
                            const int r = idx / HD8, c8 = idx % HD8, d = c8 * 8, gr = base + r - row_off;
                            kv_tile_u4[r][c8] =
                                *(const device uint4*)(pp[pg_base + gr / page_rows] + size_t(gr % page_rows) * uint(HEAD_DIM) + uint(d));
                        }
                    } else {
                        for (int idx = int(tid); idx < take * HD4; idx += 256) {
                            const int r = idx / HD4, d = (idx % HD4) * 4, gr = base + r - row_off;
                            *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * HEAD_DIM + d) =
                                *(const device vec<bfloat, 4>*)(pp[pg_base + gr / page_rows] + size_t(gr % page_rows) * uint(HEAD_DIM) + uint(d));
                        }
                    }
                } else {
                    for (int idx = int(tid); idx < take * HD4; idx += 256) {
                        const int r = idx / HD4, d = (idx % HD4) * 4, gr = base + r - row_off;
                        *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * HEAD_DIM + d) =
                            *(const device vec<bfloat, 4>*)(pp[pg_base + gr / page_rows] + size_t(gr % page_rows) * uint(HEAD_DIM) + uint(d));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(h) < num_heads) {
                    for (int r = 0; r < take; ++r) {
                        if constexpr (FAST && (EPT % 4) == 0) {
                            constexpr int EPT4 = EPT / 4;
                            const threadgroup bfloat4* kp4 = (const threadgroup bfloat4*)(kv_tile_base + r * HEAD_DIM + lane * uint(EPT));
                            bfloat4 kv_reg[EPT4];
                            #pragma unroll
                            for (int v = 0; v < EPT4; ++v) kv_reg[v] = kp4[v];
                            float dot = 0.0f;
                            {
                                #pragma clang fp reassociate(off)
                                #pragma unroll
                                for (int v = 0; v < EPT4; ++v) {
                                    const int bj = v * 4;
                                    dot += q_reg[bj + 0] * float(kv_reg[v][0]);
                                    dot += q_reg[bj + 1] * float(kv_reg[v][1]);
                                    dot += q_reg[bj + 2] * float(kv_reg[v][2]);
                                    dot += q_reg[bj + 3] * float(kv_reg[v][3]);
                                }
                            }
                            const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                            const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                            const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                            m_run = m_next; l_run = l_run * keep + w;
                            #pragma unroll
                            for (int v = 0; v < EPT4; ++v) {
                                const int bj = v * 4;
                                acc[bj + 0] = acc[bj + 0] * keep + w * float(kv_reg[v][0]);
                                acc[bj + 1] = acc[bj + 1] * keep + w * float(kv_reg[v][1]);
                                acc[bj + 2] = acc[bj + 2] * keep + w * float(kv_reg[v][2]);
                                acc[bj + 3] = acc[bj + 3] * keep + w * float(kv_reg[v][3]);
                            }
                        } else {
                            float dot = 0.0f;
                            const threadgroup bfloat* kp = kv_tile_base + r * HEAD_DIM + lane * uint(EPT);
                            for (int j = 0; j < EPT; ++j) dot += q_reg[j] * float(kp[j]);
                            const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                            const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                            const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                            m_run = m_next; l_run = l_run * keep + w;
                            for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + w * float(kp[j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (int(h) < num_heads) {
            if (lane == 0u) { m_out[part_idx] = m_run; l_out[part_idx] = l_run; }
            device float* dst = acc_out + part_idx * uint(HEAD_DIM) + lane * uint(EPT);
            for (int j = 0; j < EPT; ++j) dst[j] = acc[j];
        }
        )metal");
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_hca_global_splitk",
        indexer_detail::paged_inputs("page", 9,
            {"q", "sink", "positions", "lane_of_q", "lane_page_off", "params", "m_in", "l_in", "acc_in"},
            kMaxSplitPages),
        {"m_out", "l_out", "acc_out"},
        R"metal(
        constexpr int EPT = HEAD_DIM / 32, BK = 128;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y, s = threadgroup_position_in_grid.z;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], compress_ratio = params[2];
        const int page_rows = params[3], n_splits = params[4], row_off = params[5], row_lim = params[6];
        if (int(t) >= seq || int(s) >= n_splits) return;
        const int n_global = min((positions[t] + 1) / compress_ratio, row_lim);
        const int r0 = HAS_PREV ? row_off : (row_off + int(s) * BK);
        const int r1 = HAS_PREV ? n_global : min(r0 + BK, n_global);
        const float sm_scale = rsqrt(float(HEAD_DIM));
        const size_t part_idx = (size_t(t) * uint(num_heads) + h) * uint(n_splits) + s;

        float q_reg[EPT], acc[EPT], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            if (HAS_PREV) {
                const size_t si = size_t(t) * uint(num_heads) + h;
                m_run = m_in[si]; l_run = l_in[si];
                const device float* ap = acc_in + si * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) acc[j] = ap[j];
            } else {
                for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
            }
            if (r0 < r1) {
                const device T* qp = q + (size_t(t) * uint(num_heads) + h) * uint(HEAD_DIM) + lane * uint(EPT);
                for (int j = 0; j < EPT; ++j) q_reg[j] = float(qp[j]);
            }
        }
        if (r0 < r1) {
            const int pg_base = lane_page_off[lane_of_q[t]];
            const device bfloat* pp[12] = { page0, page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11 };
            threadgroup bfloat kv_tile[8][HEAD_DIM];
            for (int base = r0; base < r1; base += 8) {
                const int take = min(8, r1 - base);
                for (int idx = int(tid); idx < take * HEAD_DIM; idx += 256) {
                    const int r = idx / HEAD_DIM, d = idx % HEAD_DIM, gr = base + r - row_off;
                    kv_tile[r][d] = pp[pg_base + gr / page_rows][size_t(gr % page_rows) * uint(HEAD_DIM) + uint(d)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(h) < num_heads) {
                    for (int r = 0; r < take; ++r) {
                        float dot = 0.0f;
                        const threadgroup bfloat* kp = &kv_tile[r][lane * uint(EPT)];
                        for (int j = 0; j < EPT; ++j) dot += q_reg[j] * float(kp[j]);
                        const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                        const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                        const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                        m_run = m_next; l_run = l_run * keep + w;
                        for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + w * float(kp[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (int(h) < num_heads) {
            if (lane == 0u) { m_out[part_idx] = m_run; l_out[part_idx] = l_run; }
            device float* dst = acc_out + part_idx * uint(HEAD_DIM) + lane * uint(EPT);
            for (int j = 0; j < EPT; ++j) dst[j] = acc[j];
        }
        )metal");
    if (page_arrays.empty()) {
        throw std::invalid_argument("run_hca_global_splitk requires non-empty page_arrays");
    }
    Array dummy_f32 = mx::zeros({64}, mx::float32);
    auto args = indexer_detail::bind_pages(
        {mx::contiguous(q), mx::contiguous(sink), positions, lane_of_q, lane_page_off,
         make_int32_array(pvals, {8}), has_prev ? *m_in : dummy_f32,
         has_prev ? *l_in : dummy_f32, has_prev ? *acc_in : dummy_f32},
        page_arrays, kMaxSplitPages);
    auto res = use_vec
        ? vec_kernel(
              args, {{seq, num_heads, n_splits}, {seq, num_heads, n_splits}, {seq, num_heads, n_splits, head_dim}},
              {mx::float32, mx::float32, mx::float32}, {seq * 256, head_groups, n_splits}, {256, 1, 1},
              {{"T", q.dtype()}, {"HEAD_DIM", head_dim}, {"HAS_PREV", has_prev}, {"FAST", use_fast}, {"VEC8", use_vec8}},
              std::nullopt, false, {})
        : kernel(
              args, {{seq, num_heads, n_splits}, {seq, num_heads, n_splits}, {seq, num_heads, n_splits, head_dim}},
              {mx::float32, mx::float32, mx::float32}, {seq * 256, head_groups, n_splits}, {256, 1, 1},
              {{"T", q.dtype()}, {"HEAD_DIM", head_dim}, {"HAS_PREV", has_prev}},
              std::nullopt, false, {});
    if (use_vec && !decode_attn_dispatch_counters_paused()) {
        ++hca_global_vec_dispatches;
        if (use_vec8) ++hca_global_vec8_dispatches;
    }
    m_out = std::move(res[0]); l_out = std::move(res[1]);
    return std::move(res[2]);
}

inline Array run_hca_swa_merge(const Array& q, const Array& sink, const Array& positions,
                               const Array& lane_of_q, const Array& swa_meta,
                               const std::vector<Array>& swa_arrays,
                               int sliding_window, int ring_size, int head_dim, int n_splits,
                               const Array* m_part, const Array* l_part, const Array* acc_part) {
    constexpr int kMaxSwaLanes = 4;
    const int seq = q.shape(0), num_heads = q.shape(1), head_groups = (num_heads + 7) / 8;
    const bool has_splits = (m_part != nullptr && n_splits > 0);
    const int32_t pvals[8] = {seq, num_heads, sliding_window, ring_size, has_splits ? n_splits : 0, 0, 0, 0};
    const bool use_vec = ernie55_vec_decode_enabled() &&
                         mx::default_device() == mx::Device::gpu &&
                         seq > 0 && num_heads > 0 &&
                         ring_size > 0 &&
                         head_dim > 0 && (head_dim % 32) == 0 &&
                         all_bf16_vec4_aligned_2d(swa_arrays, head_dim, ring_size);
    const bool use_fast = use_vec && decode_fast_enabled();
    const bool use_vec8 = use_fast && all_bf16_vec8_aligned_2d(swa_arrays, head_dim, ring_size);
    static const auto vec_kernel = vf::metal_kernel(
        "vf_ernie55_hca_swa_merge_vec",
        indexer_detail::paged_inputs("swa", 9,
            {"q", "sink", "positions", "lane_of_q", "swa_meta", "params", "m_part", "l_part", "acc_part"},
            kMaxSwaLanes),
        {"out"},
        R"metal(
        constexpr int EPT = HEAD_DIM / 32, HD4 = HEAD_DIM / 4, HD8 = HEAD_DIM / 8;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], swa_window = params[2], ring_size = params[3], n_splits = params[4];
        if (int(t) >= seq) return;
        const int pos = positions[t], ln = lane_of_q[t];
        const bool use_ring = swa_meta[ln * 2] != 0;
        const int swa_base = swa_meta[ln * 2 + 1], k_begin = max(0, pos - swa_window + 1), k_count = pos - k_begin + 1;
        const float sm_scale = rsqrt(float(HEAD_DIM));
        const size_t state_idx = size_t(t) * uint(num_heads) + h;
        float q_reg[EPT], acc[EPT], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            const device T* qp = q + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
            for (int j = 0; j < EPT; ++j) q_reg[j] = float(qp[j]);
            m_run = sink[h]; l_run = 1.0f;
            for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                const size_t pi = state_idx * uint(n_splits) + uint(s);
                const float ls = l_part[pi];
                if (ls > 0.0f) {
                    const float ms = m_part[pi], m_next = max(m_run, ms);
                    const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                    const float take = isfinite(m_next) ? exp(ms - m_next) : 0.0f;
                    m_run = m_next; l_run = l_run * keep + ls * take;
                    const device float* ap = acc_part + pi * uint(HEAD_DIM) + lane * uint(EPT);
                    for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + ap[j] * take;
                }
            }
        }
        const device bfloat* swa_ptrs[4] = {swa0, swa1, swa2, swa3};
        const device bfloat* swa_src = swa_ptrs[ln];
        const bool runtime_vec8 = FAST && VEC8 && ((HEAD_DIM % 8) == 0) && ((uintptr_t(swa_src) & 15ul) == 0ul);
        threadgroup uint4 kv_tile_u4[8][HD8];
        threadgroup bfloat* kv_tile_base = reinterpret_cast<threadgroup bfloat*>(kv_tile_u4);
        for (int base = 0; base < k_count; base += 8) {
            const int take = min(8, k_count - base);
            if constexpr (FAST && VEC8 && (HEAD_DIM % 8) == 0) {
                if (runtime_vec8) {
                    for (int idx = int(tid); idx < take * HD8; idx += 256) {
                        const int r = idx / HD8, c8 = idx % HD8, d = c8 * 8, kp = k_begin + base + r;
                        const int slot = use_ring ? (kp % ring_size) : (kp - swa_base);
                        kv_tile_u4[r][c8] =
                            *(const device uint4*)(swa_src + size_t(slot) * uint(HEAD_DIM) + uint(d));
                    }
                } else {
                    for (int idx = int(tid); idx < take * HD4; idx += 256) {
                        const int r = idx / HD4, d = (idx % HD4) * 4, kp = k_begin + base + r;
                        const int slot = use_ring ? (kp % ring_size) : (kp - swa_base);
                        *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * HEAD_DIM + d) =
                            *(const device vec<bfloat, 4>*)(swa_src + size_t(slot) * uint(HEAD_DIM) + uint(d));
                    }
                }
            } else {
                for (int idx = int(tid); idx < take * HD4; idx += 256) {
                    const int r = idx / HD4, d = (idx % HD4) * 4, kp = k_begin + base + r;
                    const int slot = use_ring ? (kp % ring_size) : (kp - swa_base);
                    *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * HEAD_DIM + d) =
                        *(const device vec<bfloat, 4>*)(swa_src + size_t(slot) * uint(HEAD_DIM) + uint(d));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(h) < num_heads) {
                for (int r = 0; r < take; ++r) {
                    if constexpr (FAST && (EPT % 4) == 0) {
                        constexpr int EPT4 = EPT / 4;
                        const threadgroup bfloat4* kp4 = (const threadgroup bfloat4*)(kv_tile_base + r * HEAD_DIM + lane * uint(EPT));
                        bfloat4 kv_reg[EPT4];
                        #pragma unroll
                        for (int v = 0; v < EPT4; ++v) kv_reg[v] = kp4[v];
                        float dot = 0.0f;
                        {
                            #pragma clang fp reassociate(off)
                            #pragma unroll
                            for (int v = 0; v < EPT4; ++v) {
                                const int bj = v * 4;
                                dot += q_reg[bj + 0] * float(kv_reg[v][0]);
                                dot += q_reg[bj + 1] * float(kv_reg[v][1]);
                                dot += q_reg[bj + 2] * float(kv_reg[v][2]);
                                dot += q_reg[bj + 3] * float(kv_reg[v][3]);
                            }
                        }
                        const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                        const float keep = exp(m_run - m_next), w = exp(score - m_next);
                        m_run = m_next; l_run = l_run * keep + w;
                        #pragma unroll
                        for (int v = 0; v < EPT4; ++v) {
                            const int bj = v * 4;
                            acc[bj + 0] = acc[bj + 0] * keep + w * float(kv_reg[v][0]);
                            acc[bj + 1] = acc[bj + 1] * keep + w * float(kv_reg[v][1]);
                            acc[bj + 2] = acc[bj + 2] * keep + w * float(kv_reg[v][2]);
                            acc[bj + 3] = acc[bj + 3] * keep + w * float(kv_reg[v][3]);
                        }
                    } else {
                        float dot = 0.0f;
                        const threadgroup bfloat* kp = kv_tile_base + r * HEAD_DIM + lane * uint(EPT);
                        for (int j = 0; j < EPT; ++j) dot += q_reg[j] * float(kp[j]);
                        const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                        const float keep = exp(m_run - m_next), w = exp(score - m_next);
                        m_run = m_next; l_run = l_run * keep + w;
                        for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + w * float(kp[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(h) < num_heads) {
            device T* op = out + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
            const float inv_l = 1.0f / l_run;
            for (int j = 0; j < EPT; ++j) op[j] = static_cast<T>(acc[j] * inv_l);
        }
        )metal");
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_hca_swa_merge",
        indexer_detail::paged_inputs("swa", 9,
            {"q", "sink", "positions", "lane_of_q", "swa_meta", "params", "m_part", "l_part", "acc_part"},
            kMaxSwaLanes),
        {"out"},
        R"metal(
        constexpr int EPT = HEAD_DIM / 32;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], swa_window = params[2], ring_size = params[3], n_splits = params[4];
        if (int(t) >= seq) return;
        const int pos = positions[t], ln = lane_of_q[t];
        const bool use_ring = swa_meta[ln * 2] != 0;
        const int swa_base = swa_meta[ln * 2 + 1], k_begin = max(0, pos - swa_window + 1), k_count = pos - k_begin + 1;
        const float sm_scale = rsqrt(float(HEAD_DIM));
        const size_t state_idx = size_t(t) * uint(num_heads) + h;
        float q_reg[EPT], acc[EPT], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            const device T* qp = q + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
            for (int j = 0; j < EPT; ++j) q_reg[j] = float(qp[j]);
            m_run = sink[h]; l_run = 1.0f;
            for (int j = 0; j < EPT; ++j) acc[j] = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                const size_t pi = state_idx * uint(n_splits) + uint(s);
                const float ls = l_part[pi];
                if (ls > 0.0f) {
                    const float ms = m_part[pi], m_next = max(m_run, ms);
                    const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                    const float take = isfinite(m_next) ? exp(ms - m_next) : 0.0f;
                    m_run = m_next; l_run = l_run * keep + ls * take;
                    const device float* ap = acc_part + pi * uint(HEAD_DIM) + lane * uint(EPT);
                    for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + ap[j] * take;
                }
            }
        }
        const device bfloat* swa_ptrs[4] = {swa0, swa1, swa2, swa3};
        const device bfloat* swa_src = swa_ptrs[ln];
        threadgroup bfloat kv_tile[8][HEAD_DIM];
        for (int base = 0; base < k_count; base += 8) {
            const int take = min(8, k_count - base);
            for (int idx = int(tid); idx < take * HEAD_DIM; idx += 256) {
                const int r = idx / HEAD_DIM, d = idx % HEAD_DIM, kp = k_begin + base + r;
                const int slot = use_ring ? (kp % ring_size) : (kp - swa_base);
                kv_tile[r][d] = swa_src[size_t(slot) * uint(HEAD_DIM) + uint(d)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(h) < num_heads) {
                for (int r = 0; r < take; ++r) {
                    float dot = 0.0f;
                    const threadgroup bfloat* kp = &kv_tile[r][lane * uint(EPT)];
                    for (int j = 0; j < EPT; ++j) dot += q_reg[j] * float(kp[j]);
                    const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                    const float keep = exp(m_run - m_next), w = exp(score - m_next);
                    m_run = m_next; l_run = l_run * keep + w;
                    for (int j = 0; j < EPT; ++j) acc[j] = acc[j] * keep + w * float(kp[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (int(h) < num_heads) {
            device T* op = out + state_idx * uint(HEAD_DIM) + lane * uint(EPT);
            const float inv_l = 1.0f / l_run;
            for (int j = 0; j < EPT; ++j) op[j] = static_cast<T>(acc[j] * inv_l);
        }
        )metal");
    if (swa_arrays.empty()) {
        throw std::invalid_argument("run_hca_swa_merge requires non-empty swa_arrays");
    }
    Array dummy_f32 = mx::zeros({64}, mx::float32);
    auto args = indexer_detail::bind_pages(
        {mx::contiguous(q), mx::contiguous(sink), positions, lane_of_q, swa_meta, make_int32_array(pvals, {8}),
         has_splits ? *m_part : dummy_f32, has_splits ? *l_part : dummy_f32, has_splits ? *acc_part : dummy_f32},
        swa_arrays, kMaxSwaLanes);
    if (use_vec && !decode_attn_dispatch_counters_paused()) {
        ++hca_swa_vec_dispatches;
        if (use_vec8) ++hca_swa_vec8_dispatches;
    }
    return use_vec
        ? vec_kernel(
              args, {{seq, num_heads, head_dim}}, {q.dtype()}, {seq * 256, head_groups, 1}, {256, 1, 1},
              {{"T", q.dtype()}, {"HEAD_DIM", head_dim}, {"FAST", use_fast}, {"VEC8", use_vec8}},
              std::nullopt, false, {})[0]
        : kernel(
              args, {{seq, num_heads, head_dim}}, {q.dtype()}, {seq * 256, head_groups, 1}, {256, 1, 1},
              {{"T", q.dtype()}, {"HEAD_DIM", head_dim}}, std::nullopt, false, {})[0];
}

}  // namespace detail

struct HcaSwaSource {
    Array src;
    bool use_ring = true;
    int swa_base = 0;
    HcaSwaSource() : src(Array(0.0f)) {}
};

inline std::atomic<uint64_t>& hca_compress_fused_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t hca_compress_fused_dispatch_count() {
    return hca_compress_fused_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED=0 to select the stock HCA compressor graph.
inline bool hca_compress_fused_enabled() {
    if (!ernie55_fused_ops_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_ERNIE55_HCA_COMPRESS_FUSED");
    return value == nullptr || std::string_view(value) != "0";
}

inline HcaSwaSource hca_update_state_from_proj_stock(const Ernie55AttnConfig& cfg,
                                                     const Ernie55HcaWeights& w,
                                                     Ernie55HcaState& state,
                                                     const Array& v_new,
                                                     const Array& g_proj,
                                                     const Array& swa_kv,
                                                     const Array& yarn_freqs,
                                                     int start_pos,
                                                     int seq) {
    if (start_pos != state.total_tokens) {
        throw std::logic_error("HCA start_pos must match state.total_tokens");
    }
    if (start_pos + seq > cfg.max_position_embeddings) {
        throw std::length_error("HCA sequence exceeds max_position_embeddings");
    }
    if (seq == 0) {
        HcaSwaSource out;
        out.use_ring = true;
        out.src = state.swa_ring.ring_array();
        return out;
    }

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

    if (!comp_kv_blocks.empty()) {
        Array kv_blk = mx::stack(comp_kv_blocks, 0);
        Array gate_blk = mx::stack(comp_gate_blocks, 0);
        Array weights = mx::softmax(gate_blk, 1, true);
        Array pooled = mx::sum(mx::multiply(weights, kv_blk), 1);
        Array normed = rms_norm(pooled, w.compressor_norm, cfg.rms_norm_eps, mx::bfloat16);
        Array compressed = apply_partial_rope_positions(
            normed, yarn_freqs, comp_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
        state.global_pool.append(compressed);
    }

    HcaSwaSource out;
    out.use_ring = (seq <= state.swa_slack);
    if (out.use_ring) {
        state.swa_ring.write_rows(start_pos, swa_kv);
        out.src = state.swa_ring.ring_array();
    } else {
        Array hist = state.swa_ring.read_recent_chronological(cfg.sliding_window - 1);
        const int hist_len = hist.shape(0);
        out.swa_base = start_pos - hist_len;
        out.src = (hist_len > 0) ? mx::concatenate({hist, swa_kv}, 0) : swa_kv;
        state.swa_ring.write_rows(start_pos, swa_kv);
    }
    state.total_tokens = start_pos + seq;
    return out;
}

inline std::vector<HcaSwaSource> hca_update_states_from_proj_cohort(
    const Ernie55AttnConfig& cfg,
    const Ernie55HcaWeights& w,
    const std::vector<Ernie55HcaState*>& states,
    const Array& v_all,
    const Array& g_all,
    const Array& swa_kv_all,
    const Array& yarn_freqs,
    std::span<const int> start_positions,
    std::span<const int> row_counts,
    bool packed_vg = false) {
    const int width = static_cast<int>(states.size());
    std::vector<HcaSwaSource> swa_sources(static_cast<size_t>(width));
    if (width == 0) {
        return swa_sources;
    }
    for (int lane = 0; lane < width; ++lane) {
        const int start_pos = start_positions[static_cast<size_t>(lane)];
        const int seq = row_counts[static_cast<size_t>(lane)];
        if (start_pos != states[static_cast<size_t>(lane)]->total_tokens) {
            throw std::logic_error("HCA start_pos must match state.total_tokens");
        }
        if (start_pos + seq > cfg.max_position_embeddings) {
            throw std::length_error("HCA sequence exceeds max_position_embeddings");
        }
    }

    auto weight_dtype_ok = [](mx::Dtype dt) {
        return dt == mx::float32 || dt == mx::bfloat16 || dt == mx::float16;
    };
    const int C = cfg.compress_ratio;
    const int D = cfg.head_dim;
    const bool eligible =
        hca_compress_fused_enabled() &&
        C == 128 &&
        D == 512 &&
        cfg.qk_nope_head_dim >= 0 &&
        cfg.qk_rope_head_dim >= 0 &&
        cfg.qk_nope_head_dim + cfg.qk_rope_head_dim == 512 &&
        (cfg.qk_nope_head_dim % 2) == 0 &&
        (cfg.qk_rope_head_dim % 2) == 0 &&
        v_all.ndim() == 2 && g_all.ndim() == 2 &&
        v_all.dtype() == mx::float32 && g_all.dtype() == mx::float32 &&
        v_all.shape(1) == (packed_vg ? 1024 : 512) &&
        g_all.shape(1) == v_all.shape(1) &&
        w.compressor_ape.ndim() == 2 &&
        w.compressor_ape.shape(0) == C && w.compressor_ape.shape(1) == 512 &&
        weight_dtype_ok(w.compressor_ape.dtype()) &&
        w.compressor_norm.ndim() == 1 && w.compressor_norm.shape(0) == 512 &&
        weight_dtype_ok(w.compressor_norm.dtype()) &&
        yarn_freqs.ndim() == 1 && yarn_freqs.dtype() == mx::float32 &&
        yarn_freqs.size() >= static_cast<size_t>(cfg.qk_rope_head_dim / 2);

    const int total_rows = v_all.shape(0);
    auto project_rows = [&](const Array& projected, int begin, int end, int col) {
        if (!packed_vg && begin == 0 && end == total_rows) return projected;
        return mx::slice(projected, {begin, col}, {end, col + D});
    };
    const int gate_col = packed_vg ? D : 0;
    if (!eligible) {
        int begin = 0;
        for (int lane = 0; lane < width; ++lane) {
            const int seq = row_counts[static_cast<size_t>(lane)];
            const int end = begin + seq;
            Array v_l = project_rows(v_all, begin, end, 0);
            Array g_l = project_rows(g_all, begin, end, gate_col);
            Array swa_l = (begin == 0 && end == total_rows) ? swa_kv_all : mx::slice(swa_kv_all, {begin, 0}, {end, D});
            swa_sources[static_cast<size_t>(lane)] = hca_update_state_from_proj_stock(
                cfg, w, *states[static_cast<size_t>(lane)], v_l, g_l, swa_l, yarn_freqs,
                start_positions[static_cast<size_t>(lane)], seq);
            begin = end;
        }
        return swa_sources;
    }

    struct LanePlan {
        int row_begin = 0;
        int seq = 0;
        int start_pos = 0;
        int blk_begin = 0;
        int blk_end = 0;
        int prev_out_idx = -1;
        int tail_off = 0;
        int tail_len = 0;
        int tail_slot = 0;
        bool had_completed = false;
    };

    std::vector<LanePlan> plans(static_cast<size_t>(width));
    std::vector<int32_t> block_meta;  // 4 int32 per block: {base_row, split_r, pend_idx, prev_out_idx}
    std::vector<int32_t> comp_positions;
    std::vector<Array> pending_kvs;
    std::vector<Array> pending_gates;
    int num_prev = 0;

    int row_cursor = 0;
    for (int lane = 0; lane < width; ++lane) {
        auto& lp = plans[static_cast<size_t>(lane)];
        const int start_pos = start_positions[static_cast<size_t>(lane)];
        const int seq = row_counts[static_cast<size_t>(lane)];
        auto& state = *states[static_cast<size_t>(lane)];

        lp.row_begin = row_cursor;
        lp.seq = seq;
        lp.start_pos = start_pos;
        lp.blk_begin = static_cast<int>(comp_positions.size());

        int src_off = 0;
        int cur_pos = start_pos;
        if (seq > 0) {
            const int first_slot = cur_pos % C;
            if (first_slot > 0 && first_slot + seq >= C) {
                if (!state.pending) {
                    state.pending = std::make_shared<HcaPendingBlock>(C, D);
                }
                const int pend_idx = static_cast<int>(pending_kvs.size());
                pending_kvs.push_back(mx::contiguous(state.pending->kv_f32));
                pending_gates.push_back(mx::contiguous(state.pending->gate_f32));
                const int take0 = C - first_slot;
                const int block_idx = ((cur_pos + take0) / C) - 1;
                block_meta.push_back(row_cursor);
                block_meta.push_back(first_slot);
                block_meta.push_back(pend_idx);
                block_meta.push_back(-1);
                comp_positions.push_back(block_idx * C);
                src_off += take0;
                cur_pos += take0;
            }
            while (seq - src_off >= C && (cur_pos % C) == 0) {
                const int block_idx = cur_pos / C;
                block_meta.push_back(row_cursor + src_off);
                block_meta.push_back(0);
                block_meta.push_back(0);
                block_meta.push_back(-1);
                comp_positions.push_back(block_idx * C);
                src_off += C;
                cur_pos += C;
            }
            lp.blk_end = static_cast<int>(comp_positions.size());
            lp.had_completed = (lp.blk_end > lp.blk_begin);
            lp.tail_off = src_off;
            lp.tail_len = seq - src_off;
            lp.tail_slot = cur_pos % C;
            if (lp.had_completed && lp.tail_len <= state.swa_slack) {
                lp.prev_out_idx = num_prev++;
                block_meta[static_cast<size_t>(lp.blk_end - 1) * 4u + 3u] = lp.prev_out_idx;
            }
        } else {
            lp.blk_end = lp.blk_begin;
        }
        row_cursor += seq;
    }

    const int total_blocks = static_cast<int>(comp_positions.size());
    std::optional<Array> compressed_all;
    std::optional<Array> prev_kv_all;
    std::optional<Array> prev_gate_all;

    if (total_blocks > 0) {
        Array v_c = mx::contiguous(v_all);
        Array g_c = packed_vg ? v_c : mx::contiguous(g_all);
        Array ape_c = mx::contiguous(w.compressor_ape);
        Array nw_c = mx::contiguous(w.compressor_norm);
        Array inv_c = mx::contiguous(yarn_freqs);
        Array dummy_p = mx::zeros({1, 1, 1}, mx::float32);
        Array pkv_c = pending_kvs.empty()
                          ? dummy_p
                          : (pending_kvs.size() == 1
                                 ? mx::reshape(pending_kvs[0], {1, C, D})
                                 : mx::stack(pending_kvs, 0));
        Array pgate_c = pending_gates.empty()
                            ? dummy_p
                            : (pending_gates.size() == 1
                                   ? mx::reshape(pending_gates[0], {1, C, D})
                                   : mx::stack(pending_gates, 0));
        Array meta_arr = detail::make_int32_array(block_meta.data(), {total_blocks, 4});
        Array pos_arr = detail::make_int32_array(comp_positions.data(), {total_blocks});
        Array eps_arr = mx::reshape(Array(cfg.rms_norm_eps, mx::float32), {1});

        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_hca_compress_pool_norm_rope",
            {"v_all", "g_all", "ape", "norm_w", "inv_freqs", "pkv", "pgate", "meta", "positions", "eps_arr"},
            {"out", "prev_kv", "prev_gate"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const uint tid = thread_index_in_threadgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint blk = threadgroup_position_in_grid.y;
            const int base_row = meta[size_t(blk) * 4u + 0u];
            const int split_r = meta[size_t(blk) * 4u + 1u];
            const int pend_idx = meta[size_t(blk) * 4u + 2u];
            const int prev_idx = meta[size_t(blk) * 4u + 3u];

            threadgroup float s_pool[512];

            // 8 simdgroups x 64 cols/sg = 512 cols; each iter handles 4 cols (packed_float4).
            // Each lane handles rows r = lane + k*32 (k=0..3), matching MLX col_reduce
            // strided-32 pairwise reduction order at 0 ULP.
            for (uint it = 0u; it < 16u; ++it) {
                const uint col = sg * 64u + it * 4u;
                float4 g_reg[4];
                float4 m = float4(-INFINITY);

                for (uint k = 0u; k < 4u; ++k) {
                    const int r = int(lane + k * 32u);
                    float4 gv;
                    if (r < split_r) {
                        const size_t poff = (size_t(pend_idx) * 128u + size_t(r)) * 512u + size_t(col);
                        gv = vf_hca_load_f4(pgate + poff);
                    } else {
                        const size_t src_row = size_t(base_row + (r - split_r));
                        const size_t goff = src_row * VG_ROW_STRIDE + (VG_ROW_STRIDE - 512) + size_t(col);
                        const size_t aoff = size_t(r) * 512u + size_t(col);
                        const float4 gr = vf_hca_load_f4(g_all + goff);
                        const float4 av = float4(float(ape[aoff + 0u]), float(ape[aoff + 1u]),
                                                 float(ape[aoff + 2u]), float(ape[aoff + 3u]));
                        gv = gr + av;
                    }
                    g_reg[k] = gv;
                    if (WRITE_PREV && prev_idx >= 0) {
                        const size_t woff = (size_t(prev_idx) * 128u + size_t(r)) * 512u + size_t(col);
                        *reinterpret_cast<device packed_float4*>(prev_gate + woff) = gv;
                    }
                    m.x = (gv.x > m.x || isnan(gv.x)) ? gv.x : m.x;
                    m.y = (gv.y > m.y || isnan(gv.y)) ? gv.y : m.y;
                    m.z = (gv.z > m.z || isnan(gv.z)) ? gv.z : m.z;
                    m.w = (gv.w > m.w || isnan(gv.w)) ? gv.w : m.w;
                }

                for (ushort offset = 1u; offset < 32u; offset <<= 1u) {
                    const float4 om(
                        simd_shuffle_xor(m.x, offset),
                        simd_shuffle_xor(m.y, offset),
                        simd_shuffle_xor(m.z, offset),
                        simd_shuffle_xor(m.w, offset));
                    m.x = (om.x > m.x || isnan(om.x)) ? om.x : m.x;
                    m.y = (om.y > m.y || isnan(om.y)) ? om.y : m.y;
                    m.z = (om.z > m.z || isnan(om.z)) ? om.z : m.z;
                    m.w = (om.w > m.w || isnan(om.w)) ? om.w : m.w;
                }

                float4 e_reg[4];
                float4 sum_e = float4(0.0f);
                for (uint k = 0u; k < 4u; ++k) {
                    const float4 ev(
                        metal::precise::exp(g_reg[k].x - m.x),
                        metal::precise::exp(g_reg[k].y - m.y),
                        metal::precise::exp(g_reg[k].z - m.z),
                        metal::precise::exp(g_reg[k].w - m.w));
                    e_reg[k] = ev;
                    sum_e = sum_e + ev;
                }
                sum_e = float4(simd_sum(sum_e.x), simd_sum(sum_e.y),
                               simd_sum(sum_e.z), simd_sum(sum_e.w));

                float4 pool = float4(0.0f);
                for (uint k = 0u; k < 4u; ++k) {
                    const int r = int(lane + k * 32u);
                    float4 vv;
                    if (r < split_r) {
                        const size_t poff = (size_t(pend_idx) * 128u + size_t(r)) * 512u + size_t(col);
                        vv = vf_hca_load_f4(pkv + poff);
                    } else {
                        const size_t src_row = size_t(base_row + (r - split_r));
                        const size_t voff = src_row * VG_ROW_STRIDE + size_t(col);
                        vv = vf_hca_load_f4(v_all + voff);
                    }
                    if (WRITE_PREV && prev_idx >= 0) {
                        const size_t woff = (size_t(prev_idx) * 128u + size_t(r)) * 512u + size_t(col);
                        *reinterpret_cast<device packed_float4*>(prev_kv + woff) = vv;
                    }
                    const float4 wv = e_reg[k] / sum_e;
                    pool = pool + (wv * vv);
                }
                pool = float4(simd_sum(pool.x), simd_sum(pool.y),
                              simd_sum(pool.z), simd_sum(pool.w));

                if (lane == 0u) {
                    s_pool[col + 0u] = pool.x;
                    s_pool[col + 1u] = pool.y;
                    s_pool[col + 2u] = pool.z;
                    s_pool[col + 3u] = pool.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float s_inv_rms;
            if (tid < 32u) {
                float total = 0.0f;
                for (uint b = 0u; b < 4u; ++b) {
                    const uint off = tid * 4u + b * 128u;
                    const float x0 = s_pool[off + 0u];
                    const float x1 = s_pool[off + 1u];
                    const float x2 = s_pool[off + 2u];
                    const float x3 = s_pool[off + 3u];
                    total += x0 * x0;
                    total += x1 * x1;
                    total += x2 * x2;
                    total += x3 * x3;
                }
                total = simd_sum(total);
                if (tid == 0u) {
                    s_inv_rms = metal::precise::rsqrt(total * (1.0f / 512.0f) + eps_arr[0]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint e0 = tid * 2u;
            const uint e1 = e0 + 1u;
            const float inv = s_inv_rms;
            const float y0 = (s_pool[e0] * inv) * float(norm_w[e0]);
            const float y1 = (s_pool[e1] * inv) * float(norm_w[e1]);
            const bfloat16_t b0 = static_cast<bfloat16_t>(y0);
            const bfloat16_t b1 = static_cast<bfloat16_t>(y1);

            const size_t out_base = size_t(blk) * 512u;
            if (ROPE_DIM > 0 && e0 >= uint(ROPE_OFF) && e0 < uint(ROPE_OFF + ROPE_DIM)) {
                const uint rp = (e0 - uint(ROPE_OFF)) / 2u;
                const float angle = float(positions[blk]) * inv_freqs[rp];
                const float c = cos(angle);
                const float s = sin(angle);
                const float re = float(b0);
                const float im = float(b1);
                out[out_base + e0] = static_cast<bfloat16_t>(metal::fma(re, c, -(im * s)));
                out[out_base + e1] = static_cast<bfloat16_t>(metal::fma(re, s, im * c));
            } else {
                out[out_base + e0] = b0;
                out[out_base + e1] = b1;
            }
            )metal",
            R"metal(
            inline float4 vf_hca_load_f4(const device float* p) {
                return float4(*reinterpret_cast<const device packed_float4*>(p));
            }
            inline float4 vf_hca_load_f4(const constant float* p) {
                return float4(p[0], p[1], p[2], p[3]);
            }
            )metal",
            true);

        const bool write_prev = (num_prev > 0);
        const mx::Shape prev_shape = write_prev ? mx::Shape{num_prev, C, D} : mx::Shape{1, 1, 1};
        auto outs = kernel(
            {v_c, g_c, ape_c, nw_c, inv_c, pkv_c, pgate_c, meta_arr, pos_arr, eps_arr},
            {{total_blocks, D}, prev_shape, prev_shape},
            {mx::bfloat16, mx::float32, mx::float32},
            {256, total_blocks, 1}, {256, 1, 1},
            {{"T_APE", ape_c.dtype()}, {"T_NW", nw_c.dtype()},
             {"ROPE_OFF", cfg.qk_nope_head_dim}, {"ROPE_DIM", cfg.qk_rope_head_dim},
             {"WRITE_PREV", write_prev}, {"VG_ROW_STRIDE", packed_vg ? 1024 : 512}},
            std::nullopt, false, {});
        compressed_all = std::move(outs[0]);
        if (write_prev) {
            prev_kv_all = std::move(outs[1]);
            prev_gate_all = std::move(outs[2]);
        }
        hca_compress_fused_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }

    std::optional<Array> ape_f32_lazy;
    auto get_ape_f32 = [&]() -> const Array& {
        if (!ape_f32_lazy.has_value()) {
            ape_f32_lazy = w.compressor_ape.dtype() == mx::float32
                               ? w.compressor_ape
                               : mx::astype(w.compressor_ape, mx::float32);
        }
        return *ape_f32_lazy;
    };

    for (int lane = 0; lane < width; ++lane) {
        const auto& lp = plans[static_cast<size_t>(lane)];
        auto& state = *states[static_cast<size_t>(lane)];
        if (lp.seq == 0) {
            swa_sources[static_cast<size_t>(lane)].use_ring = true;
            swa_sources[static_cast<size_t>(lane)].src = state.swa_ring.ring_array();
            continue;
        }
        if (lp.had_completed) {
            Array lane_comp = (lp.blk_begin == 0 && lp.blk_end == total_blocks)
                                  ? *compressed_all
                                  : mx::slice(*compressed_all, {lp.blk_begin, 0}, {lp.blk_end, D});
            state.global_pool.append(lane_comp);
            if (lp.prev_out_idx >= 0) {
                Array pkv = (num_prev == 1)
                                ? mx::squeeze(*prev_kv_all, 0)
                                : mx::squeeze(mx::slice(*prev_kv_all, {lp.prev_out_idx, 0, 0},
                                                        {lp.prev_out_idx + 1, C, D}), 0);
                Array pgate = (num_prev == 1)
                                  ? mx::squeeze(*prev_gate_all, 0)
                                  : mx::squeeze(mx::slice(*prev_gate_all, {lp.prev_out_idx, 0, 0},
                                                          {lp.prev_out_idx + 1, C, D}), 0);
                state.prev_completed = std::make_shared<HcaPendingBlock>(std::move(pkv), std::move(pgate), C, D);
            } else {
                state.prev_completed.reset();
            }
            if (lp.tail_len == 0) {
                state.pending.reset();
            } else {
                state.pending = std::make_shared<HcaPendingBlock>(C, D);
                const int r0 = lp.row_begin + lp.tail_off;
                const int r1 = r0 + lp.tail_len;
                Array vp = project_rows(v_all, r0, r1, 0);
                Array gp_raw = project_rows(g_all, r0, r1, gate_col);
                Array ape_sl = mx::slice(get_ape_f32(), {0, 0}, {lp.tail_len, D});
                Array gp = mx::add(gp_raw, ape_sl);
                state.pending->kv_f32 = mx::slice_update(state.pending->kv_f32, vp, {0, 0}, {lp.tail_len, D});
                state.pending->gate_f32 = mx::slice_update(state.pending->gate_f32, gp, {0, 0}, {lp.tail_len, D});
            }
        } else if (lp.tail_len > 0) {
            if (!state.pending) {
                state.pending = std::make_shared<HcaPendingBlock>(C, D);
            } else if (state.pending.use_count() > 1) {
                state.pending = std::make_shared<HcaPendingBlock>(*state.pending);
            }
            const int r0 = lp.row_begin;
            const int r1 = r0 + lp.tail_len;
            Array vp = project_rows(v_all, r0, r1, 0);
            Array gp_raw = project_rows(g_all, r0, r1, gate_col);
            Array ape_sl = mx::slice(get_ape_f32(), {lp.tail_slot, 0}, {lp.tail_slot + lp.tail_len, D});
            Array gp = mx::add(gp_raw, ape_sl);
            state.pending->kv_f32 = mx::slice_update(
                state.pending->kv_f32, vp, {lp.tail_slot, 0}, {lp.tail_slot + lp.tail_len, D});
            state.pending->gate_f32 = mx::slice_update(
                state.pending->gate_f32, gp, {lp.tail_slot, 0}, {lp.tail_slot + lp.tail_len, D});
            if ((lp.tail_slot + lp.tail_len) > state.swa_slack) {
                state.prev_completed.reset();
            }
        }

        const int r0 = lp.row_begin;
        const int r1 = r0 + lp.seq;
        Array swa_l = (r0 == 0 && r1 == total_rows) ? swa_kv_all : mx::slice(swa_kv_all, {r0, 0}, {r1, D});
        auto& out = swa_sources[static_cast<size_t>(lane)];
        out.use_ring = (lp.seq <= state.swa_slack);
        if (out.use_ring) {
            state.swa_ring.write_rows(lp.start_pos, swa_l);
            out.src = state.swa_ring.ring_array();
        } else {
            Array hist = state.swa_ring.read_recent_chronological(cfg.sliding_window - 1);
            const int hist_len = hist.shape(0);
            out.swa_base = lp.start_pos - hist_len;
            out.src = (hist_len > 0) ? mx::concatenate({hist, swa_l}, 0) : swa_l;
            state.swa_ring.write_rows(lp.start_pos, swa_l);
        }
        state.total_tokens = lp.start_pos + lp.seq;
    }
    return swa_sources;
}

inline HcaSwaSource hca_update_state_from_proj(const Ernie55AttnConfig& cfg,
                                               const Ernie55HcaWeights& w,
                                               Ernie55HcaState& state,
                                               const Array& v_new,
                                               const Array& g_proj,
                                               const Array& swa_kv,
                                               const Array& yarn_freqs,
                                               int start_pos,
                                               int seq,
                                               bool packed_vg = false) {
    const std::vector<Ernie55HcaState*> states{&state};
    const std::array<int, 1> starts{start_pos};
    const std::array<int, 1> counts{seq};
    return hca_update_states_from_proj_cohort(
        cfg, w, states, v_new, g_proj, swa_kv, yarn_freqs, starts, counts, packed_vg)[0];
}

inline Array hca_run_chunked_splitk_swa(const Ernie55AttnConfig& cfg,
                                        const Array& q_rot, const Array& sink_f32,
                                        const Array& pos_arr, const Array& lq_arr,
                                        const Array& swa_meta_arr, const std::vector<Array>& swa_arrs,
                                        const std::vector<Array>& page_arrays, const Array& lane_page_off,
                                        int page_rows, int ring_size, int max_global) {
    const int seq = q_rot.shape(0);
    if (max_global <= 0) {
        return detail::run_hca_swa_merge(q_rot, sink_f32, pos_arr, lq_arr, swa_meta_arr, swa_arrs,
            cfg.sliding_window, ring_size, cfg.head_dim, 0, nullptr, nullptr, nullptr);
    }
    constexpr size_t kMaxSplitPages = 12;
    const int n_sp_total = std::max(1, (max_global + 127) / 128);
    const int q_step = std::max(1, 512 / n_sp_total);
    auto run_sub = [&](const Array& q_sub, const Array& p_sub, const Array& l_sub) -> Array {
        if (page_arrays.size() <= kMaxSplitPages) {
            Array mp(0.0f), lp(0.0f);
            Array ap = detail::run_hca_global_splitk(q_sub, sink_f32, p_sub, l_sub, lane_page_off,
                page_arrays, page_rows, cfg.compress_ratio, cfg.head_dim, n_sp_total, 0, max_global,
                nullptr, nullptr, nullptr, mp, lp);
            return detail::run_hca_swa_merge(q_sub, sink_f32, p_sub, l_sub, swa_meta_arr, swa_arrs,
                cfg.sliding_window, ring_size, cfg.head_dim, n_sp_total, &mp, &lp, &ap);
        }
        if ((page_rows % 128) == 0) {
            std::vector<Array> m_parts, l_parts, a_parts;
            for (size_t p0 = 0; p0 < page_arrays.size(); p0 += kMaxSplitPages) {
                const size_t p_end = std::min(page_arrays.size(), p0 + kMaxSplitPages);
                std::vector<Array> sp(page_arrays.begin() + static_cast<ptrdiff_t>(p0),
                                      page_arrays.begin() + static_cast<ptrdiff_t>(p_end));
                const int32_t lo[2] = {0, static_cast<int32_t>(sp.size())};
                const int row_off = static_cast<int>(p0) * page_rows;
                const int row_lim = std::min(max_global, static_cast<int>(p_end) * page_rows);
                const int w_sp = std::max(1, (row_lim - row_off + 127) / 128);
                Array mp(0.0f), lp(0.0f);
                Array ap = detail::run_hca_global_splitk(q_sub, sink_f32, p_sub, l_sub,
                    detail::make_int32_array(lo, {2}), sp, page_rows, cfg.compress_ratio, cfg.head_dim,
                    w_sp, row_off, row_lim, nullptr, nullptr, nullptr, mp, lp);
                m_parts.push_back(std::move(mp)); l_parts.push_back(std::move(lp)); a_parts.push_back(std::move(ap));
            }
            Array ma = m_parts.size() == 1 ? m_parts[0] : mx::concatenate(m_parts, 2);
            Array la = l_parts.size() == 1 ? l_parts[0] : mx::concatenate(l_parts, 2);
            Array aa = a_parts.size() == 1 ? a_parts[0] : mx::concatenate(a_parts, 2);
            return detail::run_hca_swa_merge(q_sub, sink_f32, p_sub, l_sub, swa_meta_arr, swa_arrs,
                cfg.sliding_window, ring_size, cfg.head_dim, ma.shape(2), &ma, &la, &aa);
        }
        Array m_run = mx::full({q_sub.shape(0), cfg.num_attention_heads}, -std::numeric_limits<float>::infinity(), mx::float32);
        Array l_run = mx::zeros({q_sub.shape(0), cfg.num_attention_heads}, mx::float32);
        Array acc_run = mx::zeros({q_sub.shape(0), cfg.num_attention_heads, cfg.head_dim}, mx::float32);
        for (size_t p0 = 0; p0 < page_arrays.size(); p0 += kMaxSplitPages) {
            const size_t p_end = std::min(page_arrays.size(), p0 + kMaxSplitPages);
            std::vector<Array> sp(page_arrays.begin() + static_cast<ptrdiff_t>(p0),
                                  page_arrays.begin() + static_cast<ptrdiff_t>(p_end));
            const int32_t lo[2] = {0, static_cast<int32_t>(sp.size())};
            Array mn(0.0f), ln(0.0f);
            Array an = detail::run_hca_global_splitk(q_sub, sink_f32, p_sub, l_sub,
                detail::make_int32_array(lo, {2}), sp, page_rows, cfg.compress_ratio, cfg.head_dim,
                1, static_cast<int>(p0) * page_rows, std::min(max_global, static_cast<int>(p_end) * page_rows),
                &m_run, &l_run, &acc_run, mn, ln);
            m_run = std::move(mn); l_run = std::move(ln); acc_run = std::move(an);
        }
        return detail::run_hca_swa_merge(q_sub, sink_f32, p_sub, l_sub, swa_meta_arr, swa_arrs,
            cfg.sliding_window, ring_size, cfg.head_dim, 1, &m_run, &l_run, &acc_run);
    };
    if (seq <= q_step) return run_sub(q_rot, pos_arr, lq_arr);
    std::vector<Array> parts;
    const size_t hca_partial_bytes = static_cast<size_t>(seq) *
                                     static_cast<size_t>(cfg.num_attention_heads) *
                                     static_cast<size_t>(n_sp_total) *
                                     static_cast<size_t>(cfg.head_dim + 2) * sizeof(float);
    const bool use_pipe = detail::splitk_pipe_should_fence(hca_partial_bytes, true);
    std::optional<Array> prev_part;
    for (int q0 = 0; q0 < seq; q0 += q_step) {
        const int q1 = std::min(seq, q0 + q_step);
        parts.push_back(run_sub(mx::slice(q_rot, {q0, 0, 0}, {q1, cfg.num_attention_heads, cfg.head_dim}),
                                mx::slice(pos_arr, {q0}, {q1}), mx::slice(lq_arr, {q0}, {q1})));
        vf::async_eval(parts.back());
        if (use_pipe) {
            if (prev_part.has_value()) {
                mx::eval(*prev_part);
                ++detail::hca_splitk_pipe_fences;
            }
            prev_part = parts.back();
        }
    }
    if (prev_part.has_value()) {
        mx::eval(*prev_part);
        prev_part.reset();
    }
    return mx::concatenate(parts, 0);
}

inline Array hca_attention_single_lane(const Ernie55AttnConfig& cfg,
                                       const Ernie55HcaWeights& w,
                                       const Ernie55HcaState& state,
                                       const Array& q_rot,
                                       const HcaSwaSource& swa,
                                       int start_pos,
                                       bool exact_lanes = true) {
    const int seq = q_rot.shape(0);
    Array sink_f32 = w.attn_sink.dtype() == mx::float32 ? w.attn_sink : mx::astype(w.attn_sink, mx::float32);
    if (!exact_lanes && mx::metal::is_nax_available() && seq >= 16 && cfg.head_dim == 512 &&
        q_rot.dtype() == mx::bfloat16) {
        return hca_prefill_attention(
            q_rot, sink_f32, state.global_pool, swa.src, start_pos,
            cfg.compress_ratio, cfg.sliding_window, swa.swa_base,
            swa.use_ring ? state.swa_ring.ring_size() : 0);
    }
    std::vector<int32_t> q_positions(static_cast<size_t>(seq)), lq(static_cast<size_t>(seq), 0);
    for (int i = 0; i < seq; ++i) q_positions[static_cast<size_t>(i)] = start_pos + i;
    Array pos_arr = detail::make_int32_array(q_positions.data(), {seq});
    const int max_global = (start_pos + seq) / cfg.compress_ratio;
    std::vector<Array> page_arrays;
    if (max_global > 0) {
        for (size_t p = 0; p < state.global_pool.page_count(); ++p) {
            if (state.global_pool.page_valid_rows(p, max_global) <= 0) break;
            page_arrays.push_back(state.global_pool.page_ptr(p)->rows);
        }
    }
    const int32_t lo[2] = {0, static_cast<int32_t>(page_arrays.size())}, sm[2] = {swa.use_ring ? 1 : 0, swa.swa_base};
    return hca_run_chunked_splitk_swa(cfg, q_rot, sink_f32, pos_arr, detail::make_int32_array(lq.data(), {seq}),
        detail::make_int32_array(sm, {2}), {mx::contiguous(swa.src)}, page_arrays,
        detail::make_int32_array(lo, {2}), state.global_pool.page_rows(), state.swa_ring.ring_size(), max_global);
}

inline Array hca_core_attention_from_proj(const Ernie55AttnConfig& cfg,
                                          const Ernie55HcaWeights& w,
                                          Ernie55HcaState& state,
                                          const Array& v_new,
                                          const Array& g_proj,
                                          const Array& swa_kv,
                                          const Array& q_rot,
                                          const Array& yarn_freqs,
                                          int start_pos,
                                          bool exact_lanes = true,
                                          bool packed_vg = false) {
    const int seq = q_rot.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.num_attention_heads, cfg.head_dim}, q_rot.dtype());
    }
    HcaSwaSource swa = hca_update_state_from_proj(
        cfg, w, state, v_new, g_proj, swa_kv, yarn_freqs, start_pos, seq, packed_vg);
    return hca_attention_single_lane(cfg, w, state, q_rot, swa, start_pos, exact_lanes);
}

// Set VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ=0 to split packed HCA compressor,
// MLA 3-way Q/indexer-K/KV, and MLA Q_b/indexer-Q projections into separate launches.
inline bool ernie55_packed_attn_proj_enabled() {
    if (mx::default_device() != mx::Device::gpu) return false;
    const char* value = std::getenv("VESPERFORGE_ERNIE55_PACKED_ATTN_PROJ");
    return value == nullptr || std::string_view(value) != "0";
}

inline std::atomic<uint64_t>& hca_packed_compressor_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t hca_packed_compressor_dispatch_count() {
    return hca_packed_compressor_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& mla_packed_qkv3_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t mla_packed_qkv3_dispatch_count() {
    return mla_packed_qkv3_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& mla_packed_qb_idx_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t mla_packed_qb_idx_dispatch_count() {
    return mla_packed_qb_idx_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::array<Array, 2> ernie55_project_hca_compressor(const Array& x,
                                                           const Ernie55HcaWeights& w,
                                                           bool exact_lanes) {
    if (w.packed_compressor.out_dim == 0) {
        return {ernie55_linear(x, w.compressor_linear_wkv, exact_lanes, mx::float32),
                ernie55_linear(x, w.compressor_linear_wgate, exact_lanes, mx::float32)};
    }
    const int width = w.packed_compressor.out_dim / 2;
    if (!ernie55_packed_attn_proj_enabled() || (!exact_lanes && x.shape(0) >= 16)) {
        return {ernie55_linear(x, vf::bailing::fp8_part_view(w.packed_compressor, 0, width),
                               exact_lanes, mx::float32),
                ernie55_linear(x, vf::bailing::fp8_part_view(w.packed_compressor, width, w.packed_compressor.out_dim),
                               exact_lanes, mx::float32)};
    }
    if (x.shape(0) > 0) {
        hca_packed_compressor_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return vf::bailing::project_fp8_parts(
        x, w.packed_compressor,
        std::array{&w.compressor_linear_wkv, &w.compressor_linear_wgate},
        exact_lanes, mx::float32);
}

inline bool hca_use_packed_dense_compressor(const Array& x, const Ernie55HcaWeights& w,
                                            bool exact_lanes) {
    return !exact_lanes && x.shape(0) >= 1024 && w.packed_dense_compressor.out_dim != 0 &&
        hca_compress_fused_enabled() && ernie55_pack_dense_compressor_enabled() &&
        mx::metal::is_nax_available() && mx::config::get("MLX_ENABLE_TF32", 1);
}

inline std::array<Array, 2> hca_project_compressor_for_pool(
    const Array& x, const Ernie55HcaWeights& w, bool exact_lanes, bool packed_vg) {
    if (!packed_vg) return ernie55_project_hca_compressor(x, w, exact_lanes);
    Array vg = ernie55_linear(x, w.packed_dense_compressor, false, mx::float32);
    return {vg, vg};
}

inline std::array<Array, 2> ernie55_project_hca_qkv(const Array& x,
                                                    const Ernie55HcaWeights& w,
                                                    const Ernie55AttnConfig& cfg,
                                                    bool exact_lanes) {
    const int rows = x.shape(0);
    if ((rows == 16 || rows == 64 || rows == 2048 || rows == 4096) &&
        w.packed_qkv.in_dim == 4096 && w.packed_qkv.out_dim == 1536 && cfg.q_lora_rank == 1024 &&
        ernie55_use_fp8_packed_prefill(x, w.packed_qkv, exact_lanes)) {
        return ernie55_project_fp8_packed_prefill(x, w.packed_qkv, std::array{1024, 1536});
    }
    return ernie55_project_qkv(x, w.packed_qkv, w.linear_q_down_proj,
                              w.linear_kv_proj, cfg.q_lora_rank, exact_lanes);
}

inline std::array<Array, 3> ernie55_project_mla_qkv_ik(const Array& x,
                                                       const Ernie55MlaDsaWeights& w,
                                                       const Ernie55AttnConfig& cfg,
                                                       bool exact_lanes) {
    const int q_w = cfg.mla_q_lora_rank;
    const int ik_w = cfg.index_head_dim;
    const int kv_w = cfg.mla_kv_lora_rank + cfg.mla_qk_rope_head_dim;
    if (w.packed_qkv.out_dim == q_w + ik_w + kv_w) {
        const int rows = x.shape(0);
        if ((rows == 16 || rows == 64 || rows == 4096) &&
            w.packed_qkv.in_dim == 4096 && q_w == 1024 && ik_w == 128 && kv_w == 576 &&
            ernie55_packed_attn_proj_enabled() &&
            ernie55_use_fp8_packed_prefill(x, w.packed_qkv, exact_lanes)) {
            return ernie55_project_fp8_packed_prefill(x, w.packed_qkv, std::array{1024, 1152, 1728});
        }
        if (!ernie55_packed_attn_proj_enabled() || (!exact_lanes && x.shape(0) >= 16)) {
            return {ernie55_linear(x, vf::bailing::fp8_part_view(w.packed_qkv, 0, q_w),
                                   exact_lanes, mx::bfloat16),
                    ernie55_linear(x, vf::bailing::fp8_part_view(w.packed_qkv, q_w, q_w + ik_w),
                                   exact_lanes, mx::bfloat16),
                    ernie55_linear(x, vf::bailing::fp8_part_view(w.packed_qkv, q_w + ik_w, q_w + ik_w + kv_w),
                                   exact_lanes, mx::bfloat16)};
        }
        if (x.shape(0) > 0) {
            mla_packed_qkv3_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        }
        auto [q_ik, kv_a] = vf::bailing::fp8_block_split2_metal(
            x, w.packed_qkv.weight, w.packed_qkv.scales, q_w + ik_w);
        return {mx::slice(q_ik, {0, 0}, {rows, q_w}),
                mx::slice(q_ik, {0, q_w}, {rows, q_w + ik_w}),
                std::move(kv_a)};
    }
    auto [q_a, kv_a] = ernie55_project_qkv(x, w.packed_qkv, w.q_a_proj,
                                           w.kv_a_proj_with_mqa, q_w, exact_lanes);
    Array ik_raw = ernie55_linear(x, w.indexer_wk, exact_lanes, mx::bfloat16);
    return {std::move(q_a), std::move(ik_raw), std::move(kv_a)};
}

inline std::pair<Array, std::optional<Array>> ernie55_project_mla_qb_idx(
    const Array& qr, const Ernie55MlaDsaWeights& w, int q_b_width,
    bool any_sparse, bool exact_lanes) {
    if (w.packed_q_b_idx.out_dim == 0) {
        Array q_b = ernie55_linear(qr, w.q_b_proj, exact_lanes, mx::bfloat16);
        if (!any_sparse) return {std::move(q_b), std::nullopt};
        return {std::move(q_b), ernie55_linear(qr, w.indexer_wq_b, exact_lanes, mx::bfloat16)};
    }
    if (!any_sparse) {
        return {ernie55_linear(qr, vf::bailing::fp8_part_view(w.packed_q_b_idx, 0, q_b_width),
                               exact_lanes, mx::bfloat16),
                std::nullopt};
    }
    const int rows = qr.shape(0);
    if ((rows == 512 || rows == 2048) && w.packed_q_b_idx.in_dim == 1024 &&
        q_b_width == 16384 && w.packed_q_b_idx.out_dim == 24576 &&
        ernie55_packed_attn_proj_enabled() &&
        ernie55_use_fp8_packed_prefill(qr, w.packed_q_b_idx, exact_lanes)) {
        auto [q, iq] = ernie55_project_fp8_packed_prefill(qr, w.packed_q_b_idx, std::array{16384, 24576});
        return {std::move(q), std::move(iq)};
    }
    if (!ernie55_packed_attn_proj_enabled() || (!exact_lanes && qr.shape(0) >= 16)) {
        return {ernie55_linear(qr, vf::bailing::fp8_part_view(w.packed_q_b_idx, 0, q_b_width),
                               exact_lanes, mx::bfloat16),
                ernie55_linear(qr, vf::bailing::fp8_part_view(w.packed_q_b_idx, q_b_width, w.packed_q_b_idx.out_dim),
                               exact_lanes, mx::bfloat16)};
    }
    if (qr.shape(0) > 0) {
        mla_packed_qb_idx_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    auto [q_b, iq_raw] = vf::bailing::fp8_block_split2_metal(
        qr, w.packed_q_b_idx.weight, w.packed_q_b_idx.scales, q_b_width);
    return {std::move(q_b), std::move(iq_raw)};
}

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
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    const bool packed_vg = hca_use_packed_dense_compressor(x_bf16, w, exact_lanes);
    auto [v_new, g_proj] = hca_project_compressor_for_pool(x_bf16, w, exact_lanes, packed_vg);
    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    Array raw_kv_proj = ernie55_project_kv(x_bf16, w.packed_qkv, w.linear_kv_proj,
                                           cfg.q_lora_rank, exact_lanes);
    std::vector<int> positions(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        positions[static_cast<size_t>(i)] = start_pos + i;
    }
    Array swa_kv = hca_kv_rms_norm_rope(
        raw_kv_proj, w.kv_layernorm, yarn_freqs, positions,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, cfg.rms_norm_eps);
    Array attn_out = hca_core_attention_from_proj(
        cfg, w, state, v_new, g_proj, swa_kv, q_rot, yarn_freqs, start_pos, exact_lanes, packed_vg);
    return apply_vha_coalesced_opt_rope(
        attn_out, w.vha_postmix_U, w.vha_postmix_V,
        &yarn_freqs, &positions, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);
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
    const int g_in = cfg.hca_o_group_in_dim();
    const auto& groups = w.o_group_weights(cfg);
    Array wo_a = detail::grouped_o_proj_3d(
        o_mixed, w.linear_o_group_proj, groups, cfg.o_groups, cfg.o_lora_rank, g_in, exact_lanes);
    if (wo_a.ndim() != 2) {
        Array grouped = mx::reshape(o_mixed, {seq, cfg.o_groups, g_in});
        std::vector<Array> group_outs;
        group_outs.reserve(static_cast<size_t>(cfg.o_groups));
        for (int g = 0; g < cfg.o_groups; ++g) {
            Array in_g = mx::squeeze(mx::slice(grouped, {0, g, 0}, {seq, g + 1, g_in}), 1);
            group_outs.push_back(ernie55_linear(in_g, groups[static_cast<size_t>(g)],
                                                exact_lanes, mx::bfloat16));
        }
        wo_a = mx::concatenate(group_outs, -1);
    }
    Array gate_logits = ernie55_linear(qr, w.gate_proj, exact_lanes, mx::float32);
    Array gated = gate_sigmoid_bf16_mul(wo_a, gate_logits);
    return ernie55_linear(gated, w.o_proj, exact_lanes, mx::bfloat16);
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
    auto [q_down, kv] = ernie55_project_hca_qkv(x_bf16, w, cfg, exact_lanes);
    Array qr = rms_norm(q_down, w.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    Array q_up = ernie55_linear(qr, w.linear_q_up_proj, exact_lanes, mx::bfloat16);
    Array q_heads = mx::reshape(q_up, {rows, cfg.num_attention_heads, cfg.head_dim});
    const Array yarn_freqs = detail::yarn_inv_freqs_gpu(
        cfg.qk_rope_head_dim, cfg.compress_rope_theta,
        cfg.original_max_position_embeddings, cfg.yarn_factor,
        cfg.yarn_beta_fast, cfg.yarn_beta_slow);
    Array q_rot = rms_norm_hca_q_512_rope(
        q_heads, yarn_freqs, positions,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false, cfg.rms_norm_eps);

    // Hoist lane-independent KV and compressor projections out of the lane loop.
    const bool packed_vg = hca_use_packed_dense_compressor(x_bf16, w, exact_lanes);
    auto [v_all, g_all] = hca_project_compressor_for_pool(x_bf16, w, exact_lanes, packed_vg);
    Array swa_kv_all = hca_kv_rms_norm_rope(
        kv, w.kv_layernorm, yarn_freqs, positions,
        cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, cfg.rms_norm_eps);

    std::vector<HcaSwaSource> swa_sources = hca_update_states_from_proj_cohort(
        cfg, w, states, v_all, g_all, swa_kv_all, yarn_freqs, start_positions, row_counts, packed_vg);

    // Merge up to 4 lanes into one fixed-block Split-K global + SWA launch.
    std::vector<Array> merged_pages;
    std::vector<int32_t> lane_page_off(static_cast<size_t>(width + 1), 0);
    int max_global_all = 0;
    const int page_rows0 = states[0]->global_pool.page_rows();
    const int ring_size0 = states[0]->swa_ring.ring_size();
    const bool prefer_nax_prefill =
        !exact_lanes && mx::metal::is_nax_available() && cfg.head_dim == 512 &&
        q_rot.dtype() == mx::bfloat16 &&
        std::any_of(row_counts.begin(), row_counts.end(), [](int rc) { return rc >= 16; });
    bool can_merge = (width <= 4) && !prefer_nax_prefill;
    for (int lane = 0; lane < width && can_merge; ++lane) {
        const auto& st = *states[static_cast<size_t>(lane)];
        if (st.global_pool.page_rows() != page_rows0 || st.swa_ring.ring_size() != ring_size0) {
            can_merge = false;
            break;
        }
        const int lg = (start_positions[lane] + row_counts[lane]) / cfg.compress_ratio;
        max_global_all = std::max(max_global_all, lg);
        lane_page_off[static_cast<size_t>(lane)] = static_cast<int32_t>(merged_pages.size());
        for (size_t p = 0; p < st.global_pool.page_count(); ++p) {
            if (st.global_pool.page_valid_rows(p, lg) <= 0) break;
            merged_pages.push_back(st.global_pool.page_ptr(p)->rows);
        }
        if (merged_pages.size() > 12) can_merge = false;
    }
    lane_page_off[static_cast<size_t>(width)] = static_cast<int32_t>(merged_pages.size());

    Array o_mixed(0.0f);
    if (can_merge) {
        std::vector<int32_t> pos_i32(positions.begin(), positions.end()), lq, sm;
        std::vector<Array> sa;
        lq.reserve(static_cast<size_t>(rows)); sm.reserve(static_cast<size_t>(width * 2)); sa.reserve(static_cast<size_t>(width));
        for (int lane = 0; lane < width; ++lane) {
            for (int r = 0; r < row_counts[lane]; ++r) lq.push_back(lane);
            sm.push_back(swa_sources[static_cast<size_t>(lane)].use_ring ? 1 : 0);
            sm.push_back(swa_sources[static_cast<size_t>(lane)].swa_base);
            sa.push_back(mx::contiguous(swa_sources[static_cast<size_t>(lane)].src));
        }
        Array pos_a = detail::make_int32_array(pos_i32.data(), {rows}), lq_a = detail::make_int32_array(lq.data(), {rows});
        Array sm_a = detail::make_int32_array(sm.data(), {width * 2});
        Array sink_f32 = w.attn_sink.dtype() == mx::float32 ? w.attn_sink : mx::astype(w.attn_sink, mx::float32);
        Array attn_all = hca_run_chunked_splitk_swa(cfg, q_rot, sink_f32, pos_a, lq_a, sm_a, sa,
            merged_pages, detail::make_int32_array(lane_page_off.data(), {width + 1}),
            page_rows0, ring_size0, max_global_all);
        o_mixed = apply_vha_coalesced_opt_rope(
            attn_all, w.vha_postmix_U, w.vha_postmix_V,
            &yarn_freqs, &positions, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);
    } else {
        std::vector<Array> lane_outs;
        lane_outs.reserve(static_cast<size_t>(width));
        int begin = 0;
        for (int lane = 0; lane < width; ++lane) {
            const int end = begin + row_counts[lane];
            Array q_l = (begin == 0 && end == rows) ? q_rot
                            : mx::slice(q_rot, {begin, 0, 0}, {end, cfg.num_attention_heads, cfg.head_dim});
            lane_outs.push_back(hca_attention_single_lane(
                cfg, w, *states[static_cast<size_t>(lane)], q_l,
                swa_sources[static_cast<size_t>(lane)], start_positions[static_cast<size_t>(lane)],
                exact_lanes));
            begin = end;
        }
        o_mixed = apply_vha_coalesced_opt_rope_lanes(
            lane_outs, w.vha_postmix_U, w.vha_postmix_V,
            &yarn_freqs, &positions, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);
    }
    return hca_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array hca_forward(const Ernie55AttnConfig& cfg,
                         const Ernie55HcaWeights& w,
                         Ernie55HcaState& state,
                         const Array& x,
                         int start_pos,
                         bool exact_lanes = true) {
    if (x.shape(0) == 0) return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    const std::vector<Ernie55HcaState*> states{&state};
    const int sp[1] = {start_pos};
    const int rc[1] = {x.shape(0)};
    return hca_forward_cohort(cfg, w, states, x, sp, rc, exact_lanes);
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
    const int rows_p = page_k.shape(0);
    std::vector<Array> pages{mx::contiguous(page_k)};
    Array k32 = indexer_detail::score_pages_simd(
        iq, u, pages, old_counts, rows_p, rows_p, page_base_idx);
    Array j_ids = mx::broadcast_to(
        mx::expand_dims(mx::arange(page_base_idx, page_base_idx + rows_p, mx::uint64), 0),
        k32.shape());
    Array packed = mx::bitwise_or(mx::left_shift(mx::astype(k32, mx::uint64), Array(uint64_t{32})),
                                  j_ids);
    return mx::where(mx::equal(k32, Array(uint32_t{0xFFFFFFFFu})),
                     Array(uint64_t{0xFFFFFFFFFFFFFFFFULL}), packed);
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
                                  std::optional<Array>& acc_out,
                                  int topk_w = 0) {
    constexpr int kMaxBatchPages = 16;
    const int seq = q_abs.shape(0);
    const int num_heads = q_abs.shape(1);
    const int m_sel = dense_causal ? 0 : selected_ids.shape(1);
    const int head_groups = (num_heads + 7) / 8;
    const int page_rows = pages[page_offset]->capacity_rows;

    const int32_t pvals[6] = {seq, num_heads, batch_rows, batch_start_row, m_sel, topk_w};
    Array params = make_int32_array(pvals, {6});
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
                const int topk_w = params[5];
                int seg_lo[2] = {0, m_sel};
                int seg_hi[2] = {m_sel, m_sel};
                int n_segs = 1;
                if (topk_w > 0 && topk_w <= m_sel) {
                    auto bsearch = [&](int target) -> int {
                        int l = 0, r = topk_w;
                        while (l < r) {
                            const int mid = (l + r) >> 1;
                            const int v = selected_ids[row_ids_base + uint(mid)];
                            if (v >= 0 && v < target) l = mid + 1;
                            else r = mid;
                        }
                        return l;
                    };
                    seg_lo[0] = bsearch(batch_start_row);
                    seg_hi[0] = bsearch(batch_end_row);
                    seg_lo[1] = topk_w;
                    seg_hi[1] = m_sel;
                    n_segs = 2;
                }
                for (int sg_i = 0; sg_i < n_segs; ++sg_i) {
                    const int s_lo = seg_lo[sg_i];
                    const int s_hi = seg_hi[sg_i];
                    for (int base = s_lo; base < s_hi; base += 8) {
                        if (tid < 8u) {
                            const int s = base + int(tid);
                            int loc = -1;
                            uchar ok = 0u;
                            if (s < s_hi) {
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
                            if (slot_ok[r] != 0u) { any_ok = true; break; }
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
                                for (int j = 0; j < EPT_KV; ++j) acc[j] = acc[j] * keep + w * float(c_ptr[j]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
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

// Bind each batch's partials directly and carry the FP32 online softmax
// state across groups. The last group alone normalizes and casts.
inline constexpr int kMlaSplitkReduceBatches = 4;

inline Array reduce_mla_splitk_batches(std::vector<Array> inputs, int seq, int heads,
                                      int rank, int splits, int batches,
                                      mx::Dtype dtype, bool first, bool last) {
    static const auto kernel = [] {
        std::vector<std::string> names{"prior", "params"};
        for (int i = 0; i < kMlaSplitkReduceBatches; ++i) {
            for (const char* prefix : {"m", "l", "acc"}) {
                names.push_back(prefix + std::to_string(i));
            }
        }
        return vf::metal_kernel(
            "vf_ernie55_mla_splitk_reduce", names, {"out"},
            R"metal(
            constexpr int EPT_KV = R_KV / 32;
            const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, h = hg * 8u + sg;
            if (int(t) >= params[0] || int(h) >= params[1]) return;
            const size_t si = size_t(t) * uint(params[1]) + h;
            const size_t state = si * (R_KV + 2ul);
            float m_run = FIRST ? prior[h] : prior[state + R_KV];
            float l_run = FIRST ? 1.0f : prior[state + R_KV + 1ul];
            float acc[EPT_KV];
            for (int j = 0; j < EPT_KV; ++j) {
                acc[j] = FIRST ? 0.0f : prior[state + lane * uint(EPT_KV) + j];
            }

            const device float* m[] = {m0, m1, m2, m3};
            const device float* l[] = {l0, l1, l2, l3};
            const device float* a[] = {acc0, acc1, acc2, acc3};
            for (int b = 0; b < params[3]; ++b) {
                for (int s = 0; s < params[2]; ++s) {
                    const size_t pi = si * uint(params[2]) + uint(s);
                    const float ls = l[b][pi];
                    if (ls > 0.0f) {
                        const float ms = m[b][pi], m_next = max(m_run, ms);
                        const float keep = exp(m_run - m_next), take = exp(ms - m_next);
                        m_run = m_next; l_run = l_run * keep + ls * take;
                        const device float* ap = a[b] + pi * uint(R_KV) + lane * uint(EPT_KV);
                        for (int j = 0; j < EPT_KV; ++j) acc[j] = acc[j] * keep + ap[j] * take;
                    }
                }
            }

            if constexpr (LAST) {
                device O* op = out + si * uint(R_KV) + lane * uint(EPT_KV);
                const float inv_l = 1.0f / l_run;
                for (int j = 0; j < EPT_KV; ++j) op[j] = static_cast<O>(acc[j] * inv_l);
            } else {
                device O* op = out + state + lane * uint(EPT_KV);
                for (int j = 0; j < EPT_KV; ++j) op[j] = static_cast<O>(acc[j]);
                if (lane == 0u) {
                    out[state + R_KV] = static_cast<O>(m_run);
                    out[state + R_KV + 1ul] = static_cast<O>(l_run);
                }
            }
            )metal");
    }();
    static_assert(2 + 3 * kMlaSplitkReduceBatches + 1 <= 31);
    const int32_t params[8] = {seq, heads, splits, batches};
    inputs[1] = make_int32_array(params, {8});
    // Unused slots alias the first batch so every pointer is device-backed.
    for (int i = batches; i < kMlaSplitkReduceBatches; ++i) {
        for (int slot = 0; slot < 3; ++slot) {
            inputs.push_back(inputs[2 + slot]);
        }
    }
    if (!decode_attn_dispatch_counters_paused()) ++mla_splitk_reduce_dispatches;
    return kernel(inputs, {{seq, heads, last ? rank : rank + 2}}, {dtype},
                  {seq * 256, (heads - 1) / 8 + 1, 1}, {256, 1, 1},
                  {{"O", dtype}, {"R_KV", rank}, {"FIRST", first}, {"LAST", last}},
                  std::nullopt, false, {})[0];
}

// Parallel Split-K sparse MLA decode over up to 14 pages per independent batch.
inline Array run_mla_sparse_splitk_decode(const Array& q_abs, const Array& q_rope,
                                          const Array& sink_f32, const Array& selected_ids,
                                          const Array& positions,
                                          const std::vector<const PagedBf16Page*>& pages,
                                          int page_rows, int max_vis, int topk_w,
                                          int r_kv, int rope_dim, float sm_scale,
                                          Array* m_out_debug = nullptr,
                                          Array* l_out_debug = nullptr,
                                          Array* acc_out_debug = nullptr) {
    constexpr int kMaxSplitPages = 14, kCandBlock = 256;
    const int seq = q_abs.shape(0), num_heads = q_abs.shape(1), m_sel = selected_ids.shape(1);
    if (q_abs.size() == 0) return mx::zeros(q_abs.shape(), q_abs.dtype());
    if (pages.empty() || page_rows <= 0) {
        throw std::invalid_argument("MLA Split-K requires non-empty pages with positive row capacity");
    }
    constexpr int kMaxInt = std::numeric_limits<int>::max();
    if (seq > kMaxInt / 256 || m_sel > kMaxInt - kCandBlock ||
        r_kv > kMaxInt - std::max(2, rope_dim) ||
        pages.size() - 1 > static_cast<size_t>(kMaxInt / page_rows)) {
        throw std::invalid_argument("MLA Split-K dimensions exceed the launch range");
    }
    const int head_groups = (num_heads - 1) / 8 + 1;
    const int splits_per_batch = std::max(1, (m_sel + kCandBlock - 1) / kCandBlock);
    const int n_batches = static_cast<int>((pages.size() - 1) / kMaxSplitPages + 1);
    const bool chain = mx::default_device() == mx::Device::gpu &&
                       !m_out_debug && !l_out_debug && !acc_out_debug &&
                       sink_f32.size() >= 8 &&
                       static_cast<size_t>(seq) * num_heads * splits_per_batch >= 8;
    const size_t mla_partial_bytes = static_cast<size_t>(seq) *
                                     static_cast<size_t>(num_heads) *
                                     static_cast<size_t>(n_batches) *
                                     static_cast<size_t>(splits_per_batch) *
                                     static_cast<size_t>(r_kv + 2) * sizeof(float);
    const bool allow_pipe = splitk_pipe_should_fence(mla_partial_bytes, false);
    const bool pipe_groups = chain && allow_pipe &&
                             n_batches > 3 &&
                             int64_t{seq} * n_batches * splits_per_batch > 512;
    const int batches_per_reduce =
        chain ? std::min(n_batches, pipe_groups ? 3 : kMlaSplitkReduceBatches) : n_batches;
    const int active_batches =
        pipe_groups ? std::min(n_batches, 2 * batches_per_reduce) : batches_per_reduce;
    const int budget_step =
        static_cast<int>(512 / (int64_t{active_batches} * splits_per_batch));
    const int q_step = chain ? std::max(8, budget_step) : std::max(1, budget_step);
    if (seq > q_step) {
        std::vector<Array> parts;
        const bool use_pipe = allow_pipe;
        std::optional<Array> prev_part;
        for (int q0 = 0; q0 < seq; q0 += q_step) {
            const int q1 = std::min(seq, q0 + q_step);
            parts.push_back(run_mla_sparse_splitk_decode(
                mx::slice(q_abs, {q0, 0, 0}, {q1, num_heads, r_kv}),
                mx::slice(q_rope, {q0, 0, 0}, {q1, num_heads, rope_dim}),
                sink_f32, mx::slice(selected_ids, {q0, 0}, {q1, m_sel}),
                mx::slice(positions, {q0}, {q1}), pages, page_rows, max_vis, topk_w, r_kv, rope_dim, sm_scale));
            vf::async_eval(parts.back());
            if (use_pipe) {
                if (prev_part.has_value()) {
                    mx::eval(*prev_part);
                    ++mla_splitk_pipe_fences;
                }
                prev_part = parts.back();
            }
        }
        if (prev_part.has_value()) {
            mx::eval(*prev_part);
            prev_part.reset();
        }
        return mx::concatenate(parts, 0);
    }

    static const auto splitk_vec_kernel = vf::metal_kernel(
        "vf_ernie55_mla_sparse_splitk_vec",
        indexer_detail::paged_inputs("page", 6,
            {"q_abs", "q_rope", "selected_ids", "positions", "params", "scale"}, kMaxSplitPages),
        {"m_out", "l_out", "acc_out"},
        R"metal(
        constexpr int EPT_KV = R_KV / 32, EPT_ROPE = ROPE_DIM / 32, STRIDE = R_KV + ROPE_DIM;
        constexpr int STRIDE4 = STRIDE / 4, STRIDE8 = STRIDE / 8;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y, sp = threadgroup_position_in_grid.z;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], batch_rows = params[2];
        const int batch_start = params[3], m_sel = params[4], topk_w = params[5], n_sp = params[6];
        if (int(t) >= seq || int(sp) >= n_sp) return;
        const int pos = positions[t], batch_end = batch_start + batch_rows;
        const float sm_scale = scale[0];
        const size_t part_idx = (size_t(t) * uint(num_heads) + h) * uint(n_sp) + sp, row_ids_base = size_t(t) * uint(m_sel);
        auto bsearch = [&](int target) -> int {
            int l = 0, r = topk_w;
            while (l < r) {
                const int mid = (l + r) >> 1, v = selected_ids[row_ids_base + uint(mid)];
                if (v >= 0 && v < target) l = mid + 1; else r = mid;
            }
            return l;
        };
        const int lo0 = (topk_w > 0 && topk_w <= m_sel) ? bsearch(batch_start) : 0;
        const int hi0 = (topk_w > 0 && topk_w <= m_sel) ? bsearch(batch_end) : m_sel;
        const int cnt0 = hi0 - lo0;
        const int near_lo = (topk_w > 0 && topk_w <= m_sel && pos >= batch_start && (pos - (m_sel - topk_w)) < batch_end) ? topk_w : m_sel;
        const int total_cand = cnt0 + (m_sel - near_lo);
        const int c_begin = int(sp) * 256, c_end = min(c_begin + 256, total_cand);

        float qa_reg[EPT_KV], qr_reg[EPT_ROPE], acc[EPT_KV], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            for (int j = 0; j < EPT_KV; ++j) acc[j] = 0.0f;
            if (c_begin < c_end) {
                const device T* qap = q_abs + (size_t(t) * uint(num_heads) + h) * uint(R_KV) + lane * uint(EPT_KV);
                const device T* qrp = q_rope + (size_t(t) * uint(num_heads) + h) * uint(ROPE_DIM) + lane * uint(EPT_ROPE);
                for (int j = 0; j < EPT_KV; ++j) qa_reg[j] = float(qap[j]);
                for (int j = 0; j < EPT_ROPE; ++j) qr_reg[j] = float(qrp[j]);
            }
        }
        if (c_begin < c_end) {
            const device bfloat* pp[14] = { page0, page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11, page12, page13 };
            threadgroup uint4 kv_tile_u4[8][STRIDE8];
            threadgroup bfloat* kv_tile_base = reinterpret_cast<threadgroup bfloat*>(kv_tile_u4);
            threadgroup int slot_loc[8]; threadgroup uchar slot_ok[8];
            bool runtime_vec8 = false;
            if constexpr (FAST && VEC8 && (STRIDE % 8) == 0) {
                uintptr_t ptr_mask = 0ul;
                #pragma unroll
                for (int p = 0; p < 14; ++p) ptr_mask |= uintptr_t(pp[p]);
                runtime_vec8 = ((ptr_mask & 15ul) == 0ul);
            }
            for (int base = c_begin; base < c_end; base += 8) {
                if (tid < 8u) {
                    const int c = base + int(tid); int loc = -1; uchar ok = 0u;
                    if (c < c_end) {
                        const int gid = selected_ids[row_ids_base + uint((c < cnt0) ? (lo0 + c) : (near_lo + c - cnt0))];
                        if (gid >= batch_start && gid < batch_end && gid <= pos) { loc = gid - batch_start; ok = 1u; }
                    }
                    slot_loc[tid] = loc; slot_ok[tid] = ok;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bool any_ok = false;
                for (int r = 0; r < 8; ++r) if (slot_ok[r]) { any_ok = true; break; }
                if (!any_ok) { threadgroup_barrier(mem_flags::mem_threadgroup); continue; }
                if constexpr (FAST && VEC8 && (STRIDE % 8) == 0) {
                    if (runtime_vec8) {
                        for (int idx = int(tid); idx < 8 * STRIDE8; idx += 256) {
                            const int r = idx / STRIDE8;
                            if (!slot_ok[r]) continue;
                            const int c8 = idx % STRIDE8, d = c8 * 8, rb = slot_loc[r];
                            kv_tile_u4[r][c8] =
                                *(const device uint4*)(pp[rb / PAGE_ROWS] + size_t(rb % PAGE_ROWS) * uint(STRIDE) + uint(d));
                        }
                    } else {
                        for (int idx = int(tid); idx < 8 * STRIDE4; idx += 256) {
                            const int r = idx / STRIDE4;
                            if (!slot_ok[r]) continue;
                            const int d = (idx % STRIDE4) * 4, rb = slot_loc[r];
                            *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * STRIDE + d) =
                                *(const device vec<bfloat, 4>*)(pp[rb / PAGE_ROWS] + size_t(rb % PAGE_ROWS) * uint(STRIDE) + uint(d));
                        }
                    }
                } else {
                    for (int idx = int(tid); idx < 8 * STRIDE4; idx += 256) {
                        const int r = idx / STRIDE4;
                        if (!slot_ok[r]) continue;
                        const int d = (idx % STRIDE4) * 4, rb = slot_loc[r];
                        *(threadgroup vec<bfloat, 4>*)(kv_tile_base + r * STRIDE + d) =
                            *(const device vec<bfloat, 4>*)(pp[rb / PAGE_ROWS] + size_t(rb % PAGE_ROWS) * uint(STRIDE) + uint(d));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(h) < num_heads) {
                    for (int r = 0; r < 8; ++r) {
                        if (!slot_ok[r]) continue;
                        if constexpr (FAST && (EPT_KV % 4) == 0) {
                            constexpr int EPT_KV4 = EPT_KV / 4;
                            const threadgroup bfloat4* cp4 = (const threadgroup bfloat4*)(kv_tile_base + r * STRIDE + lane * uint(EPT_KV));
                            bfloat4 cv_reg[EPT_KV4];
                            #pragma unroll
                            for (int v = 0; v < EPT_KV4; ++v) cv_reg[v] = cp4[v];
                            float dot = 0.0f;
                            {
                                #pragma clang fp reassociate(off)
                                #pragma unroll
                                for (int v = 0; v < EPT_KV4; ++v) {
                                    const int bj = v * 4;
                                    dot += qa_reg[bj + 0] * float(cv_reg[v][0]);
                                    dot += qa_reg[bj + 1] * float(cv_reg[v][1]);
                                    dot += qa_reg[bj + 2] * float(cv_reg[v][2]);
                                    dot += qa_reg[bj + 3] * float(cv_reg[v][3]);
                                }
                                if constexpr (EPT_ROPE == 2) {
                                    const bfloat2 kp_reg2 = *(const threadgroup bfloat2*)(kv_tile_base + r * STRIDE + uint(R_KV) + lane * 2u);
                                    dot += qr_reg[0] * float(kp_reg2[0]);
                                    dot += qr_reg[1] * float(kp_reg2[1]);
                                } else {
                                    const threadgroup bfloat* kp = kv_tile_base + r * STRIDE + uint(R_KV) + lane * uint(EPT_ROPE);
                                    for (int j = 0; j < EPT_ROPE; ++j) dot += qr_reg[j] * float(kp[j]);
                                }
                            }
                            const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                            const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                            const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                            m_run = m_next; l_run = l_run * keep + w;
                            #pragma unroll
                            for (int v = 0; v < EPT_KV4; ++v) {
                                const int bj = v * 4;
                                acc[bj + 0] = acc[bj + 0] * keep + w * float(cv_reg[v][0]);
                                acc[bj + 1] = acc[bj + 1] * keep + w * float(cv_reg[v][1]);
                                acc[bj + 2] = acc[bj + 2] * keep + w * float(cv_reg[v][2]);
                                acc[bj + 3] = acc[bj + 3] * keep + w * float(cv_reg[v][3]);
                            }
                        } else {
                            float dot = 0.0f;
                            const threadgroup bfloat* cp = kv_tile_base + r * STRIDE + lane * uint(EPT_KV);
                            const threadgroup bfloat* kp = kv_tile_base + r * STRIDE + uint(R_KV) + lane * uint(EPT_ROPE);
                            for (int j = 0; j < EPT_KV; ++j) dot += qa_reg[j] * float(cp[j]);
                            for (int j = 0; j < EPT_ROPE; ++j) dot += qr_reg[j] * float(kp[j]);
                            const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                            const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                            const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                            m_run = m_next; l_run = l_run * keep + w;
                            for (int j = 0; j < EPT_KV; ++j) acc[j] = acc[j] * keep + w * float(cp[j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (int(h) < num_heads) {
            if (lane == 0u) { m_out[part_idx] = m_run; l_out[part_idx] = l_run; }
            device float* dst = acc_out + part_idx * uint(R_KV) + lane * uint(EPT_KV);
            for (int j = 0; j < EPT_KV; ++j) dst[j] = acc[j];
        }
        )metal");

    static const auto splitk_kernel = vf::metal_kernel(
        "vf_ernie55_mla_sparse_splitk",
        indexer_detail::paged_inputs("page", 6,
            {"q_abs", "q_rope", "selected_ids", "positions", "params", "scale"}, kMaxSplitPages),
        {"m_out", "l_out", "acc_out"},
        R"metal(
        constexpr int EPT_KV = R_KV / 32, EPT_ROPE = ROPE_DIM / 32, STRIDE = R_KV + ROPE_DIM;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y, sp = threadgroup_position_in_grid.z;
        const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint h = hg * 8u + sg;
        const int seq = params[0], num_heads = params[1], batch_rows = params[2];
        const int batch_start = params[3], m_sel = params[4], topk_w = params[5], n_sp = params[6];
        if (int(t) >= seq || int(sp) >= n_sp) return;
        const int pos = positions[t], batch_end = batch_start + batch_rows;
        const float sm_scale = scale[0];
        const size_t part_idx = (size_t(t) * uint(num_heads) + h) * uint(n_sp) + sp, row_ids_base = size_t(t) * uint(m_sel);
        auto bsearch = [&](int target) -> int {
            int l = 0, r = topk_w;
            while (l < r) {
                const int mid = (l + r) >> 1, v = selected_ids[row_ids_base + uint(mid)];
                if (v >= 0 && v < target) l = mid + 1; else r = mid;
            }
            return l;
        };
        const int lo0 = (topk_w > 0 && topk_w <= m_sel) ? bsearch(batch_start) : 0;
        const int hi0 = (topk_w > 0 && topk_w <= m_sel) ? bsearch(batch_end) : m_sel;
        const int cnt0 = hi0 - lo0;
        const int near_lo = (topk_w > 0 && topk_w <= m_sel && pos >= batch_start && (pos - (m_sel - topk_w)) < batch_end) ? topk_w : m_sel;
        const int total_cand = cnt0 + (m_sel - near_lo);
        const int c_begin = int(sp) * 256, c_end = min(c_begin + 256, total_cand);

        float qa_reg[EPT_KV], qr_reg[EPT_ROPE], acc[EPT_KV], m_run = -INFINITY, l_run = 0.0f;
        if (int(h) < num_heads) {
            for (int j = 0; j < EPT_KV; ++j) acc[j] = 0.0f;
            if (c_begin < c_end) {
                const device T* qap = q_abs + (size_t(t) * uint(num_heads) + h) * uint(R_KV) + lane * uint(EPT_KV);
                const device T* qrp = q_rope + (size_t(t) * uint(num_heads) + h) * uint(ROPE_DIM) + lane * uint(EPT_ROPE);
                for (int j = 0; j < EPT_KV; ++j) qa_reg[j] = float(qap[j]);
                for (int j = 0; j < EPT_ROPE; ++j) qr_reg[j] = float(qrp[j]);
            }
        }
        if (c_begin < c_end) {
            const device bfloat* pp[14] = { page0, page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11, page12, page13 };
            threadgroup bfloat kv_tile[8][STRIDE];
            threadgroup int slot_loc[8]; threadgroup uchar slot_ok[8];
            for (int base = c_begin; base < c_end; base += 8) {
                if (tid < 8u) {
                    const int c = base + int(tid); int loc = -1; uchar ok = 0u;
                    if (c < c_end) {
                        const int gid = selected_ids[row_ids_base + uint((c < cnt0) ? (lo0 + c) : (near_lo + c - cnt0))];
                        if (gid >= batch_start && gid < batch_end && gid <= pos) { loc = gid - batch_start; ok = 1u; }
                    }
                    slot_loc[tid] = loc; slot_ok[tid] = ok;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bool any_ok = false;
                for (int r = 0; r < 8; ++r) if (slot_ok[r]) { any_ok = true; break; }
                if (!any_ok) { threadgroup_barrier(mem_flags::mem_threadgroup); continue; }
                for (int idx = int(tid); idx < 8 * STRIDE; idx += 256) {
                    const int r = idx / STRIDE;
                    if (!slot_ok[r]) continue;
                    const int d = idx % STRIDE, rb = slot_loc[r];
                    kv_tile[r][d] = pp[rb / PAGE_ROWS][size_t(rb % PAGE_ROWS) * uint(STRIDE) + uint(d)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int(h) < num_heads) {
                    for (int r = 0; r < 8; ++r) {
                        if (!slot_ok[r]) continue;
                        float dot = 0.0f;
                        const threadgroup bfloat* cp = &kv_tile[r][lane * uint(EPT_KV)];
                        const threadgroup bfloat* kp = &kv_tile[r][uint(R_KV) + lane * uint(EPT_ROPE)];
                        for (int j = 0; j < EPT_KV; ++j) dot += qa_reg[j] * float(cp[j]);
                        for (int j = 0; j < EPT_ROPE; ++j) dot += qr_reg[j] * float(kp[j]);
                        const float score = simd_sum(dot) * sm_scale, m_next = max(m_run, score);
                        const float keep = isfinite(m_next) ? exp(m_run - m_next) : 0.0f;
                        const float w = isfinite(m_next) ? exp(score - m_next) : 0.0f;
                        m_run = m_next; l_run = l_run * keep + w;
                        for (int j = 0; j < EPT_KV; ++j) acc[j] = acc[j] * keep + w * float(cp[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (int(h) < num_heads) {
            if (lane == 0u) { m_out[part_idx] = m_run; l_out[part_idx] = l_run; }
            device float* dst = acc_out + part_idx * uint(R_KV) + lane * uint(EPT_KV);
            for (int j = 0; j < EPT_KV; ++j) dst[j] = acc[j];
        }
        )metal");

    static const auto reduce_kernel = vf::metal_kernel(
        "vf_ernie55_mla_splitk_concat_reduce", {"sink", "m_all", "l_all", "acc_all", "params"}, {"out"},
        R"metal(
        constexpr int EPT_KV = R_KV / 32;
        const uint t = threadgroup_position_in_grid.x, hg = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, h = hg * 8u + sg;
        if (int(t) >= params[0] || int(h) >= params[1]) return;
        const size_t si = size_t(t) * uint(params[1]) + h;
        float m_run = sink[h], l_run = 1.0f, acc[EPT_KV];
        for (int j = 0; j < EPT_KV; ++j) acc[j] = 0.0f;
        for (int s = 0; s < params[2]; ++s) {
            const size_t pi = si * uint(params[2]) + uint(s);
            const float ls = l_all[pi];
            if (ls > 0.0f) {
                const float ms = m_all[pi], m_next = max(m_run, ms);
                const float keep = exp(m_run - m_next), take = exp(ms - m_next);
                m_run = m_next; l_run = l_run * keep + ls * take;
                const device float* ap = acc_all + pi * uint(R_KV) + lane * uint(EPT_KV);
                for (int j = 0; j < EPT_KV; ++j) acc[j] = acc[j] * keep + ap[j] * take;
            }
        }
        device T* op = out + si * uint(R_KV) + lane * uint(EPT_KV);
        const float inv_l = 1.0f / l_run;
        for (int j = 0; j < EPT_KV; ++j) op[j] = static_cast<T>(acc[j] * inv_l);
        )metal");

    Array qa_c = mx::contiguous(q_abs), qr_c = mx::contiguous(q_rope), sel_c = mx::contiguous(selected_ids);
    const float svals[8] = {sm_scale, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array scale_arr = make_float32_array(svals, {8});
    Array state = mx::contiguous(sink_f32);
    Array qa_group = qa_c;
    std::vector<Array> m_parts, l_parts, a_parts;
    std::vector<Array> reduce_inputs;
    std::optional<Array> prev_state;
    int pending = 0;
    for (size_t p0 = 0; p0 < pages.size(); p0 += kMaxSplitPages) {
        const size_t p_end = std::min(pages.size(), p0 + kMaxSplitPages);
        const int b_start = static_cast<int>(p0) * page_rows;
        int b_rows = 0;
        std::vector<Array> bp;
        bp.reserve(p_end - p0);
        for (size_t p = p0; p < p_end; ++p) {
            const int need_rows = std::max(0, std::min(max_vis - static_cast<int>(p) * page_rows, page_rows));
            if (pages[p]->capacity_rows < need_rows ||
                pages[p]->rows.ndim() != 2 || pages[p]->rows.shape(0) < need_rows ||
                pages[p]->rows.shape(1) != (r_kv + rope_dim)) {
                throw std::invalid_argument("run_mla_sparse_splitk_decode page row capacity is shorter than max_vis");
            }
            b_rows += need_rows;
            bp.push_back(pages[p]->rows);
        }
        const int32_t pvals[8] = {seq, num_heads, b_rows, b_start, m_sel, topk_w, splits_per_batch, 0};
        auto args = indexer_detail::bind_pages(
            {qa_group, qr_c, sel_c, positions, make_int32_array(pvals, {8}), scale_arr}, bp, kMaxSplitPages);
        bool use_vec = ernie55_vec_decode_enabled() &&
                       mx::default_device() == mx::Device::gpu &&
                       seq > 0 && num_heads > 0 &&
                       r_kv > 0 && (r_kv % 32) == 0 &&
                       rope_dim > 0 && (rope_dim % 32) == 0 &&
                       !bp.empty();
        const bool use_fast = use_vec && decode_fast_enabled();
        bool use_vec8 = use_fast;
        if (use_vec) {
            for (const Array& p : bp) {
                if (!indexer_detail::is_bf16_vec4_aligned_2d(p, r_kv + rope_dim)) {
                    use_vec = false;
                    use_vec8 = false;
                    break;
                }
                if (use_vec8 && !is_bf16_vec8_aligned_2d(p, r_kv + rope_dim)) {
                    use_vec8 = false;
                }
            }
        }
        auto res = use_vec
            ? splitk_vec_kernel(
                  args, {{seq, num_heads, splits_per_batch}, {seq, num_heads, splits_per_batch},
                         {seq, num_heads, splits_per_batch, r_kv}},
                  {mx::float32, mx::float32, mx::float32}, {seq * 256, head_groups, splits_per_batch}, {256, 1, 1},
                  {{"T", q_abs.dtype()}, {"R_KV", r_kv}, {"ROPE_DIM", rope_dim}, {"PAGE_ROWS", page_rows},
                   {"FAST", use_fast}, {"VEC8", use_vec8}},
                  std::nullopt, false, {})
            : splitk_kernel(
                  args, {{seq, num_heads, splits_per_batch}, {seq, num_heads, splits_per_batch},
                         {seq, num_heads, splits_per_batch, r_kv}},
                  {mx::float32, mx::float32, mx::float32}, {seq * 256, head_groups, splits_per_batch}, {256, 1, 1},
                  {{"T", q_abs.dtype()}, {"R_KV", r_kv}, {"ROPE_DIM", rope_dim}, {"PAGE_ROWS", page_rows}},
                  std::nullopt, false, {});
        if (use_vec && !decode_attn_dispatch_counters_paused()) {
            ++mla_sparse_vec_dispatches;
            if (use_vec8) ++mla_sparse_vec8_dispatches;
        }
        if (chain) {
            if (pending == 0) {
                reduce_inputs = {state, state};  // The reducer fills the params slot.
                reduce_inputs.reserve(2 + 3 * kMlaSplitkReduceBatches);
            }
            for (Array& partial : res) reduce_inputs.push_back(std::move(partial));
            ++pending;
            const bool last = p_end == pages.size();
            if (pending == batches_per_reduce || last) {
                state = reduce_mla_splitk_batches(std::move(reduce_inputs), seq, num_heads, r_kv,
                    splits_per_batch, pending, last ? q_abs.dtype() : mx::float32,
                    p0 / kMaxSplitPages + 1 == static_cast<size_t>(pending), last);
                if (pipe_groups) {
                    // Submit the current group before waiting for the preceding
                    // command buffer to release its partials.
                    auto wait_state = std::exchange(prev_state, state);
                    vf::async_eval(state);
                    if (wait_state.has_value()) {
                        mx::eval(*wait_state);
                        ++mla_splitk_pipe_fences;
                    }
                    if (last) {
                        mx::eval(state);
                        ++mla_splitk_pipe_fences;
                        return state;
                    }
                } else if (last) {
                    return state;
                }
                // Keep the lazy groups in producer and reducer order.
                qa_group = mx::depends({qa_c}, {state})[0];
                pending = 0;
            }
        } else {
            m_parts.push_back(std::move(res[0]));
            l_parts.push_back(std::move(res[1]));
            a_parts.push_back(std::move(res[2]));
        }
    }
    Array m_all = m_parts.size() == 1 ? m_parts[0] : mx::concatenate(m_parts, 2);
    Array l_all = l_parts.size() == 1 ? l_parts[0] : mx::concatenate(l_parts, 2);
    Array a_all = a_parts.size() == 1 ? a_parts[0] : mx::concatenate(a_parts, 2);
    if (m_out_debug) *m_out_debug = m_all;
    if (l_out_debug) *l_out_debug = l_all;
    if (acc_out_debug) *acc_out_debug = a_all;
    const int32_t rvals[3] = {seq, num_heads, m_all.shape(2)};
    return reduce_kernel({state, m_all, l_all, a_all, make_int32_array(rvals, {3})},
                         {{seq, num_heads, r_kv}}, {q_abs.dtype()}, {seq * 256, head_groups, 1}, {256, 1, 1},
                         {{"T", q_abs.dtype()}, {"R_KV", r_kv}}, std::nullopt, false, {})[0];
}

}  // namespace detail

// Select top-K older indices in [0, max(0, pos+1-window)) and append unique recent window
// [max(0, pos+1-window), pos] without duplicates. Returns [T, <= topk + window] int32
// padded with -1 for shorter queries.
inline Array select_mla_dsa_indices(const Ernie55AttnConfig& cfg,
                                    const Array& iq,
                                    const Array& u,
                                    const PagedBf16Pool& index_k_pool,
                                    const std::vector<int>& query_positions,
                                    bool exact_lanes = true) {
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
    std::vector<int32_t> q_pos_i32(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        const int p = query_positions[static_cast<size_t>(i)];
        const int old_cnt = std::max(0, p + 1 - cfg.mla_sliding_window);
        old_counts[static_cast<size_t>(i)] = old_cnt;
        q_pos_i32[static_cast<size_t>(i)] = p;
        max_old = std::max(max_old, old_cnt);
        max_pos = std::max(max_pos, p);
    }
    if (max_old > index_k_pool.length()) {
        throw std::out_of_range("MLA-DSA indexer query exceeds index_k_pool length");
    }

    const int topk = cfg.index_topk;
    const int win = cfg.mla_sliding_window;
    const int topk_w = std::min(topk, max_old);
    const int near_w = std::min(win, max_pos + 1);
    if (max_old <= 0) {
        std::vector<int32_t> near_buf(static_cast<size_t>(seq) * static_cast<size_t>(near_w), -1);
        for (int i = 0; i < seq; ++i) {
            const int p = q_pos_i32[static_cast<size_t>(i)];
            for (int j = 0; j <= p; ++j) {
                near_buf[static_cast<size_t>(i) * static_cast<size_t>(near_w) +
                         static_cast<size_t>(j)] = j;
            }
        }
        return detail::make_int32_array(near_buf.data(), {seq, near_w});
    }

    // Bound per-tile uint32 key buffer to <= 51.2 MiB at 200K and <= 256 MiB at 1M.
    const int q_tile = (max_old > 100000) ? 64 : 128;
    const int page_rows = index_k_pool.page_rows();
    const int chunk_stride = indexer_detail::kIndexerMaxPages * page_rows;

    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    const bool pipeline_tiles = seq > q_tile && ernie55_indexer_pipe_enabled() && on_gpu;
    std::vector<Array> tile_outs;
    std::optional<Array> prev_tile;
    auto schedule_tile = [&](const Array& cur) {
        if (seq <= q_tile || !on_gpu) return;
        vf::async_eval(cur);
        if (pipeline_tiles) {
            if (prev_tile) {
                mx::eval(*prev_tile);
                ++indexer_detail::indexer_pipe_lag_evals;
            }
            prev_tile = cur;
        }
    };
    for (int q0 = 0; q0 < seq; q0 += q_tile) {
        const int qn = std::min(q_tile, seq - q0);
        Array iq_sub = (q0 == 0 && qn == seq)
                           ? iq
                           : mx::slice(iq, {q0, 0, 0}, {q0 + qn, cfg.index_n_heads, cfg.index_head_dim});
        Array u_sub = (q0 == 0 && qn == seq)
                          ? u
                          : mx::slice(u, {q0, 0}, {q0 + qn, cfg.index_n_heads});
        int tile_max_old = 0;
        for (int i = 0; i < qn; ++i) {
            tile_max_old = std::max(tile_max_old, old_counts[static_cast<size_t>(q0 + i)]);
        }
        Array old_arr = detail::make_int32_array(old_counts.data() + q0, {qn});
        Array pos_arr = detail::make_int32_array(q_pos_i32.data() + q0, {qn});

        if (tile_max_old <= 0) {
            std::vector<Array> dummy{mx::full({qn, 1}, uint32_t{0xFFFFFFFFu}, mx::uint32)};
            tile_outs.push_back(indexer_detail::radix_select_chunks(
                dummy, old_arr, pos_arr, 1, topk, topk_w, near_w));
            schedule_tile(tile_outs.back());
            continue;
        }

        const bool use_exact_nax =
            ernie55_indexer_nax_enabled() && on_gpu && mx::metal::is_nax_available() &&
            iq_sub.dtype() == mx::bfloat16 && u_sub.dtype() == mx::float32 &&
            cfg.index_head_dim == 128 && cfg.index_n_heads > 0 &&
            (cfg.index_n_heads % 8) == 0 && cfg.index_n_heads <= 64 &&
            topk > 0 && topk <= 2048;

        const size_t total_pages = index_k_pool.page_count();
        if (use_exact_nax) {
            Array iq_c = is_known_row_contiguous(iq_sub) ? iq_sub : mx::contiguous(iq_sub);
            Array u_c = is_known_row_contiguous(u_sub) ? u_sub : mx::contiguous(u_sub);
            Array iq_hm = mx::contiguous(mx::transpose(iq_c, {1, 0, 2}));
            Array u_hm = mx::contiguous(mx::transpose(u_c, {1, 0}));
            std::vector<std::vector<Array>> chunk_pages_list;
            std::vector<int> chunk_rows_list;
            std::vector<int> chunk_bases_list;
            std::vector<Array> score_u16_chunks;
            std::optional<Array> global_hist;
            std::optional<Array> k_stats;
            for (size_t p0 = 0; p0 < total_pages; p0 += indexer_detail::kIndexerMaxPages) {
                int batch_rows = 0;
                std::vector<Array> batch_pages;
                const size_t p_end = std::min(total_pages, p0 + indexer_detail::kIndexerMaxPages);
                for (size_t p = p0; p < p_end; ++p) {
                    const int valid = index_k_pool.page_valid_rows(p, tile_max_old);
                    if (valid <= 0) break;
                    batch_rows += valid;
                    batch_pages.push_back(index_k_pool.page_ptr(p)->rows);
                }
                if (batch_rows <= 0) break;
                const int batch_base = static_cast<int>(p0) * page_rows;
                auto [sc_u16, gh, ks] = indexer_detail::score_pages_exact_nax_key16_hist(
                    iq_hm, u_hm, batch_pages, old_arr,
                    page_rows, batch_rows, batch_base);
                score_u16_chunks.push_back(std::move(sc_u16));
                if (!global_hist) {
                    global_hist = std::move(gh);
                    k_stats = std::move(ks);
                } else {
                    global_hist = mx::add(*global_hist, gh);
                    Array k_max = mx::maximum(mx::slice(*k_stats, {0}, {1}), mx::slice(ks, {0}, {1}));
                    Array k_lossy = mx::bitwise_or(mx::slice(*k_stats, {1}, {2}), mx::slice(ks, {1}, {2}));
                    k_stats = mx::concatenate({k_max, k_lossy}, 0);
                }
                chunk_pages_list.push_back(std::move(batch_pages));
                chunk_rows_list.push_back(batch_rows);
                chunk_bases_list.push_back(batch_base);
            }
            tile_outs.push_back(indexer_detail::select_exact_nax_chunks(
                iq_c, u_c, chunk_pages_list, chunk_rows_list, chunk_bases_list,
                score_u16_chunks, *global_hist, *k_stats, old_arr, pos_arr,
                page_rows, chunk_stride, topk, topk_w, near_w));
            schedule_tile(tile_outs.back());
            continue;
        }

        std::vector<Array> key_chunks;
        for (size_t p0 = 0; p0 < total_pages; p0 += indexer_detail::kIndexerMaxPages) {
            int batch_rows = 0;
            std::vector<Array> batch_pages;
            const size_t p_end = std::min(total_pages, p0 + indexer_detail::kIndexerMaxPages);
            for (size_t p = p0; p < p_end; ++p) {
                const int valid = index_k_pool.page_valid_rows(p, tile_max_old);
                if (valid <= 0) break;
                batch_rows += valid;
                batch_pages.push_back(index_k_pool.page_ptr(p)->rows);
            }
            if (batch_rows <= 0) break;
            const int batch_base = static_cast<int>(p0) * page_rows;
            key_chunks.push_back(indexer_detail::score_pages_nax_or_simd(
                iq_sub, u_sub, batch_pages, old_arr,
                page_rows, batch_rows, batch_base, !exact_lanes && ernie55_indexer_nax_enabled()));
        }

        tile_outs.push_back(indexer_detail::radix_select_chunks(
            key_chunks, old_arr, pos_arr, chunk_stride, topk, topk_w, near_w));
        schedule_tile(tile_outs.back());
    }
    if (prev_tile) {
        mx::eval(*prev_tile);
        prev_tile.reset();
    }
    return tile_outs.size() == 1 ? tile_outs[0] : mx::concatenate(tile_outs, 0);
}

inline Array mla_dsa_latent_attn_from_proj(const Ernie55AttnConfig& cfg,
                                           const Ernie55MlaDsaWeights& w,
                                           Ernie55MlaDsaState& state,
                                           const Array& latent_rows,
                                           const Array& ik_had,
                                           const Array& q_abs,
                                           const Array& q_rope_rot,
                                           const Array* iq_had_all,
                                           const Array* u_all,
                                           int start_pos,
                                           bool exact_lanes) {
    const int seq = q_abs.shape(0);
    if (seq == 0) {
        return mx::zeros({0, cfg.mla_num_attention_heads, cfg.mla_kv_lora_rank}, mx::bfloat16);
    }
    if (start_pos != state.total_tokens) {
        throw std::logic_error("MLA-DSA start_pos must match state.total_tokens");
    }
    if (start_pos + seq > cfg.max_position_embeddings) {
        throw std::length_error("MLA-DSA sequence exceeds max_position_embeddings");
    }

    state.latent_pool.append(latent_rows);
    state.index_k_pool.append(ik_had);
    state.total_tokens = start_pos + seq;

    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(
        cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim));
    Array sink_f32 = w.softmax_offset_f32();
    const int page_rows = state.latent_pool.page_rows();

    auto run_seg = [&](int s0, int s1, bool dense_bypass) -> Array {
        const int seg_len = s1 - s0;
        Array qa_s = (s0 == 0 && s1 == seq)
                         ? q_abs
                         : mx::slice(q_abs, {s0, 0, 0}, {s1, cfg.mla_num_attention_heads, cfg.mla_kv_lora_rank});
        Array qr_s = (s0 == 0 && s1 == seq)
                         ? q_rope_rot
                         : mx::slice(q_rope_rot, {s0, 0, 0}, {s1, cfg.mla_num_attention_heads, cfg.mla_qk_rope_head_dim});
        std::vector<int> seg_pos(static_cast<size_t>(seg_len));
        for (int i = 0; i < seg_len; ++i) {
            seg_pos[static_cast<size_t>(i)] = start_pos + s0 + i;
        }
        Array selected = mx::zeros({1, 1}, mx::int32);
        if (!dense_bypass) {
            Array iq_s = (s0 == 0 && s1 == seq)
                             ? *iq_had_all
                             : mx::slice(*iq_had_all, {s0, 0, 0}, {s1, cfg.index_n_heads, cfg.index_head_dim});
            Array u_s = (s0 == 0 && s1 == seq)
                            ? *u_all
                            : mx::slice(*u_all, {s0, 0}, {s1, cfg.index_n_heads});
            selected = select_mla_dsa_indices(cfg, iq_s, u_s, state.index_k_pool, seg_pos, exact_lanes);
        }

        if (!exact_lanes && mx::metal::is_nax_available() && seg_len >= 16 &&
            cfg.mla_kv_lora_rank == 512 && cfg.mla_qk_rope_head_dim == 64 &&
            qa_s.dtype() == mx::bfloat16 && qr_s.dtype() == mx::bfloat16) {
            return mla_prefill_attention(
                qa_s, qr_s, sink_f32, state.latent_pool, selected,
                start_pos + s0, sm_scale, dense_bypass);
        }

        Array pos_arr = detail::make_int32_array(seg_pos.data(), {seg_len});
        const int max_vis = start_pos + s1;
        std::vector<const PagedBf16Page*> pages;
        for (size_t p = 0; p < state.latent_pool.page_count(); ++p) {
            if (state.latent_pool.page_valid_rows(p, max_vis) <= 0) break;
            pages.push_back(state.latent_pool.page_ptr(p));
        }

        const int max_old_seg = std::max(0, max_vis - cfg.mla_sliding_window);
        const int topk_w = dense_bypass ? 0 : std::min(cfg.index_topk, max_old_seg);
        if (!dense_bypass && (exact_lanes || seg_len <= 16) && selected.shape(1) > 128) {
            return detail::run_mla_sparse_splitk_decode(
                qa_s, qr_s, sink_f32, selected, pos_arr, pages, page_rows, max_vis,
                topk_w, cfg.mla_kv_lora_rank, cfg.mla_qk_rope_head_dim, sm_scale);
        }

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
                qa_s, qr_s, sink_f32, selected, pos_arr, pages, p0, b_rows, b_start,
                cfg.mla_kv_lora_rank, cfg.mla_qk_rope_head_dim, sm_scale,
                dense_bypass, first_b, last_b,
                m_run ? &*m_run : nullptr, l_run ? &*l_run : nullptr,
                acc_run ? &*acc_run : nullptr, m_next, l_next, acc_next, topk_w);
            if (last_b) {
                o_lat = std::move(res);
            } else {
                m_run = std::move(m_next);
                l_run = std::move(l_next);
                acc_run = std::move(acc_next);
            }
        }
        return o_lat;
    };

    const int bypass_limit = cfg.mla_max_selected();
    if (start_pos < bypass_limit && start_pos + seq > bypass_limit) {
        const int split = bypass_limit - start_pos;
        return mx::concatenate({run_seg(0, split, true), run_seg(split, seq, false)}, 0);
    }
    return run_seg(0, seq, start_pos + seq <= bypass_limit);
}

// Set VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS=0 to keep the stock transpose and
// row_exact_matmul path for multi-row (R in 2..32) FP32 w_uk / w_uv_t absorption.
inline bool mla_absorb_rows_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS");
    return !(env && std::string_view(env) == "0");
}

// Set VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS_LANES=0 to fall back to concatenate + mla_absorb_uv_rows.
inline bool mla_absorb_rows_lanes_enabled() {
    if (!mla_absorb_rows_enabled()) return false;
    const char* env = std::getenv("VESPERFORGE_ERNIE55_MLA_ABSORB_ROWS_LANES");
    return !(env && std::string_view(env) == "0");
}

inline std::atomic<uint64_t>& mla_absorb_rows_uk_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t>& mla_absorb_rows_uv_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t>& mla_absorb_rows_uv_lanes_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t mla_absorb_rows_uk_dispatch_count() {
    return mla_absorb_rows_uk_dispatch_counter().load(std::memory_order_relaxed);
}

inline uint64_t mla_absorb_rows_uv_dispatch_count() {
    return mla_absorb_rows_uv_dispatch_counter().load(std::memory_order_relaxed);
}

inline uint64_t mla_absorb_rows_uv_lanes_dispatch_count() {
    return mla_absorb_rows_uv_lanes_dispatch_counter().load(std::memory_order_relaxed);
}

inline uint64_t mla_absorb_rows_dispatch_count() {
    return mla_absorb_rows_uk_dispatch_count() + mla_absorb_rows_uv_dispatch_count() +
        mla_absorb_rows_uv_lanes_dispatch_count();
}

inline bool& mla_absorb_rows_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

struct PauseMlaAbsorbRowsDispatchCounter {
    bool saved = mla_absorb_rows_dispatch_counter_paused();
    PauseMlaAbsorbRowsDispatchCounter() noexcept {
        mla_absorb_rows_dispatch_counter_paused() = true;
    }
    ~PauseMlaAbsorbRowsDispatchCounter() noexcept {
        mla_absorb_rows_dispatch_counter_paused() = saved;
    }
};

namespace mla_absorb_detail {

inline constexpr int kMinRows = 2;
inline constexpr int kMaxRows = 32;
inline constexpr int kMaxTileRows = 8;

inline Array launch(const Array& x, const Array& w, int k_dim, int n_dim) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mla_absorb_rows", {"x", "w"}, {"out"}, R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint r_base = threadgroup_position_in_grid.z * uint(RT);
        const uint r_total = uint(x_shape[0]);
        const uint H = uint(x_shape[1]);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_lane = lane & 3u;
        const uint k_lane = lane >> 2u;
        const uint n4 = threadgroup_position_in_grid.x * 8u + sg * 4u + n_lane;
        const device packed_float4* wp =
            (const device packed_float4*)(w + size_t(h) * size_t(K_DIM) * size_t(N_DIM)) + n4;
        const size_t x_s0 = size_t(x_strides[0]);
        const size_t x_s1 = size_t(x_strides[1]);
        const device bfloat* xh = x + size_t(h) * x_s1;
        float4 acc[RT];
        for (uint r = 0; r < uint(RT); ++r) {
            acc[r] = float4(0.0f);
        }
        for (uint step = 0; step < uint(K_STEPS); ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            const device packed_float4* wk = wp + kb * uint(N4);
            for (uint dk = 0; dk < 4u; ++dk) {
                const float4 wv = float4(wk[dk * uint(N4)]);
                const uint k = kb + dk;
                for (uint r = 0; r < uint(RT); ++r) {
                    const uint row = r_base + r;
                    if (!HAS_TAIL || row < r_total) {
                        const float xv = float(xh[size_t(row) * x_s0 + size_t(k)]);
                        acc[r] = metal::fma(wv, float4(xv), acc[r]);
                    }
                }
            }
        }
        for (uint r = 0; r < uint(RT); ++r) {
            const uint row = r_base + r;
            if (!HAS_TAIL || row < r_total) {
                float4 v = acc[r];
                v += simd_shuffle_down(v, 16);
                v += simd_shuffle_down(v, 8);
                v += simd_shuffle_down(v, 4);
                if (k_lane == 0u) {
                    const size_t obase = (size_t(row) * size_t(H) + size_t(h)) * size_t(N_DIM) +
                        size_t(n4) * 4ul;
                    *(device bfloat4*)(out + obase) = bfloat4(v);
                }
            }
        }
        )metal",
        "", false);

    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int rt = rows <= kMaxTileRows ? rows : kMaxTileRows;
    const int r_blocks = (rows + rt - 1) / rt;
    const bool has_tail = (rows % rt) != 0;
    const int grid_x = ((n_dim / 4) / 8) * 64;
    std::vector<int64_t> x_st;
    const bool direct_x = partial_rope_synthesize_strides(x, x_st, 0) &&
        x_st.size() == 3 && x_st[0] >= 0 && x_st[1] >= 0 && x_st[2] == 1;
    const Array xc = direct_x ? x : mx::contiguous(x);
    const Array wc = (w.is_available() && w.flags().row_contiguous) ? w : mx::contiguous(w);
    return kernel(
        {xc, wc}, {{rows, heads, n_dim}}, {mx::bfloat16},
        {grid_x, heads, r_blocks}, {64, 1, 1},
        {{"RT", rt},
         {"HAS_TAIL", has_tail},
         {"K_DIM", k_dim},
         {"N_DIM", n_dim},
         {"K_STEPS", k_dim / 32},
         {"N4", n_dim / 4}},
        std::nullopt, false, {})[0];
}

inline bool qualified(bool is_uv, int rows) {
    if (rows < kMinRows || rows > kMaxRows) {
        return false;
    }
    const int rt = rows <= kMaxTileRows ? rows : kMaxTileRows;
    const bool has_tail = (rows % rt) != 0;
    const size_t slot_idx = has_tail ? 7u : static_cast<size_t>(rt - kMinRows);
    static thread_local std::array<std::array<std::optional<bool>, 8>, 2> cache{};
    auto& slot = cache[is_uv ? 1 : 0][slot_idx];
    if (slot.has_value()) {
        return *slot;
    }
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        const PauseMlaAbsorbRowsDispatchCounter pause_probe;
        constexpr int probe_heads = 8;
        const int probe_rows = has_tail ? 11 : rt;
        const int k = is_uv ? 512 : 192;
        const int n = is_uv ? 256 : 512;
        const uint32_t seed = 0x65353561u + static_cast<uint32_t>(is_uv ? 32 : 0) +
            static_cast<uint32_t>(slot_idx);
        Array x = mx::astype(
            mx::random::normal({probe_rows, probe_heads, k}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(seed)),
            mx::bfloat16);
        Array w = mx::random::normal({probe_heads, k, n}, mx::float32, 0.0f, 0.125f,
                                     mx::random::key(seed + 100u));
        Array x_h = mx::transpose(mx::astype(x, mx::float32), {1, 0, 2});
        Array ref = mx::astype(
            mx::transpose(mx::squeeze(mx::matmul(mx::expand_dims(x_h, -2),
                                                 mx::expand_dims(w, -3)),
                                      -2),
                          {1, 0, 2}),
            mx::bfloat16);
        Array got = launch(x, w, k, n);
        Array ref_c = mx::contiguous(ref);
        Array got_c = mx::contiguous(got);
        mx::eval(ref_c, got_c);
        mx::synchronize(stream);
        ok = ref_c.shape() == got_c.shape() && ref_c.nbytes() == got_c.nbytes() &&
            std::memcmp(ref_c.data<uint8_t>(), got_c.data<uint8_t>(), ref_c.nbytes()) == 0;
    } catch (...) {
        ok = false;
    }
    slot = ok;
    return ok;
}

inline Array launch_uv_lanes(const std::vector<Array>& xs, const Array& w) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mla_absorb_uv_rows_lanes",
        {"x0", "x1", "x2", "x3", "w", "lane_meta"},
        {"out"},
        R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint r_base = threadgroup_position_in_grid.z * uint(RT);
        const uint r_total = uint(lane_meta[12]);
        const uint H = uint(lane_meta[13]);
        const uint e0 = uint(lane_meta[0]);
        const uint e1 = uint(lane_meta[1]);
        const uint e2 = uint(lane_meta[2]);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_lane = lane & 3u;
        const uint k_lane = lane >> 2u;
        const uint n4 = threadgroup_position_in_grid.x * 8u + sg * 4u + n_lane;
        const device packed_float4* wp =
            (const device packed_float4*)(w + size_t(h) * size_t(K_DIM) * size_t(N_DIM)) + n4;

        const device bfloat* xr[RT];
        float4 acc[RT];
        for (uint r = 0; r < uint(RT); ++r) {
            acc[r] = float4(0.0f);
            const uint row = r_base + r;
            if (!HAS_TAIL || row < r_total) {
                if (row < e0) {
                    xr[r] = x0 + size_t(row) * size_t(lane_meta[4]) + size_t(h) * size_t(lane_meta[8]);
                } else if (row < e1) {
                    xr[r] = x1 + size_t(row - e0) * size_t(lane_meta[5]) + size_t(h) * size_t(lane_meta[9]);
                } else if (row < e2) {
                    xr[r] = x2 + size_t(row - e1) * size_t(lane_meta[6]) + size_t(h) * size_t(lane_meta[10]);
                } else {
                    xr[r] = x3 + size_t(row - e2) * size_t(lane_meta[7]) + size_t(h) * size_t(lane_meta[11]);
                }
            } else {
                xr[r] = x0;
            }
        }
        for (uint step = 0; step < uint(K_STEPS); ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            const device packed_float4* wk = wp + kb * uint(N4);
            for (uint dk = 0; dk < 4u; ++dk) {
                const float4 wv = float4(wk[dk * uint(N4)]);
                const uint k = kb + dk;
                for (uint r = 0; r < uint(RT); ++r) {
                    const uint row = r_base + r;
                    if (!HAS_TAIL || row < r_total) {
                        const float xv = float(xr[r][size_t(k)]);
                        acc[r] = metal::fma(wv, float4(xv), acc[r]);
                    }
                }
            }
        }
        for (uint r = 0; r < uint(RT); ++r) {
            const uint row = r_base + r;
            if (!HAS_TAIL || row < r_total) {
                float4 v = acc[r];
                v += simd_shuffle_down(v, 16);
                v += simd_shuffle_down(v, 8);
                v += simd_shuffle_down(v, 4);
                if (k_lane == 0u) {
                    const size_t obase = (size_t(row) * size_t(H) + size_t(h)) * size_t(N_DIM) +
                        size_t(n4) * 4ul;
                    *(device bfloat4*)(out + obase) = bfloat4(v);
                }
            }
        }
        )metal",
        "", false);

    const int width = static_cast<int>(xs.size());
    const int heads = xs[0].shape(1);
    int total_rows = 0;
    int32_t meta[16] = {};
    std::array<Array, 4> xcs = {Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    for (int i = 0; i < width; ++i) {
        total_rows += xs[static_cast<size_t>(i)].shape(0);
        meta[i] = static_cast<int32_t>(total_rows);
        std::vector<int64_t> x_st;
        const bool direct_x = partial_rope_synthesize_strides(xs[static_cast<size_t>(i)], x_st, 0) &&
            x_st.size() == 3 &&
            x_st[0] >= 0 && x_st[0] <= INT32_MAX &&
            x_st[1] >= 0 && x_st[1] <= INT32_MAX &&
            x_st[2] == 1;
        xcs[static_cast<size_t>(i)] = direct_x ? xs[static_cast<size_t>(i)] : mx::contiguous(xs[static_cast<size_t>(i)]);
        meta[4 + i] = direct_x ? static_cast<int32_t>(x_st[0]) : static_cast<int32_t>(heads * 512);
        meta[8 + i] = direct_x ? static_cast<int32_t>(x_st[1]) : 512;
    }
    for (int i = width; i < 4; ++i) {
        meta[i] = static_cast<int32_t>(total_rows);
        xcs[static_cast<size_t>(i)] = xcs[0];
        meta[4 + i] = meta[4];
        meta[8 + i] = meta[8];
    }
    meta[12] = static_cast<int32_t>(total_rows);
    meta[13] = static_cast<int32_t>(heads);
    meta[14] = static_cast<int32_t>(width);
    meta[15] = 0;

    const int rt = total_rows <= kMaxTileRows ? total_rows : kMaxTileRows;
    const int r_blocks = (total_rows + rt - 1) / rt;
    const bool has_tail = (total_rows % rt) != 0;
    const int grid_x = ((256 / 4) / 8) * 64;
    const Array wc = (w.is_available() && w.flags().row_contiguous) ? w : mx::contiguous(w);
    return kernel(
        {xcs[0], xcs[1], xcs[2], xcs[3], wc, detail::make_int32_array(meta, {16})},
        {{total_rows, heads, 256}}, {mx::bfloat16},
        {grid_x, heads, r_blocks}, {64, 1, 1},
        {{"RT", rt},
         {"HAS_TAIL", has_tail},
         {"K_DIM", 512},
         {"N_DIM", 256},
         {"K_STEPS", 512 / 32},
         {"N4", 256 / 4}},
        std::nullopt, false, {})[0];
}

inline bool qualified_uv_lanes(int total_rows) {
    if (total_rows < kMinRows || total_rows > kMaxRows) {
        return false;
    }
    const int rt = total_rows <= kMaxTileRows ? total_rows : kMaxTileRows;
    const bool has_tail = (total_rows % rt) != 0;
    const size_t slot_idx = has_tail ? 7u : static_cast<size_t>(rt - kMinRows);
    static thread_local std::array<std::optional<bool>, 8> cache{};
    auto& slot = cache[slot_idx];
    if (slot.has_value()) {
        return *slot;
    }
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        const PauseMlaAbsorbRowsDispatchCounter pause_probe;
        constexpr int probe_heads = 8;
        const int probe_rows = has_tail ? 11 : rt;
        const int r0 = probe_rows / 2;
        const int r1 = probe_rows - r0;
        const uint32_t seed = 0x653535b1u + static_cast<uint32_t>(slot_idx);
        Array x0 = mx::astype(
            mx::random::normal({r0, probe_heads, 512}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(seed)),
            mx::bfloat16);
        Array x1 = mx::astype(
            mx::random::normal({r1, probe_heads, 512}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(seed + 17u)),
            mx::bfloat16);
        Array w = mx::random::normal({probe_heads, 512, 256}, mx::float32, 0.0f, 0.125f,
                                     mx::random::key(seed + 100u));
        Array x_cat = mx::concatenate({x0, x1}, 0);
        Array x_h = mx::transpose(mx::astype(x_cat, mx::float32), {1, 0, 2});
        Array ref = mx::astype(
            mx::transpose(mx::squeeze(mx::matmul(mx::expand_dims(x_h, -2),
                                                 mx::expand_dims(w, -3)),
                                      -2),
                          {1, 0, 2}),
            mx::bfloat16);
        Array got = launch_uv_lanes({x0, x1}, w);
        Array ref_c = mx::contiguous(ref);
        Array got_c = mx::contiguous(got);
        mx::eval(ref_c, got_c);
        mx::synchronize(stream);
        ok = ref_c.shape() == got_c.shape() && ref_c.nbytes() == got_c.nbytes() &&
            std::memcmp(ref_c.data<uint8_t>(), got_c.data<uint8_t>(), ref_c.nbytes()) == 0;
    } catch (...) {
        ok = false;
    }
    slot = ok;
    return ok;
}

inline bool qualified_uv_head_major_lanes() {
    static thread_local std::optional<bool> cached;
    if (cached.has_value()) {
        return *cached;
    }
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        constexpr int probe_heads = 64;
        constexpr int r0 = 32;
        constexpr int r1 = 64;
        constexpr uint32_t seed = 0x653536a7u;
        Array x0 = mx::astype(
            mx::random::normal({r0, probe_heads, 512}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(seed)),
            mx::bfloat16);
        Array x1 = mx::astype(
            mx::random::normal({r1, probe_heads, 512}, mx::float32, 0.0f, 0.5f,
                               mx::random::key(seed + 17u)),
            mx::bfloat16);
        Array w_bf = mx::astype(
            mx::random::normal({probe_heads, 512, 256}, mx::float32, 0.0f, 0.125f,
                               mx::random::key(seed + 100u)),
            mx::bfloat16);
        Array x_cat = mx::concatenate({x0, x1}, 0);
        Array ref = mx::matmul(mx::transpose(x_cat, {1, 0, 2}), w_bf);
        Array y0 = mx::matmul(mx::transpose(x0, {1, 0, 2}), w_bf);
        Array y1 = mx::matmul(mx::transpose(x1, {1, 0, 2}), w_bf);
        Array got = mx::concatenate({y0, y1}, 1);
        Array ref_c = mx::contiguous(ref);
        Array got_c = mx::contiguous(got);
        mx::eval(ref_c, got_c);
        mx::synchronize(stream);
        ok = ref_c.shape() == got_c.shape() && ref_c.nbytes() == got_c.nbytes() &&
             std::memcmp(ref_c.data<uint8_t>(), got_c.data<uint8_t>(), ref_c.nbytes()) == 0;
    } catch (...) {
        ok = false;
    }
    cached = ok;
    return ok;
}

}  // namespace mla_absorb_detail

// Multi-row (R in 2..32) single-read FP32 MLA key absorption with direct BF16 I/O:
// x [R, H, 192] bf16 @ w_uk [H, 192, 512] fp32 -> [R, H, 512] bf16 at 0-ULP parity.
inline std::optional<Array> mla_absorb_uk_rows(const Array& x, const Array& w) {
    if (!mla_absorb_rows_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::float32 ||
        x.ndim() != 3 || w.ndim() != 3 ||
        x.shape(0) < mla_absorb_detail::kMinRows || x.shape(0) > mla_absorb_detail::kMaxRows ||
        x.shape(1) < 1 || x.shape(1) != w.shape(0) ||
        x.shape(2) != 192 || w.shape(1) != 192 || w.shape(2) != 512) {
        return std::nullopt;
    }
    if (!mla_absorb_detail::qualified(false, x.shape(0))) {
        return std::nullopt;
    }
    Array out = mla_absorb_detail::launch(x, w, 192, 512);
    if (!mla_absorb_rows_dispatch_counter_paused()) {
        mla_absorb_rows_uk_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

// Multi-row (R in 2..32) single-read FP32 MLA value unembedding with direct BF16 I/O:
// x [R, H, 512] bf16 @ w_uv_t [H, 512, 256] fp32 -> [R, H, 256] bf16 at 0-ULP parity.
inline std::optional<Array> mla_absorb_uv_rows(const Array& x, const Array& w) {
    if (!mla_absorb_rows_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::float32 ||
        x.ndim() != 3 || w.ndim() != 3 ||
        x.shape(0) < mla_absorb_detail::kMinRows || x.shape(0) > mla_absorb_detail::kMaxRows ||
        x.shape(1) < 1 || x.shape(1) != w.shape(0) ||
        x.shape(2) != 512 || w.shape(1) != 512 || w.shape(2) != 256) {
        return std::nullopt;
    }
    if (!mla_absorb_detail::qualified(true, x.shape(0))) {
        return std::nullopt;
    }
    Array out = mla_absorb_detail::launch(x, w, 512, 256);
    if (!mla_absorb_rows_dispatch_counter_paused()) {
        mla_absorb_rows_uv_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

// Multi-lane (W in 2..4, total R in 2..32) single-read FP32 MLA value unembedding:
// reads lane_lats directly without concatenate at 0-ULP parity.
inline std::optional<Array> mla_absorb_uv_rows_lanes(const std::vector<Array>& lane_lats,
                                                     const Array& w) {
    const int width = static_cast<int>(lane_lats.size());
    if (width < 2 || width > 4 ||
        !mla_absorb_rows_lanes_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        w.dtype() != mx::float32 || w.ndim() != 3 ||
        w.shape(0) < 1 || w.shape(1) != 512 || w.shape(2) != 256) {
        return std::nullopt;
    }
    const int heads = w.shape(0);
    int total_rows = 0;
    for (int i = 0; i < width; ++i) {
        const Array& x = lane_lats[static_cast<size_t>(i)];
        if (x.dtype() != mx::bfloat16 || x.ndim() != 3 ||
            x.shape(0) < 1 || x.shape(1) != heads || x.shape(2) != 512) {
            return std::nullopt;
        }
        total_rows += x.shape(0);
    }
    if (total_rows < mla_absorb_detail::kMinRows || total_rows > mla_absorb_detail::kMaxRows) {
        return std::nullopt;
    }
    if (!mla_absorb_detail::qualified_uv_lanes(total_rows)) {
        return std::nullopt;
    }
    Array out = mla_absorb_detail::launch_uv_lanes(lane_lats, w);
    if (!mla_absorb_rows_dispatch_counter_paused()) {
        mla_absorb_rows_uv_lanes_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

inline Array mla_absorb_matmul(const Array& inp, const Array& proj, bool exact_lanes) {
    if (!exact_lanes && inp.shape(0) >= 16) {
        Array x_h = mx::transpose(
            inp.dtype() == mx::bfloat16 ? inp : mx::astype(inp, mx::bfloat16), {1, 0, 2});
        Array w_bf = proj.dtype() == mx::bfloat16 ? proj : mx::astype(proj, mx::bfloat16);
        return mx::transpose(mx::matmul(x_h, w_bf), {1, 0, 2});
    }
    if (exact_lanes) {
        if (auto fast = mla_absorb_uk_rows(inp, proj)) {
            return std::move(*fast);
        }
        if (auto fast = mla_absorb_uv_rows(inp, proj)) {
            return std::move(*fast);
        }
    }
    Array x_h = mx::transpose(mx::astype(inp, mx::float32), {1, 0, 2});
    return mx::astype(mx::transpose(row_exact_matmul(x_h, proj, exact_lanes), {1, 0, 2}),
                      mx::bfloat16);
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
    Array gated = gate_sigmoid_bf16_mul(o_flat, gate_logits);
    return ernie55_linear(gated, w.o_proj, exact_lanes, mx::bfloat16);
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
    bool any_sparse = false;
    const int bypass_limit = cfg.mla_max_selected();
    for (int lane = 0; lane < width; ++lane) {
        if (start_positions[lane] + row_counts[lane] > bypass_limit) {
            any_sparse = true;
            break;
        }
    }
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    auto [q_a, ik_raw_all, kv_a_all] = ernie55_project_mla_qkv_ik(x_bf16, w, cfg, exact_lanes);
    Array qr = rms_norm(q_a, w.q_a_layernorm, cfg.rms_norm_eps, mx::bfloat16);
    const int q_head_dim = cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim;
    const int q_b_width = cfg.mla_num_attention_heads * q_head_dim;
    auto [q_b, iq_raw_flat] = ernie55_project_mla_qb_idx(qr, w, q_b_width, any_sparse, exact_lanes);
    Array q_heads = mx::reshape(q_b, {rows, cfg.mla_num_attention_heads, q_head_dim});
    Array q_nope = mx::slice(q_heads, {0, 0, 0},
                             {rows, cfg.mla_num_attention_heads, cfg.mla_qk_nope_head_dim});
    Array q_rope_raw = mx::slice(q_heads, {0, 0, cfg.mla_qk_nope_head_dim},
                                 {rows, cfg.mla_num_attention_heads, q_head_dim});
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.mla_qk_rope_head_dim, cfg.mla_rope_theta);
    Array q_rope_rot = apply_partial_rope_positions(
        q_rope_raw, plain_freqs, positions, 0, cfg.mla_qk_rope_head_dim, true, false);

    // Hoist lane-independent KV, indexer, W_uk, and W_uv_t projections out of the lane loop.
    const Array idx_freqs = detail::plain_inv_freqs_gpu(cfg.index_rope_dim, cfg.mla_rope_theta);
    Array latent_all = mla_kv_latent_prep(
        kv_a_all, w.kv_a_layernorm, plain_freqs, positions,
        cfg.mla_kv_lora_rank, cfg.mla_qk_rope_head_dim, cfg.rms_norm_eps);

    Array ik_had_all = indexer_k_ln_rope_hadamard(
        ik_raw_all, w.indexer_k_norm_weight, w.indexer_k_norm_bias, idx_freqs, positions,
        cfg.index_rope_dim, cfg.index_layer_norm_eps);

    auto [w_uk, w_uv_t] = w.decompose_kv_b(cfg);
    Array q_abs_all = mla_absorb_matmul(q_nope, w_uk, exact_lanes);

    std::optional<Array> iq_had_all;
    std::optional<Array> u_all;
    if (any_sparse) {
        Array iq_raw_all = mx::reshape(*iq_raw_flat, {rows, cfg.index_n_heads, cfg.index_head_dim});
        iq_had_all = indexer_q_rope_hadamard(iq_raw_all, idx_freqs, positions, cfg.index_rope_dim);
        const float iw_scale = 1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim * cfg.index_n_heads));
        u_all = ernie55_linear(x_bf16, w.indexer_weights_proj, exact_lanes, mx::float32) *
                Array(iw_scale, mx::float32);
    }

    std::vector<Array> lane_lats;
    lane_lats.reserve(static_cast<size_t>(width));
    int begin = 0;
    for (int lane = 0; lane < width; ++lane) {
        const int end = begin + row_counts[lane];
        const bool full = (begin == 0 && end == rows);
        Array lat_l = full ? latent_all : mx::slice(latent_all, {begin, 0}, {end, cfg.mla_latent_stride()});
        Array ik_l = full ? ik_had_all : mx::slice(ik_had_all, {begin, 0}, {end, cfg.index_head_dim});
        Array qa_l = full ? q_abs_all : mx::slice(q_abs_all, {begin, 0, 0}, {end, cfg.mla_num_attention_heads, cfg.mla_kv_lora_rank});
        Array qrr_l = full ? q_rope_rot : mx::slice(q_rope_rot, {begin, 0, 0}, {end, cfg.mla_num_attention_heads, cfg.mla_qk_rope_head_dim});
        std::optional<Array> iq_l;
        std::optional<Array> u_l;
        if (any_sparse) {
            iq_l = full ? *iq_had_all : mx::slice(*iq_had_all, {begin, 0, 0}, {end, cfg.index_n_heads, cfg.index_head_dim});
            u_l = full ? *u_all : mx::slice(*u_all, {begin, 0}, {end, cfg.index_n_heads});
        }
        lane_lats.push_back(mla_dsa_latent_attn_from_proj(
            cfg, w, *states[static_cast<size_t>(lane)], lat_l, ik_l, qa_l, qrr_l,
            iq_l ? &*iq_l : nullptr, u_l ? &*u_l : nullptr,
            start_positions[static_cast<size_t>(lane)], exact_lanes));
        begin = end;
    }
    Array o_mixed(0.0f);
    bool mixed_done = false;
    if (!exact_lanes &&
        vha_lanes_enabled() &&
        ernie55_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        w_uv_t.ndim() == 3 &&
        w_uv_t.shape(0) == 64 &&
        w_uv_t.shape(1) == 512 &&
        w_uv_t.shape(2) == 256 &&
        w.vha_postmix_U.ndim() == 2 &&
        w.vha_postmix_V.ndim() == 2 &&
        w.vha_postmix_U.shape(0) == 64 &&
        w.vha_postmix_V.shape(0) == 64) {
        if (lane_lats.size() == 1 &&
            lane_lats[0].ndim() == 3 &&
            lane_lats[0].shape(0) >= 16 &&
            lane_lats[0].shape(1) == 64 &&
            lane_lats[0].shape(2) == 512) {
            Array w_uv_bf = w_uv_t.dtype() == mx::bfloat16
                ? w_uv_t
                : mx::astype(w_uv_t, mx::bfloat16);
            Array lat_bf = lane_lats[0].dtype() == mx::bfloat16
                ? lane_lats[0]
                : mx::astype(lane_lats[0], mx::bfloat16);
            Array y_h = mx::matmul(mx::transpose(lat_bf, {1, 0, 2}), w_uv_bf);
            o_mixed = apply_vha_coalesced_opt_rope(
                y_h, w.vha_postmix_U, w.vha_postmix_V,
                nullptr, nullptr, 0, 0, true, true, /*head_major=*/true);
            mixed_done = true;
        } else if (lane_lats.size() >= 2 && lane_lats.size() <= 4) {
            bool all_ready = true;
            for (const Array& lat : lane_lats) {
                if (lat.ndim() != 3 || lat.shape(0) < 32 ||
                    lat.shape(1) != 64 || lat.shape(2) != 512) {
                    all_ready = false;
                    break;
                }
            }
            if (all_ready && mla_absorb_detail::qualified_uv_head_major_lanes()) {
                Array w_uv_bf = w_uv_t.dtype() == mx::bfloat16
                    ? w_uv_t
                    : mx::astype(w_uv_t, mx::bfloat16);
                std::vector<Array> lane_hm;
                lane_hm.reserve(lane_lats.size());
                for (const Array& lat : lane_lats) {
                    Array lat_bf = lat.dtype() == mx::bfloat16
                        ? lat
                        : mx::astype(lat, mx::bfloat16);
                    lane_hm.push_back(mx::matmul(mx::transpose(lat_bf, {1, 0, 2}), w_uv_bf));
                }
                o_mixed = apply_vha_coalesced_opt_rope_lanes(
                    lane_hm, w.vha_postmix_U, w.vha_postmix_V,
                    nullptr, nullptr, 0, 0, true, true, /*head_major=*/true);
                mixed_done = true;
            }
        }
    }
    if (!mixed_done) {
        Array o_exp(0.0f);
        if (exact_lanes && lane_lats.size() >= 2 && lane_lats.size() <= 4) {
            if (auto fast = mla_absorb_uv_rows_lanes(lane_lats, w_uv_t)) {
                o_exp = std::move(*fast);
            } else {
                Array o_lat_all = mx::concatenate(lane_lats, 0);
                o_exp = mla_absorb_matmul(o_lat_all, w_uv_t, exact_lanes);
            }
        } else {
            Array o_lat_all = lane_lats.size() == 1 ? lane_lats[0] : mx::concatenate(lane_lats, 0);
            o_exp = mla_absorb_matmul(o_lat_all, w_uv_t, exact_lanes);
        }
        o_mixed = apply_vha_coalesced_opt_rope(o_exp, w.vha_postmix_U, w.vha_postmix_V);
    }
    return mla_dsa_output_from_mixed(cfg, w, o_mixed, qr, exact_lanes);
}

inline Array mla_dsa_forward(const Ernie55AttnConfig& cfg,
                             const Ernie55MlaDsaWeights& w,
                             Ernie55MlaDsaState& state,
                             const Array& x,
                             int start_pos,
                             bool exact_lanes = true) {
    if (x.shape(0) == 0) return mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
    const std::vector<Ernie55MlaDsaState*> states{&state};
    const int sp[1] = {start_pos};
    const int rc[1] = {x.shape(0)};
    return mla_dsa_forward_cohort(cfg, w, states, x, sp, rc, exact_lanes);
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

// Prewarm HCA global/SWA and MLA sparse decode vec PSOs without polluting dispatch counters.
// All probe tensors keep numel >= 8 to satisfy Metal device buffer alignment guards.
inline void prewarm_ernie55_decode_attn(const Ernie55AttnConfig& cfg = Ernie55AttnConfig::production()) {
    if (mx::default_device() != mx::Device::gpu || !ernie55_vec_decode_enabled()) {
        return;
    }
    const detail::PauseDecodeAttnDispatchCounters pause_counters;
    constexpr int pw_seq = 8;
    constexpr int pw_rows = 8;
    const int hca_heads = cfg.num_attention_heads;
    const int hca_dim = cfg.head_dim;
    const int mla_heads = cfg.mla_num_attention_heads;
    const int r_kv = cfg.mla_kv_lora_rank;
    const int rope_dim = cfg.mla_qk_rope_head_dim;

    if (hca_heads > 0 && hca_dim > 0 && (hca_dim % 32) == 0) {
        Array q_hca = mx::zeros({pw_seq, hca_heads, hca_dim}, mx::bfloat16);
        Array sink_hca = mx::zeros({std::max(8, hca_heads)}, mx::float32);
        const int32_t pos_v[pw_seq] = {256, 256, 256, 256, 256, 256, 256, 256};
        const int32_t lq_v[pw_seq] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t lpo_v[8] = {0, 1, 1, 1, 1, 1, 1, 1};
        const int32_t swa_meta_v[8] = {1, 0, 1, 0, 1, 0, 1, 0};
        Array pos = detail::make_int32_array(pos_v, {pw_seq});
        Array lq = detail::make_int32_array(lq_v, {pw_seq});
        Array lpo = detail::make_int32_array(lpo_v, {8});
        Array swa_meta = detail::make_int32_array(swa_meta_v, {4, 2});
        Array page0 = mx::zeros({pw_rows, hca_dim}, mx::bfloat16);
        Array swa0 = mx::zeros({pw_rows, hca_dim}, mx::bfloat16);
        mx::eval({q_hca, sink_hca, page0, swa0});

        Array m0(0.0f), l0(0.0f);
        Array a0 = detail::run_hca_global_splitk(
            q_hca, sink_hca, pos, lq, lpo, {page0}, pw_rows, cfg.compress_ratio, hca_dim, 1, 0, pw_rows,
            nullptr, nullptr, nullptr, m0, l0);
        Array m0_sq = mx::squeeze(m0, 2);
        Array l0_sq = mx::squeeze(l0, 2);
        Array a0_sq = mx::squeeze(a0, 2);
        Array m1(0.0f), l1(0.0f);
        Array a1 = detail::run_hca_global_splitk(
            q_hca, sink_hca, pos, lq, lpo, {page0}, pw_rows, cfg.compress_ratio, hca_dim, 1, 0, pw_rows,
            &m0_sq, &l0_sq, &a0_sq, m1, l1);
        Array o_swa = detail::run_hca_swa_merge(
            q_hca, sink_hca, pos, lq, swa_meta, {swa0},
            cfg.sliding_window, pw_rows, hca_dim, 1, &m1, &l1, &a1);
        mx::eval({o_swa});
    }

    if (mla_heads > 0 && r_kv > 0 && (r_kv % 32) == 0 && rope_dim > 0 && (rope_dim % 32) == 0) {
        Array qa = mx::zeros({pw_seq, mla_heads, r_kv}, mx::bfloat16);
        Array qr = mx::zeros({pw_seq, mla_heads, rope_dim}, mx::bfloat16);
        Array sink_mla = mx::zeros({std::max(8, mla_heads)}, mx::float32);
        const int32_t pos_v[pw_seq] = {7, 7, 7, 7, 7, 7, 7, 7};
        Array pos = detail::make_int32_array(pos_v, {pw_seq});
        Array sel = mx::zeros({pw_seq, 8}, mx::int32);
        PagedBf16Page pg(pw_rows, r_kv + rope_dim);
        pg.rows = mx::zeros({pw_rows, r_kv + rope_dim}, mx::bfloat16);
        mx::eval({qa, qr, sink_mla, sel, pg.rows});
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(
            cfg.mla_qk_nope_head_dim + cfg.mla_qk_rope_head_dim));
        Array o_mla = detail::run_mla_sparse_splitk_decode(
            qa, qr, sink_mla, sel, pos, {&pg}, cfg.mla_page_rows, pw_rows, 4, r_kv, rope_dim, sm_scale);
        mx::eval({o_mla});
    }
}

}  // namespace vf::ernie55
