#pragma once

// Parameterized Ling-3.2 (Bailing V3) configuration, 4096-row paged 576-dim
// latent MLA KV pool (lossless BF16 and three-plane Q8_0), KDA recurrent and
// short-conv state, and zero-snapshot rs_replay rollback structures.

#include "metal_kernel.hpp"
#include "row_contiguous.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::bailing {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kDefaultKvPageRows = 4096;
inline constexpr int kQ8BlockSize = 32;
inline constexpr int kKdaChunkSize = 16;
inline constexpr int kAbsorbPrefillThreshold = 2048;

enum class LatentKvMode : uint8_t {
    bf16 = 0,
    q8_0 = 1,
};

struct BailingV3Config {
    int vocab_size = 157184;
    int hidden_size = 2560;
    int num_hidden_layers = 42;
    int num_nextn_layers = 1;
    int layer_group_size = 6;
    int first_k_dense_replace = 2;
    int num_heads = 32;
    int head_dim = 128;
    int dense_inter_size = 6144;
    int moe_inter_size = 768;
    int num_experts = 512;
    int top_k = 8;
    int n_group = 8;
    int topk_group = 4;
    float routed_scaling_factor = 2.5f;
    int num_shared_experts = 1;

    // Optional Q-LoRA rank: nullopt for air, 1536 for flash.
    std::optional<int> q_lora_rank = std::nullopt;
    int kv_lora_rank = 512;
    int qk_nope_dim = 128;
    int qk_rope_dim = 64;
    int v_head_dim = 128;

    int short_conv_kernel_size = 4;
    float kda_lower_bound = -5.0f;
    int kda_chunk_size = kKdaChunkSize;
    float rms_norm_eps = 1e-6f;

    float rope_theta = 6000000.0f;
    int max_position_embeddings = 1048576;
    int original_max_position_embeddings = 262144;
    float yarn_factor = 4.0f;
    float yarn_mscale = 1.0f;
    float yarn_mscale_all_dim = 0.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    std::array<int, 3> mrope_section = {8, 12, 12};

    int kv_page_rows = kDefaultKvPageRows;
    int absorb_prefill_threshold = kAbsorbPrefillThreshold;

    // Independent per-layer SwiGLU limits (0.0f disables clipping).
    std::vector<float> routed_swiglu_limits;
    std::vector<float> shared_swiglu_limits;

    int total_layers() const { return num_hidden_layers + num_nextn_layers; }
    int latent_dim() const { return kv_lora_rank + qk_rope_dim; }
    int qk_head_dim() const { return qk_nope_dim + qk_rope_dim; }
    int kda_proj_dim() const { return num_heads * head_dim; }
    int conv_history_len() const { return short_conv_kernel_size - 1; }

    bool is_mla_layer(int layer) const {
        if (layer == num_hidden_layers && num_nextn_layers > 0) {
            return true;
        }
        return ((layer + 1) % layer_group_size) == 0;
    }

    bool is_kda_layer(int layer) const {
        return layer >= 0 && layer < num_hidden_layers && !is_mla_layer(layer);
    }

    bool is_moe_layer(int layer) const {
        return layer >= first_k_dense_replace;
    }

    float routed_swiglu_limit(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(routed_swiglu_limits.size())) {
            return 0.0f;
        }
        return routed_swiglu_limits[static_cast<size_t>(layer)];
    }

    float shared_swiglu_limit(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(shared_swiglu_limits.size())) {
            return 0.0f;
        }
        return shared_swiglu_limits[static_cast<size_t>(layer)];
    }

    int mla_slot(int layer) const {
        if (!is_mla_layer(layer)) {
            return -1;
        }
        int slot = 0;
        for (int i = 0; i < layer; ++i) {
            if (is_mla_layer(i)) {
                ++slot;
            }
        }
        return slot;
    }

    int kda_slot(int layer) const {
        if (!is_kda_layer(layer)) {
            return -1;
        }
        int slot = 0;
        for (int i = 0; i < layer; ++i) {
            if (is_kda_layer(i)) {
                ++slot;
            }
        }
        return slot;
    }

    int num_mla_slots() const {
        int count = 0;
        for (int i = 0; i < total_layers(); ++i) {
            if (is_mla_layer(i)) {
                ++count;
            }
        }
        return count;
    }

    int num_kda_slots() const {
        int count = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (is_kda_layer(i)) {
                ++count;
            }
        }
        return count;
    }

    static BailingV3Config ling32_air() {
        BailingV3Config c;
        c.vocab_size = 157184;
        c.hidden_size = 2560;
        c.num_hidden_layers = 42;
        c.num_nextn_layers = 1;
        c.layer_group_size = 6;
        c.first_k_dense_replace = 2;
        c.num_heads = 32;
        c.head_dim = 128;
        c.dense_inter_size = 6144;
        c.moe_inter_size = 768;
        c.num_experts = 512;
        c.top_k = 8;
        c.n_group = 8;
        c.topk_group = 4;
        c.routed_scaling_factor = 2.5f;
        c.num_shared_experts = 1;
        c.q_lora_rank = std::nullopt;
        c.kv_lora_rank = 512;
        c.qk_nope_dim = 128;
        c.qk_rope_dim = 64;
        c.v_head_dim = 128;
        c.routed_swiglu_limits.assign(static_cast<size_t>(c.total_layers()), 0.0f);
        c.shared_swiglu_limits.assign(static_cast<size_t>(c.total_layers()), 0.0f);
        for (int l = 35; l <= 41; ++l) {
            c.routed_swiglu_limits[static_cast<size_t>(l)] = 4.0f;
        }
        for (int l = 34; l <= 39; ++l) {
            c.shared_swiglu_limits[static_cast<size_t>(l)] = 5.0f;
        }
        for (int l = 40; l <= 41; ++l) {
            c.shared_swiglu_limits[static_cast<size_t>(l)] = 7.0f;
        }
        return c;
    }

    static BailingV3Config ling32_flash() {
        BailingV3Config c = ling32_air();
        c.hidden_size = 4096;
        c.num_hidden_layers = 72;
        c.num_nextn_layers = 1;
        c.layer_group_size = 8;
        c.first_k_dense_replace = 4;
        c.num_heads = 64;
        c.dense_inter_size = 10240;
        c.moe_inter_size = 1280;
        c.q_lora_rank = 1536;
        c.routed_swiglu_limits.assign(static_cast<size_t>(c.total_layers()), 0.0f);
        c.shared_swiglu_limits.assign(static_cast<size_t>(c.total_layers()), 0.0f);
        for (int l = 64; l <= 71; ++l) {
            c.routed_swiglu_limits[static_cast<size_t>(l)] = 10.0f;
            c.shared_swiglu_limits[static_cast<size_t>(l)] = 10.0f;
        }
        return c;
    }

    static BailingV3Config mini_air() {
        BailingV3Config c;
        c.vocab_size = 256;
        c.hidden_size = 256;
        c.num_hidden_layers = 3;
        c.num_nextn_layers = 1;
        c.layer_group_size = 3;
        c.first_k_dense_replace = 1;
        c.num_heads = 4;
        c.head_dim = 32;
        c.dense_inter_size = 256;
        c.moe_inter_size = 128;
        c.num_experts = 16;
        c.top_k = 4;
        c.n_group = 4;
        c.topk_group = 2;
        c.routed_scaling_factor = 2.5f;
        c.num_shared_experts = 1;
        c.q_lora_rank = std::nullopt;
        c.kv_lora_rank = 64;
        c.qk_nope_dim = 32;
        c.qk_rope_dim = 16;
        c.v_head_dim = 32;
        c.mrope_section = {2, 3, 3};
        c.kv_page_rows = kDefaultKvPageRows;
        c.routed_swiglu_limits = {0.0f, 0.0f, 4.0f, 0.0f};
        c.shared_swiglu_limits = {0.0f, 5.0f, 7.0f, 0.0f};
        return c;
    }

    static BailingV3Config mini_flash() {
        BailingV3Config c = mini_air();
        c.hidden_size = 256;
        c.num_hidden_layers = 4;
        c.num_nextn_layers = 1;
        c.layer_group_size = 4;
        c.first_k_dense_replace = 1;
        c.q_lora_rank = 96;
        c.routed_swiglu_limits = {0.0f, 0.0f, 10.0f, 10.0f, 0.0f};
        c.shared_swiglu_limits = {0.0f, 0.0f, 10.0f, 10.0f, 0.0f};
        return c;
    }

    void validate() const {
        if (vocab_size <= 0 || hidden_size <= 0 || num_hidden_layers <= 0 ||
            num_nextn_layers < 0 || num_nextn_layers > 1) {
            throw std::invalid_argument("invalid BailingV3 base dimensions");
        }
        if (layer_group_size <= 0 || first_k_dense_replace < 0 ||
            first_k_dense_replace > num_hidden_layers) {
            throw std::invalid_argument("invalid BailingV3 layer topology");
        }
        if (num_heads <= 0 || head_dim <= 0 || kv_lora_rank <= 0 ||
            qk_nope_dim <= 0 || qk_rope_dim <= 0 || (qk_rope_dim % 2) != 0 ||
            v_head_dim <= 0 || (kv_lora_rank % kQ8BlockSize) != 0) {
            throw std::invalid_argument("invalid BailingV3 attention dimensions");
        }
        if (q_lora_rank.has_value() && *q_lora_rank <= 0) {
            throw std::invalid_argument("q_lora_rank must be positive when set");
        }
        if (num_experts <= 0 || top_k <= 0 || top_k > num_experts ||
            n_group <= 0 || (num_experts % n_group) != 0 ||
            topk_group <= 0 || topk_group > n_group ||
            (num_experts / n_group) < 2 ||
            top_k > topk_group * (num_experts / n_group)) {
            throw std::invalid_argument("invalid BailingV3 MoE routing geometry");
        }
        if (short_conv_kernel_size < 2 || kda_chunk_size <= 0 || kda_chunk_size > 16 ||
            kda_lower_bound >= 0.0f) {
            throw std::invalid_argument("invalid BailingV3 KDA parameters");
        }
        if (kv_page_rows <= 0 || max_position_embeddings <= 0) {
            throw std::invalid_argument("invalid BailingV3 KV paging configuration");
        }
    }
};

// Quantize [rows, kv_lora_rank] BF16/F32 latent c_kv into symmetric INT8 block=32
// values and BF16 scales, keeping k_pe lossless in BF16.
inline std::pair<Array, Array> quantize_latent_c_kv_q8(const Array& c_kv) {
    const int rows = c_kv.shape(0);
    const int dim = c_kv.shape(1);
    const int blocks = dim / kQ8BlockSize;
    Array f = mx::astype(mx::reshape(c_kv, {rows, blocks, kQ8BlockSize}), mx::float32);
    Array amax = mx::max(mx::abs(f), -1, true);
    Array scale = mx::maximum(amax / Array(127.0f), Array(1e-8f));
    Array q = mx::astype(mx::clip(mx::round(f / scale), Array(-127.0f), Array(127.0f)), mx::int8);
    return {mx::reshape(q, {rows, dim}),
            mx::astype(mx::reshape(scale, {rows, blocks}), mx::bfloat16)};
}

inline Array dequantize_latent_c_kv_q8(const Array& q8, const Array& scales) {
    const int rows = q8.shape(0);
    const int dim = q8.shape(1);
    const int blocks = dim / kQ8BlockSize;
    Array qf = mx::astype(mx::reshape(q8, {rows, blocks, kQ8BlockSize}), mx::float32);
    Array sf = mx::astype(mx::reshape(scales, {rows, blocks, 1}), mx::float32);
    return mx::astype(mx::reshape(qf * sf, {rows, dim}), mx::bfloat16);
}

// Set VESPERFORGE_BAILING_KV_PACK=0 to quantize and pack Q8_0 latent rows with stock MLX ops.
inline bool bailing_kv_pack_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_KV_PACK");
    return !(env && std::string_view(env) == "0");
}

// Set VESPERFORGE_BAILING_FUSED_PAGE_INIT=0 to initialize new latent KV pages with stock zeros + slice_update.
inline bool bailing_fused_page_init_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_FUSED_PAGE_INIT");
    return !(env && std::string_view(env) == "0");
}

inline std::atomic<uint64_t>& bailing_kv_pack_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_kv_pack_dispatch_count() {
    return bailing_kv_pack_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool& bailing_kv_pack_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

// Pauses the process-wide Q8_0 pack dispatch counter on this thread while a prewarm runs.
struct PauseKvPackDispatchCounter {
    bool saved = bailing_kv_pack_dispatch_counter_paused();
    PauseKvPackDispatchCounter() noexcept { bailing_kv_pack_dispatch_counter_paused() = true; }
    ~PauseKvPackDispatchCounter() noexcept { bailing_kv_pack_dispatch_counter_paused() = saved; }
};

// Quantize and pack [rows, rank] BF16 c_kv and [rows, rope] BF16 k_pe into
// [out_rows, q8_row_bytes] bytes, zeroing rows [rows, out_rows) when alloc_rows > rows.
// One simdgroup owns one 32-value block, so the scale needs no threadgroup memory.
// The active rows match quantize_latent_c_kv_q8 plus concatenation at 0 ULP.
inline Array pack_latent_kv_q8_kernel(const Array& c_kv, const Array& k_pe, int alloc_rows = -1) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_pack_latent_kv_q8", {"c_kv", "k_pe", "params"}, {"out"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const uint col = thread_position_in_grid.x;
        const uint block = col >> 5u;
        const size_t y = thread_position_in_grid.y;
        const uint rank = uint(params[0]);
        const uint rope = uint(params[1]);
        const uint blocks = uint(params[2]);
        const size_t row_bytes = size_t(params[3]);
        const size_t rows = size_t(params[4]);
        const size_t out_rows = size_t(params[5]);
        if (col >= rank) return;

        if (y >= rows) {
            const size_t tail_bytes = (out_rows - rows) * row_bytes;
            const size_t byte_off = ((y - rows) * size_t(rank) + size_t(col)) * 16u;
            if (byte_off >= tail_bytes) return;
            device uint8_t* tail_dst = out + rows * row_bytes + byte_off;
            if (byte_off + 16u <= tail_bytes && (reinterpret_cast<uintptr_t>(tail_dst) & 3u) == 0u) {
                *reinterpret_cast<device packed_uint4*>(tail_dst) = packed_uint4(0u, 0u, 0u, 0u);
            } else {
                const size_t n = min(size_t(16u), tail_bytes - byte_off);
                for (size_t b = 0u; b < n; ++b) {
                    tail_dst[b] = uint8_t(0u);
                }
            }
            return;
        }

        const size_t row = y;
        device uint8_t* dst = out + row * row_bytes;
        const float v = float(c_kv[row * rank + col]);
        const float peak = simd_any(isnan(v)) ? NAN : simd_max(metal::abs(v));
        float scale = peak / 127.0f;
        scale = isnan(scale) || scale > 1e-8f ? scale : 1e-8f;
        float q = rint(v / scale);
        q = isnan(q) || q > -127.0f ? q : -127.0f;
        q = isnan(q) || q < 127.0f ? q : 127.0f;
        dst[col] = as_type<uint8_t>(int8_t(q));
        if (lane == 0u) {
            reinterpret_cast<device bfloat16_t*>(dst + rank)[block] = bfloat16_t(scale);
        }
        if (col < rope) {
            reinterpret_cast<device bfloat16_t*>(dst + rank + blocks * 2u)[col] =
                k_pe[row * rope + col];
        }
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int rows = c_kv.shape(0);
    const int out_rows = alloc_rows > rows ? alloc_rows : rows;
    const int rank = c_kv.shape(1);
    const int rope = k_pe.shape(1);
    const int blocks = rank / kQ8BlockSize;
    const int row_bytes = rank + blocks * 2 + rope * 2;
    const size_t tail_bytes = static_cast<size_t>(out_rows - rows) * static_cast<size_t>(row_bytes);
    const size_t zero_stride = static_cast<size_t>(rank) * 16u;
    const int zero_slices = tail_bytes == 0u
        ? 0
        : static_cast<int>((tail_bytes + zero_stride - 1u) / zero_stride);
    const int grid_y = rows + zero_slices;
    const int tg_x = std::min(blocks * kQ8BlockSize, 256);
    const int tg_y = std::min(grid_y, std::max(1, 256 / tg_x));
    const std::array<int32_t, 8> params{rank, rope, blocks, row_bytes, rows, out_rows, 0, 0};
    const Array c = vf::is_known_row_contiguous(c_kv) ? c_kv : mx::contiguous(c_kv);
    const Array k = vf::is_known_row_contiguous(k_pe) ? k_pe : mx::contiguous(k_pe);
    if (!bailing_kv_pack_dispatch_counter_paused()) {
        bailing_kv_pack_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return kernel({c, k, Array(params.data(), {8}, mx::int32)}, {{out_rows, row_bytes}}, {mx::uint8},
                  {blocks * kQ8BlockSize, grid_y, 1}, {tg_x, tg_y, 1}, {},
                  std::nullopt, false, {})[0];
}

// Initialize a [alloc_rows, rank + rope] BF16 latent KV page in one GPU pass.
// Rows [0, take) copy c_kv and k_pe as raw uint16 bits, and rows [take, alloc_rows)
// are zeroed to 0x0000 to uphold the NAX zero-tail invariant.
inline Array init_latent_kv_bf16_page(const Array& c_kv, const Array& k_pe, int alloc_rows) {
    const int take = c_kv.shape(0);
    const int rank = c_kv.shape(1);
    const int rope = k_pe.shape(1);
    const int latent_dim = rank + rope;
    if (bailing_fused_page_init_enabled() && mx::default_device() == mx::Device::gpu &&
        c_kv.ndim() == 2 && k_pe.ndim() == 2 &&
        c_kv.dtype() == mx::bfloat16 && k_pe.dtype() == mx::bfloat16 &&
        k_pe.shape(0) == take && take > 0 && alloc_rows >= take &&
        rank > 0 && rope > 0 && c_kv.size() >= 8 && k_pe.size() >= 8) {
        static const auto kernel = vf::metal_kernel(
            "vf_bailing_init_latent_kv_bf16_page", {"c_kv", "k_pe", "params"}, {"out"}, R"metal(
            const uint2 p = thread_position_in_grid.xy;
            const uint col = p.x * 8u;
            const uint row = p.y;
            const uint take = uint(params[0]);
            const uint alloc_rows = uint(params[1]);
            const uint rank = uint(params[2]);
            const uint latent_dim = uint(params[3]);
            if (row >= alloc_rows || col >= latent_dim) return;

            device uint16_t* dst =
                reinterpret_cast<device uint16_t*>(out) + size_t(row) * size_t(latent_dim) + size_t(col);
            const bool full8 = (col + 8u <= latent_dim);
            if (row >= take) {
                if (full8) {
                    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(0u, 0u, 0u, 0u);
                } else {
                    for (uint i = 0u; col + i < latent_dim; ++i) {
                        dst[i] = uint16_t(0u);
                    }
                }
                return;
            }

            const device uint16_t* c_u16 = reinterpret_cast<const device uint16_t*>(c_kv);
            const device uint16_t* k_u16 = reinterpret_cast<const device uint16_t*>(k_pe);
            if (col + 8u <= rank) {
                const long s1 = c_kv_strides[1];
                const device uint16_t* src =
                    c_u16 + long(row) * c_kv_strides[0] + long(col) * s1;
                if (s1 == 1 && (reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
                    const ushort4 v0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src));
                    const ushort4 v1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src + 4u));
                    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                    *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                } else {
                    const ushort4 v0(src[0], src[s1], src[2 * s1], src[3 * s1]);
                    const ushort4 v1(src[4 * s1], src[5 * s1], src[6 * s1], src[7 * s1]);
                    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                    *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                }
            } else if (col >= rank && full8) {
                const uint k_col = col - rank;
                const long s1 = k_pe_strides[1];
                const device uint16_t* src =
                    k_u16 + long(row) * k_pe_strides[0] + long(k_col) * s1;
                if (s1 == 1 && (reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
                    const ushort4 v0 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src));
                    const ushort4 v1 = ushort4(*reinterpret_cast<const device packed_ushort4*>(src + 4u));
                    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                    *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                } else {
                    const ushort4 v0(src[0], src[s1], src[2 * s1], src[3 * s1]);
                    const ushort4 v1(src[4 * s1], src[5 * s1], src[6 * s1], src[7 * s1]);
                    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(v0);
                    *reinterpret_cast<device packed_ushort4*>(dst + 4u) = packed_ushort4(v1);
                }
            } else {
                const long c_row_off = long(row) * c_kv_strides[0];
                const long c_s1 = c_kv_strides[1];
                const long k_row_off = long(row) * k_pe_strides[0];
                const long k_s1 = k_pe_strides[1];
                for (uint i = 0u; i < 8u && col + i < latent_dim; ++i) {
                    const uint ci = col + i;
                    if (ci < rank) {
                        dst[i] = c_u16[c_row_off + long(ci) * c_s1];
                    } else {
                        dst[i] = k_u16[k_row_off + long(ci - rank) * k_s1];
                    }
                }
            }
            )metal",
            "", /*ensure_row_contiguous=*/false);
        const int columns = (latent_dim + 7) / 8;
        const int tg_x = std::min(columns, 128);
        const int tg_y = std::min(alloc_rows, std::max(1, 256 / tg_x));
        const std::array<int32_t, 8> meta{take, alloc_rows, rank, latent_dim, 0, 0, 0, 0};
        return kernel({c_kv, k_pe, Array(meta.data(), {8}, mx::int32)},
                      {{alloc_rows, latent_dim}}, {mx::bfloat16},
                      {columns, alloc_rows, 1}, {tg_x, tg_y, 1}, {},
                      std::nullopt, false, {})[0];
    }

    Array page = mx::zeros({alloc_rows, latent_dim}, mx::bfloat16);
    page = mx::slice_update(page, c_kv, {0, 0}, {take, rank});
    return mx::slice_update(page, k_pe, {0, rank}, {take, latent_dim});
}

// Pack BF16 latent rows into the Q8_0 page layout.
inline Array pack_latent_kv_q8(const Array& c_kv, const Array& k_pe) {
    if (bailing_kv_pack_enabled() && mx::default_device() == mx::Device::gpu &&
        c_kv.dtype() == mx::bfloat16 && k_pe.dtype() == mx::bfloat16 &&
        c_kv.size() >= 8 && k_pe.size() >= 8 && k_pe.shape(1) <= c_kv.shape(1)) {
        return pack_latent_kv_q8_kernel(c_kv, k_pe);
    }
    auto [q8, scales] = quantize_latent_c_kv_q8(c_kv);
    return mx::concatenate({mx::view(mx::contiguous(q8), mx::uint8),
                            mx::view(mx::contiguous(scales), mx::uint8),
                            mx::view(mx::contiguous(k_pe), mx::uint8)},
                           -1);
}

// Single page of the 4096-row paged 576-dim latent MLA KV pool.
struct LatentKvPage {
    // BF16 mode stores [page_rows, kv_lora_rank + qk_rope_dim] BF16.
    Array bf16_latent;
    // Q8_0 single-buffer mode packs each row as [c_kv_q8 (int8), scales (bf16), k_pe (bf16)] bytes.
    Array q8_packed;
    int capacity_rows = 0;

    static int q8_row_bytes(int kv_lora_rank, int qk_rope_dim) {
        return kv_lora_rank + (kv_lora_rank / kQ8BlockSize) * 2 + qk_rope_dim * 2;
    }

    LatentKvPage(int rows, int kv_lora_rank, int qk_rope_dim, LatentKvMode mode)
        : bf16_latent(mode == LatentKvMode::bf16
                          ? mx::zeros({rows, kv_lora_rank + qk_rope_dim}, mx::bfloat16)
                          : Array(0.0f)),
          q8_packed(mode == LatentKvMode::q8_0
                        ? mx::zeros({rows, q8_row_bytes(kv_lora_rank, qk_rope_dim)}, mx::uint8)
                        : Array(0.0f)),
          capacity_rows(rows) {}

    LatentKvPage(int rows, Array data, LatentKvMode mode)
        : bf16_latent(mode == LatentKvMode::bf16 ? std::move(data) : Array(0.0f)),
          q8_packed(mode == LatentKvMode::q8_0 ? std::move(data) : Array(0.0f)),
          capacity_rows(rows) {}
};

// Demand-paged latent MLA KV pool. Starts at 0 pages and appends fixed
// page_rows (default 4096) pages on demand without ever jumping to max_rows.
class PagedLatentKvPool {
public:
    PagedLatentKvPool() = default;
    PagedLatentKvPool(int kv_lora_rank, int qk_rope_dim, int page_rows, int max_rows,
                      LatentKvMode mode = LatentKvMode::bf16)
        : kv_lora_rank_(kv_lora_rank),
          qk_rope_dim_(qk_rope_dim),
          page_rows_(page_rows),
          max_rows_(max_rows),
          mode_(mode) {}

    LatentKvMode mode() const { return mode_; }
    int kv_lora_rank() const { return kv_lora_rank_; }
    int qk_rope_dim() const { return qk_rope_dim_; }
    int latent_dim() const { return kv_lora_rank_ + qk_rope_dim_; }
    int q8_row_bytes() const { return LatentKvPage::q8_row_bytes(kv_lora_rank_, qk_rope_dim_); }
    int raw_row_bytes() const {
        return mode_ == LatentKvMode::bf16 ? latent_dim() * 2 : q8_row_bytes();
    }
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
        const size_t cap = static_cast<size_t>(capacity_rows());
        if (mode_ == LatentKvMode::bf16) {
            return cap * static_cast<size_t>(latent_dim()) * 2u;
        }
        return cap * static_cast<size_t>(q8_row_bytes());
    }

    void ensure_capacity(int needed) {
        if (max_rows_ > 0 && needed > max_rows_) {
            throw std::length_error("latent KV append exceeds max_position_embeddings");
        }
        while (capacity_rows() < needed) {
            const int remaining = max_rows_ > 0 ? (max_rows_ - capacity_rows()) : page_rows_;
            const int alloc_rows = std::min(page_rows_, remaining);
            pages_.push_back(std::make_shared<LatentKvPage>(
                alloc_rows, kv_lora_rank_, qk_rope_dim_, mode_));
        }
    }

    void append(const Array& c_kv, const Array& k_pe) {
        const int count = c_kv.shape(0);
        if (count <= 0) {
            return;
        }
        const int end = length_ + count;
        if (max_rows_ > 0 && end > max_rows_) {
            throw std::length_error("latent KV append exceeds max_position_embeddings");
        }
        const bool fused_init = bailing_fused_page_init_enabled();
        if (!fused_init) {
            ensure_capacity(end);
        }

        Array c_bf16 = c_kv.dtype() == mx::bfloat16 ? c_kv : mx::astype(c_kv, mx::bfloat16);
        Array k_bf16 = k_pe.dtype() == mx::bfloat16 ? k_pe : mx::astype(k_pe, mx::bfloat16);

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
                Array c_part = (src_off == 0 && take == count)
                    ? c_bf16
                    : mx::slice(c_bf16, {src_off, 0}, {src_off + take, kv_lora_rank_});
                Array k_part = (src_off == 0 && take == count)
                    ? k_bf16
                    : mx::slice(k_bf16, {src_off, 0}, {src_off + take, qk_rope_dim_});

                std::shared_ptr<LatentKvPage> new_page;
                if (mode_ == LatentKvMode::bf16) {
                    new_page = std::make_shared<LatentKvPage>(
                        alloc_rows, init_latent_kv_bf16_page(c_part, k_part, alloc_rows), mode_);
                } else if (bailing_kv_pack_enabled() && mx::default_device() == mx::Device::gpu &&
                           c_part.dtype() == mx::bfloat16 && k_part.dtype() == mx::bfloat16 &&
                           c_part.size() >= 8 && k_part.size() >= 8 &&
                           qk_rope_dim_ <= kv_lora_rank_) {
                    new_page = std::make_shared<LatentKvPage>(
                        alloc_rows, pack_latent_kv_q8_kernel(c_part, k_part, alloc_rows), mode_);
                } else {
                    new_page = std::make_shared<LatentKvPage>(
                        alloc_rows, kv_lora_rank_, qk_rope_dim_, mode_);
                    new_page->q8_packed = mx::slice_update(
                        new_page->q8_packed, pack_latent_kv_q8(c_part, k_part),
                        {0, 0}, {take, q8_row_bytes()});
                }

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
            if (owner.use_count() > 1) owner = std::make_shared<LatentKvPage>(*owner);
            auto& page = *owner;
            const int take = std::min(count - src_off, page.capacity_rows - page_off);

            Array c_part = mx::slice(c_bf16, {src_off, 0}, {src_off + take, kv_lora_rank_});
            Array k_part = mx::slice(k_bf16, {src_off, 0}, {src_off + take, qk_rope_dim_});

            if (mode_ == LatentKvMode::bf16) {
                // Write both planes straight into the page without a joined copy.
                page.bf16_latent = mx::slice_update(
                    page.bf16_latent, c_part, {page_off, 0}, {page_off + take, kv_lora_rank_});
                page.bf16_latent = mx::slice_update(
                    page.bf16_latent, k_part, {page_off, kv_lora_rank_},
                    {page_off + take, latent_dim()});
            } else {
                page.q8_packed = mx::slice_update(
                    page.q8_packed, pack_latent_kv_q8(c_part, k_part),
                    {page_off, 0}, {page_off + take, q8_row_bytes()});
            }

            src_off += take;
            dst_pos += take;
        }
        length_ = end;
    }

    void retain_append_roots(int start, std::vector<Array>& out) const {
        for (int row = start; row < length_; row = (row / page_rows_ + 1) * page_rows_) {
            const auto& page = *pages_[static_cast<size_t>(row / page_rows_)];
            if (mode_ == LatentKvMode::bf16) {
                out.push_back(page.bf16_latent);
            } else {
                out.push_back(page.q8_packed);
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

    // Read up to `rows` (<= page_rows) from a single page without concatenating
    // or dequantizing any other page.
    std::pair<Array, Array> read_page(size_t page_idx, int rows) const {
        if (page_idx >= pages_.size()) {
            throw std::out_of_range("latent KV page index out of range");
        }
        const auto& page = *pages_[page_idx];
        if (rows < 0 || rows > page.capacity_rows) {
            throw std::out_of_range("latent KV page row count out of range");
        }
        if (rows == 0) {
            return {mx::zeros({0, kv_lora_rank_}, mx::bfloat16),
                    mx::zeros({0, qk_rope_dim_}, mx::bfloat16)};
        }
        if (mode_ == LatentKvMode::bf16) {
            return {mx::slice(page.bf16_latent, {0, 0}, {rows, kv_lora_rank_}),
                    mx::slice(page.bf16_latent, {0, kv_lora_rank_}, {rows, latent_dim()})};
        }
        const int q_end = kv_lora_rank_;
        const int s_end = q_end + (kv_lora_rank_ / kQ8BlockSize) * 2;
        const int pe_end = s_end + qk_rope_dim_ * 2;
        Array q_slice = mx::view(mx::contiguous(mx::slice(page.q8_packed, {0, 0}, {rows, q_end})), mx::int8);
        Array s_slice = mx::view(mx::contiguous(mx::slice(page.q8_packed, {0, q_end}, {rows, s_end})), mx::bfloat16);
        Array pe_slice = mx::view(mx::contiguous(mx::slice(page.q8_packed, {0, s_end}, {rows, pe_end})), mx::bfloat16);
        return {dequantize_latent_c_kv_q8(q_slice, s_slice), pe_slice};
    }

    // Read the contiguous packed Q8_0 page as a row slice for direct use by Metal.
    Array read_page_q8_packed(size_t page_idx, int rows) const {
        if (mode_ != LatentKvMode::q8_0) {
            throw std::invalid_argument("packed Q8 latent KV requires Q8_0 mode");
        }
        const auto& page = *pages_.at(page_idx);
        if (rows < 0 || rows > page.capacity_rows) {
            throw std::out_of_range("latent KV page row count out of range");
        }
        return mx::slice(page.q8_packed, {0, 0}, {rows, q8_row_bytes()});
    }

    // Read up to `rows` (<= page_rows) from a single page as packed [rows, latent_dim] BF16.
    // Zero-copy slice in BF16 mode, or dequantizes c_kv once and concatenates in Q8_0 mode.
    Array read_page_packed_bf16(size_t page_idx, int rows) const {
        if (page_idx >= pages_.size()) {
            throw std::out_of_range("latent KV page index out of range");
        }
        const auto& page = *pages_[page_idx];
        if (rows < 0 || rows > page.capacity_rows) {
            throw std::out_of_range("latent KV page row count out of range");
        }
        if (rows == 0) {
            return mx::zeros({0, latent_dim()}, mx::bfloat16);
        }
        if (mode_ == LatentKvMode::bf16) {
            return mx::slice(page.bf16_latent, {0, 0}, {rows, latent_dim()});
        }
        auto [c_bf16, k_bf16] = read_page(page_idx, rows);
        return mx::concatenate({c_bf16, k_bf16}, -1);
    }

    // Read [0, count) as (c_kv_bf16 [count, kv_lora_rank], k_pe_bf16 [count, qk_rope_dim]).
    std::pair<Array, Array> read_latent(int count) const {
        if (count <= 0) {
            return {mx::zeros({0, kv_lora_rank_}, mx::bfloat16),
                    mx::zeros({0, qk_rope_dim_}, mx::bfloat16)};
        }
        if (count > length_) {
            throw std::out_of_range("latent KV read exceeds length");
        }

        std::vector<Array> c_parts;
        std::vector<Array> k_parts;
        for (size_t i = 0; i < pages_.size(); ++i) {
            const int take = page_valid_rows(i, count);
            if (take <= 0) {
                break;
            }
            auto [cp, kp] = read_page(i, take);
            c_parts.push_back(std::move(cp));
            k_parts.push_back(std::move(kp));
        }

        if (c_parts.size() == 1) {
            return {c_parts[0], k_parts[0]};
        }
        return {mx::concatenate(c_parts, 0), mx::concatenate(k_parts, 0)};
    }

    void truncate(int new_length) {
        if (new_length < 0 || new_length > length_) {
            throw std::logic_error("latent KV rollback past current length");
        }
        length_ = new_length;
    }

    void reset() {
        pages_.clear();
        length_ = 0;
    }

    // Copy raw stored rows [row_start, row_start + count) synchronously into `writer`
    // across arbitrary `page_rows_` boundaries without allocating intermediate MLX arrays.
    template <typename WriterT>
    void copy_raw_rows_into(int row_start, int count, WriterT& writer) const {
        if (row_start < 0 || count < 0 || row_start + count > length_) {
            throw std::out_of_range("latent KV raw read out of range");
        }
        if (count == 0) {
            return;
        }
        struct SliceSpan {
            const LatentKvPage* page;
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
            const LatentKvPage& page = *pages_.at(page_idx);
            const int take = std::min(remaining, page.capacity_rows - page_off);
            const Array& storage = mode_ == LatentKvMode::bf16 ? page.bf16_latent : page.q8_packed;
            if (!storage.is_available()) {
                pending_eval.push_back(storage);
            }
            spans.push_back({&page, page_off, take});
            pos += take;
            remaining -= take;
        }
        if (!pending_eval.empty()) {
            mx::eval(pending_eval);
        }

        const int expected_cols = mode_ == LatentKvMode::bf16 ? latent_dim() : q8_row_bytes();
        const mx::Dtype expected_dtype = mode_ == LatentKvMode::bf16 ? mx::bfloat16 : mx::uint8;
        const size_t row_bytes = static_cast<size_t>(raw_row_bytes());
        for (const auto& s : spans) {
            const LatentKvPage& page = *s.page;
            const Array& storage = mode_ == LatentKvMode::bf16 ? page.bf16_latent : page.q8_packed;
            const size_t expected_bytes = static_cast<size_t>(page.capacity_rows) * row_bytes;
            if (!storage.is_available()) {
                throw std::runtime_error("latent KV page is not evaluated");
            }
            if (storage.dtype() != expected_dtype) {
                throw std::runtime_error("latent KV page dtype mismatch");
            }
            if (!storage.flags().row_contiguous) {
                throw std::runtime_error("latent KV page must be row-contiguous");
            }
            if (storage.ndim() != 2 || storage.shape(0) != page.capacity_rows ||
                storage.shape(1) != expected_cols || storage.nbytes() != expected_bytes) {
                throw std::runtime_error("latent KV page geometry mismatch");
            }
            if (storage.template data<void>() == nullptr) {
                throw std::runtime_error("latent KV page data pointer is null");
            }
        }

        for (const auto& s : spans) {
            const Array& storage =
                mode_ == LatentKvMode::bf16 ? s.page->bf16_latent : s.page->q8_packed;
            const auto* base = static_cast<const uint8_t*>(storage.template data<void>());
            writer.bytes(base + static_cast<size_t>(s.page_off) * row_bytes,
                         static_cast<size_t>(s.take) * row_bytes);
        }
    }

    void install_page(size_t page_idx, std::shared_ptr<LatentKvPage> page) {
        if (page_idx >= pages_.size()) {
            pages_.resize(page_idx + 1);
        }
        pages_[page_idx] = std::move(page);
    }

    void set_length(int new_length) {
        if (new_length < 0 || new_length > capacity_rows()) {
            throw std::out_of_range("latent KV length exceeds installed page capacity");
        }
        length_ = new_length;
    }

private:
    int kv_lora_rank_ = 512;
    int qk_rope_dim_ = 64;
    int page_rows_ = kDefaultKvPageRows;
    int max_rows_ = 1048576;
    LatentKvMode mode_ = LatentKvMode::bf16;
    int length_ = 0;
    std::vector<std::shared_ptr<LatentKvPage>> pages_;
};

// Constant-size KDA recurrent and short-conv state for one KDA layer.
struct KdaLayerState {
    Array conv_q;    // [conv_history, H * d] BF16
    Array conv_k;    // [conv_history, H * d] BF16
    Array conv_v;    // [conv_history, H * d] BF16
    Array recurrent; // [H, d, d] FP32

    KdaLayerState()
        : conv_q(Array(0.0f)),
          conv_k(Array(0.0f)),
          conv_v(Array(0.0f)),
          recurrent(Array(0.0f)) {}

    KdaLayerState(int num_heads, int head_dim, int conv_history)
        : conv_q(mx::zeros({conv_history, num_heads * head_dim}, mx::bfloat16)),
          conv_k(mx::zeros({conv_history, num_heads * head_dim}, mx::bfloat16)),
          conv_v(mx::zeros({conv_history, num_heads * head_dim}, mx::bfloat16)),
          recurrent(mx::zeros({num_heads, head_dim, head_dim}, mx::float32)) {}

    void collect_roots(std::vector<Array>& out) const {
        out.insert(out.end(), {recurrent, conv_q, conv_k, conv_v});
    }

    size_t allocated_bytes() const {
        return conv_q.nbytes() + conv_k.nbytes() + conv_v.nbytes() + recurrent.nbytes();
    }
};

// Compact micro-batch record for zero-snapshot rs_replay rollback.
// Stores only the T projected input rows (no T-way snapshot of [H, d, d]).
struct KdaReplayRecord {
    Array q_raw;  // [T, H * d] BF16
    Array k_raw;  // [T, H * d] BF16
    Array v_raw;  // [T, H * d] BF16
    Array f_raw;  // [T, H * d] BF16
    Array b_raw;  // [T, H] BF16

    KdaReplayRecord()
        : q_raw(Array(0.0f)),
          k_raw(Array(0.0f)),
          v_raw(Array(0.0f)),
          f_raw(Array(0.0f)),
          b_raw(Array(0.0f)) {}
};

// Mutable inference session for one Ling-3.2 sequence.
class BailingSession {
public:
    explicit BailingSession(const BailingV3Config& config,
                            LatentKvMode kv_mode = LatentKvMode::bf16)
        : config_(config), kv_mode_(kv_mode), last_hidden_(Array(0.0f)) {
        config_.validate();
        reset();
    }

    const BailingV3Config& config() const { return config_; }
    LatentKvMode kv_mode() const { return kv_mode_; }
    int position() const { return position_; }
    int rope_pos() const { return rope_pos_; }
    bool is_multimodal() const { return multimodal_; }
    void set_position(int pos) {
        position_ = pos;
        rope_pos_ = pos;
    }
    void set_positions(int kv_pos, int rope_pos) {
        position_ = kv_pos;
        rope_pos_ = rope_pos;
    }
    void mark_multimodal() {
        multimodal_ = true;
        mtp_enabled = false;
    }

    KdaLayerState& kda_state(int layer) {
        const int slot = config_.kda_slot(layer);
        if (slot < 0) {
            throw std::out_of_range("layer is not a KDA layer");
        }
        return kda_states_[static_cast<size_t>(slot)];
    }

    const KdaLayerState& kda_state(int layer) const {
        const int slot = config_.kda_slot(layer);
        if (slot < 0) {
            throw std::out_of_range("layer is not a KDA layer");
        }
        return kda_states_[static_cast<size_t>(slot)];
    }

    PagedLatentKvPool& mla_kv(int layer) {
        const int slot = config_.mla_slot(layer);
        if (slot < 0) {
            throw std::out_of_range("layer is not an MLA layer");
        }
        return mla_kv_[static_cast<size_t>(slot)];
    }

    const PagedLatentKvPool& mla_kv(int layer) const {
        const int slot = config_.mla_slot(layer);
        if (slot < 0) {
            throw std::out_of_range("layer is not an MLA layer");
        }
        return mla_kv_[static_cast<size_t>(slot)];
    }

    void collect_state_roots(std::vector<Array>& out) const {
        for (const auto& state : kda_states_) {
            state.collect_roots(out);
        }
        out.push_back(last_hidden_);
    }

    bool mtp_enabled = false;
    uint64_t mtp_stats[6]{};

    bool has_last_hidden() const { return has_last_hidden_; }
    const Array& last_hidden() const { return last_hidden_; }
    void set_last_hidden(const Array& h) {
        last_hidden_ = h;
        has_last_hidden_ = true;
    }

    void reset() {
        position_ = 0;
        rope_pos_ = 0;
        multimodal_ = false;
        has_last_hidden_ = false;
        last_hidden_ = Array(0.0f);
        kda_states_.clear();
        kda_states_.reserve(static_cast<size_t>(config_.num_kda_slots()));
        for (int i = 0; i < config_.num_kda_slots(); ++i) {
            kda_states_.emplace_back(
                config_.num_heads, config_.head_dim, config_.conv_history_len());
        }
        mla_kv_.clear();
        mla_kv_.reserve(static_cast<size_t>(config_.num_mla_slots()));
        for (int i = 0; i < config_.num_mla_slots(); ++i) {
            mla_kv_.emplace_back(config_.kv_lora_rank, config_.qk_rope_dim,
                                 config_.kv_page_rows, config_.max_position_embeddings,
                                 kv_mode_);
        }
    }

private:
    BailingV3Config config_;
    LatentKvMode kv_mode_ = LatentKvMode::bf16;
    int position_ = 0;
    int rope_pos_ = 0;
    bool multimodal_ = false;
    bool has_last_hidden_ = false;
    Array last_hidden_;
    std::vector<KdaLayerState> kda_states_;
    std::vector<PagedLatentKvPool> mla_kv_;
};

}  // namespace vf::bailing
