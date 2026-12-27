#pragma once

// Runtime configuration and native weight contracts for ERNIE 5.5 Flash Preview.
// Reuses vf::bailing::LinearWeight for dense and FP8 E4M3 [128, 128] projections
// and stores routed experts as native 3D MXFP4 banks without BF16 expansion.

#include "bailing_quant.hpp"
#include "dsv41_packed_head.hpp"

#include <mlx/mlx.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vf::ernie55 {

namespace mx = mlx::core;
using Array = mx::array;
using LinearWeight = vf::bailing::LinearWeight;
using WeightFormat = vf::bailing::WeightFormat;

inline bool ernie55_fused_ops_enabled() {
    // VESPERFORGE_ERNIE55_FUSED_OPS=0 disables fused VHA, Q RMSNorm+RoPE,
    // gate sigmoid multiply, tiled mHC prefill, decode mHC projection and
    // rinv+sinkhorn, and post-combine add2 kernels.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_FUSED_OPS");
    return value == nullptr || std::string_view(value) != "0";
}

inline Array ernie55_linear(const Array& x, const LinearWeight& w, bool exact_lanes,
                            mx::Dtype out_dtype) {
    if (exact_lanes && w.format == vf::bailing::WeightFormat::dense &&
        mx::default_device() == mx::Device::gpu) {
        return vf::bailing::dense_linear_exact_metal(x, w.weight, out_dtype);
    }
    return vf::bailing::linear_project(x, w, exact_lanes, out_dtype);
}

using LmHead = std::variant<LinearWeight, dsv41::packed_head::PackedHead>;

inline Array ernie55_head_project(const Array& x, const LmHead& head, bool exact_lanes) {
    namespace packed_head = dsv41::packed_head;
    const auto* packed = std::get_if<packed_head::PackedHead>(&head);
    if (!packed) return ernie55_linear(x, std::get<LinearWeight>(head), exact_lanes, mx::float32);

    if (packed_head::supports_gpu(*packed, x)) {
        if (!exact_lanes && x.shape(0) >= 16 && mx::metal::is_nax_available()) {
            return packed_head::nax(*packed, x);
        }
        // SIMT tiles wider exact projections without materializing the BF16 head.
        if (exact_lanes || x.shape(0) <= 16) return packed_head::simt(*packed, x, mx::float32);
    }
    const auto dense = mx::default_device() == mx::Device::gpu
        ? packed_head::unpack_gpu(*packed) : packed_head::unpack(*packed);
    return ernie55_linear(x, LinearWeight::make_dense(dense), exact_lanes, mx::float32);
}

// VESPERFORGE_ERNIE55_FP8_PACKED_PREFILL=0 uses separate prefill matmuls.
inline bool ernie55_use_fp8_packed_prefill(const Array& x, const LinearWeight& packed, bool exact_lanes) {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_FP8_PACKED_PREFILL");
    return !exact_lanes && x.shape(0) >= 16 && packed.out_dim != 0 &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available() &&
        packed.weight.size() * sizeof(uint16_t) <= vf::bailing::fp8_prefill_budget &&
        (value == nullptr || std::string_view(value) != "0");
}

template <size_t N>
inline std::array<Array, N> ernie55_project_fp8_packed_prefill(
    const Array& x, const LinearWeight& packed, const std::array<int, N>& ends,
    mx::Dtype dtype = mx::bfloat16) {
    auto weight = vf::bailing::dequantize_fp8_block_128_bf16_metal(packed.weight, packed.scales);
    auto y = mx::astype(mx::matmul(mx::astype(x, mx::bfloat16), mx::transpose(weight)), dtype);
    return [&]<size_t... I>(std::index_sequence<I...>) {
        return std::array{mx::slice(y, {0, I == 0 ? 0 : ends[I - 1]}, {x.shape(0), ends[I]})...};
    }(std::make_index_sequence<N>{});
}

inline std::array<Array, 2> ernie55_project_qkv(const Array& x, const LinearWeight& packed,
                                               const LinearWeight& query, const LinearWeight& kv,
                                               int first_width, bool exact_lanes) {
    if (packed.out_dim == 0) {
        return {ernie55_linear(x, query, exact_lanes, mx::bfloat16),
                ernie55_linear(x, kv, exact_lanes, mx::bfloat16)};
    }
    if (!exact_lanes && x.shape(0) >= 16) {
        return {ernie55_linear(x, vf::bailing::fp8_part_view(packed, 0, first_width),
                              false, mx::bfloat16),
                ernie55_linear(x, vf::bailing::fp8_part_view(packed, first_width, packed.out_dim),
                              false, mx::bfloat16)};
    }
    return vf::bailing::fp8_block_split2_metal(x, packed.weight, packed.scales, first_width);
}

inline Array ernie55_project_kv(const Array& x, const LinearWeight& packed,
                                const LinearWeight& kv, int first_width, bool exact_lanes) {
    if (packed.out_dim == 0) return ernie55_linear(x, kv, exact_lanes, mx::bfloat16);
    return ernie55_linear(x, vf::bailing::fp8_part_view(packed, first_width, packed.out_dim),
                          exact_lanes, mx::bfloat16);
}

inline constexpr int kFp8BlockSize = vf::bailing::kFp8BlockSize;
inline constexpr int kMxfp4GroupSize = 32;
inline constexpr int kMxfp4Bits = 4;
inline constexpr int kMxfp4ValsPerU32 = 32 / kMxfp4Bits;

struct Ernie55Config {
    // Core dimensions and vocabulary.
    int vocab_size = 201216;
    int hidden_size = 4096;
    int num_hidden_layers = 43;
    int first_k_dense_replace = 1;
    int intermediate_size = 14336;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    int bos_token_id = 1;
    int eos_token_id = 2;
    int pad_token_id = 0;
    bool tie_word_embeddings = false;

    // Attention schedule: 128 selects HCA and -2 selects hybrid MLA-DSA.
    std::vector<int> compress_ratios = default_compress_ratios();

    // HCA and VHA parameters.
    int num_attention_heads = 64;
    int num_key_value_heads = 1;
    int head_dim = 512;
    int v_head_dim = 512;
    int q_lora_rank = 1024;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 448;
    int qk_rope_head_dim = 64;
    int sliding_window = 128;
    int o_groups = 8;
    int o_lora_rank = 1024;
    int vha_rank = 16;
    bool use_vha_attention = true;
    bool use_gated_attn = true;
    bool gated_attn_use_q_lora = true;
    bool use_qk_norm = true;
    bool rope_interleave = true;
    float compress_rope_theta = 160000.0f;
    float yarn_factor = 16.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int yarn_original_max_position_embeddings = 65536;

    // Hybrid MLA-DSA parameters.
    int hybrid_mla_num_attention_heads = 64;
    int hybrid_mla_num_key_value_heads = 64;
    int hybrid_mla_q_lora_rank = 1024;
    int hybrid_mla_kv_lora_rank = 512;
    int hybrid_mla_qk_nope_head_dim = 192;
    int hybrid_mla_qk_rope_head_dim = 64;
    int hybrid_mla_v_head_dim = 256;
    float rope_theta = 8000000.0f;
    bool add_full_attention_sink_bias = true;
    int index_n_heads = 64;
    int index_head_dim = 128;
    int index_topk = 2048;
    bool use_fast_hadamard = true;
    bool enable_flashindexer = false;

    // Four-stream mHC parameters.
    bool enable_hyper_connections = true;
    int hc_mult = 4;
    float hc_eps = 1e-6f;
    int hc_sinkhorn_iters = 20;
    // Controls whether terminal mhc_contract adds eps outside sqrt (default)
    // or inside sqrt (alternative reference switch).
    bool mhc_contract_eps_outside_sqrt = true;

    // SiTU-GLU and latent MoE parameters.
    float activation_situ_beta = 4.0f;
    float activation_situ_linear_beta = 25.0f;
    int moe_latent_size = 2048;
    int moe_intermediate_size = 2048;
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 10;
    int moe_layer_freq = 1;
    int n_group = 1;
    int topk_group = 1;
    bool norm_topk_prob = true;
    bool latent_moe_use_norm = true;
    bool moe_split_feature_routing = true;
    bool moe_shared_expert_gate = false;
    float routed_scaling_factor = 3.0f;
    bool routed_scaling_factor_learnable = true;

    // Output MultiMax head.
    bool use_multimax = true;

    // DSpark speculative draft parameters.
    int num_nextn_predict_layers = 0;
    int dspark_num_stages = 3;
    int dspark_block_size = 7;
    int dspark_markov_rank = 256;
    int dspark_noise_token_id = 1024;
    std::vector<int> dspark_target_layer_ids = {40, 41, 42};

    // Quantization profile.
    int fp8_block_size = kFp8BlockSize;
    int mxfp4_group_size = kMxfp4GroupSize;
    int mxfp4_bits = kMxfp4Bits;

    static std::vector<int> default_compress_ratios() {
        return {
            128, 128, 128, 128, 128, 128, 128, -2,
            128, 128, 128, 128, 128, 128, -2,
            128, 128, 128, 128, 128, 128, -2,
            128, 128, 128, 128, 128, 128, -2,
            128, 128, 128, 128, 128, 128, -2,
            128, 128, 128, 128, 128, 128, -2
        };
    }

    bool is_mla_layer(int layer) const {
        return layer >= 0 && layer < static_cast<int>(compress_ratios.size()) &&
               compress_ratios[static_cast<size_t>(layer)] == -2;
    }

    bool is_hca_layer(int layer) const {
        return layer >= 0 && layer < static_cast<int>(compress_ratios.size()) &&
               compress_ratios[static_cast<size_t>(layer)] > 0;
    }

    bool is_moe_layer(int layer) const {
        if (layer < first_k_dense_replace || layer >= num_hidden_layers) {
            return false;
        }
        return ((layer - first_k_dense_replace) % moe_layer_freq) == 0;
    }

    int mhc_flat_dim() const { return hc_mult * hidden_size; }
    int mhc_proj_dim() const { return (2 + hc_mult) * hc_mult; }
    int hca_heads_per_o_group() const { return num_attention_heads / o_groups; }
    int hca_o_group_in_dim() const { return hca_heads_per_o_group() * v_head_dim; }
    int hca_o_group_total_out_dim() const { return o_groups * o_lora_rank; }

    void validate() const {
        if (vocab_size <= 0) {
            throw std::invalid_argument("Ernie55Config: vocab_size must be positive");
        }
        if (hidden_size <= 0) {
            throw std::invalid_argument("Ernie55Config: hidden_size must be positive");
        }
        if (num_hidden_layers <= 0) {
            throw std::invalid_argument("Ernie55Config: num_hidden_layers must be positive");
        }
        if (first_k_dense_replace < 0 || first_k_dense_replace > num_hidden_layers) {
            throw std::invalid_argument("Ernie55Config: first_k_dense_replace out of range");
        }
        if (intermediate_size <= 0) {
            throw std::invalid_argument("Ernie55Config: intermediate_size must be positive");
        }
        if (max_position_embeddings <= 0) {
            throw std::invalid_argument("Ernie55Config: max_position_embeddings must be positive");
        }
        if (!(rms_norm_eps > 0.0f)) {
            throw std::invalid_argument("Ernie55Config: rms_norm_eps must be positive");
        }
        if (static_cast<int>(compress_ratios.size()) != num_hidden_layers) {
            throw std::invalid_argument("Ernie55Config: compress_ratios length must match num_hidden_layers");
        }
        for (int ratio : compress_ratios) {
            if (ratio != -2 && ratio <= 0) {
                throw std::invalid_argument("Ernie55Config: compress_ratios entry must be -2 or positive");
            }
        }
        if (num_attention_heads <= 0 || num_key_value_heads <= 0) {
            throw std::invalid_argument("Ernie55Config: attention head counts must be positive");
        }
        if (o_groups <= 0 || o_lora_rank <= 0 || (num_attention_heads % o_groups) != 0) {
            throw std::invalid_argument("Ernie55Config: invalid o_groups or o_lora_rank");
        }
        if (head_dim != qk_nope_head_dim + qk_rope_head_dim || v_head_dim <= 0) {
            throw std::invalid_argument("Ernie55Config: HCA head dimensions are inconsistent");
        }
        if (q_lora_rank <= 0 || kv_lora_rank <= 0 || sliding_window <= 0) {
            throw std::invalid_argument("Ernie55Config: HCA LoRA or sliding_window must be positive");
        }
        if (use_vha_attention && vha_rank <= 0) {
            throw std::invalid_argument("Ernie55Config: vha_rank must be positive");
        }
        if (hybrid_mla_num_attention_heads <= 0 || hybrid_mla_num_key_value_heads <= 0 ||
            hybrid_mla_q_lora_rank <= 0 || hybrid_mla_kv_lora_rank <= 0 ||
            hybrid_mla_qk_nope_head_dim <= 0 || hybrid_mla_qk_rope_head_dim <= 0 ||
            hybrid_mla_v_head_dim <= 0) {
            throw std::invalid_argument("Ernie55Config: hybrid MLA dimensions must be positive");
        }
        if (index_n_heads <= 0 || index_head_dim <= 0 || index_topk <= 0) {
            throw std::invalid_argument("Ernie55Config: DSA indexer dimensions must be positive");
        }
        if (hc_mult <= 0 || !(hc_eps > 0.0f) || hc_sinkhorn_iters <= 0) {
            throw std::invalid_argument("Ernie55Config: invalid mHC configuration");
        }
        if (!(activation_situ_beta > 0.0f) || !(activation_situ_linear_beta > 0.0f)) {
            throw std::invalid_argument("Ernie55Config: SiTU beta parameters must be positive");
        }
        if (moe_layer_freq <= 0 || moe_latent_size <= 0 || moe_intermediate_size <= 0) {
            throw std::invalid_argument("Ernie55Config: MoE dimensions must be positive");
        }
        if (n_routed_experts <= 0 || num_experts_per_tok <= 0 ||
            num_experts_per_tok > n_routed_experts) {
            throw std::invalid_argument("Ernie55Config: invalid routed expert count or top-k");
        }
        if (n_group <= 0 || topk_group <= 0 || topk_group > n_group ||
            (n_routed_experts % n_group) != 0) {
            throw std::invalid_argument("Ernie55Config: invalid expert group configuration");
        }
        if (fp8_block_size != kFp8BlockSize) {
            throw std::invalid_argument("Ernie55Config: fp8_block_size must be 128");
        }
        if (mxfp4_group_size != kMxfp4GroupSize || mxfp4_bits != kMxfp4Bits) {
            throw std::invalid_argument("Ernie55Config: MXFP4 must use group_size=32 and bits=4");
        }
        if ((moe_latent_size % mxfp4_group_size) != 0 ||
            (moe_intermediate_size % mxfp4_group_size) != 0) {
            throw std::invalid_argument("Ernie55Config: MoE latent and intermediate sizes must divide by 32");
        }
        if (dspark_num_stages < 0 || dspark_block_size < 0 || dspark_markov_rank < 0) {
            throw std::invalid_argument("Ernie55Config: negative DSpark parameter");
        }
        if (dspark_num_stages > 0) {
            if (dspark_block_size <= 0 || dspark_markov_rank <= 0 ||
                dspark_noise_token_id < 0 || dspark_noise_token_id >= vocab_size) {
                throw std::invalid_argument("Ernie55Config: invalid DSpark draft parameters");
            }
            for (int lid : dspark_target_layer_ids) {
                if (lid < 0 || lid >= num_hidden_layers) {
                    throw std::invalid_argument("Ernie55Config: dspark_target_layer_ids out of range");
                }
            }
        }
    }
};

// Checkpoint geometry from the loader. The other fields of `Ernie55Config` keep their defaults.
struct NativeConfig {
    int32_t vocab_size;
    int32_t hidden_size;
    int32_t num_hidden_layers;
    int32_t intermediate_size;
    int32_t max_position_embeddings;
    int32_t num_attention_heads;
    int32_t head_dim;
    int32_t v_head_dim;
    int32_t q_lora_rank;
    int32_t kv_lora_rank;
    int32_t qk_nope_head_dim;
    int32_t qk_rope_head_dim;
    int32_t sliding_window;
    int32_t o_groups;
    int32_t o_lora_rank;
    int32_t hybrid_mla_num_attention_heads;
    int32_t hybrid_mla_num_key_value_heads;
    int32_t hybrid_mla_q_lora_rank;
    int32_t hybrid_mla_kv_lora_rank;
    int32_t hybrid_mla_qk_nope_head_dim;
    int32_t hybrid_mla_qk_rope_head_dim;
    int32_t hybrid_mla_v_head_dim;
    int32_t index_n_heads;
    int32_t index_head_dim;
    int32_t index_topk;
    int32_t moe_latent_size;
    int32_t moe_intermediate_size;
    int32_t n_routed_experts;
    int32_t num_experts_per_tok;
    int32_t dspark_block_size;
    int32_t dspark_markov_rank;
    int32_t dspark_noise_token_id;
    int32_t dspark_target_layer_ids[3];
    const int32_t* compress_ratios;  // One entry per layer.

    Ernie55Config config() const {
        Ernie55Config c;
        c.vocab_size = vocab_size;
        c.hidden_size = hidden_size;
        c.num_hidden_layers = num_hidden_layers;
        c.intermediate_size = intermediate_size;
        c.max_position_embeddings = max_position_embeddings;
        c.num_attention_heads = num_attention_heads;
        c.head_dim = head_dim;
        c.v_head_dim = v_head_dim;
        c.q_lora_rank = q_lora_rank;
        c.kv_lora_rank = kv_lora_rank;
        c.qk_nope_head_dim = qk_nope_head_dim;
        c.qk_rope_head_dim = qk_rope_head_dim;
        c.sliding_window = sliding_window;
        c.o_groups = o_groups;
        c.o_lora_rank = o_lora_rank;
        c.hybrid_mla_num_attention_heads = hybrid_mla_num_attention_heads;
        c.hybrid_mla_num_key_value_heads = hybrid_mla_num_key_value_heads;
        c.hybrid_mla_q_lora_rank = hybrid_mla_q_lora_rank;
        c.hybrid_mla_kv_lora_rank = hybrid_mla_kv_lora_rank;
        c.hybrid_mla_qk_nope_head_dim = hybrid_mla_qk_nope_head_dim;
        c.hybrid_mla_qk_rope_head_dim = hybrid_mla_qk_rope_head_dim;
        c.hybrid_mla_v_head_dim = hybrid_mla_v_head_dim;
        c.index_n_heads = index_n_heads;
        c.index_head_dim = index_head_dim;
        c.index_topk = index_topk;
        c.moe_latent_size = moe_latent_size;
        c.moe_intermediate_size = moe_intermediate_size;
        c.n_routed_experts = n_routed_experts;
        c.num_experts_per_tok = num_experts_per_tok;
        c.dspark_block_size = dspark_block_size;
        c.dspark_markov_rank = dspark_markov_rank;
        c.dspark_noise_token_id = dspark_noise_token_id;
        c.dspark_target_layer_ids.assign(std::begin(dspark_target_layer_ids), std::end(dspark_target_layer_ids));
        c.compress_ratios.assign(compress_ratios, compress_ratios + num_hidden_layers);
        return c;
    }
};

// Native 3D MXFP4 expert weight bank [E, out_dim, in_dim/8] uint32 plus
// raw UE8M0 scales [E, out_dim, in_dim/32] uint8. Never expands to BF16.
struct Mxfp4ExpertBank3D {
    Array packed;  // [E, out_dim, in_dim / 8] uint32
    Array scales;  // [E, out_dim, in_dim / 32] uint8 (UE8M0)
    int num_experts = 0;
    int out_dim = 0;
    int in_dim = 0;
    int group_size = kMxfp4GroupSize;
    int bits = kMxfp4Bits;

    Mxfp4ExpertBank3D() : packed(Array(0u)), scales(Array(uint8_t{0})) {}

    static Mxfp4ExpertBank3D make(const Array& packed_u32,
                                  const Array& scales_u8,
                                  int group_size = kMxfp4GroupSize,
                                  int bits = kMxfp4Bits) {
        if (packed_u32.ndim() != 3 || scales_u8.ndim() != 3) {
            throw std::invalid_argument("Mxfp4ExpertBank3D: packed and scales must be 3D");
        }
        if (packed_u32.dtype() != mx::uint32) {
            throw std::invalid_argument("Mxfp4ExpertBank3D: packed weight must be uint32");
        }
        if (scales_u8.dtype() != mx::uint8) {
            throw std::invalid_argument("Mxfp4ExpertBank3D: scales must be uint8 UE8M0");
        }
        if (group_size != kMxfp4GroupSize || bits != kMxfp4Bits) {
            throw std::invalid_argument("Mxfp4ExpertBank3D: only group_size=32 and bits=4 are supported");
        }
        const int e = packed_u32.shape(0);
        const int out = packed_u32.shape(1);
        const int packed_k = packed_u32.shape(2);
        const int in = packed_k * kMxfp4ValsPerU32;
        if (scales_u8.shape(0) != e || scales_u8.shape(1) != out ||
            scales_u8.shape(2) * group_size != in) {
            throw std::invalid_argument("Mxfp4ExpertBank3D: scales shape does not match packed weight");
        }
        Mxfp4ExpertBank3D bank;
        bank.packed = packed_u32;
        bank.scales = scales_u8;
        bank.num_experts = e;
        bank.out_dim = out;
        bank.in_dim = in;
        bank.group_size = group_size;
        bank.bits = bits;
        return bank;
    }

    size_t nbytes() const { return packed.nbytes() + scales.nbytes(); }
};

// Grouped linear projection for HCA WO-A: [num_groups, group_out_dim, group_in_dim].
// Supports zero-copy slicing from a stacked checkpoint [G * out, in] FP8 or dense tensor
// as well as explicit 3D [G, out, in] FP8 tensors with [G, ceil(out/128), ceil(in/128)] scales.
struct GroupedLinearWeight {
    int num_groups = 0;
    int group_out_dim = 0;
    int group_in_dim = 0;
    std::vector<LinearWeight> groups;
    LinearWeight stacked;  // Shares the backing buffers of the group views

    static GroupedLinearWeight make_from_stacked(const LinearWeight& stacked, int num_groups) {
        if (num_groups <= 0 || stacked.out_dim <= 0 || (stacked.out_dim % num_groups) != 0) {
            throw std::invalid_argument("GroupedLinearWeight: stacked out_dim must divide by num_groups");
        }
        const int g_out = stacked.out_dim / num_groups;
        const int g_in = stacked.in_dim;
        if (stacked.format == WeightFormat::fp8_block_128 && (g_out % kFp8BlockSize) != 0) {
            throw std::invalid_argument("GroupedLinearWeight: FP8 group_out_dim must divide by 128");
        }

        GroupedLinearWeight gw;
        gw.num_groups = num_groups;
        gw.group_out_dim = g_out;
        gw.group_in_dim = g_in;
        gw.groups.reserve(static_cast<size_t>(num_groups));

        gw.stacked = stacked;
        const int sb_rows = g_out / kFp8BlockSize;
        for (int g = 0; g < num_groups; ++g) {
            const int r0 = g * g_out;
            const int r1 = r0 + g_out;
            if (stacked.format == WeightFormat::fp8_block_128) {
                Array w_g = mx::slice(stacked.weight, {r0, 0}, {r1, g_in});
                Array s_g = mx::slice(stacked.scales,
                                      {g * sb_rows, 0},
                                      {(g + 1) * sb_rows, stacked.scales.shape(1)});
                gw.groups.push_back(LinearWeight::make_fp8_block(w_g, s_g));
            } else if (stacked.format == WeightFormat::dense) {
                Array w_g = mx::slice(stacked.weight, {r0, 0}, {r1, g_in});
                gw.groups.push_back(LinearWeight::make_dense(w_g));
            } else {
                throw std::invalid_argument("GroupedLinearWeight: unsupported stacked weight format");
            }
        }
        return gw;
    }

    static GroupedLinearWeight make_fp8_grouped(const Array& w_u8_3d, const Array& scales_3d) {
        if (w_u8_3d.ndim() != 3 || scales_3d.ndim() != 3) {
            throw std::invalid_argument("GroupedLinearWeight: 3D FP8 weight and scales required");
        }
        const int g_cnt = w_u8_3d.shape(0);
        const int g_out = w_u8_3d.shape(1);
        const int g_in = w_u8_3d.shape(2);
        const int mb = (g_out + kFp8BlockSize - 1) / kFp8BlockSize;
        const int kb = (g_in + kFp8BlockSize - 1) / kFp8BlockSize;
        if (scales_3d.shape(0) != g_cnt || scales_3d.shape(1) != mb || scales_3d.shape(2) != kb) {
            throw std::invalid_argument("GroupedLinearWeight: 3D FP8 scale shape mismatch");
        }

        GroupedLinearWeight gw;
        gw.num_groups = g_cnt;
        gw.group_out_dim = g_out;
        gw.group_in_dim = g_in;
        gw.groups.reserve(static_cast<size_t>(g_cnt));
        for (int g = 0; g < g_cnt; ++g) {
            Array w_g = mx::squeeze(mx::slice(w_u8_3d, {g, 0, 0}, {g + 1, g_out, g_in}), 0);
            Array s_g = mx::squeeze(mx::slice(scales_3d, {g, 0, 0}, {g + 1, mb, kb}), 0);
            gw.groups.push_back(LinearWeight::make_fp8_block(w_g, s_g));
        }
        return gw;
    }

    static GroupedLinearWeight make_dense_grouped(const Array& w_3d) {
        if (w_3d.ndim() != 3) {
            throw std::invalid_argument("GroupedLinearWeight: 3D dense weight required");
        }
        const int g_cnt = w_3d.shape(0);
        const int g_out = w_3d.shape(1);
        const int g_in = w_3d.shape(2);

        GroupedLinearWeight gw;
        gw.num_groups = g_cnt;
        gw.group_out_dim = g_out;
        gw.group_in_dim = g_in;
        gw.groups.reserve(static_cast<size_t>(g_cnt));
        for (int g = 0; g < g_cnt; ++g) {
            Array w_g = mx::squeeze(mx::slice(w_3d, {g, 0, 0}, {g + 1, g_out, g_in}), 0);
            gw.groups.push_back(LinearWeight::make_dense(w_g));
        }
        return gw;
    }

    size_t nbytes() const {
        size_t total = 0;
        for (const auto& g : groups) {
            total += g.nbytes();
        }
        return total;
    }
};

// Per-branch 4-stream mHC weights (attention or MLP hyper-connection).
// Checkpoint stores mapping_proj in [hc_mult * hidden_size, (2 + hc_mult) * hc_mult] layout.
struct MhcWeights {
    Array mapping_proj;                // F32 [hc_mult * hidden_size, (2 + hc_mult) * hc_mult]
    std::optional<Array> mapping_proj_t;  // Pre-transposed row-contiguous F32 [mix_hc, k_dim]
    Array alpha_pre;                   // F32 [1]
    Array alpha_post;                  // F32 [1]
    Array alpha_res;                   // F32 [1]
    Array bias;                        // F32 [(2 + hc_mult) * hc_mult]
    std::optional<Array> alpha_pre_f32;
    std::optional<Array> alpha_post_f32;
    std::optional<Array> alpha_res_f32;
    std::optional<Array> bias_f32;

    MhcWeights()
        : mapping_proj(Array(0.0f)),
          alpha_pre(Array(0.0f)),
          alpha_post(Array(0.0f)),
          alpha_res(Array(0.0f)),
          bias(Array(0.0f)) {}

    void pretranspose(std::vector<Array>& roots) {
        if (!mapping_proj_t) {
            mapping_proj_t = mx::contiguous(mx::transpose(mx::astype(mapping_proj, mx::float32)));
            roots.push_back(*mapping_proj_t);
        }
        if (!alpha_pre_f32) {
            alpha_pre_f32 = mx::contiguous(mx::reshape(mx::astype(alpha_pre, mx::float32), {1}));
            roots.push_back(*alpha_pre_f32);
        }
        if (!alpha_post_f32) {
            alpha_post_f32 = mx::contiguous(mx::reshape(mx::astype(alpha_post, mx::float32), {1}));
            roots.push_back(*alpha_post_f32);
        }
        if (!alpha_res_f32) {
            alpha_res_f32 = mx::contiguous(mx::reshape(mx::astype(alpha_res, mx::float32), {1}));
            roots.push_back(*alpha_res_f32);
        }
        if (!bias_f32) {
            bias_f32 = mx::contiguous(
                mx::reshape(mx::astype(bias, mx::float32), {static_cast<int>(bias.size())}));
            roots.push_back(*bias_f32);
        }
    }

    size_t nbytes() const {
        const size_t proj_bytes = mapping_proj_t ? mapping_proj_t->nbytes() : mapping_proj.nbytes();
        const size_t ap_bytes = alpha_pre_f32 ? alpha_pre_f32->nbytes() : alpha_pre.nbytes();
        const size_t aq_bytes = alpha_post_f32 ? alpha_post_f32->nbytes() : alpha_post.nbytes();
        const size_t ar_bytes = alpha_res_f32 ? alpha_res_f32->nbytes() : alpha_res.nbytes();
        const size_t b_bytes = bias_f32 ? bias_f32->nbytes() : bias.nbytes();
        return proj_bytes + ap_bytes + aq_bytes + ar_bytes + b_bytes;
    }
};

// Terminal 4-stream collapse head (model.mhc_contract and model.mtp.mhc_contract).
struct MhcContractWeights {
    Array hc_head_fn;                // F32 [hc_mult * hidden_size, hc_mult]
    std::optional<Array> hc_head_fn_t;  // Pre-transposed row-contiguous F32 [hc_mult, k_dim]
    Array hc_head_base;              // F32 [hc_mult]
    Array hc_head_scale;             // F32 [1]

    MhcContractWeights()
        : hc_head_fn(Array(0.0f)),
          hc_head_base(Array(0.0f)),
          hc_head_scale(Array(0.0f)) {}

    void pretranspose(std::vector<Array>& roots) {
        if (hc_head_fn_t) return;
        hc_head_fn_t = mx::contiguous(mx::transpose(mx::astype(hc_head_fn, mx::float32)));
        roots.push_back(*hc_head_fn_t);
    }

    size_t nbytes() const {
        const size_t fn_bytes = hc_head_fn_t ? hc_head_fn_t->nbytes() : hc_head_fn.nbytes();
        return fn_bytes + hc_head_base.nbytes() + hc_head_scale.nbytes();
    }
};

// Dynamically loaded MultiMax piecewise logit calibration parameters.
struct MultiMaxWeights {
    Array ranges;  // BF16 [4]
    Array ts;      // BF16 [4]

    std::optional<Array> params_f32;

    MultiMaxWeights() : ranges(Array(0.0f)), ts(Array(0.0f)) {}

    Array metal_params() const {
        if (params_f32) return *params_f32;
        return mx::concatenate({mx::reshape(mx::astype(ranges, mx::float32), {4}),
                                mx::reshape(mx::astype(ts, mx::float32), {4})});
    }

    size_t nbytes() const {
        return ranges.nbytes() + ts.nbytes() + (params_f32 ? params_f32->nbytes() : 0);
    }
};

// Layer-0 dense SiTU-GLU MLP weights.
struct DenseSituMlpWeights {
    LinearWeight gate_proj;  // FP8 [14336, 4096]
    LinearWeight up_proj;    // FP8 [14336, 4096]
    LinearWeight down_proj;  // FP8 [4096, 14336]
    LinearWeight packed_gate_up;

    size_t nbytes() const {
        return gate_proj.nbytes() + up_proj.nbytes() + down_proj.nbytes() + packed_gate_up.nbytes();
    }
};

// Set VESPERFORGE_ERNIE55_PACK_MOE_BANKS=0 to keep separate MoE projections.
inline bool ernie55_pack_moe_banks_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_PACK_MOE_BANKS");
    return !value || std::string_view(value) != "0";
}

// Latent MoE weights for L1..L42 and DSpark draft stages.
struct LatentMoeWeights {
    LinearWeight gate;                  // BF16 [512, 4096]
    LinearWeight gate_1;                // BF16 [512, 4096]
    LinearWeight packed_gate;          // BF16 [1024, 4096]
    Array e_score_correction_bias;      // F32 [512]
    Array routed_scaling_factor_param;  // F32 [512]

    LinearWeight fc1_latent_proj;  // FP8 [2048, 4096]
    LinearWeight fc2_latent_proj;  // FP8 [4096, 2048]
    Array latent_norm;             // BF16 [2048]

    // Contiguous 3D MXFP4 routed expert banks (w1=gate, w2=down, w3=up).
    Mxfp4ExpertBank3D w1_bank;  // [512, 2048, 256] U32 + [512, 2048, 64] U8
    Mxfp4ExpertBank3D w2_bank;  // [512, 2048, 256] U32 + [512, 2048, 64] U8
    Mxfp4ExpertBank3D w3_bank;  // [512, 2048, 256] U32 + [512, 2048, 64] U8

    // Independent shared expert operating on full 4096-d hidden input.
    LinearWeight shared_w1;  // FP8 [2048, 4096] (gate)
    LinearWeight shared_w2;  // FP8 [4096, 2048] (down)
    LinearWeight shared_w3;  // FP8 [2048, 4096] (up)
    LinearWeight packed_latent_shared;

    LatentMoeWeights()
        : e_score_correction_bias(Array(0.0f)),
          routed_scaling_factor_param(Array(0.0f)),
          latent_norm(Array(0.0f)) {}

    void pack_router() {
        if (packed_gate.out_dim != 0 || !ernie55_pack_moe_banks_enabled() ||
            mx::default_device() != mx::Device::gpu ||
            gate.out_dim != 512 || gate.in_dim != 4096 ||
            gate.format != WeightFormat::dense || gate_1.format != WeightFormat::dense ||
            gate.weight.dtype() != mx::bfloat16 || gate.weight.shape() != gate_1.weight.shape() ||
            gate_1.weight.dtype() != mx::bfloat16) {
            return;
        }

        Array joined = mx::concatenate({gate.weight, gate_1.weight}, 0);
        const int mid = gate.out_dim;
        const int width = gate.in_dim;
        // Row slices share the joined buffer and keep the exact decode path.
        Array first = mx::slice(joined, {0, 0}, {mid, width});
        Array second = mx::slice(joined, {mid, 0}, {2 * mid, width});
        mx::eval(joined, first, second);
        mx::synchronize();
        packed_gate = LinearWeight::make_dense(joined);
        gate = LinearWeight::make_dense(first);
        gate_1 = LinearWeight::make_dense(second);
    }

    void pack_shared_projections() {
        vf::bailing::pack_fp8_parts(packed_latent_shared,
                                    std::array{&fc1_latent_proj, &shared_w1, &shared_w3});
        pack_router();
    }

    size_t nbytes() const {
        const size_t gate_bytes = packed_gate.out_dim != 0
            ? packed_gate.nbytes() : gate.nbytes() + gate_1.nbytes();
        return gate_bytes +
               e_score_correction_bias.nbytes() + routed_scaling_factor_param.nbytes() +
               fc1_latent_proj.nbytes() + fc2_latent_proj.nbytes() + latent_norm.nbytes() +
               w1_bank.nbytes() + w2_bank.nbytes() + w3_bank.nbytes() +
               shared_w1.nbytes() + shared_w2.nbytes() + shared_w3.nbytes() +
               packed_latent_shared.nbytes();
    }
};

}  // namespace vf::ernie55
