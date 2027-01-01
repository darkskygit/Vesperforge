#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <mlx/mlx.h>

#include "dsv41_bf16_gemv.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "dsv41_packed_head.hpp"
#include "glm_mmap_embed.hpp"
#include "glm_router.hpp"
#include "nemochonk_dsa.hpp"
#include "nemochonk_gdp.hpp"
#include "nemochonk_moe.hpp"
#include "nemochonk_wide_residual.hpp"
#include "oqh_fwht.hpp"
#include "text_weights.hpp"

namespace vf::nemochonk {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kPrefillIndexerQueryTile = 128;
inline constexpr int kPrefillEvalBlockInterval = 4;
inline constexpr int kPrefillCohortMaxRows = 4096;

inline int dsa_decode_split_k(int active_keys) noexcept {
    if (active_keys <= 64) {
        return 1;
    }
    if (active_keys <= 192) {
        return 2;
    }
    if (active_keys <= 512) {
        return 4;
    }
    if (active_keys <= 1024) {
        return 8;
    }
    return 16;
}

enum class TensorDType : uint32_t {
    Bf16 = 0,
    F32 = 1,
    U32 = 2,
    U8 = 3,
    U16 = 4,
    F16 = 5,
};

struct TensorView {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    const int32_t* dims = nullptr;
    size_t rank = 0;
    uint32_t dtype = 0;

    Array copy() const;
};

enum class BlockKind : int32_t {
    GdpDense = 0,
    GdpOnly = 1,
    DsaMoe = 2,
    GdpMoe = 3,
};

struct FoldedBlockSpec {
    int32_t kind = 0;
    int32_t primary_sublayer = 0;
    int32_t secondary_sublayer = -1;
};

struct NativeConfig {
    int32_t vocab_size = 0;
    int32_t dim = 0;
    int32_t n_layers = 0;
    int32_t num_blocks = 0;
    int32_t max_position_embeddings = 0;
    float norm_eps = 1e-5f;
    int32_t wide_n_streams = 3;
    float wide_max_forget = 0.1f;
    float clamp_scale = 16.0f;
    int32_t shortcut_moe_pos1 = 1;
    int32_t unemb_logits_in_fp32 = 1;

    // Dense FFN (ffn.ffn.{w1,w2})
    int32_t dense_hidden_dim = 0;

    // GDP
    int32_t gdp_n_qk_heads = 0;
    int32_t gdp_n_v_heads = 0;
    int32_t gdp_qk_head_dim = 0;
    int32_t gdp_v_head_dim = 0;
    int32_t gdp_num_householder = 0;
    int32_t gdp_conv_kernel_size = 0;
    float gdp_l2_eps = 1e-6f;
    float gdp_beta_scale = 1.0f;
    float gdp_decay_lower_bound = 0.0f;
    int32_t gdp_has_decay_lower_bound = 0;

    // DSA (Sparse NoPE MQA and ReLU FP8 Lightning Indexer)
    int32_t dsa_n_heads = 0;
    int32_t dsa_head_dim = 0;
    int32_t dsa_idx_n_heads = 0;
    int32_t dsa_idx_head_dim = 0;
    int32_t dsa_idx_topk = 0;
    float dsa_layernorm_eps = 1e-6f;
    float dsa_softmax_scale = 0.0625f;

    // MoE
    int32_t moe_num_experts = 0;
    int32_t moe_top_k = 0;
    int32_t moe_n_groups = 1;
    int32_t moe_topk_groups = 1;
    float moe_route_scale = 1.0f;
    int32_t moe_norm_topk_prob = 1;
    // 0 selects Score (post-sigmoid), 1 selects Logit (pre-sigmoid).
    int32_t moe_router_bias_space = 0;
    int32_t moe_unbiased_renorm = 0;
    int32_t moe_latent_dim = 0;
    int32_t moe_latent_rms_norm = 1;
    int32_t moe_expert_hidden_dim = 0;
    int32_t moe_num_shared_experts = 0;
    int32_t moe_shared_hidden_dim = 0;

    // Companion quantization defaults
    int32_t default_affine_bits = 3;
    int32_t default_affine_group_size = 128;
    int32_t oqh_rot_block_in = 256;

    const FoldedBlockSpec* blocks = nullptr;
};

struct LinearWeight {
    enum class Kind : uint8_t {
        Empty,
        Bf16,
        Mxfp8,
        Affine,
        Trellis,
    };

    Kind kind = Kind::Empty;
    int out_features = 0;
    int in_features = 0;
    int bits = 0;
    int group_size = 0;
    std::optional<Array> weight;
    std::optional<Array> scales;
    std::optional<Array> biases;
    std::optional<TrellisLinearEntry> trellis;

    bool valid() const noexcept {
        switch (kind) {
        case Kind::Empty:
            return false;
        case Kind::Bf16:
            return weight.has_value();
        case Kind::Mxfp8:
            return weight.has_value() && scales.has_value();
        case Kind::Affine:
            return weight.has_value() && scales.has_value() && biases.has_value();
        case Kind::Trellis:
            return trellis.has_value();
        }
        return false;
    }
    size_t nbytes() const noexcept;
    Array project(const Array& x, bool exact_lanes) const;
};

struct GdpWeights {
    LinearWeight wq;
    LinearWeight wk;
    LinearWeight wv;
    LinearWeight w_beta;
    LinearWeight w_decay;
    LinearWeight wo_gate;
    LinearWeight wo;
    LinearWeight w_in_fused;
    int in_q_end = 0;
    int in_k_end = 0;
    int in_v_end = 0;
    int in_decay_end = 0;
    int in_beta_end = 0;
    int in_gate_end = 0;
    std::optional<Array> q_conv1d;
    std::optional<Array> k_conv1d;
    std::optional<Array> v_conv1d;
    std::optional<Array> a_log;
    std::optional<Array> dt_bias;
    std::optional<Array> o_norm;
};

// Row-exact BF16 GEMV for W=1..16 lanes, any N>=1, K>=128 with K % 128 == 0.
std::optional<Array> nc_bf16_gemv_row_exact(const Array& x2d, const Array& w);

struct DsaWeights {
    LinearWeight wq;
    LinearWeight wk;
    LinearWeight wv;
    LinearWeight wo;
    std::optional<Array> idx_q_input_norm_w;
    std::optional<Array> idx_q_input_norm_b;
    LinearWeight idx_wq_b;
    LinearWeight idx_wk;
    std::optional<Array> idx_k_norm_w;
    std::optional<Array> idx_k_norm_b;
    LinearWeight idx_weights_proj;
};

struct DenseFfnWeights {
    LinearWeight w1;
    LinearWeight w2;
};

struct MoeWeights {
    enum class BankKind : uint8_t {
        None,
        Mxfp4,
        Affine,
        AffineRotated,
        Trellis,
    };

    LinearWeight gate;
    std::optional<Array> expert_biases;
    LinearWeight shared_w1;
    LinearWeight shared_w2;
    LinearWeight routed_down_proj;
    std::optional<Array> routed_expert_norm;
    LinearWeight routed_up_proj;

    BankKind bank_kind = BankKind::None;
    int affine_bits = 3;
    int affine_group_size = 128;
    int rot_block_in = 256;
    std::optional<Array> w1_weight;
    std::optional<Array> w1_scales;
    std::optional<Array> w1_biases;
    std::optional<oqh::Mask> w1_mask;
    std::optional<Array> w2_weight;
    std::optional<Array> w2_scales;
    std::optional<Array> w2_biases;
    std::optional<oqh::Mask> w2_mask;
    std::optional<moe::TrellisMoe2MatBank> trellis_bank;
};

struct FoldedBlockWeights {
    BlockKind kind = BlockKind::GdpOnly;
    int primary_sublayer = 0;
    int secondary_sublayer = -1;

    std::optional<Array> attn_norm;
    std::optional<Array> attn_read_logit;
    std::optional<Array> attn_ret_logit;
    std::optional<Array> attn_wr_logit;

    std::optional<Array> ffn_norm;
    std::optional<Array> ffn_read_logit;
    std::optional<Array> ffn_ret_logit;
    std::optional<Array> ffn_wr_logit;

    std::optional<Array> shortcut_moe_norm;
    std::optional<Array> shortcut_moe_read_logit;
    std::optional<Array> shortcut_moe_ret_logit;
    std::optional<Array> shortcut_moe_wr_logit;

    GdpWeights gdp;
    DsaWeights dsa;
    DenseFfnWeights dense_ffn;
    MoeWeights moe;
};

// Lossless host packer matching src/nemochonk_loader.rs::pack_block_fp8_to_mxfp8.
std::pair<Array, Array> pack_block_fp8_to_mxfp8(const Array& weight_bf16, const Array& qscale);

struct NemoChonkModel {
    NativeConfig cfg{};
    std::vector<FoldedBlockSpec> block_specs;
    std::vector<FoldedBlockWeights> blocks;
    std::vector<int> sublayer_to_block;
    std::vector<bool> sublayer_is_secondary;

    std::optional<Array> embed_tokens;
    glm_mmap_embed::Source streamed_embed;
    glm_mmap_embed::Source streamed_embed_standby;
    uint64_t evicted_embed_bytes = 0;

    std::optional<Array> wide_residual_out_logit;
    std::optional<Array> final_norm;
    std::optional<Array> lm_head;
    std::optional<dsv41::packed_head::PackedHead> packed_lm_head;

    explicit NemoChonkModel(const NativeConfig& config);

    void load_tensor(std::string_view name, const TensorView& view);
    void load_array(std::string name, Array arr);
    void load_mxfp8_linear(
        std::string_view weight_name,
        const TensorView& packed_u32,
        const TensorView& scales_u8);
    void load_mxfp8_arrays(std::string weight_name, Array packed_u32, Array scales_u8);
    void load_mxfp8_from_bf16_qscale(
        std::string_view weight_name,
        const TensorView& weight_bf16,
        const TensorView& qscale_view);
    void load_affine_linear(
        std::string_view weight_name,
        const TensorView& packed_u32,
        const TensorView& scales_bf16,
        const TensorView& biases_bf16,
        int bits,
        int group_size);
    void load_affine_arrays(
        std::string weight_name,
        Array packed_u32,
        Array scales_bf16,
        Array biases_bf16,
        int bits,
        int group_size);
    uint32_t* allocate_mxfp4_expert_bank(
        int sublayer,
        int matrix_idx,
        uint8_t** out_scales,
        size_t* out_words,
        size_t* out_scale_bytes);
    bool try_load_packed_lm_head(int fd, uint64_t offset);
    bool install_embedding(glm_mmap_embed::Source source, bool active);
    uint64_t evict_embedding();
    uint64_t resident_embed_bytes() const noexcept;
    void finish();
    uint64_t weight_bytes() const noexcept;

    Array embed_ids(std::span<const uint32_t> ids) const;
    Array project_lm_head(const Array& h_norm, bool exact_lanes) const;

private:
    struct PendingMxfp8 {
        Array weight;
        Array scales;
    };
    struct PendingAffine {
        Array weight;
        Array scales;
        Array biases;
        int bits = 0;
        int group_size = 0;
    };
    std::map<std::string, Array, std::less<>> tensors_;
    std::map<std::string, PendingMxfp8, std::less<>> mxfp8_linears_;
    std::map<std::string, PendingAffine, std::less<>> affine_linears_;
    uint64_t total_weight_bytes_ = 0;
    bool finished_ = false;
};

struct GdpBlockState {
    std::optional<Array> s_state;
    std::optional<Array> conv_q;
    std::optional<Array> conv_k;
    std::optional<Array> conv_v;
};

struct GdpMark {
    std::optional<Array> s_state;
    std::optional<Array> conv_q;
    std::optional<Array> conv_k;
    std::optional<Array> conv_v;
};

struct DsaMark {
    int length = 0;
};

struct NemoChonkMark {
    int position = 0;
    std::vector<GdpMark> gdp_marks;
    std::vector<DsaMark> dsa_marks;
};

struct NemoChonkSession {
    int max_context = 0;
    int position = 0;
    std::vector<GdpBlockState> gdp_states;
    std::vector<dsa::DsaKvCache> dsa_caches;
    std::vector<int> block_state_ordinal;

    static NemoChonkSession create(const NemoChonkModel& model, int max_context);
    void set_context_limit(const NemoChonkModel& model, int max_context);
    void reset();
    NemoChonkMark capture_mark() const;
    void restore_mark(const NemoChonkMark& mark);
    bool same_dsa_buffers(const NemoChonkSession& other) const noexcept;
    void visit_state_arrays(const std::function<void(const Array&)>& fn) const;
};

struct PrefillLane {
    NemoChonkSession* session = nullptr;
    std::span<const uint32_t> tokens;
    bool logits_needed = true;
};

Array forward_prefill(
    const NemoChonkModel& model,
    NemoChonkSession& session,
    std::span<const uint32_t> tokens,
    bool return_all_logits = false,
    bool logits_needed = true);

std::vector<std::optional<Array>> forward_prefill_cohort(
    const NemoChonkModel& model,
    std::span<const PrefillLane> lanes);

Array forward_decode_batch(
    const NemoChonkModel& model,
    std::span<NemoChonkSession* const> lanes,
    std::span<const uint32_t> tokens);

} // namespace vf::nemochonk
