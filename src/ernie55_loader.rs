//! Checkpoint layout and bounded host streaming for ERNIE 5.5 Flash Preview.

use crate::aligned_io::{AlignedScratch, enable_nocache, pread_aligned, pread_aligned_uninit};
use crate::deepseek41_loader::FileIdentity;
use serde::{Deserialize, Deserializer, de};
use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, File},
    mem::MaybeUninit,
    ops::Range,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

const SHARD_COUNT: usize = 128;
const TRUNK_WEIGHT_BYTES: u64 = 154_851_592_556;
const DSPARK_WEIGHT_BYTES: u64 = 11_031_006_620;
const EXPERTS: usize = 512;
const EXPERT_ROWS: usize = 2048;
const PACKED_COLS: usize = 256;
const SCALE_COLS: usize = 64;
const LAYERS: usize = 43;
const DRAFT_STAGES: usize = 3;

macro_rules! require_config {
    ($config:expr, $($field:ident = $expected:expr,)*) => {
        $(
            if $config.$field != $expected {
                return Err(format!("{} expects {:?}, got {:?}", stringify!($field), $expected, $config.$field));
            }
        )*
    };
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ernie55RopeScaling {
    pub beta_fast: usize,
    pub beta_slow: usize,
    pub factor: usize,
    pub original_max_position_embeddings: usize,
    #[serde(rename = "type")]
    pub kind: String,
}

impl Ernie55RopeScaling {
    fn validate(&self) -> Result<(), String> {
        require_config!(
            self,
            beta_fast = 32,
            beta_slow = 1,
            factor = 16,
            original_max_position_embeddings = 65536,
            kind = "yarn",
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ernie55Quantization {
    pub activation_scheme: String,
    pub fmt: String,
    pub quant_method: String,
    pub expert_dtype: String,
    pub scale_fmt: String,
    pub weight_block_size: Vec<usize>,
}

impl Ernie55Quantization {
    fn validate(&self) -> Result<(), String> {
        require_config!(
            self,
            activation_scheme = "dynamic",
            fmt = "e4m3",
            quant_method = "fp8",
            expert_dtype = "mxfp4",
            scale_fmt = "ue8m0",
            weight_block_size = [128, 128],
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ernie55Config {
    pub activation_situ_beta: f64,
    pub activation_situ_linear_beta: f64,
    pub add_full_attention_sink_bias: bool,
    pub architectures: Vec<String>,
    pub attention_bias: bool,
    pub bos_token_id: usize,
    pub compress_ratios: Vec<i32>,
    pub compress_rope_theta: f64,
    pub csa_dense_mode: bool,
    pub dspark_block_size: usize,
    pub dspark_markov_rank: usize,
    pub dspark_noise_token_id: usize,
    pub dspark_target_layer_ids: Vec<usize>,
    pub enable_hyper_connections: bool,
    pub eos_token_id: usize,
    pub experimental_attention_variant: String,
    pub first_k_dense_replace: usize,
    pub gated_attn_act: String,
    pub gated_attn_use_q_lora: bool,
    pub gated_linear_unit: bool,
    pub hc_eps: f64,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hca_rope_type: String,
    pub head_dim: usize,
    pub hidden_act: String,
    pub hidden_size: usize,
    pub hybrid_mla_attention: String,
    pub hybrid_mla_kv_lora_rank: usize,
    pub hybrid_mla_num_attention_heads: usize,
    pub hybrid_mla_num_key_value_heads: usize,
    pub hybrid_mla_q_lora_rank: usize,
    pub hybrid_mla_qk_nope_head_dim: usize,
    pub hybrid_mla_qk_rope_head_dim: usize,
    pub hybrid_mla_v_head_dim: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    pub index_topk: usize,
    pub intermediate_size: usize,
    pub kv_lora_rank: usize,
    pub latent_moe_use_norm: bool,
    pub max_position_embeddings: usize,
    pub model_type: String,
    pub moe_group_experts: bool,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub moe_layer_freq: usize,
    pub moe_shared_expert_gate: bool,
    pub moe_split_feature_routing: bool,
    pub moe_token_dispatcher_type: String,
    pub mqa_split_kv_b_proj: bool,
    pub mtp_shared_last_layer: bool,
    pub multimax: String,
    pub n_group: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub norm_topk_prob: bool,
    pub num_attention_heads: usize,
    pub num_experts_per_tok: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub num_nextn_predict_layers: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub pad_token_id: usize,
    pub q_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_norm_type: String,
    pub qk_pos_emb_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_interleave: bool,
    pub rope_scaling: Ernie55RopeScaling,
    pub rope_theta: usize,
    pub rope_type: String,
    pub rotary_base: usize,
    pub rotary_percent: f64,
    pub routed_scaling_factor: f64,
    pub routed_scaling_factor_learnable: bool,
    pub scoring_func: String,
    pub sliding_window: usize,
    pub tie_word_embeddings: bool,
    pub topk_group: usize,
    pub topk_method: String,
    pub torch_dtype: String,
    pub transformers_version: String,
    pub use_attn_merger: bool,
    pub use_bias: bool,
    pub use_cache: bool,
    pub use_dense_mtp: bool,
    pub use_fast_hadamard: bool,
    pub use_gated_attn: bool,
    pub use_mla: bool,
    pub use_qk_norm: bool,
    pub use_vha_attention: bool,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub quantization_config: Ernie55Quantization,
}

impl Ernie55Config {
    pub fn recognizes(config: &serde_json::Value) -> bool {
        config["model_type"].as_str() == Some("ernie5_5_moe")
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let config: Self =
            serde_json::from_slice(bytes).map_err(|err| format!("ERNIE 5.5 config: {err}"))?;
        config.validate()?;
        Ok(config)
    }
    fn validate(&self) -> Result<(), String> {
        require_config!(
            self,
            activation_situ_beta = 4.0,
            activation_situ_linear_beta = 25.0,
            add_full_attention_sink_bias = true,
            architectures = ["Ernie5_5_MoeForCausalLM"],
            attention_bias = false,
            bos_token_id = 1,
            compress_ratios = [
                128, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128,
                128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128,
                128, -2, 128, 128, 128, 128, 128, 128, -2
            ],
            compress_rope_theta = 160000.0,
            csa_dense_mode = true,
            dspark_block_size = 7,
            dspark_markov_rank = 256,
            dspark_noise_token_id = 1024,
            dspark_target_layer_ids = [40, 41, 42],
            enable_hyper_connections = true,
            eos_token_id = 2,
            experimental_attention_variant = "dsv4_hybrid",
            first_k_dense_replace = 1,
            gated_attn_act = "sigmoid",
            gated_attn_use_q_lora = true,
            gated_linear_unit = true,
            hc_eps = 1e-06,
            hc_mult = 4,
            hc_sinkhorn_iters = 20,
            hca_rope_type = "yarn",
            head_dim = 512,
            hidden_act = "situ",
            hidden_size = 4096,
            hybrid_mla_attention = "mqa_dsa",
            hybrid_mla_kv_lora_rank = 512,
            hybrid_mla_num_attention_heads = 64,
            hybrid_mla_num_key_value_heads = 64,
            hybrid_mla_q_lora_rank = 1024,
            hybrid_mla_qk_nope_head_dim = 192,
            hybrid_mla_qk_rope_head_dim = 64,
            hybrid_mla_v_head_dim = 256,
            index_head_dim = 128,
            index_n_heads = 64,
            index_topk = 2048,
            intermediate_size = 14336,
            kv_lora_rank = 512,
            latent_moe_use_norm = true,
            model_type = "ernie5_5_moe",
            moe_group_experts = false,
            moe_intermediate_size = 2048,
            moe_latent_size = 2048,
            moe_layer_freq = 1,
            moe_shared_expert_gate = false,
            moe_split_feature_routing = true,
            moe_token_dispatcher_type = "deepep",
            mqa_split_kv_b_proj = true,
            mtp_shared_last_layer = true,
            multimax = "lm_head",
            n_group = 1,
            n_routed_experts = 512,
            n_shared_experts = 1,
            norm_topk_prob = true,
            num_attention_heads = 64,
            num_experts_per_tok = 10,
            num_hidden_layers = 43,
            num_key_value_heads = 1,
            num_nextn_predict_layers = 0,
            o_groups = 8,
            o_lora_rank = 1024,
            pad_token_id = 0,
            q_lora_rank = 1024,
            qk_nope_head_dim = 448,
            qk_norm_type = "per_head",
            qk_pos_emb_head_dim = 64,
            qk_rope_head_dim = 64,
            rms_norm_eps = 1e-06,
            rope_interleave = true,
            rope_theta = 8000000,
            rope_type = "rope",
            rotary_base = 8000000,
            rotary_percent = 1.0,
            routed_scaling_factor = 3.0,
            routed_scaling_factor_learnable = true,
            scoring_func = "sigmoid",
            sliding_window = 128,
            tie_word_embeddings = false,
            topk_group = 1,
            topk_method = "noaux_tc",
            torch_dtype = "bfloat16",
            transformers_version = "4.46.1",
            use_attn_merger = true,
            use_bias = false,
            use_cache = true,
            use_dense_mtp = false,
            use_fast_hadamard = true,
            use_gated_attn = true,
            use_mla = false,
            use_qk_norm = true,
            use_vha_attention = true,
            v_head_dim = 512,
            vocab_size = 201216,
        );
        if self.max_position_embeddings == 0 {
            return Err("max_position_embeddings must be positive".into());
        }
        self.rope_scaling
            .validate()
            .map_err(|err| format!("rope_scaling.{err}"))?;
        self.quantization_config
            .validate()
            .map_err(|err| format!("quantization_config.{err}"))?;
        Ok(())
    }
}

const TRUNK_GLOBAL: &[Spec] = &[
    Spec::raw("lm_head.weight", DType::Bf16, &[201216, 4096]),
    Spec::raw("model.embed_tokens.weight", DType::Bf16, &[201216, 4096]),
    Spec::raw("model.lm_head.multimax_ranges", DType::Bf16, &[4]),
    Spec::raw("model.lm_head.multimax_ts", DType::Bf16, &[4]),
    Spec::raw("model.mhc_contract.hc_head_base", DType::F32, &[4]),
    Spec::raw("model.mhc_contract.hc_head_fn", DType::F32, &[16384, 4]),
    Spec::raw("model.mhc_contract.hc_head_scale", DType::F32, &[1]),
    Spec::raw("model.norm.weight", DType::Bf16, &[4096]),
];

const DRAFT_GLOBAL: &[Spec] = &[
    Spec::raw(
        "model.mtp.confidence_head.projection.weight",
        DType::Bf16,
        &[1, 4352],
    ),
    Spec::raw("model.mtp.feature_norm.weight", DType::Bf16, &[4096]),
    Spec::fp8("model.mtp.feature_projection", ".weight", [4096, 12288]),
    Spec::raw(
        "model.mtp.markov_head.markov_w1.weight",
        DType::Bf16,
        &[256, 201216],
    ),
    Spec::raw(
        "model.mtp.markov_head.markov_w2.weight",
        DType::Bf16,
        &[201216, 256],
    ),
    Spec::raw("model.mtp.mhc_contract.hc_head_base", DType::F32, &[4]),
    Spec::raw("model.mtp.mhc_contract.hc_head_fn", DType::F32, &[16384, 4]),
    Spec::raw("model.mtp.mhc_contract.hc_head_scale", DType::F32, &[1]),
    Spec::raw("model.mtp.norm.weight", DType::Bf16, &[4096]),
];

const BLOCK: &[Spec] = &[
    Spec::raw("input_layernorm.weight", DType::Bf16, &[4096]),
    Spec::raw("mlp_hyper_connection.alpha_post", DType::F32, &[1]),
    Spec::raw("mlp_hyper_connection.alpha_pre", DType::F32, &[1]),
    Spec::raw("mlp_hyper_connection.alpha_res", DType::F32, &[1]),
    Spec::raw("mlp_hyper_connection.bias", DType::F32, &[24]),
    Spec::raw(
        "mlp_hyper_connection.mapping_proj.weight",
        DType::F32,
        &[16384, 24],
    ),
    Spec::raw("post_attention_layernorm.weight", DType::Bf16, &[4096]),
    Spec::raw(
        "self_attention_hyper_connection.alpha_post",
        DType::F32,
        &[1],
    ),
    Spec::raw(
        "self_attention_hyper_connection.alpha_pre",
        DType::F32,
        &[1],
    ),
    Spec::raw(
        "self_attention_hyper_connection.alpha_res",
        DType::F32,
        &[1],
    ),
    Spec::raw("self_attention_hyper_connection.bias", DType::F32, &[24]),
    Spec::raw(
        "self_attention_hyper_connection.mapping_proj.weight",
        DType::F32,
        &[16384, 24],
    ),
];

const MOE: &[Spec] = &[
    Spec::raw(
        "block_sparse_moe.e_score_correction_bias",
        DType::F32,
        &[512],
    ),
    Spec::fp8("block_sparse_moe.fc1_latent_proj", ".weight", [2048, 4096]),
    Spec::fp8("block_sparse_moe.fc2_latent_proj", ".weight", [4096, 2048]),
    Spec::raw(
        "block_sparse_moe.gate.routed_scaling_factor_param",
        DType::F32,
        &[512],
    ),
    Spec::raw("block_sparse_moe.gate.weight", DType::Bf16, &[512, 4096]),
    Spec::raw("block_sparse_moe.gate.weight_1", DType::Bf16, &[512, 4096]),
    Spec::raw("block_sparse_moe.latent_norm.weight", DType::Bf16, &[2048]),
    Spec::fp8(
        "block_sparse_moe.shared_experts.w1",
        ".weight",
        [2048, 4096],
    ),
    Spec::fp8(
        "block_sparse_moe.shared_experts.w2",
        ".weight",
        [4096, 2048],
    ),
    Spec::fp8(
        "block_sparse_moe.shared_experts.w3",
        ".weight",
        [2048, 4096],
    ),
];

const VHA: &[Spec] = &[
    Spec::raw("self_attn.vha_postmix_U", DType::Bf16, &[64, 16]),
    Spec::raw("self_attn.vha_postmix_V", DType::Bf16, &[64, 16]),
];

const SWA: &[Spec] = &[
    Spec::raw("self_attn.core_attention.attn_sink", DType::F32, &[64]),
    Spec::fp8("self_attn.gate_proj", ".weight", [8192, 1024]),
    Spec::raw("self_attn.kv_layernorm.weight", DType::Bf16, &[512]),
    Spec::fp8("self_attn.linear_kv_proj", ".weight", [512, 4096]),
    Spec::fp8("self_attn.linear_o_group_proj", "", [8192, 4096]),
    Spec::fp8("self_attn.linear_q_down_proj", ".weight", [1024, 4096]),
    Spec::fp8("self_attn.linear_q_up_proj", ".weight", [32768, 1024]),
    Spec::fp8("self_attn.o_proj", ".weight", [4096, 8192]),
    Spec::raw("self_attn.q_layernorm.weight", DType::Bf16, &[1024]),
];

const HCA: &[Spec] = &[
    Spec::raw(
        "self_attn.core_attention.compressor.ape",
        DType::F32,
        &[128, 512],
    ),
    Spec::raw(
        "self_attn.core_attention.compressor.linear_wgate.weight",
        DType::Bf16,
        &[512, 4096],
    ),
    Spec::raw(
        "self_attn.core_attention.compressor.linear_wkv.weight",
        DType::Bf16,
        &[512, 4096],
    ),
    Spec::raw(
        "self_attn.core_attention.compressor.norm.weight",
        DType::Bf16,
        &[512],
    ),
];

const MLA: &[Spec] = &[
    Spec::raw(
        "self_attn.core_attention.indexer.k_norm.bias",
        DType::Bf16,
        &[128],
    ),
    Spec::raw(
        "self_attn.core_attention.indexer.k_norm.weight",
        DType::Bf16,
        &[128],
    ),
    Spec::raw(
        "self_attn.core_attention.indexer.weights_proj.weight",
        DType::Bf16,
        &[64, 4096],
    ),
    Spec::raw(
        "self_attn.core_attention.indexer.wk.weight",
        DType::Bf16,
        &[128, 4096],
    ),
    Spec::fp8(
        "self_attn.core_attention.indexer.wq_b",
        ".weight",
        [8192, 1024],
    ),
    Spec::raw(
        "self_attn.core_attention.softmax_offset",
        DType::Bf16,
        &[64],
    ),
    Spec::fp8("self_attn.gate_proj", ".weight", [16384, 1024]),
    Spec::raw("self_attn.kv_a_layernorm.weight", DType::Bf16, &[512]),
    Spec::fp8("self_attn.kv_a_proj_with_mqa", ".weight", [576, 4096]),
    Spec::fp8("self_attn.kv_b_proj", ".weight", [28672, 512]),
    Spec::fp8("self_attn.o_proj", ".weight", [4096, 16384]),
    Spec::raw("self_attn.q_a_layernorm.weight", DType::Bf16, &[1024]),
    Spec::fp8("self_attn.q_a_proj", ".weight", [1024, 4096]),
    Spec::fp8("self_attn.q_b_proj", ".weight", [16384, 1024]),
];

const DENSE: &[Spec] = &[
    Spec::fp8("mlp.down_proj", ".weight", [4096, 14336]),
    Spec::fp8("mlp.gate_proj", ".weight", [14336, 4096]),
    Spec::fp8("mlp.up_proj", ".weight", [14336, 4096]),
];

const FLASHINDEXER: &[Spec] = &[
    Spec::raw(
        "self_attn.core_attention.indexer.flashindexer_bias",
        DType::Bf16,
        &[64],
    ),
    Spec::raw(
        "self_attn.core_attention.indexer.linear_gate.weight",
        DType::Bf16,
        &[64, 4096],
    ),
];

/// Tensor ownership follows the checkpoint namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Owner {
    TrunkGlobal,
    Trunk(usize),
    DraftGlobal,
    Draft(usize),
    FlashIndexer(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Projection {
    Gate,
    Down,
    Up,
}

impl Projection {
    const ALL: [Self; 3] = [Self::Gate, Self::Down, Self::Up];

    fn checkpoint_name(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Down => "w2",
            Self::Up => "w3",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum DType {
    #[serde(rename = "BF16")]
    Bf16,
    F32,
    I8,
    #[serde(rename = "F8_E4M3")]
    Fp8,
    #[serde(rename = "F8_E8M0")]
    E8m0,
}

impl DType {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::I8 => "I8",
            Self::Fp8 => "F8_E4M3",
            Self::E8m0 => "F8_E8M0",
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I8 | Self::Fp8 | Self::E8m0 => 1,
        }
    }
}

enum Spec {
    Raw(&'static str, DType, &'static [usize]),
    Fp8(&'static str, &'static str, [usize; 2]),
}

impl Spec {
    const fn raw(name: &'static str, dtype: DType, shape: &'static [usize]) -> Self {
        Self::Raw(name, dtype, shape)
    }

    const fn fp8(name: &'static str, suffix: &'static str, shape: [usize; 2]) -> Self {
        Self::Fp8(name, suffix, shape)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPart {
    pub expert: usize,
    pub projection: Projection,
    pub scale: bool,
}

#[derive(Debug)]
pub struct TensorSpec {
    pub owner: Owner,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub expert: Option<ExpertPart>,
}

impl TensorSpec {
    pub fn bytes(&self) -> usize {
        self.dtype.bytes() * self.shape.iter().product::<usize>()
    }
}

/// The complete supported layout, including a separate catalog for optional FlashIndexer weights.
pub fn checkpoint_layout(sidecar: bool) -> BTreeMap<String, TensorSpec> {
    let mut layout = BTreeMap::new();
    if sidecar {
        for layer in (7..LAYERS).step_by(7) {
            add_specs(
                &mut layout,
                &format!("model.layers.{layer}."),
                Owner::FlashIndexer(layer),
                FLASHINDEXER,
            );
        }
        return layout;
    }

    add_specs(&mut layout, "", Owner::TrunkGlobal, TRUNK_GLOBAL);
    add_specs(&mut layout, "", Owner::DraftGlobal, DRAFT_GLOBAL);
    for layer in 0..LAYERS {
        let owner = Owner::Trunk(layer);
        let prefix = format!("model.layers.{layer}.");
        add_specs(&mut layout, &prefix, owner, BLOCK);
        add_specs(&mut layout, &prefix, owner, VHA);
        if layer != 0 && layer % 7 == 0 {
            add_specs(&mut layout, &prefix, owner, MLA);
        } else {
            add_specs(&mut layout, &prefix, owner, SWA);
            add_specs(&mut layout, &prefix, owner, HCA);
        }
        if layer == 0 {
            add_specs(&mut layout, &prefix, owner, DENSE);
        } else {
            add_moe(&mut layout, &prefix, owner);
        }
    }
    for stage in 0..DRAFT_STAGES {
        let owner = Owner::Draft(stage);
        let prefix = format!("model.mtp.{stage}.");
        add_specs(&mut layout, &prefix, owner, BLOCK);
        add_specs(&mut layout, &prefix, owner, VHA);
        add_specs(&mut layout, &prefix, owner, SWA);
        add_moe(&mut layout, &prefix, owner);
    }
    layout
}

fn add_specs(
    layout: &mut BTreeMap<String, TensorSpec>,
    prefix: &str,
    owner: Owner,
    specs: &[Spec],
) {
    for spec in specs {
        let mut insert = |name, dtype, shape| {
            layout.insert(
                name,
                TensorSpec {
                    owner,
                    dtype,
                    shape,
                    expert: None,
                },
            );
        };
        match *spec {
            Spec::Raw(name, dtype, shape) => {
                insert(format!("{prefix}{name}"), dtype, shape.to_vec())
            }
            Spec::Fp8(name, suffix, [rows, cols]) => {
                insert(
                    format!("{prefix}{name}{suffix}"),
                    DType::Fp8,
                    vec![rows, cols],
                );
                insert(
                    format!("{prefix}{name}{suffix}_scale_inv"),
                    DType::F32,
                    vec![rows.div_ceil(128), cols.div_ceil(128)],
                );
            }
        }
    }
}

fn add_moe(layout: &mut BTreeMap<String, TensorSpec>, prefix: &str, owner: Owner) {
    add_specs(layout, prefix, owner, MOE);
    for expert in 0..EXPERTS {
        for projection in Projection::ALL {
            let name = projection.checkpoint_name();
            for (suffix, dtype, cols, scale) in [
                ("weight", DType::I8, PACKED_COLS * 4, false),
                ("weight_scale_inv", DType::E8m0, SCALE_COLS, true),
            ] {
                layout.insert(
                    format!("{prefix}block_sparse_moe.experts.{expert}.{name}.{suffix}"),
                    TensorSpec {
                        owner,
                        dtype,
                        shape: vec![EXPERT_ROWS, cols],
                        expert: Some(ExpertPart {
                            expert,
                            projection,
                            scale,
                        }),
                    },
                );
            }
        }
    }
}

struct UniqueMap<V>(BTreeMap<String, V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for UniqueMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor<V>(std::marker::PhantomData<V>);
        impl<'de, V: Deserialize<'de>> de::Visitor<'de> for Visitor<V> {
            type Value = UniqueMap<V>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with unique keys")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut entries = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, V>()? {
                    match entries.entry(key) {
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            entry.insert(value);
                        }
                        std::collections::btree_map::Entry::Occupied(entry) => {
                            return Err(de::Error::custom(format!(
                                "duplicate key {}",
                                entry.key()
                            )));
                        }
                    }
                }
                Ok(UniqueMap(entries))
            }
        }
        deserializer.deserialize_map(Visitor(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    metadata: IndexMetadata,
    weight_map: UniqueMap<String>,
}

#[derive(Deserialize)]
struct IndexMetadata {
    total_size: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeaderEntry {
    dtype: DType,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HeaderRecord {
    Tensor(HeaderEntry),
    Metadata(UniqueMap<String>),
}

struct Shard {
    path: PathBuf,
    identity: FileIdentity,
}

impl Shard {
    fn open(&self) -> Result<File, String> {
        let file = open_file(&self.path)?;
        self.verify(&file)?;
        enable_nocache(&file, &self.path)?;
        Ok(file)
    }

    fn verify(&self, file: &File) -> Result<(), String> {
        if FileIdentity::of(file).map_err(|err| err.to_string())? != self.identity {
            return Err(format!("checkpoint shard changed: {}", self.path.display()));
        }
        Ok(())
    }
}

fn open_file(path: &Path) -> Result<File, String> {
    File::open(path).map_err(|err| format!("{}: {err}", path.display()))
}

#[derive(Debug)]
pub struct Tensor {
    pub spec: TensorSpec,
    pub range: Range<u64>,
    pub(crate) shard: usize,
}

/// A manifest holds only validated headers and file identities.
pub struct Ernie55Manifest {
    pub config: Ernie55Config,
    metadata: (Vec<u8>, Vec<u8>),
    tensors: BTreeMap<String, Tensor>,
    shards: Vec<Shard>,
}

impl Ernie55Manifest {
    pub fn inspect(directory: &Path) -> Result<Self, String> {
        let json = |name| fs::read(directory.join(name)).map_err(|err| format!("{name}: {err}"));
        let metadata = (json("config.json")?, json("model.safetensors.index.json")?);
        let config = Ernie55Config::parse(&metadata.0)?;
        let index: Index = serde_json::from_slice(&metadata.1)
            .map_err(|err| format!("ERNIE 5.5 weight index: {err}"))?;
        if index.metadata.total_size != TRUNK_WEIGHT_BYTES + DSPARK_WEIGHT_BYTES {
            return Err(format!(
                "unsupported checkpoint payload size {}",
                index.metadata.total_size
            ));
        }
        let names: BTreeMap<_, _> = (1..=SHARD_COUNT)
            .map(|number| {
                (
                    format!("model-{number:05}-of-{SHARD_COUNT:05}.safetensors"),
                    number - 1,
                )
            })
            .collect();
        let mut layout = checkpoint_layout(false);
        let mut by_shard: Vec<BTreeMap<String, TensorSpec>> =
            (0..SHARD_COUNT).map(|_| BTreeMap::new()).collect();
        for (key, name) in index.weight_map.0 {
            let &shard = names
                .get(&name)
                .ok_or_else(|| format!("{key}: unexpected shard {name}"))?;
            let spec = layout
                .remove(&key)
                .ok_or_else(|| format!("unexpected checkpoint tensor {key}"))?;
            by_shard[shard].insert(key, spec);
        }
        if let Some((key, _)) = layout.first_key_value() {
            return Err(format!("checkpoint index is missing {key}"));
        }

        let mut shards = Vec::with_capacity(SHARD_COUNT + 1);
        let mut tensors = BTreeMap::new();
        for (name, shard) in names {
            let expected = std::mem::take(&mut by_shard[shard]);
            if expected.is_empty() {
                return Err(format!("checkpoint index does not use shard {name}"));
            }
            shards.push(
                inspect_shard(directory.join(&name), shard, expected, &mut tensors)
                    .map_err(|err| format!("{name}: {err}"))?,
            );
        }
        let sidecar_name = "flashindexer/flashindexer.safetensors";
        let sidecar = directory.join(sidecar_name);
        if sidecar
            .try_exists()
            .map_err(|err| format!("{sidecar_name}: {err}"))?
        {
            shards.push(
                inspect_shard(sidecar, SHARD_COUNT, checkpoint_layout(true), &mut tensors)
                    .map_err(|err| format!("{sidecar_name}: {err}"))?,
            );
        }
        Ok(Self {
            config,
            metadata,
            tensors,
            shards,
        })
    }

    pub(crate) fn pin_source(&self, root: &Path) -> Result<crate::session_cache::PinnedSource, String> {
        let files = self.shards[..SHARD_COUNT].iter().map(|shard| {
            let pinned = crate::deepseek41_loader::PinnedShard::new(shard.open()?).map_err(|e| e.to_string())?;
            shard.verify(&pinned.file)?;
            Ok((shard.path.file_name().unwrap().into(), pinned))
        }).collect::<Result<_, String>>()?;
        let (config, index) = self.metadata.clone();
        Ok(crate::session_cache::PinnedSource::safetensors(root, config, index, files))
    }

    pub(crate) fn open_embedding(&self, cache_bytes: usize) -> Result<Box<crate::engram_stream::StreamEmbed>, String> {
        let tensor = &self.tensors["model.embed_tokens.weight"];
        let shard = &self.shards[tensor.shard];
        let pinned = crate::deepseek41_loader::PinnedShard::new(shard.open()?).map_err(|e| e.to_string())?;
        shard.verify(&pinned.file)?;
        crate::glm_embed::dense_bf16(&pinned, tensor.range.start, self.config.vocab_size,
            self.config.hidden_size, cache_bytes).map_err(|e| e.to_string())
    }

    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.tensors
    }

    /// Read any tensor, including ordinary FP8 blocks and their F32 scales, into caller storage.
    pub fn read_tensor_into(&self, name: &str, output: &mut [u8]) -> Result<(), String> {
        self.read_tensor_into_with_scratch(name, output, &mut AlignedScratch::new())
    }

    pub(crate) fn read_tensor_into_with_scratch(
        &self,
        name: &str,
        output: &mut [u8],
        scratch: &mut AlignedScratch,
    ) -> Result<(), String> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("unknown tensor {name}"))?;
        if output.len() != tensor.spec.bytes() {
            return Err(format!(
                "{name}: expected {} output bytes",
                tensor.spec.bytes()
            ));
        }
        self.with_tensor_file(tensor, |file| {
            pread_aligned(
                file,
                self.shards[tensor.shard].identity.size,
                tensor.range.start,
                output,
                scratch,
            )
            .map_err(|err| format!("{name}: {err}"))
        })
    }

    pub(crate) fn with_tensor_file<T>(
        &self, tensor: &Tensor, read: impl FnOnce(&File) -> Result<T, String>,
    ) -> Result<T, String> {
        let shard = &self.shards[tensor.shard];
        let file = shard.open()?;
        let result = read(&file);
        shard.verify(&file)?;
        result
    }

    /// Stage one complete projection at a time and move its only buffers to the callback.
    pub fn stream_expert_banks(
        &self,
        mut on_trunk: impl FnMut(ExpertBank) -> Result<(), String>,
        mut on_draft: Option<&mut dyn FnMut(ExpertBank) -> Result<(), String>>,
    ) -> Result<(), String> {
        let mut scratch = AlignedScratch::new();
        self.walk_expert_banks(on_draft.is_some(), |owner, projection, parts| {
            let bank = assemble_bank(&self.shards, owner, projection, parts, &mut scratch)?;
            match owner {
                Owner::Trunk(_) => on_trunk(bank),
                Owner::Draft(_) => on_draft.as_mut().expect("draft callback was selected")(bank),
                _ => unreachable!("only layer tensors contain routed experts"),
            }
        })
    }

    /// Fill the runtime's final storage directly, one complete projection at a time.
    pub(crate) async fn stream_expert_banks_into(
        &self,
        include_dspark: bool,
        mut on_bank: impl AsyncFnMut(
            Owner,
            Projection,
            usize,
            usize,
            ExpertBankSource<'_>,
        ) -> Result<(), String>,
    ) -> Result<(), String> {
        for ((owner, projection), mut parts) in self.expert_banks(include_dspark) {
            parts.sort_unstable_by_key(|(_, tensor, _)| (tensor.shard, tensor.range.start));
            validate_bank(owner, projection, &parts)?;
            on_bank(
                owner,
                projection,
                WEIGHT_WORDS,
                SCALE_BYTES,
                ExpertBankSource {
                    shards: &self.shards,
                    parts: &parts,
                },
            )
            .await?;
            crate::text::yield_load_step().await;
        }
        Ok(())
    }

    fn walk_expert_banks(
        &self,
        include_dspark: bool,
        mut visit: impl FnMut(Owner, Projection, &[BankPart<'_>]) -> Result<(), String>,
    ) -> Result<(), String> {
        for ((owner, projection), mut parts) in self.expert_banks(include_dspark) {
            parts.sort_unstable_by_key(|(_, tensor, _)| (tensor.shard, tensor.range.start));
            visit(owner, projection, &parts)?;
        }
        Ok(())
    }

    fn expert_banks(
        &self,
        include_dspark: bool,
    ) -> BTreeMap<(Owner, Projection), Vec<BankPart<'_>>> {
        let mut banks = BTreeMap::<_, Vec<_>>::new();
        for (name, tensor) in &self.tensors {
            if let Some(part) = tensor.spec.expert {
                if matches!(tensor.spec.owner, Owner::Draft(_)) && !include_dspark {
                    continue;
                }
                banks
                    .entry((tensor.spec.owner, part.projection))
                    .or_default()
                    .push((name.as_str(), tensor, part));
            }
        }
        banks
    }
}

fn inspect_shard(
    path: PathBuf,
    shard: usize,
    mut expected: BTreeMap<String, TensorSpec>,
    tensors: &mut BTreeMap<String, Tensor>,
) -> Result<Shard, String> {
    let file = open_file(&path)?;
    if !file.metadata().map_err(|err| err.to_string())?.is_file() {
        return Err("expected a regular file".into());
    }
    let identity = FileIdentity::of(&file).map_err(|err| err.to_string())?;
    let mut length = [0; 8];
    file.read_exact_at(&mut length, 0)
        .map_err(|err| err.to_string())?;
    let length = u64::from_le_bytes(length);
    if length == 0 || length >= 100_000_000 || length + 8 > identity.size {
        return Err("invalid SafeTensors header length".into());
    }
    let data_start = 8 + length;
    let mut json = vec![0; length as usize];
    file.read_exact_at(&mut json, 8)
        .map_err(|err| err.to_string())?;
    let UniqueMap(header) =
        serde_json::from_slice::<UniqueMap<HeaderRecord>>(&json).map_err(|err| err.to_string())?;
    let mut entries = Vec::with_capacity(header.len());
    for (key, record) in header {
        let entry = match record {
            HeaderRecord::Tensor(entry) if key != "__metadata__" => entry,
            HeaderRecord::Metadata(UniqueMap(_)) if key == "__metadata__" => continue,
            _ => return Err(format!("{key}: invalid SafeTensors header entry")),
        };
        let spec = expected
            .remove(&key)
            .ok_or_else(|| format!("unexpected tensor {key}"))?;
        if (entry.dtype, &entry.shape) != (spec.dtype, &spec.shape) {
            return Err(format!(
                "{key}: expected {:?} {:?}, got {:?} {:?}",
                spec.dtype, spec.shape, entry.dtype, entry.shape
            ));
        }
        let [start, end] = entry.data_offsets;
        if end.checked_sub(start) != Some(spec.bytes() as u64) || end > identity.size - data_start {
            return Err(format!("{key}: invalid data offsets {start}..{end}"));
        }
        entries.push((
            key,
            Tensor {
                spec,
                range: data_start + start..data_start + end,
                shard,
            },
        ));
    }
    if let Some((key, _)) = expected.first_key_value() {
        return Err(format!("missing tensor {key}"));
    }
    entries.sort_unstable_by_key(|(_, tensor)| tensor.range.start);
    let mut cursor = data_start;
    for (key, tensor) in entries {
        if tensor.range.start != cursor {
            return Err(format!(
                "{key}: noncontiguous SafeTensors payload at {cursor}"
            ));
        }
        cursor = tensor.range.end;
        match tensors.entry(key) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(tensor);
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                return Err(format!("duplicate tensor {}", entry.key()));
            }
        }
    }
    if cursor != identity.size {
        return Err(format!("uncovered SafeTensors payload at {cursor}"));
    }
    let shard = Shard { path, identity };
    shard.verify(&file)?;
    Ok(shard)
}

/// Native packed words and raw E8M0 bytes in expert, row, column order.
#[derive(Debug)]
pub struct ExpertBank {
    pub owner: Owner,
    pub projection: Projection,
    pub weight_shape: [usize; 3],
    pub scale_shape: [usize; 3],
    pub weights: Vec<u32>,
    pub scales: Vec<u8>,
}

const WEIGHT_WORDS: usize = EXPERTS * EXPERT_ROWS * PACKED_COLS;
const SCALE_BYTES: usize = EXPERTS * EXPERT_ROWS * SCALE_COLS;
type BankPart<'a> = (&'a str, &'a Tensor, ExpertPart);
pub(crate) struct ExpertBankSource<'a> {
    shards: &'a [Shard],
    parts: &'a [BankPart<'a>],
}

impl ExpertBankSource<'_> {
    pub(crate) async fn fill_with_scratch(
        self,
        weights: &mut [MaybeUninit<u32>],
        scales: &mut [MaybeUninit<u8>],
        scratch: &mut AlignedScratch,
    ) -> Result<(), String> {
        fill_bank_steps(self.shards, self.parts, weights, scales, scratch).await
    }
}

fn validate_bank(
    owner: Owner,
    projection: Projection,
    parts: &[BankPart<'_>],
) -> Result<(), String> {
    let (experts, rows, packed_cols, scale_cols) = (EXPERTS, EXPERT_ROWS, PACKED_COLS, SCALE_COLS);
    let mut seen = vec![[false; 2]; experts];
    for &(name, tensor, part) in parts {
        let (dtype, cols) = if part.scale {
            (DType::E8m0, scale_cols)
        } else {
            (DType::I8, packed_cols * 4)
        };
        if tensor.spec.owner != owner
            || part.projection != projection
            || part.expert >= experts
            || tensor.spec.dtype != dtype
            || tensor.spec.shape != [rows, cols]
        {
            return Err(format!("{name}: invalid expert bank tensor"));
        }
        if std::mem::replace(&mut seen[part.expert][usize::from(part.scale)], true) {
            return Err(format!("{name}: duplicate expert bank tensor"));
        }
    }
    if let Some(expert) = seen.iter().position(|pair| *pair != [true; 2]) {
        return Err(format!(
            "{owner:?} {projection:?}: missing weight or scale for expert {expert}"
        ));
    }

    Ok(())
}

fn assemble_bank(
    shards: &[Shard],
    owner: Owner,
    projection: Projection,
    parts: &[BankPart<'_>],
    scratch: &mut AlignedScratch,
) -> Result<ExpertBank, String> {
    validate_bank(owner, projection, parts)?;
    let mut weights = Vec::with_capacity(WEIGHT_WORDS);
    let mut scales = Vec::with_capacity(SCALE_BYTES);
    crate::text::finish_steps(fill_bank_steps(
        shards,
        parts,
        weights.spare_capacity_mut(),
        scales.spare_capacity_mut(),
        scratch,
    ))?;
    // SAFETY: validate_bank verified every expert slot is present so fill_bank initialized every byte.
    unsafe {
        weights.set_len(WEIGHT_WORDS);
        scales.set_len(SCALE_BYTES);
    }
    Ok(ExpertBank {
        owner,
        projection,
        weight_shape: [EXPERTS, EXPERT_ROWS, PACKED_COLS],
        scale_shape: [EXPERTS, EXPERT_ROWS, SCALE_COLS],
        weights,
        scales,
    })
}

async fn fill_bank_steps(
    shards: &[Shard],
    parts: &[BankPart<'_>],
    weights: &mut [MaybeUninit<u32>],
    scales: &mut [MaybeUninit<u8>],
    scratch: &mut AlignedScratch,
) -> Result<(), String> {
    if weights.len() != WEIGHT_WORDS || scales.len() != SCALE_BYTES {
        return Err("invalid ERNIE 5.5 bank storage length".into());
    }
    let words_per_expert = EXPERT_ROWS * PACKED_COLS;
    let scales_per_expert = EXPERT_ROWS * SCALE_COLS;
    for group in parts.chunk_by(|a, b| a.1.shard == b.1.shard) {
        let shard = &shards[group[0].1.shard];
        let file = shard.open()?;
        for &(name, tensor, part) in group {
            let output = if part.scale {
                let start = part.expert * scales_per_expert;
                &mut scales[start..start + scales_per_expert]
            } else {
                let start = part.expert * words_per_expert;
                let words = &mut weights[start..start + words_per_expert];
                // SAFETY: MaybeUninit<u32> has the same 4-byte layout as four MaybeUninit<u8>
                // elements and the returned slice keeps the exclusive borrow of the destination words.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        words.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                        std::mem::size_of_val(words),
                    )
                }
            };
            if let Err(err) = pread_aligned_uninit(
                &file,
                shard.identity.size,
                tensor.range.start,
                output,
                scratch,
            ) {
                shard.verify(&file)?;
                return Err(format!("{name}: {err}"));
            }
        }
        shard.verify(&file)?;
        crate::text::yield_load_step().await;
    }
    #[cfg(target_endian = "big")]
    for word in weights {
        // SAFETY: validate_bank guarantees every expert word was populated by pread above.
        word.write(u32::from_le(unsafe { word.assume_init() }));
    }
    Ok(())
}

/// Static resident weight and BF16 cache budget. Transient buffers are accounted for separately.
pub fn estimate_memory_bytes(
    max_tokens: usize,
    streams: usize,
    include_dspark: bool,
) -> Result<u64, String> {
    let tokens = max_tokens as u128;
    let window = 128;
    let hca_kv = 37 * (tokens / window + tokens.min(window)) * 512 * 2;
    let compressor = 37 * window * 512 * 2 * 4;
    let mla_kv = 6 * tokens * (512 + 64) * 2;
    let index_k = 6 * tokens * 128 * 2;
    let draft_kv = if include_dspark {
        3 * window * 512 * 2
    } else {
        0
    };
    let weights = u128::from(
        TRUNK_WEIGHT_BYTES
            + if include_dspark {
                DSPARK_WEIGHT_BYTES
            } else {
                0
            },
    );
    (hca_kv + compressor + mla_kv + index_k + draft_kv)
        .checked_mul(streams as u128)
        .and_then(|cache| cache.checked_add(weights))
        .and_then(|total| u64::try_from(total).ok())
        .ok_or_else(|| "ERNIE 5.5 memory budget overflow".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod fixture {
        use crate as vesperforge;
        include!("../tests/support/ernie55.rs");
    }

    #[test]
    fn dense_tensor_reads_unaligned_bytes_and_rejects_in_flight_truncation() {
        let fixture = fixture::Fixture::new();
        let path = fixture.path().join("weights.safetensors");
        let data: Vec<u8> = (0..83).collect();
        fs::write(&path, &data).unwrap();
        let writer = File::options().write(true).open(&path).unwrap();
        let tensor = Tensor {
            spec: TensorSpec { owner: Owner::TrunkGlobal, dtype: DType::Bf16, shape: vec![32], expert: None },
            range: 3..67,
            shard: 0,
        };
        let manifest = Ernie55Manifest {
            config: Ernie55Config::parse(fixture::CONFIG.as_bytes()).unwrap(),
            metadata: Default::default(),
            tensors: BTreeMap::from([("dense".into(), tensor)]),
            shards: vec![Shard { path, identity: FileIdentity::of(&writer).unwrap() }],
        };
        let mut scratch = AlignedScratch::new();
        let mut output = [0; 64];
        manifest.read_tensor_into_with_scratch("dense", &mut output, &mut scratch).unwrap();
        assert_eq!(output, data[3..67]);

        let tensor = &manifest.tensors["dense"];
        let error = manifest.with_tensor_file(tensor, |file| {
            pread_aligned(file, data.len() as u64, tensor.range.start, &mut output, &mut scratch).unwrap();
            writer.set_len(66).unwrap();
            Ok(())
        }).unwrap_err();
        assert!(error.contains("checkpoint shard changed"));
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn expert_bank_reads_unaligned_bytes_and_rejects_shard_changes_between_steps() {
        use std::{future::Future, task::{Context, Waker}};

        let fixture = fixture::Fixture::new();
        let expert = 3;
        let projection = Projection::Gate;
        let mut shards = Vec::new();
        let mut tensors = Vec::new();
        let mut payloads = Vec::new();
        for (shard, (dtype, cols)) in [(DType::I8, PACKED_COLS * 4), (DType::E8m0, SCALE_COLS)]
            .into_iter().enumerate()
        {
            let path = fixture.path().join(format!("shard-{shard}"));
            let writer = File::options().create_new(true).write(true).open(&path).unwrap();
            let payload: Vec<_> = (0..EXPERT_ROWS * cols)
                .map(|i| (i ^ (i >> 8) ^ shard) as u8)
                .collect();
            let start = 47;
            writer.write_all_at(&payload, start).unwrap();
            let end = start + payload.len() as u64;
            shards.push(Shard { path, identity: FileIdentity::of(&writer).unwrap() });
            tensors.push(Tensor {
                spec: TensorSpec { owner: Owner::Trunk(1), dtype, shape: vec![EXPERT_ROWS, cols], expert: None },
                range: start..end,
                shard,
            });
            payloads.push(payload);
        }
        let parts = [
            ("weight", &tensors[0], ExpertPart { projection, expert, scale: false }),
            ("scale", &tensors[1], ExpertPart { projection, expert, scale: true }),
        ];
        let source = || ExpertBankSource { shards: &shards, parts: &parts };
        // Reserve the bank's real geometry, touching only the two slices written by this fixture.
        let mut weights = Vec::with_capacity(WEIGHT_WORDS);
        let mut scales = Vec::with_capacity(SCALE_BYTES);
        let weights = &mut weights.spare_capacity_mut()[..WEIGHT_WORDS];
        let scales = &mut scales.spare_capacity_mut()[..SCALE_BYTES];
        let mut scratch = AlignedScratch::new();
        crate::text::finish_steps(source().fill_with_scratch(weights, scales, &mut scratch)).unwrap();
        let words = EXPERT_ROWS * PACKED_COLS;
        let bytes = EXPERT_ROWS * SCALE_COLS;
        // SAFETY: the successful fill initialized exactly these two fixture ranges.
        unsafe {
            let weight = std::slice::from_raw_parts(weights[expert * words..].as_ptr().cast::<u8>(), words * 4);
            let scale = std::slice::from_raw_parts(scales[expert * bytes..].as_ptr().cast::<u8>(), bytes);
            assert_eq!(weight, payloads[0]);
            assert_eq!(scale, payloads[1]);
        }

        let mut fill = std::pin::pin!(source().fill_with_scratch(weights, scales, &mut scratch));
        let mut ctx = Context::from_waker(Waker::noop());
        assert!(fill.as_mut().poll(&mut ctx).is_pending());
        let writer = File::options().write(true).open(&shards[1].path).unwrap();
        writer.set_len(tensors[1].range.end - 1).unwrap();
        let std::task::Poll::Ready(Err(error)) = fill.as_mut().poll(&mut ctx) else {
            panic!("changed shard was accepted");
        };
        assert!(error.contains("checkpoint shard changed"), "{error}");
    }
}
