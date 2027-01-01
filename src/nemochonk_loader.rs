//! NemoChonk checkpoint schema, sublayer folding, key routing, and lossless MXFP8 repacking.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs,
    ops::Range,
    path::Path,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Bytes per token per DSA layer for UE8M0 block-32 FP8 KV cache (264 B K + 264 B V).
pub const NEMOCHONK_DSA_KV_BYTES_PER_TOK_LAYER: u64 = 528;
/// Bytes per token per DSA layer for FP8 Lightning Indexer K cache (128 B FP8 + 4 B UE8M0).
pub const NEMOCHONK_DSA_INDEXER_K_BYTES_PER_TOK_LAYER: u64 = 132;
/// Total dynamic cache growth per token per DSA layer.
pub const NEMOCHONK_DSA_TOTAL_BYTES_PER_TOK_LAYER: u64 =
    NEMOCHONK_DSA_KV_BYTES_PER_TOK_LAYER + NEMOCHONK_DSA_INDEXER_K_BYTES_PER_TOK_LAYER;

/// Top-level trunk tensor keys required in every NemoChonk checkpoint.
pub const REQUIRED_TRUNK_TOP_LEVEL_KEYS: [&str; 4] = [
    "tok_embeddings.weight",
    "wide_residual_readout.read_logit",
    "norm.weight",
    "output.weight",
];

/// Non-trunk key prefixes skipped during trunk load so their shard pages are never faulted.
pub const SKIPPED_NON_TRUNK_PREFIXES: [&str; 9] = [
    "mtp_layers.",
    "mtp_linear.",
    "mtp_norm.weight",
    "mtp_norm_e.weight",
    "mtp_norm_h.weight",
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
];

/// Exact 17 GDP sublayer keys expected under `layers.{i}.*`.
pub const GDP_SUBLAYER_SUFFIXES: [&str; 17] = [
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.w_beta.weight",
    "attention.w_decay.weight",
    "attention.wo_gate.weight",
    "attention.wo.weight",
    "attention.q_conv1d.weight",
    "attention.k_conv1d.weight",
    "attention.v_conv1d.weight",
    "attention.decay.A_log",
    "attention.decay.dt_bias",
    "attention.o_norm.weight",
    "attention_norm.weight",
    "attention_connection.reader.read_logit",
    "attention_connection.writer.discount.retention_logit",
    "attention_connection.writer.write_logit",
];

/// Exact 15 non-qscale DSA sublayer keys expected under `layers.{i}.*`.
pub const DSA_SUBLAYER_SUFFIXES: [&str; 15] = [
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
    "attention.indexer.wq_b.weight",
    "attention.indexer.wk.weight",
    "attention.indexer.weights_proj.weight",
    "attention.indexer.q_input_norm.weight",
    "attention.indexer.q_input_norm.bias",
    "attention.indexer.k_norm.weight",
    "attention.indexer.k_norm.bias",
    "attention_norm.weight",
    "attention_connection.reader.read_logit",
    "attention_connection.writer.discount.retention_logit",
    "attention_connection.writer.write_logit",
];

/// Exact 5 block-FP8 `.qscale_weight` suffixes on each DSA sublayer when quantized.
pub const DSA_QSCALE_SUFFIXES: [&str; 5] = [
    "attention.wq.qscale_weight",
    "attention.wk.qscale_weight",
    "attention.wv.qscale_weight",
    "attention.wo.qscale_weight",
    "attention.indexer.wq_b.qscale_weight",
];

/// Exact 6 non-qscale Dense FFN sublayer keys expected under `layers.{i}.*`.
/// Dense FFN projections use the double `ffn.ffn.{w1,w2}` prefix.
pub const DENSE_FFN_SUBLAYER_SUFFIXES: [&str; 6] = [
    "ffn.ffn.w1.weight",
    "ffn.ffn.w2.weight",
    "ffn_norm.weight",
    "ffn_connection.reader.read_logit",
    "ffn_connection.writer.discount.retention_logit",
    "ffn_connection.writer.write_logit",
];

/// Exact 2 block-FP8 `.qscale_weight` suffixes on each Dense FFN sublayer when quantized.
pub const DENSE_FFN_QSCALE_SUFFIXES: [&str; 2] = [
    "ffn.ffn.w1.qscale_weight",
    "ffn.ffn.w2.qscale_weight",
];

/// Exact 2 block-FP8 `.qscale_weight` suffixes on each MoE sublayer shared expert when quantized.
pub const SHARED_EXPERT_QSCALE_SUFFIXES: [&str; 2] = [
    "shared_experts.w1.qscale_weight",
    "shared_experts.w2.qscale_weight",
];

/// Core non-expert MoE sublayer suffixes expected under `layers.{i}.*` for DsaMoe and GdpMoe.
pub const MOE_CORE_SUFFIXES: [&str; 13] = [
    "ffn_norm.weight",
    "ffn_connection.reader.read_logit",
    "ffn_connection.writer.discount.retention_logit",
    "ffn_connection.writer.write_logit",
    "gate.weight",
    "gate.e_score_correction_bias",
    "shared_experts.w1.weight",
    "shared_experts.w2.weight",
    "routed_expert_down_proj.weight",
    "routed_expert_up_proj.weight",
    "routed_expert_down_norm.weight",
    "shortcut_moe_connection.reader.read_logit",
    "shortcut_moe_norm.weight",
];

/// Optional alias suffixes accepted inside MoE sublayers across checkpoint exports.
const MOE_OPTIONAL_SUFFIXES: [&str; 4] = [
    "gate.bias",
    "routed_expert_up_norm.weight",
    "expert_latent_rms_norm.weight",
    "shortcut_moe_connection.writer.write_logit",
];

/// Errors returned while parsing, validating, or repacking NemoChonk checkpoints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkLoadError {
    Io(String),
    Json(String),
    InvalidParams(String),
    InvalidHybridPattern(String),
    DsaSharingMismatch {
        layer: usize,
        expected: &'static str,
        found: String,
    },
    NonEmptyESublayer {
        layer: usize,
        key: String,
    },
    MissingTrunkKey(String),
    UnclaimedKey(String),
    InvalidQscale(String),
    InvalidBlockFp8(String),
    InvalidExpertBank(String),
}

impl fmt::Display for NemoChonkLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "IO error: {msg}"),
            Self::Json(msg) => write!(f, "JSON error: {msg}"),
            Self::InvalidParams(msg) => write!(f, "Invalid NemoChonk params: {msg}"),
            Self::InvalidHybridPattern(msg) => write!(f, "Invalid hybrid layer pattern: {msg}"),
            Self::DsaSharingMismatch {
                layer,
                expected,
                found,
            } => write!(
                f,
                "DSA sharing mismatch at sublayer {layer}: expected {expected:?}, found {found:?}"
            ),
            Self::NonEmptyESublayer { layer, key } => write!(
                f,
                "Folded E sublayer {layer} must contain zero keys, found {key:?}"
            ),
            Self::MissingTrunkKey(key) => write!(f, "Missing required trunk key {key:?}"),
            Self::UnclaimedKey(key) => write!(f, "Unclaimed checkpoint weight key {key:?}"),
            Self::InvalidQscale(msg) => write!(f, "Invalid block-FP8 qscale: {msg}"),
            Self::InvalidBlockFp8(msg) => write!(f, "Invalid block-FP8 weight: {msg}"),
            Self::InvalidExpertBank(msg) => write!(f, "Invalid expert bank: {msg}"),
        }
    }
}

impl std::error::Error for NemoChonkLoadError {}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_one() -> usize {
    1
}

/// Authoritative NemoChonk checkpoint schema parsed from `params.json`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkParams {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub nope: Option<String>,
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub layer_naming_convention: Option<String>,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
    pub dsa: NemoChonkDsaConfig,
    pub gdp: NemoChonkGdpConfig,
    pub moe: NemoChonkMoeConfig,
    pub residual: NemoChonkResidualOuter,
    #[serde(default)]
    pub quantization: Option<NemoChonkBlockFp8Config>,
    #[serde(default)]
    pub converted: Option<NemoChonkConvertedFlags>,
    #[serde(default)]
    pub mtp: Option<NemoChonkMtpConfig>,
    #[serde(default)]
    pub vision_encoder: Option<NemoChonkVisionStub>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkDsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    #[serde(default)]
    pub match_nope: bool,
    #[serde(default)]
    pub ssmax_scaling: bool,
    pub norm_eps: f32,
    pub sharing: String,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkGdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay: NemoChonkGdpDecay,
    pub num_householder: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkGdpDecay {
    pub activation: String,
    pub lower_bound: Option<f32>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum RouterBiasSpace {
    Score,
    Logit,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkMoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    pub num_expert_groups: usize,
    #[serde(default = "default_one")]
    pub num_expert_groups_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub experts_fake_quant: Option<String>,
    pub renorm_strategy: String,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: RouterBiasSpace,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkResidualOuter {
    pub wide_residual: NemoChonkWideResidualConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkWideResidualConfig {
    pub num_residuals: usize,
    pub wide_embedding: bool,
    pub write_init_scale: f32,
    pub retention: NemoChonkRetentionConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkRetentionConfig {
    pub init: f32,
    pub max_forget: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkBlockFp8Config {
    pub qscheme_act: String,
    pub qformat_weight: String,
    pub qdynamic_act: bool,
    pub qscheme_weight: String,
    pub use_ue8m0_for_qscales: bool,
    pub block_size_out: usize,
    pub block_size_in: usize,
    pub quantize_kv_a: bool,
    pub qformat_act: String,
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkConvertedFlags {
    #[serde(rename = "PackMxfp4RoutedExperts", default)]
    pub pack_mxfp4_routed_experts: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkMtpConfig {
    pub depth: usize,
    pub n_layers: usize,
    pub target_activation_layers: String,
    pub is_moe: bool,
    #[serde(default)]
    pub shortcut_moe: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct NemoChonkVisionStub {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

/// Folded transformer block produced from `hybrid_layer_pattern`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldedBlock {
    GdpDense {
        gdp_sublayer: usize,
        ffn_sublayer: usize,
    },
    GdpOnly {
        gdp_sublayer: usize,
    },
    DsaMoe {
        sublayer: usize,
        empty_e_sublayer: usize,
    },
    GdpMoe {
        sublayer: usize,
        empty_e_sublayer: usize,
    },
}

/// Projection group owning one `.qscale_weight` tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QscaleTargetKind {
    DsaProjection,
    SharedExpert,
    DenseFfn,
}

/// Paired pre-scaled BF16 weight key and its UE8M0 F32 `.qscale_weight` key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QscaleBinding {
    pub layer: usize,
    pub kind: QscaleTargetKind,
    pub weight_key: String,
    pub qscale_key: String,
}

/// Routed expert storage mode recognized per MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedExpertStorage {
    /// Native per-expert MXFP4: `layers.{i}.experts.{0..E-1}.w{1,2}.{weight,weight_scale}`.
    NativeMxfp4,
    /// Stacked 3-bit trellis: `layers.{i}.experts.w{1,2}.{tq_words,tq_rscale,tq_isign,tq_osign}`.
    OqhTrellis,
    /// Stacked 3-bit rotated affine: `layers.{i}.experts.w{1,2}.{weight,oqh_scales,oqh_biases,oqh_signs}`.
    OqhAffineRotated,
    /// Stacked 3-bit affine: `layers.{i}.experts.w{1,2}.{weight,scales,biases}`.
    OqhAffine,
}

/// Zero-copy shard span descriptor for one per-expert MXFP4 weight and scale pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSliceRef {
    pub expert_index: usize,
    pub shard: String,
    pub weight_key: String,
    pub scale_key: String,
    pub weight_range: Range<usize>,
    pub scale_range: Range<usize>,
}

/// Routed expert bank layout discovered for one folded MoE block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertBankDescriptor {
    pub layer: usize,
    pub storage: RoutedExpertStorage,
    pub w1_keys: Vec<String>,
    pub w2_keys: Vec<String>,
}

/// Validated checkpoint key routing summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkKeyPlan {
    pub blocks: Vec<FoldedBlock>,
    pub top_level_keys: Vec<String>,
    pub skipped_keys: Vec<String>,
    pub qscale_bindings: Vec<QscaleBinding>,
    pub expert_banks: Vec<ExpertBankDescriptor>,
    pub trunk_key_count: usize,
    pub skipped_key_count: usize,
}

impl NemoChonkParams {
    /// Detect NemoChonk metadata from a parsed `params.json` or fallback `config.json`.
    pub fn recognizes(raw: &Value) -> bool {
        let Some(obj) = raw.as_object() else {
            return false;
        };
        if obj.contains_key("hybrid_layer_pattern")
            && obj.contains_key("gdp")
            && obj.contains_key("dsa")
        {
            return true;
        }
        obj.get("model_type").and_then(Value::as_str) == Some("nemochonk")
    }

    pub fn from_file(path: &Path) -> Result<Self, NemoChonkLoadError> {
        let text = fs::read_to_string(path)
            .map_err(|err| NemoChonkLoadError::Io(format!("{}: {err}", path.display())))?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, NemoChonkLoadError> {
        let params: Self =
            serde_json::from_str(text).map_err(|err| NemoChonkLoadError::Json(err.to_string()))?;
        params.validate()?;
        Ok(params)
    }

    pub fn is_nano_95b(&self) -> bool {
        self.dim == 3072 && self.n_layers == 72
    }

    pub fn is_flash_422b(&self) -> bool {
        self.dim == 5632 && self.n_layers == 92
    }

    /// Fold `hybrid_layer_pattern` into deterministic execution blocks.
    pub fn fold_blocks(&self) -> Result<Vec<FoldedBlock>, NemoChonkLoadError> {
        fold_hybrid_pattern(&self.hybrid_layer_pattern)
    }

    /// Validate structural invariants of `params.json`.
    pub fn validate(&self) -> Result<(), NemoChonkLoadError> {
        if self.dim == 0 || self.n_layers == 0 || self.head_dim == 0 || self.vocab_size == 0 {
            return Err(NemoChonkLoadError::InvalidParams(
                "dim, n_layers, head_dim and vocab_size must be positive".into(),
            ));
        }
        if self.max_position_embeddings == 0 {
            return Err(NemoChonkLoadError::InvalidParams(
                "max_position_embeddings must be positive".into(),
            ));
        }
        if self.hybrid_layer_pattern.len() != self.n_layers {
            return Err(NemoChonkLoadError::InvalidHybridPattern(format!(
                "hybrid_layer_pattern length {} does not match n_layers {}",
                self.hybrid_layer_pattern.len(),
                self.n_layers
            )));
        }
        if self.gdp.n_qk_heads == 0 || self.gdp.n_qk_heads != self.gdp.n_v_heads {
            return Err(NemoChonkLoadError::InvalidParams(format!(
                "gdp n_qk_heads ({}) must be positive and equal n_v_heads ({})",
                self.gdp.n_qk_heads, self.gdp.n_v_heads
            )));
        }
        if self.gdp.conv_kernel_size == 0 {
            return Err(NemoChonkLoadError::InvalidParams(
                "gdp conv_kernel_size must be positive".into(),
            ));
        }
        if self.moe.num_experts == 0 || self.moe.num_experts_per_tok == 0 {
            return Err(NemoChonkLoadError::InvalidParams(
                "moe num_experts and num_experts_per_tok must be positive".into(),
            ));
        }
        if let Some(quant) = &self.quantization {
            if quant.block_size_in != 32 || quant.block_size_out != 1 {
                return Err(NemoChonkLoadError::InvalidParams(format!(
                    "unsupported block-FP8 shape [{}, {}], expected [1, 32]",
                    quant.block_size_out, quant.block_size_in
                )));
            }
        }
        let sharing: Vec<&str> = self.dsa.sharing.split(',').map(str::trim).collect();
        if sharing.len() != self.n_layers {
            return Err(NemoChonkLoadError::InvalidParams(format!(
                "dsa.sharing has {} entries, expected {}",
                sharing.len(),
                self.n_layers
            )));
        }
        for (idx, (ch, share)) in self
            .hybrid_layer_pattern
            .chars()
            .zip(sharing.iter())
            .enumerate()
        {
            let expected = if ch == '*' { "full" } else { "off" };
            if *share != expected {
                return Err(NemoChonkLoadError::DsaSharingMismatch {
                    layer: idx,
                    expected,
                    found: (*share).to_owned(),
                });
            }
        }
        let _ = self.fold_blocks()?;
        Ok(())
    }

    pub fn dsa_layer_count(&self) -> usize {
        self.hybrid_layer_pattern
            .bytes()
            .filter(|&b| b == b'*')
            .count()
    }

    pub fn gdp_layer_count(&self) -> usize {
        self.hybrid_layer_pattern
            .bytes()
            .filter(|&b| b == b'M')
            .count()
    }

    /// Dynamic KV plus Lightning Indexer cache growth in bytes per context token.
    pub fn kv_bytes_per_token(&self) -> u64 {
        (self.dsa_layer_count() as u64)
            .saturating_mul(NEMOCHONK_DSA_TOTAL_BYTES_PER_TOK_LAYER)
    }

    /// Fixed GDP recurrent and short-convolution state in bytes per active lane.
    pub fn recurrent_state_bytes_per_lane(&self) -> u64 {
        let gdp_layers = self.gdp_layer_count() as u64;
        let qk_heads = self.gdp.n_qk_heads as u64;
        let v_heads = self.gdp.n_v_heads as u64;
        let qk_dim = self.gdp.qk_head_dim as u64;
        let v_dim = self.gdp.v_head_dim as u64;
        let hh = self.gdp.num_householder as u64;
        let conv_tail = self.gdp.conv_kernel_size.saturating_sub(1) as u64;

        let matrix_bytes = v_heads
            .saturating_mul(v_dim)
            .saturating_mul(qk_dim)
            .saturating_mul(4);
        let q_conv_width = qk_heads.saturating_mul(qk_dim);
        let k_conv_width = q_conv_width.saturating_mul(hh);
        let v_conv_width = v_heads.saturating_mul(v_dim).saturating_mul(hh);
        let conv_bytes = q_conv_width
            .saturating_add(k_conv_width)
            .saturating_add(v_conv_width)
            .saturating_mul(conv_tail)
            .saturating_mul(2);

        gdp_layers.saturating_mul(matrix_bytes.saturating_add(conv_bytes))
    }
}

/// Deterministic folding state machine over `hybrid_layer_pattern`.
pub fn fold_hybrid_pattern(pattern: &str) -> Result<Vec<FoldedBlock>, NemoChonkLoadError> {
    if pattern.is_empty() {
        return Err(NemoChonkLoadError::InvalidHybridPattern(
            "hybrid_layer_pattern cannot be empty".into(),
        ));
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let cur = chars[i];
        let next = chars.get(i + 1).copied();
        match (cur, next) {
            ('M', Some('-')) => {
                blocks.push(FoldedBlock::GdpDense {
                    gdp_sublayer: i,
                    ffn_sublayer: i + 1,
                });
                i += 2;
            }
            ('M', Some('E')) => {
                blocks.push(FoldedBlock::GdpMoe {
                    sublayer: i,
                    empty_e_sublayer: i + 1,
                });
                i += 2;
            }
            ('*', Some('E')) => {
                blocks.push(FoldedBlock::DsaMoe {
                    sublayer: i,
                    empty_e_sublayer: i + 1,
                });
                i += 2;
            }
            ('M', _) => {
                blocks.push(FoldedBlock::GdpOnly { gdp_sublayer: i });
                i += 1;
            }
            ('*', other) => {
                return Err(NemoChonkLoadError::InvalidHybridPattern(format!(
                    "DSA sublayer '*' at index {i} must be followed by 'E', found {other:?}"
                )));
            }
            (other, _) => {
                return Err(NemoChonkLoadError::InvalidHybridPattern(format!(
                    "unexpected sublayer token {other:?} at index {i}"
                )));
            }
        }
    }
    Ok(blocks)
}

/// True when `key` belongs to MTP or vision prefixes skipped during trunk load.
pub fn is_skipped_non_trunk_key(key: &str) -> bool {
    SKIPPED_NON_TRUNK_PREFIXES.iter().any(|prefix| {
        if prefix.ends_with('.') {
            key.starts_with(prefix)
        } else {
            key == *prefix
        }
    })
}

/// Route and validate every key in a checkpoint `weight_map` against `params`.
pub fn validate_weight_map(
    params: &NemoChonkParams,
    weight_map: &BTreeMap<String, String>,
) -> Result<NemoChonkKeyPlan, NemoChonkLoadError> {
    params.validate()?;
    let blocks = params.fold_blocks()?;
    let has_block_fp8 = params.quantization.is_some();

    let mut top_level_keys = Vec::new();
    let mut skipped_keys = Vec::new();
    let mut by_layer: BTreeMap<usize, BTreeSet<&str>> = BTreeMap::new();
    let mut unclaimed = Vec::new();

    for key in weight_map.keys() {
        if is_skipped_non_trunk_key(key) {
            skipped_keys.push(key.clone());
            continue;
        }
        if REQUIRED_TRUNK_TOP_LEVEL_KEYS.contains(&key.as_str()) {
            top_level_keys.push(key.clone());
            continue;
        }
        if let Some((layer, suffix)) = split_layer_key(key) {
            by_layer.entry(layer).or_default().insert(suffix);
        } else {
            unclaimed.push(key.clone());
        }
    }

    if let Some(key) = unclaimed.into_iter().next() {
        return Err(NemoChonkLoadError::UnclaimedKey(key));
    }

    let top_set: BTreeSet<&str> = top_level_keys.iter().map(String::as_str).collect();
    for required in REQUIRED_TRUNK_TOP_LEVEL_KEYS {
        if !top_set.contains(required) {
            return Err(NemoChonkLoadError::MissingTrunkKey(required.to_owned()));
        }
    }

    let mut qscale_bindings = Vec::new();
    let mut expert_banks = Vec::new();

    for &block in &blocks {
        match block {
            FoldedBlock::GdpDense {
                gdp_sublayer,
                ffn_sublayer,
            } => {
                let mut gdp_keys = by_layer.remove(&gdp_sublayer).unwrap_or_default();
                claim_required_suffixes(gdp_sublayer, &mut gdp_keys, &GDP_SUBLAYER_SUFFIXES)?;
                ensure_layer_empty(gdp_sublayer, &gdp_keys)?;

                let mut ffn_keys = by_layer.remove(&ffn_sublayer).unwrap_or_default();
                claim_required_suffixes(ffn_sublayer, &mut ffn_keys, &DENSE_FFN_SUBLAYER_SUFFIXES)?;
                if has_block_fp8 {
                    claim_qscale_suffixes(
                        ffn_sublayer,
                        QscaleTargetKind::DenseFfn,
                        &mut ffn_keys,
                        &DENSE_FFN_QSCALE_SUFFIXES,
                        &mut qscale_bindings,
                    )?;
                }
                ensure_layer_empty(ffn_sublayer, &ffn_keys)?;
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                let mut gdp_keys = by_layer.remove(&gdp_sublayer).unwrap_or_default();
                claim_required_suffixes(gdp_sublayer, &mut gdp_keys, &GDP_SUBLAYER_SUFFIXES)?;
                ensure_layer_empty(gdp_sublayer, &gdp_keys)?;
            }
            FoldedBlock::DsaMoe {
                sublayer,
                empty_e_sublayer,
            } => {
                if let Some(stray) = by_layer.remove(&empty_e_sublayer)
                    && let Some(&first) = stray.iter().next()
                {
                    return Err(NemoChonkLoadError::NonEmptyESublayer {
                        layer: empty_e_sublayer,
                        key: format!("layers.{empty_e_sublayer}.{first}"),
                    });
                }
                let mut keys = by_layer.remove(&sublayer).unwrap_or_default();
                claim_required_suffixes(sublayer, &mut keys, &DSA_SUBLAYER_SUFFIXES)?;
                if has_block_fp8 {
                    claim_qscale_suffixes(
                        sublayer,
                        QscaleTargetKind::DsaProjection,
                        &mut keys,
                        &DSA_QSCALE_SUFFIXES,
                        &mut qscale_bindings,
                    )?;
                }
                let bank = claim_moe_suffixes(
                    sublayer,
                    params.moe.num_experts,
                    has_block_fp8,
                    &mut keys,
                    &mut qscale_bindings,
                )?;
                expert_banks.push(bank);
                ensure_layer_empty(sublayer, &keys)?;
            }
            FoldedBlock::GdpMoe {
                sublayer,
                empty_e_sublayer,
            } => {
                if let Some(stray) = by_layer.remove(&empty_e_sublayer)
                    && let Some(&first) = stray.iter().next()
                {
                    return Err(NemoChonkLoadError::NonEmptyESublayer {
                        layer: empty_e_sublayer,
                        key: format!("layers.{empty_e_sublayer}.{first}"),
                    });
                }
                let mut keys = by_layer.remove(&sublayer).unwrap_or_default();
                claim_required_suffixes(sublayer, &mut keys, &GDP_SUBLAYER_SUFFIXES)?;
                let bank = claim_moe_suffixes(
                    sublayer,
                    params.moe.num_experts,
                    has_block_fp8,
                    &mut keys,
                    &mut qscale_bindings,
                )?;
                expert_banks.push(bank);
                ensure_layer_empty(sublayer, &keys)?;
            }
        }
    }

    if let Some((layer, suffixes)) = by_layer.into_iter().next()
        && let Some(&first) = suffixes.iter().next()
    {
        return Err(NemoChonkLoadError::UnclaimedKey(format!(
            "layers.{layer}.{first}"
        )));
    }

    let skipped_key_count = skipped_keys.len();
    let trunk_key_count = weight_map.len().saturating_sub(skipped_key_count);
    Ok(NemoChonkKeyPlan {
        blocks,
        top_level_keys,
        skipped_keys,
        qscale_bindings,
        expert_banks,
        trunk_key_count,
        skipped_key_count,
    })
}

fn split_layer_key(key: &str) -> Option<(usize, &str)> {
    let rest = key.strip_prefix("layers.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    if idx_str.is_empty() || suffix.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer = idx_str.parse::<usize>().ok()?;
    Some((layer, suffix))
}

fn claim_required_suffixes(
    layer: usize,
    keys: &mut BTreeSet<&str>,
    required: &[&str],
) -> Result<(), NemoChonkLoadError> {
    for &suffix in required {
        if !keys.remove(suffix) {
            return Err(NemoChonkLoadError::MissingTrunkKey(format!(
                "layers.{layer}.{suffix}"
            )));
        }
    }
    Ok(())
}

fn claim_qscale_suffixes(
    layer: usize,
    kind: QscaleTargetKind,
    keys: &mut BTreeSet<&str>,
    qscales: &[&str],
    bindings: &mut Vec<QscaleBinding>,
) -> Result<(), NemoChonkLoadError> {
    for &suffix in qscales {
        if !keys.remove(suffix) {
            return Err(NemoChonkLoadError::MissingTrunkKey(format!(
                "layers.{layer}.{suffix}"
            )));
        }
        let weight_suffix = suffix.strip_suffix(".qscale_weight").expect("qscale suffix");
        bindings.push(QscaleBinding {
            layer,
            kind,
            weight_key: format!("layers.{layer}.{weight_suffix}.weight"),
            qscale_key: format!("layers.{layer}.{suffix}"),
        });
    }
    Ok(())
}

fn claim_moe_suffixes(
    layer: usize,
    num_experts: usize,
    has_block_fp8: bool,
    keys: &mut BTreeSet<&str>,
    qscale_bindings: &mut Vec<QscaleBinding>,
) -> Result<ExpertBankDescriptor, NemoChonkLoadError> {
    claim_required_suffixes(layer, keys, &MOE_CORE_SUFFIXES)?;
    for &opt in &MOE_OPTIONAL_SUFFIXES {
        keys.remove(opt);
    }
    if has_block_fp8 {
        claim_qscale_suffixes(
            layer,
            QscaleTargetKind::SharedExpert,
            keys,
            &SHARED_EXPERT_QSCALE_SUFFIXES,
            qscale_bindings,
        )?;
    }
    claim_routed_experts(layer, num_experts, keys)
}

fn claim_routed_experts(
    layer: usize,
    num_experts: usize,
    keys: &mut BTreeSet<&str>,
) -> Result<ExpertBankDescriptor, NemoChonkLoadError> {
    const TRELLIS_W1: [&str; 4] = [
        "experts.w1.tq_words",
        "experts.w1.tq_rscale",
        "experts.w1.tq_isign",
        "experts.w1.tq_osign",
    ];
    const TRELLIS_W2: [&str; 4] = [
        "experts.w2.tq_words",
        "experts.w2.tq_rscale",
        "experts.w2.tq_isign",
        "experts.w2.tq_osign",
    ];
    const OQH_V1_W1: [&str; 4] = [
        "experts.w1.weight",
        "experts.w1.oqh_scales",
        "experts.w1.oqh_biases",
        "experts.w1.oqh_signs",
    ];
    const OQH_V1_W2: [&str; 4] = [
        "experts.w2.weight",
        "experts.w2.oqh_scales",
        "experts.w2.oqh_biases",
        "experts.w2.oqh_signs",
    ];
    const AFFINE_W1: [&str; 3] = ["experts.w1.weight", "experts.w1.scales", "experts.w1.biases"];
    const AFFINE_W2: [&str; 3] = ["experts.w2.weight", "experts.w2.scales", "experts.w2.biases"];

    if keys.contains(TRELLIS_W1[0]) {
        claim_required_suffixes(layer, keys, &TRELLIS_W1)?;
        claim_required_suffixes(layer, keys, &TRELLIS_W2)?;
        return Ok(ExpertBankDescriptor {
            layer,
            storage: RoutedExpertStorage::OqhTrellis,
            w1_keys: TRELLIS_W1
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
            w2_keys: TRELLIS_W2
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
        });
    }

    if keys.contains(OQH_V1_W1[1])
        || keys.contains(OQH_V1_W1[2])
        || keys.contains(OQH_V1_W1[3])
    {
        claim_required_suffixes(layer, keys, &OQH_V1_W1)?;
        claim_required_suffixes(layer, keys, &OQH_V1_W2)?;
        return Ok(ExpertBankDescriptor {
            layer,
            storage: RoutedExpertStorage::OqhAffineRotated,
            w1_keys: OQH_V1_W1
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
            w2_keys: OQH_V1_W2
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
        });
    }

    if keys.contains(AFFINE_W1[0]) {
        claim_required_suffixes(layer, keys, &AFFINE_W1)?;
        claim_required_suffixes(layer, keys, &AFFINE_W2)?;
        return Ok(ExpertBankDescriptor {
            layer,
            storage: RoutedExpertStorage::OqhAffine,
            w1_keys: AFFINE_W1
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
            w2_keys: AFFINE_W2
                .iter()
                .map(|s| format!("layers.{layer}.{s}"))
                .collect(),
        });
    }

    let mut w1_keys = Vec::with_capacity(num_experts * 2);
    let mut w2_keys = Vec::with_capacity(num_experts * 2);
    for e in 0..num_experts {
        let s_w1 = format!("experts.{e}.w1.weight");
        let s_w1_scale = format!("experts.{e}.w1.weight_scale");
        let s_w2 = format!("experts.{e}.w2.weight");
        let s_w2_scale = format!("experts.{e}.w2.weight_scale");
        for suffix in [&s_w1, &s_w1_scale, &s_w2, &s_w2_scale] {
            if !keys.remove(suffix.as_str()) {
                return Err(NemoChonkLoadError::MissingTrunkKey(format!(
                    "layers.{layer}.{suffix}"
                )));
            }
        }
        w1_keys.push(format!("layers.{layer}.{s_w1}"));
        w1_keys.push(format!("layers.{layer}.{s_w1_scale}"));
        w2_keys.push(format!("layers.{layer}.{s_w2}"));
        w2_keys.push(format!("layers.{layer}.{s_w2_scale}"));
    }

    Ok(ExpertBankDescriptor {
        layer,
        storage: RoutedExpertStorage::NativeMxfp4,
        w1_keys,
        w2_keys,
    })
}

fn ensure_layer_empty(layer: usize, keys: &BTreeSet<&str>) -> Result<(), NemoChonkLoadError> {
    if let Some(&first) = keys.iter().next() {
        return Err(NemoChonkLoadError::UnclaimedKey(format!(
            "layers.{layer}.{first}"
        )));
    }
    Ok(())
}

/// Convert IEEE BF16 bit pattern to F32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert F32 to IEEE BF16 with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Exact magnitude lookup table for all 127 finite non-negative FP8 E4M3FN codes (`0x00..=0x7e`).
const FP8_E4M3_MAG: [f32; 127] = build_fp8_e4m3_table();

const fn build_fp8_e4m3_table() -> [f32; 127] {
    let mut table = [0.0f32; 127];
    let mut code = 0usize;
    while code < 127 {
        let exp = (code >> 3) & 0x0f;
        let man = code & 0x07;
        let val = if exp == 0 {
            (man as f32) * (1.0 / 512.0)
        } else {
            let sig = 1.0 + (man as f32) * 0.125;
            let shift = (exp as i32) - 7;
            if shift >= 0 {
                sig * ((1u32 << (shift as u32)) as f32)
            } else {
                sig / ((1u32 << ((-shift) as u32)) as f32)
            }
        };
        table[code] = val;
        code += 1;
    }
    table
}

/// Dequantize an OCP FP8 E4M3FN byte to F32.
#[inline]
pub fn dequant_fp8_e4m3(code: u8) -> f32 {
    let mag_code = (code & 0x7f) as usize;
    if mag_code == 0x7f {
        return f32::NAN;
    }
    let val = FP8_E4M3_MAG[mag_code];
    if (code & 0x80) != 0 {
        -val
    } else {
        val
    }
}

/// Round an F32 value to OCP FP8 E4M3FN using round-to-nearest-even (max finite magnitude 448.0).
#[inline]
pub fn round_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }
    let sign = if value.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let mag = value.abs();
    if mag == 0.0 {
        return sign;
    }
    if mag >= 448.0 {
        return sign | 0x7e;
    }
    let hi_idx = FP8_E4M3_MAG.partition_point(|&entry| entry < mag);
    if hi_idx == 0 {
        return sign;
    }
    let lo_idx = hi_idx - 1;
    let d_lo = mag - FP8_E4M3_MAG[lo_idx];
    let d_hi = FP8_E4M3_MAG[hi_idx] - mag;
    let chosen = if d_lo < d_hi {
        lo_idx
    } else if d_hi < d_lo {
        hi_idx
    } else if (lo_idx & 1) == 0 {
        lo_idx
    } else {
        hi_idx
    };
    sign | (chosen as u8)
}

/// Extract an exact OCP MX UE8M0 power-of-two exponent byte from an F32 scale.
/// Supports `0x0040_0000` (`2^-127` -> `0x00`) and rejects non-finite or `0xFF` scales.
pub fn ue8m0_from_f32(scale: f32) -> Result<u8, NemoChonkLoadError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(NemoChonkLoadError::InvalidQscale(format!(
            "qscale {scale} must be finite and positive"
        )));
    }
    let bits = scale.to_bits();
    if bits == 0x0040_0000 {
        return Ok(0x00);
    }
    if (bits & 0x007f_ffff) != 0 {
        return Err(NemoChonkLoadError::InvalidQscale(format!(
            "qscale {scale} (0x{bits:08x}) is not an exact power of two"
        )));
    }
    let exp = ((bits >> 23) & 0xff) as u8;
    if exp == 0x00 || exp == 0xff {
        return Err(NemoChonkLoadError::InvalidQscale(format!(
            "qscale exponent 0x{exp:02x} is invalid for UE8M0"
        )));
    }
    Ok(exp)
}

/// Recover the exact F32 scale from an OCP MX UE8M0 exponent byte.
/// Maps `0x00` to `2^-127` (`0x0040_0000`) and `0xFF` to `NaN`.
#[inline]
pub fn ue8m0_to_f32(scale: u8) -> f32 {
    match scale {
        0x00 => f32::from_bits(0x0040_0000),
        0xff => f32::NAN,
        _ => f32::from_bits((scale as u32) << 23),
    }
}

fn bf16_ulp_distance(a: u16, b: u16) -> u16 {
    let a_zero = (a & 0x7fff) == 0;
    let b_zero = (b & 0x7fff) == 0;
    if a_zero && b_zero {
        return 0;
    }
    if (a & 0x8000) == (b & 0x8000) {
        a.abs_diff(b)
    } else {
        (a & 0x7fff).saturating_add(b & 0x7fff)
    }
}

/// Losslessly repack a pre-scaled BF16 weight tensor and its block-32 F32 UE8M0 scales
/// into contiguous MXFP8 (`[rows, cols]` E4M3FN bytes + `[rows, cols / 32]` UE8M0 bytes).
///
/// Pre-scaled BF16 weights already hold real values (`w_real = fp8_code * qscale_weight`),
/// so repacking divides by `qscale_weight` and checks round-trip error within 1 BF16 ULP.
pub fn pack_block_fp8_to_mxfp8(
    weight_bf16: &[u16],
    qscale_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), NemoChonkLoadError> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(NemoChonkLoadError::InvalidBlockFp8(format!(
            "cols {cols} must be a positive multiple of 32"
        )));
    }
    let expected_weights = rows
        .checked_mul(cols)
        .ok_or_else(|| NemoChonkLoadError::InvalidBlockFp8("weight element count overflow".into()))?;
    if weight_bf16.len() != expected_weights {
        return Err(NemoChonkLoadError::InvalidBlockFp8(format!(
            "weight_bf16 length {} does not match {rows}x{cols} ({expected_weights})",
            weight_bf16.len()
        )));
    }
    let blocks_per_row = cols / 32;
    let expected_scales = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| NemoChonkLoadError::InvalidBlockFp8("scale element count overflow".into()))?;
    if qscale_f32.len() != expected_scales {
        return Err(NemoChonkLoadError::InvalidQscale(format!(
            "qscale_f32 length {} does not match {rows}x{blocks_per_row} ({expected_scales})",
            qscale_f32.len()
        )));
    }

    let mut packed = Vec::with_capacity(expected_weights);
    let mut scales = Vec::with_capacity(expected_scales);

    for r in 0..rows {
        let row_w = &weight_bf16[r * cols..(r + 1) * cols];
        let row_s = &qscale_f32[r * blocks_per_row..(r + 1) * blocks_per_row];
        for (b, &qscale) in row_s.iter().enumerate() {
            let ue8m0 = ue8m0_from_f32(qscale)?;
            scales.push(ue8m0);
            let block_w = &row_w[b * 32..(b + 1) * 32];
            for (k, &w_u16) in block_w.iter().enumerate() {
                let w_f32 = bf16_to_f32(w_u16);
                if !w_f32.is_finite() {
                    return Err(NemoChonkLoadError::InvalidBlockFp8(format!(
                        "non-finite BF16 weight at ({r}, {})",
                        b * 32 + k
                    )));
                }
                let scaled = w_f32 / qscale;
                let code = round_fp8_e4m3(scaled);
                let recon_f32 = dequant_fp8_e4m3(code) * qscale;
                if !recon_f32.is_finite() {
                    return Err(NemoChonkLoadError::InvalidBlockFp8(format!(
                        "non-finite MXFP8 reconstruction at ({r}, {}): w={w_f32} recon={recon_f32} qscale={qscale}",
                        b * 32 + k
                    )));
                }
                let recon_u16 = f32_to_bf16_rne(recon_f32);
                let ulp = bf16_ulp_distance(w_u16, recon_u16);
                if ulp > 1 {
                    return Err(NemoChonkLoadError::InvalidBlockFp8(format!(
                        "lossy repack at ({r}, {}): w={w_f32} recon={recon_f32} qscale={qscale} ulp={ulp}",
                        b * 32 + k
                    )));
                }
                packed.push(code);
            }
        }
    }

    Ok((packed, scales))
}

/// Assemble per-expert MXFP4 slices into contiguous `[num_experts, out_dim, in_dim / 2]`
/// weights and `[num_experts, out_dim, in_dim / 32]` UE8M0 scales.
pub fn stack_mxfp4_expert_bank(
    expert_weights: &[&[u8]],
    expert_scales: &[&[u8]],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<u8>, Vec<u8>), NemoChonkLoadError> {
    if in_dim == 0 || !in_dim.is_multiple_of(32) || out_dim == 0 || num_experts == 0 {
        return Err(NemoChonkLoadError::InvalidExpertBank(format!(
            "invalid MXFP4 bank geometry experts={num_experts} out={out_dim} in={in_dim}"
        )));
    }
    if expert_weights.len() != num_experts || expert_scales.len() != num_experts {
        return Err(NemoChonkLoadError::InvalidExpertBank(format!(
            "expected {num_experts} expert slices, got weights={} scales={}",
            expert_weights.len(),
            expert_scales.len()
        )));
    }
    let w_per_expert = out_dim
        .checked_mul(in_dim / 2)
        .ok_or_else(|| NemoChonkLoadError::InvalidExpertBank("weight bank size overflow".into()))?;
    let s_per_expert = out_dim
        .checked_mul(in_dim / 32)
        .ok_or_else(|| NemoChonkLoadError::InvalidExpertBank("scale bank size overflow".into()))?;

    let mut weights = Vec::with_capacity(
        num_experts
            .checked_mul(w_per_expert)
            .ok_or_else(|| NemoChonkLoadError::InvalidExpertBank("total weight size overflow".into()))?,
    );
    let mut scales = Vec::with_capacity(
        num_experts
            .checked_mul(s_per_expert)
            .ok_or_else(|| NemoChonkLoadError::InvalidExpertBank("total scale size overflow".into()))?,
    );

    for (idx, (&w, &s)) in expert_weights.iter().zip(expert_scales.iter()).enumerate() {
        if w.len() != w_per_expert {
            return Err(NemoChonkLoadError::InvalidExpertBank(format!(
                "expert {idx} weight len {} does not match {w_per_expert}",
                w.len()
            )));
        }
        if s.len() != s_per_expert {
            return Err(NemoChonkLoadError::InvalidExpertBank(format!(
                "expert {idx} scale len {} does not match {s_per_expert}",
                s.len()
            )));
        }
        weights.extend_from_slice(w);
        scales.extend_from_slice(s);
    }

    Ok((weights, scales))
}
