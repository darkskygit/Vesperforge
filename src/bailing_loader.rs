//! Header-only checkpoint manifest, configuration patching, FP8 scale validation,
//! and streaming 3D expert bank assembly for parameterized Bailing V3 checkpoints.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io,
    mem::MaybeUninit,
    os::fd::AsRawFd,
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;
use serde_json::Value;

use crate::{
    deepseek41_loader::{FileIdentity, PinnedShard},
    mapped_safetensors::{Entry, Header},
    session_cache::PinnedSource,
};

const DEFAULT_ROPE_THETA: f64 = 6_000_000.0;
const DEFAULT_NATIVE_MAX_POS: usize = 262_144;
const YARN_1M_FACTOR: f64 = 4.0;
const FLASH_SENSITIVE_START_LAYER: usize = 64;
const FLASH_SENSITIVE_SWIGLU_LIMIT: f32 = 10.0;
const KDA_WY_CHUNK_SIZE: f32 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BailingVariant {
    Air,
    Flash,
}

impl BailingVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Air => "ling-3.2-air",
            Self::Flash => "ling-3.2-flash",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct BailingYarnConfig {
    pub rope_type: String,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    #[serde(default = "default_mscale")]
    pub mscale: f64,
    #[serde(default)]
    pub mscale_all_dim: f64,
}

fn default_mscale() -> f64 {
    1.0
}

#[derive(Clone, Debug, PartialEq)]
pub struct BailingConfig {
    pub variant: BailingVariant,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub tie_word_embeddings: bool,
    pub num_hidden_layers: usize,
    pub config_nextn_predict_layers: usize,
    pub num_nextn_predict_layers: usize,
    pub layer_group_size: usize,
    pub first_k_dense_replace: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_shared_experts: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f64,
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f64,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub kda_safe_gate: bool,
    pub kda_lower_bound: f32,
    pub no_kda_lora: bool,
    pub routed_swiglu_limits: Vec<f32>,
    pub shared_swiglu_limits: Vec<f32>,
    pub native_max_position_embeddings: usize,
    pub max_position_embeddings: usize,
    pub extended_max_position_embeddings: usize,
    pub extended_rope_scaling: Option<BailingYarnConfig>,
    pub rope_theta: f64,
    pub rotary_dim: usize,
    pub mrope_section: [usize; 3],
    pub rope_scaling: Option<BailingYarnConfig>,
    pub fp8_block_size: [usize; 2],
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    model_type: Option<String>,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_nextn_predict_layers: Option<usize>,
    layer_group_size: usize,
    first_k_dense_replace: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    head_dim: usize,
    intermediate_size: usize,
    moe_intermediate_size: usize,
    moe_shared_expert_intermediate_size: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    #[serde(default = "default_one")]
    num_shared_experts: usize,
    n_group: usize,
    topk_group: usize,
    routed_scaling_factor: f64,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default = "default_eps")]
    rms_norm_eps: f64,
    #[serde(default)]
    q_lora_rank: Option<usize>,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    #[serde(default = "default_conv")]
    short_conv_kernel_size: usize,
    #[serde(default = "default_true")]
    kda_safe_gate: bool,
    #[serde(default = "default_kda_lb")]
    kda_lower_bound: f32,
    #[serde(default = "default_true")]
    no_kda_lora: bool,
    #[serde(default)]
    expert_swiglu_limit_list: Option<Vec<f32>>,
    #[serde(default)]
    share_expert_swiglu_limit_list: Option<Vec<f32>>,
    #[serde(default = "default_native_ctx")]
    max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default)]
    rotary_dim: Option<usize>,
    #[serde(default = "default_mrope")]
    mrope_section: [usize; 3],
    #[serde(default)]
    rope_scaling: Option<BailingYarnConfig>,
    #[serde(default)]
    eos_token_id: Option<Value>,
    #[serde(default = "default_pad_id")]
    pad_token_id: u32,
}

fn default_one() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_eps() -> f64 {
    1e-6
}
fn default_conv() -> usize {
    4
}
fn default_kda_lb() -> f32 {
    -5.0
}
fn default_native_ctx() -> usize {
    DEFAULT_NATIVE_MAX_POS
}
fn default_rope_theta() -> f64 {
    DEFAULT_ROPE_THETA
}
fn default_mrope() -> [usize; 3] {
    [8, 12, 12]
}
fn default_pad_id() -> u32 {
    156_892
}

fn parse_eos_ids(value: Option<&Value>) -> Vec<u32> {
    match value {
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .into_iter()
            .collect(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
            .collect(),
        _ => vec![156_895],
    }
}

fn parse_fp8_block_size(raw: &Value) -> Result<[usize; 2], String> {
    let Some(qcfg) = raw.get("quantization_config") else {
        return Ok([128, 128]);
    };
    let Some(size) = qcfg.get("weight_block_size") else {
        return Ok([128, 128]);
    };
    let arr = size
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("invalid FP8 weight_block_size in config.json")?;
    let bn = arr[0]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or("invalid FP8 weight_block_size[0]")?;
    let bk = arr[1]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or("invalid FP8 weight_block_size[1]")?;
    Ok([bn, bk])
}

fn normalize_swiglu_limits(
    raw: Option<Vec<f32>>,
    num_hidden_layers: usize,
    total_layers: usize,
    label: &str,
) -> Result<Vec<f32>, String> {
    let mut list = match raw {
        Some(v) => v,
        None => vec![0.0; total_layers],
    };
    if list.len() == num_hidden_layers && total_layers > num_hidden_layers {
        list.resize(total_layers, 0.0);
    }
    if list.len() != total_layers {
        return Err(format!(
            "{label} length {} does not match layer count {total_layers}",
            list.len()
        ));
    }
    if let Some((idx, &val)) = list
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || **v < 0.0)
    {
        return Err(format!("{label}[{idx}] has invalid SwiGLU limit {val}"));
    }
    Ok(list)
}

fn validate_yarn(yarn: &BailingYarnConfig, max_pos: usize) -> Result<(), String> {
    if yarn.rope_type != "yarn" {
        return Err(format!("unsupported Bailing rope_type {:?}", yarn.rope_type));
    }
    if !yarn.factor.is_finite() || yarn.factor < 1.0 {
        return Err(format!("invalid YaRN factor {}", yarn.factor));
    }
    if yarn.original_max_position_embeddings == 0 || max_pos < yarn.original_max_position_embeddings
    {
        return Err("max_position_embeddings must cover original_max_position_embeddings".into());
    }
    if !yarn.mscale.is_finite() || yarn.mscale <= 0.0 {
        return Err(format!("invalid YaRN mscale {}", yarn.mscale));
    }
    if !yarn.mscale_all_dim.is_finite() || yarn.mscale_all_dim != 0.0 {
        return Err(format!(
            "Bailing YaRN requires mscale_all_dim == 0.0, got {}",
            yarn.mscale_all_dim
        ));
    }
    Ok(())
}

impl BailingConfig {
    pub fn recognizes(raw: &Value) -> bool {
        [&raw["text_config"]["model_type"], &raw["model_type"]]
            .into_iter()
            .any(|kind| {
                matches!(
                    kind.as_str(),
                    Some("bailing_moe_v3_vl" | "bailing_hybrid" | "bailing_moe_v3")
                )
            })
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let raw: Value = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
        Self::from_value(&raw)
    }

    pub fn from_value(raw: &Value) -> Result<Self, String> {
        if !Self::recognizes(raw) {
            return Err("config.json is not a Bailing V3 checkpoint".into());
        }
        let text_val = raw.get("text_config").unwrap_or(raw);
        let parsed: RawTextConfig =
            serde_json::from_value(text_val.clone()).map_err(|err| err.to_string())?;

        if let Some(mt) = parsed.model_type.as_deref()
            && !matches!(mt, "bailing_hybrid" | "bailing_moe_v3" | "bailing_moe_v3_vl")
        {
            return Err(format!("unsupported Bailing text model_type {mt:?}"));
        }

        if parsed.hidden_size == 0
            || parsed.num_hidden_layers == 0
            || parsed.layer_group_size == 0
            || parsed.num_attention_heads == 0
            || parsed.head_dim == 0
            || parsed.kv_lora_rank == 0
            || parsed.qk_nope_head_dim == 0
            || parsed.qk_rope_head_dim == 0
            || parsed.v_head_dim == 0
            || parsed.num_experts == 0
            || parsed.num_experts_per_tok == 0
            || parsed.num_experts_per_tok > parsed.num_experts
            || parsed.n_group == 0
            || parsed.num_experts % parsed.n_group != 0
            || parsed.topk_group == 0
            || parsed.topk_group > parsed.n_group
            || parsed.first_k_dense_replace > parsed.num_hidden_layers
            || parsed.vocab_size == 0
        {
            return Err("invalid zero or out-of-range Bailing geometry".into());
        }
        if !parsed.kda_lower_bound.is_finite() || parsed.kda_lower_bound >= 0.0 {
            return Err(format!(
                "invalid kda_lower_bound {}",
                parsed.kda_lower_bound
            ));
        }
        if !parsed.rope_theta.is_finite() || parsed.rope_theta <= 0.0 {
            return Err(format!("invalid rope_theta {}", parsed.rope_theta));
        }

        let variant = match parsed.q_lora_rank {
            Some(0) => return Err("q_lora_rank must be positive when present".into()),
            Some(_) => BailingVariant::Flash,
            None => BailingVariant::Air,
        };

        let config_mtp = parsed.num_nextn_predict_layers.unwrap_or(0);
        let total_layers = parsed.num_hidden_layers + config_mtp;

        let had_explicit_routed = parsed.expert_swiglu_limit_list.is_some();
        let had_explicit_shared = parsed.share_expert_swiglu_limit_list.is_some();
        let mut routed_swiglu_limits = normalize_swiglu_limits(
            parsed.expert_swiglu_limit_list,
            parsed.num_hidden_layers,
            total_layers,
            "expert_swiglu_limit_list",
        )?;
        let mut shared_swiglu_limits = normalize_swiglu_limits(
            parsed.share_expert_swiglu_limit_list,
            parsed.num_hidden_layers,
            total_layers,
            "share_expert_swiglu_limit_list",
        )?;

        // Auto-patch Ling-3.2-flash L=64..71 swiglu_limit=10.0 when omitted or zeroed
        // by legacy Python configs that ignored the config array.
        if variant == BailingVariant::Flash && parsed.num_hidden_layers == 72 {
            if !had_explicit_routed
                || routed_swiglu_limits[FLASH_SENSITIVE_START_LAYER..72]
                    .iter()
                    .all(|&v| v == 0.0)
            {
                for slot in &mut routed_swiglu_limits[FLASH_SENSITIVE_START_LAYER..72] {
                    *slot = FLASH_SENSITIVE_SWIGLU_LIMIT;
                }
            }
            if !had_explicit_shared
                || shared_swiglu_limits[FLASH_SENSITIVE_START_LAYER..72]
                    .iter()
                    .all(|&v| v == 0.0)
            {
                for slot in &mut shared_swiglu_limits[FLASH_SENSITIVE_START_LAYER..72] {
                    *slot = FLASH_SENSITIVE_SWIGLU_LIMIT;
                }
            }
        }

        let native_max_position_embeddings = parsed.max_position_embeddings;
        let top_max_pos = raw
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let extended_max_position_embeddings = top_max_pos
            .unwrap_or(native_max_position_embeddings)
            .max(native_max_position_embeddings);

        let top_rope_scaling = match raw.get("rope_scaling") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                serde_json::from_value::<BailingYarnConfig>(v.clone())
                    .map_err(|err| format!("invalid top-level rope_scaling: {err}"))?,
            ),
        };
        let rope_scaling = parsed.rope_scaling;
        for yarn in [&rope_scaling, &top_rope_scaling].into_iter().flatten() {
            validate_yarn(yarn, extended_max_position_embeddings)?;
        }
        let max_position_embeddings = if rope_scaling.is_some() {
            extended_max_position_embeddings
        } else {
            native_max_position_embeddings
        };

        let fp8_block_size = parse_fp8_block_size(raw)?;
        let rotary_dim = parsed.rotary_dim.unwrap_or(parsed.qk_rope_head_dim);
        if rotary_dim == 0 || rotary_dim > parsed.qk_rope_head_dim {
            return Err("rotary_dim must be in 1..=qk_rope_head_dim".into());
        }
        if parsed.mrope_section.iter().sum::<usize>() * 2 != rotary_dim {
            return Err("mrope_section sum must equal rotary_dim / 2".into());
        }

        Ok(Self {
            variant,
            vocab_size: parsed.vocab_size,
            hidden_size: parsed.hidden_size,
            tie_word_embeddings: raw["tie_word_embeddings"].as_bool().unwrap_or(false)
                || text_val["tie_word_embeddings"].as_bool().unwrap_or(false),
            num_hidden_layers: parsed.num_hidden_layers,
            config_nextn_predict_layers: config_mtp,
            num_nextn_predict_layers: config_mtp,
            layer_group_size: parsed.layer_group_size,
            first_k_dense_replace: parsed.first_k_dense_replace,
            num_attention_heads: parsed.num_attention_heads,
            num_key_value_heads: parsed
                .num_key_value_heads
                .unwrap_or(parsed.num_attention_heads),
            head_dim: parsed.head_dim,
            intermediate_size: parsed.intermediate_size,
            moe_intermediate_size: parsed.moe_intermediate_size,
            moe_shared_expert_intermediate_size: parsed.moe_shared_expert_intermediate_size,
            num_experts: parsed.num_experts,
            num_experts_per_tok: parsed.num_experts_per_tok,
            num_shared_experts: parsed.num_shared_experts,
            n_group: parsed.n_group,
            topk_group: parsed.topk_group,
            routed_scaling_factor: parsed.routed_scaling_factor,
            norm_topk_prob: parsed.norm_topk_prob,
            rms_norm_eps: parsed.rms_norm_eps,
            q_lora_rank: parsed.q_lora_rank,
            kv_lora_rank: parsed.kv_lora_rank,
            qk_nope_head_dim: parsed.qk_nope_head_dim,
            qk_rope_head_dim: parsed.qk_rope_head_dim,
            v_head_dim: parsed.v_head_dim,
            short_conv_kernel_size: parsed.short_conv_kernel_size,
            kda_safe_gate: parsed.kda_safe_gate,
            kda_lower_bound: parsed.kda_lower_bound,
            no_kda_lora: parsed.no_kda_lora,
            routed_swiglu_limits,
            shared_swiglu_limits,
            native_max_position_embeddings,
            max_position_embeddings,
            extended_max_position_embeddings,
            extended_rope_scaling: top_rope_scaling,
            rope_theta: parsed.rope_theta,
            rotary_dim,
            mrope_section: parsed.mrope_section,
            rope_scaling,
            fp8_block_size,
            eos_token_ids: parse_eos_ids(parsed.eos_token_id.as_ref()),
            pad_token_id: parsed.pad_token_id,
        })
    }

    /// Select long-context RoPE before creating the runtime model.
    pub fn apply_runtime_context(&mut self, requested: usize) -> Result<(), String> {
        // Set VESPERFORGE_BAILING_YARN_1M=1 when the request horizon is not known at startup.
        let override_yarn = std::env::var_os("VESPERFORGE_BAILING_YARN_1M").is_some_and(|v| v == "1");
        let extended = self.extended_max_position_embeddings;
        if requested > extended {
            return Err(format!(
                "requested context length {requested} exceeds the Bailing checkpoint limit {extended}"
            ));
        }
        if self.rope_scaling.is_none() && extended > self.native_max_position_embeddings
            && (override_yarn || requested > self.native_max_position_embeddings)
        {
            let yarn = self.extended_rope_scaling.clone().unwrap_or_else(|| BailingYarnConfig {
                rope_type: "yarn".into(),
                factor: YARN_1M_FACTOR,
                original_max_position_embeddings: self.native_max_position_embeddings,
                mscale: 1.0,
                mscale_all_dim: 0.0,
            });
            validate_yarn(&yarn, extended)?;
            self.rope_scaling = Some(yarn);
            self.max_position_embeddings = extended;
        }
        Ok(())
    }

    /// Override MTP layer count from checkpoint header detection and keep limit tables aligned.
    pub fn apply_detected_mtp_layers(&mut self, detected: usize) {
        self.num_nextn_predict_layers = detected;
        let total = self.total_layers();
        self.routed_swiglu_limits.resize(total, 0.0);
        self.shared_swiglu_limits.resize(total, 0.0);
    }

    /// YaRN attention scaling factor applied strictly to the rotary cos/sin sub-vector
    /// when `mscale_all_dim == 0.0`.
    pub fn rotary_attention_scale(&self) -> f64 {
        match &self.rope_scaling {
            Some(yarn) if yarn.rope_type == "yarn" && yarn.factor > 1.0 => {
                1.0 + 0.1 * yarn.factor.ln()
            }
            _ => 1.0,
        }
    }

    /// MLA QK softmax scale `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`, unscaled by
    /// YaRN mscale because `mscale_all_dim == 0.0`.
    pub fn qk_attention_scale(&self) -> f64 {
        1.0 / ((self.qk_nope_head_dim + self.qk_rope_head_dim) as f64).sqrt()
    }

    pub fn total_layers(&self) -> usize {
        self.num_hidden_layers + self.num_nextn_predict_layers
    }

    pub fn is_kda_layer(&self, layer: usize) -> bool {
        if layer >= self.num_hidden_layers {
            return false;
        }
        let grouped = (self.num_hidden_layers / self.layer_group_size) * self.layer_group_size;
        layer < grouped && !(layer + 1).is_multiple_of(self.layer_group_size)
    }

    pub fn is_mla_layer(&self, layer: usize) -> bool {
        layer < self.total_layers() && !self.is_kda_layer(layer)
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        layer >= self.first_k_dense_replace && layer < self.total_layers()
    }

    pub fn kda_layer_count(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_kda_layer(l))
            .count()
    }

    pub fn mla_layer_count(&self, include_mtp: bool) -> usize {
        let limit = if include_mtp {
            self.total_layers()
        } else {
            self.num_hidden_layers
        };
        (0..limit).filter(|&l| self.is_mla_layer(l)).count()
    }

    pub fn routed_swiglu_limit(&self, layer: usize) -> f32 {
        self.routed_swiglu_limits.get(layer).copied().unwrap_or(0.0)
    }

    pub fn shared_swiglu_limit(&self, layer: usize) -> f32 {
        self.shared_swiglu_limits.get(layer).copied().unwrap_or(0.0)
    }

    /// Worst-case C=16 WY cumulative log-decay: stays above FP32 normal min ln(2^-126).
    pub fn kda_c16_worst_log_decay(&self) -> f32 {
        KDA_WY_CHUNK_SIZE * self.kda_lower_bound
    }

    pub fn kda_state_bytes_per_seq(&self) -> u64 {
        let n_kda = self.kda_layer_count() as u64;
        let h = self.num_attention_heads as u64;
        let hd = self.head_dim as u64;
        let p = h * hd;
        let rec = h * hd * hd * 4;
        let conv = 3 * (self.short_conv_kernel_size.saturating_sub(1) as u64) * p * 2;
        n_kda * (rec + conv)
    }

    pub fn mla_latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    pub fn mla_kv_bf16_bytes_per_token(&self, include_mtp: bool) -> u64 {
        let n_mla = self.mla_layer_count(include_mtp) as u64;
        n_mla * (self.mla_latent_dim() as u64) * 2
    }

    /// Three-plane Q8_0 latent KV cache: 512 int8 + 16 fp16 scales + 64 fp16 k_pe = 672 B/layer.
    pub fn mla_kv_q8_bytes_per_token(&self, include_mtp: bool) -> u64 {
        let n_mla = self.mla_layer_count(include_mtp) as u64;
        let latent_q8 = self.kv_lora_rank as u64 + ((self.kv_lora_rank as u64) / 32) * 2;
        let k_pe = (self.qk_rope_head_dim as u64) * 2;
        n_mla * (latent_q8 + k_pe)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertProjection {
    Gate,
    Up,
    Down,
}

impl ExpertProjection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    pub(crate) fn from_suffix(s: &str) -> Option<Self> {
        match s {
            "gate_proj" => Some(Self::Gate),
            "up_proj" => Some(Self::Up),
            "down_proj" => Some(Self::Down),
            _ => None,
        }
    }
}

fn is_embedding(key: &str) -> bool {
    matches!(key.strip_prefix("model.").unwrap_or(key), "word_embeddings.weight" | "embed_tokens.weight")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BailingTensor {
    pub name: String,
    pub shard_idx: usize,
    pub path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub range: std::ops::Range<u64>,
}

impl BailingTensor {
    pub fn bytes(&self) -> u64 {
        self.range.end - self.range.start
    }
}

#[derive(Clone, Debug)]
pub struct AssembledExpertBank {
    pub layer: usize,
    pub projection: ExpertProjection,
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub block_size: [usize; 2],
    pub weight_fp8: Vec<u8>,
    pub scale_inv_f32: Vec<f32>,
}

impl AssembledExpertBank {
    pub fn total_bytes(&self) -> u64 {
        (self.weight_fp8.len() + self.scale_inv_f32.len() * 4) as u64
    }

    pub fn scale_shape(&self) -> [usize; 3] {
        [
            self.num_experts,
            self.out_dim.div_ceil(self.block_size[0]),
            self.in_dim.div_ceil(self.block_size[1]),
        ]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AssemblerStats {
    pub shards_opened: usize,
    pub shards_skipped_mtp: usize,
    /// Historical field name for the number of open source shards.
    pub max_concurrent_shard_mmaps: usize,
    pub banks_emitted: usize,
    pub total_bank_bytes_emitted: u64,
    pub max_in_flight_bank_bytes: u64,
    /// Historical field name for the largest source shard size on disk.
    pub max_shard_mmap_bytes: u64,
    pub peak_streaming_bytes: u64,
    pub peak_retained_bytes: u64,
    pub peak_overhead_ratio: f64,
}

#[derive(Debug)]
pub struct BailingManifest {
    pub root: PathBuf,
    pub config: BailingConfig,
    pub shards: Vec<PathBuf>,
    shard_names: Vec<PathBuf>,
    shard_identities: Vec<FileIdentity>,
    pub skipped_mtp_shards: Vec<PathBuf>,
    pub detected_mtp_layers: usize,
    pub tensors: BTreeMap<String, BailingTensor>,
}

fn dtype_bytes(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        _ => return None,
    })
}

fn entry_bytes(entry: &Entry) -> Option<usize> {
    let elem = dtype_bytes(&entry.dtype)?;
    let count = entry
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
    count.checked_mul(elem)
}

fn checkpoint_file(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.is_absolute()
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!("invalid checkpoint path {}", relative.display()));
    }
    let joined = root.join(relative);
    let canonical = fs::canonicalize(&joined).map_err(|err| format!("{}: {err}", joined.display()))?;
    if !canonical.starts_with(root) {
        return Err(format!(
            "checkpoint file {} escapes checkpoint directory",
            relative.display()
        ));
    }
    Ok(canonical)
}

fn read_index(root: &Path) -> Result<Option<BTreeMap<String, PathBuf>>, String> {
    let index_path = root.join("model.safetensors.index.json");
    match fs::read(&index_path) {
        Ok(bytes) => {
            #[derive(Deserialize)]
            struct IndexFile {
                weight_map: BTreeMap<String, PathBuf>,
            }
            let index: IndexFile = serde_json::from_slice(&bytes)
                .map_err(|err| format!("{}: {err}", index_path.display()))?;
            Ok(Some(index.weight_map))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.to_string()),
    }
}

fn normalize_key(name: &str) -> &str {
    name.strip_prefix("language_model.")
        .or_else(|| name.strip_prefix("model.language_model."))
        .unwrap_or(name)
}

pub(crate) fn parse_layer_index(key: &str) -> Option<(usize, &str)> {
    let rest = key
        .strip_prefix("model.layers.")
        .or_else(|| key.strip_prefix("layers."))?;
    let (idx_str, tail) = rest.split_once('.')?;
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = idx_str.parse::<usize>().ok()?;
    Some((idx, tail))
}

pub(crate) fn parse_expert_key(key: &str) -> Option<(usize, usize, ExpertProjection, bool)> {
    let (layer, tail) = parse_layer_index(key)?;
    let rest = tail.strip_prefix("mlp.experts.")?;
    let (exp_str, proj_tail) = rest.split_once('.')?;
    if exp_str.is_empty() || !exp_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let expert_idx = exp_str.parse::<usize>().ok()?;
    if let Some(proj_name) = proj_tail.strip_suffix(".weight") {
        let proj = ExpertProjection::from_suffix(proj_name)?;
        return Some((layer, expert_idx, proj, false));
    }
    if let Some(proj_name) = proj_tail
        .strip_suffix(".weight_scale_inv")
        .or_else(|| proj_tail.strip_suffix(".weight_scale"))
    {
        let proj = ExpertProjection::from_suffix(proj_name)?;
        return Some((layer, expert_idx, proj, true));
    }
    None
}

fn detect_mtp_from_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
    num_hidden_layers: usize,
) -> usize {
    let mut mtp_layers = BTreeSet::new();
    for raw_name in names {
        let key = normalize_key(raw_name);
        if let Some((layer, tail)) = parse_layer_index(key)
            && layer >= num_hidden_layers
            && tail == "eh_proj.weight"
        {
            mtp_layers.insert(layer);
        }
    }
    let mut count = 0usize;
    while mtp_layers.contains(&(num_hidden_layers + count)) {
        count += 1;
    }
    count
}

pub(crate) fn fp8_scale_name(tensors: &BTreeMap<String, BailingTensor>, weight_key: &str) -> Option<String> {
    if let Some(prefix) = weight_key.strip_suffix(".weight") {
        for suffix in [".weight_scale_inv", ".weight_scale"] {
            let cand = format!("{prefix}{suffix}");
            if tensors.contains_key(&cand) {
                return Some(cand);
            }
        }
    }
    for suffix in ["_scale_inv", "_scale"] {
        let cand = format!("{weight_key}{suffix}");
        if tensors.contains_key(&cand) {
            return Some(cand);
        }
    }
    None
}

/// Validate every F8_E4M3 tensor's scale tensor dtype and shape (`ceil(rows/bn) x ceil(cols/bk)`),
/// including non-128 tail blocks such as `kv_a_proj_with_mqa [576, D]` and MTP `g_proj [64/32, D]`.
pub fn validate_fp8_scales(
    tensors: &BTreeMap<String, BailingTensor>,
    block_size: [usize; 2],
) -> Result<(), String> {
    let [bn, bk] = block_size;
    if bn == 0 || bk == 0 {
        return Err("FP8 block_size dimensions must be positive".into());
    }
    for (key, weight) in tensors {
        if weight.dtype != "F8_E4M3" {
            continue;
        }
        let scale_key = fp8_scale_name(tensors, key)
            .ok_or_else(|| format!("FP8 tensor {key} is missing weight_scale_inv"))?;
        let scale = &tensors[&scale_key];
        if scale.dtype != "F32" {
            return Err(format!(
                "FP8 scale {scale_key} must have dtype F32, got {}",
                scale.dtype
            ));
        }
        let expected_shape = match weight.shape.as_slice() {
            [rows, cols] => {
                if *rows == 0 || *cols == 0 {
                    return Err(format!("FP8 tensor {key} has zero dimension"));
                }
                vec![rows.div_ceil(bn), cols.div_ceil(bk)]
            }
            [batch, rows, cols] => {
                if *batch == 0 || *rows == 0 || *cols == 0 {
                    return Err(format!("FP8 tensor {key} has zero dimension"));
                }
                vec![*batch, rows.div_ceil(bn), cols.div_ceil(bk)]
            }
            other => {
                return Err(format!(
                    "unsupported FP8 tensor rank for {key}: shape {other:?}"
                ));
            }
        };
        if scale.shape != expected_shape {
            return Err(format!(
                "FP8 block scale mismatch for {key} ({:?}): expected {expected_shape:?}, got {:?}",
                weight.shape, scale.shape
            ));
        }
    }
    Ok(())
}

const SHARD_READ_CHUNK: usize = 4 * 1024 * 1024;
#[cfg(target_os = "macos")]
const SHARD_PAGE_MASK: u64 = 16 * 1024 - 1;
#[cfg(not(target_os = "macos"))]
const SHARD_PAGE_MASK: u64 = 0;

#[cfg(target_os = "macos")]
#[repr(align(16384))]
struct AlignedChunk([MaybeUninit<u8>; SHARD_READ_CHUNK]);

pub(crate) struct ShardReader {
    pinned: PinnedShard,
    #[cfg(target_os = "macos")]
    scratch: Box<AlignedChunk>,
}

impl ShardReader {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let pinned = PinnedShard::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
        Self::from_pinned(pinned, path)
    }

    pub(crate) fn from_pinned(pinned: PinnedShard, path: &Path) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: The pinned descriptor stays open for the duration of the call.
            if unsafe { libc::fcntl(pinned.file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
                return Err(format!("{}: {}", path.display(), io::Error::last_os_error()));
            }
        }
        Ok(Self {
            pinned,
            #[cfg(target_os = "macos")]
            // SAFETY: every byte in AlignedChunk is MaybeUninit and needs no initialization.
            scratch: unsafe { Box::<AlignedChunk>::new_uninit().assume_init() },
        })
    }

    pub(crate) fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.pinned.file.as_raw_fd()
    }

    pub(crate) fn read(&mut self, tensor: &BailingTensor, bytes: &mut Vec<u8>) -> Result<(), String> {
        let len = self.tensor_len(tensor)?;
        bytes.clear();
        bytes.try_reserve_exact(len).map_err(|err| format!("{}: {err}", tensor.name))?;
        self.pread(tensor, &mut bytes.spare_capacity_mut()[..len])?;
        // SAFETY: pread initialized every byte in the new length.
        unsafe { bytes.set_len(len) };
        Ok(())
    }

    fn read_into(&mut self, tensor: &BailingTensor, bytes: &mut [u8]) -> Result<(), String> {
        if self.tensor_len(tensor)? != bytes.len() {
            return Err(format!("unexpected bytes for {}", tensor.name));
        }
        // SAFETY: initialized u8s can be viewed as MaybeUninit<u8> of the same length.
        // pread only writes bytes and leaves any bytes past a short read initialized.
        let buffer = unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<MaybeUninit<u8>>(), bytes.len())
        };
        self.pread(tensor, buffer)
    }

    fn tensor_len(&self, tensor: &BailingTensor) -> Result<usize, String> {
        if tensor.range.start > tensor.range.end || tensor.range.end > self.pinned.identity.size {
            return Err(format!("tensor {} exceeds shard bounds", tensor.name));
        }
        usize::try_from(tensor.bytes()).map_err(|_| "tensor byte length overflow".into())
    }

    fn pread(&mut self, tensor: &BailingTensor, buffer: &mut [MaybeUninit<u8>]) -> Result<(), String> {
        if buffer.is_empty() {
            return Ok(());
        }
        let file = &self.pinned.file;
        #[cfg(target_os = "macos")]
        {
            // APFS can bypass the cache only when both the offset and buffer are page aligned.
            let start = tensor.range.start;
            let end = tensor.range.end;
            let file_len = self.pinned.identity.size;
            let mut cursor = start & !SHARD_PAGE_MASK;
            let aligned_end = end.checked_add(SHARD_PAGE_MASK)
                .map_or(file_len, |n| (n & !SHARD_PAGE_MASK).min(file_len));
            while cursor < aligned_end {
                let count = (aligned_end - cursor).min(SHARD_READ_CHUNK as u64) as usize;
                let chunk = &mut self.scratch.0[..count];
                Self::pread_chunk(file, &tensor.name, cursor, chunk)?;
                let first = start.max(cursor);
                let last = end.min(cursor + count as u64);
                let src = (first - cursor) as usize..(last - cursor) as usize;
                let dst = (first - start) as usize..(last - start) as usize;
                buffer[dst].copy_from_slice(&chunk[src]);
                cursor += count as u64;
            }
        }
        #[cfg(not(target_os = "macos"))]
        for (index, chunk) in buffer.chunks_mut(SHARD_READ_CHUNK).enumerate() {
            let offset = tensor.range.start + (index * SHARD_READ_CHUNK) as u64;
            Self::pread_chunk(file, &tensor.name, offset, chunk)?;
        }
        Ok(())
    }

    fn pread_chunk(file: &File, name: &str, offset: u64, chunk: &mut [MaybeUninit<u8>]) -> Result<(), String> {
        let mut done = 0;
        while done < chunk.len() {
            // Re-read the partial page after a short read to keep the offset and pointer aligned.
            let start = done & !(SHARD_PAGE_MASK as usize);
            let at = libc::off_t::try_from(offset + start as u64).map_err(|_| "tensor offset overflow")?;
            // SAFETY: the slice provides the stated number of writable bytes.
            let dst = &mut chunk[start..];
            let n = unsafe { libc::pread(file.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len(), at) };
            if n < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("could not read {name}: {error}"));
            }
            let initialized = start + n as usize;
            if initialized <= done {
                return Err(format!("unexpected EOF reading {name}"));
            }
            done = initialized;
        }
        Ok(())
    }

    pub(crate) fn verify_unchanged(&self) -> Result<(), String> {
        self.pinned.verify().map_err(|err| err.to_string())
    }
}

struct BankStaging {
    out_dim: usize,
    in_dim: usize,
    block_size: [usize; 2],
    weight_fp8: Vec<u8>,
    scale_inv_f32: Vec<f32>,
    seen_weights: Vec<bool>,
    seen_scales: Vec<bool>,
    remaining: usize,
}

impl BankStaging {
    fn new(
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
        block_size: [usize; 2],
    ) -> Result<Self, String> {
        let weight_per_expert = out_dim
            .checked_mul(in_dim)
            .ok_or("expert weight dimension overflow")?;
        let total_weight = num_experts
            .checked_mul(weight_per_expert)
            .ok_or("expert bank weight size overflow")?;
        let scale_rows = out_dim.div_ceil(block_size[0]);
        let scale_cols = in_dim.div_ceil(block_size[1]);
        let scale_per_expert = scale_rows
            .checked_mul(scale_cols)
            .ok_or("expert scale dimension overflow")?;
        let total_scale = num_experts
            .checked_mul(scale_per_expert)
            .ok_or("expert bank scale size overflow")?;
        Ok(Self {
            out_dim,
            in_dim,
            block_size,
            weight_fp8: vec![0u8; total_weight],
            scale_inv_f32: vec![0.0f32; total_scale],
            seen_weights: vec![false; num_experts],
            seen_scales: vec![false; num_experts],
            remaining: num_experts * 2,
        })
    }

    fn bytes_allocated(&self) -> u64 {
        (self.weight_fp8.len() + self.scale_inv_f32.len() * 4) as u64
    }
}

fn read_pinned_header(path: &Path) -> Result<(Header, FileIdentity), String> {
    let read = || {
        let shard = PinnedShard::open(path)?;
        let header = Header::read(&shard.file)?;
        shard.verify()?;
        Ok::<_, io::Error>((header, shard.identity))
    };
    read().map_err(|err| format!("{}: {err}", path.display()))
}

impl BailingManifest {
    pub fn inspect(checkpoint: &Path, include_mtp: bool) -> Result<Self, String> {
        let root = fs::canonicalize(checkpoint).map_err(|err| err.to_string())?;
        let config_path = checkpoint_file(&root, Path::new("config.json"))?;
        let config_bytes = fs::read(&config_path).map_err(|err| format!("{}: {err}", config_path.display()))?;
        let mut config = BailingConfig::parse(&config_bytes)?;

        let index = read_index(&root)?;
        let mut single = None;
        let detected_mtp_layers = if let Some(map) = &index {
            detect_mtp_from_names(map.keys().map(String::as_str), config.num_hidden_layers)
        } else {
            let single_path = checkpoint_file(&root, Path::new("model.safetensors"))?;
            let (header, identity) = read_pinned_header(&single_path)?;
            let detected = detect_mtp_from_names(header.entries.keys().map(String::as_str), config.num_hidden_layers);
            single = Some((header, identity));
            detected
        };

        let effective_mtp = detected_mtp_layers.max(config.config_nextn_predict_layers);
        config.apply_detected_mtp_layers(if include_mtp { effective_mtp } else { 0 });
        let detected_mtp_layers = effective_mtp;

        let mut shard_relatives: BTreeSet<PathBuf> = match &index {
            Some(map) => map.values().cloned().collect(),
            None => BTreeSet::from([PathBuf::from("model.safetensors")]),
        };
        if shard_relatives.is_empty() {
            return Err("checkpoint index contains no shard files".into());
        }

        // Partition shards when `--no-mtp` (`include_mtp == false`) so MTP-only shards are never
        // opened or mapped.
        let mut mtp_only_shards = BTreeSet::new();
        if !include_mtp && let Some(map) = &index {
            let mut shard_has_trunk = BTreeSet::new();
            let mut shard_has_mtp = BTreeSet::new();
            for (name, shard) in map {
                let key = normalize_key(name);
                if let Some((layer, _)) = parse_layer_index(key)
                    && layer >= config.num_hidden_layers
                {
                    shard_has_mtp.insert(shard.clone());
                } else {
                    shard_has_trunk.insert(shard.clone());
                }
            }
            for shard in shard_has_mtp {
                if !shard_has_trunk.contains(&shard) {
                    mtp_only_shards.insert(shard);
                }
            }
        }

        let mut skipped_mtp_shards = Vec::new();
        let mut active_relatives = Vec::new();
        for rel in std::mem::take(&mut shard_relatives) {
            if mtp_only_shards.contains(&rel) {
                skipped_mtp_shards.push(rel);
            } else {
                active_relatives.push(rel);
            }
        }

        let mut shards = Vec::with_capacity(active_relatives.len());
        let mut shard_identities = Vec::with_capacity(active_relatives.len());
        let mut tensors = BTreeMap::new();
        let mut found = BTreeSet::new();

        for (shard_idx, relative) in active_relatives.iter().enumerate() {
            if relative.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
                return Err(format!("invalid checkpoint shard {}", relative.display()));
            }
            let path = checkpoint_file(&root, relative)?;
            let (header, identity) = single.take().map_or_else(|| read_pinned_header(&path), Ok)?;
            shards.push(path.clone());
            shard_identities.push(identity);

            for (name, value) in &header.entries {
                if let Some(expected) = index.as_ref().and_then(|map| map.get(name)) {
                    if expected != relative {
                        return Err(format!("wrong shard for checkpoint tensor {name}"));
                    }
                    found.insert(name.clone());
                } else if index.is_some() {
                    return Err(format!("unindexed model tensor {name}"));
                }
                let key = normalize_key(name);
                if !include_mtp
                    && let Some((layer, _)) = parse_layer_index(key)
                    && layer >= config.num_hidden_layers
                {
                    continue;
                }
                let entry: Entry = serde_json::from_value(value.clone())
                    .map_err(|err| format!("invalid tensor {name}: {err}"))?;
                let byte_len =
                    entry_bytes(&entry).ok_or_else(|| format!("invalid dtype or shape for {name}"))?;
                let range = header
                    .range(&entry, byte_len)
                    .map_err(|err| format!("invalid byte range for {name}: {err}"))?;
                let tensor = BailingTensor {
                    name: name.clone(),
                    shard_idx,
                    path: path.clone(),
                    dtype: entry.dtype,
                    shape: entry.shape,
                    range: range.start as u64..range.end as u64,
                };
                if tensors.insert(key.to_owned(), tensor).is_some() {
                    return Err(format!("duplicate checkpoint tensor {key}"));
                }
            }
        }

        if let Some(map) = &index {
            for (name, rel) in map {
                if mtp_only_shards.contains(rel) {
                    continue;
                }
                if !found.contains(name) {
                    return Err(format!("missing checkpoint tensor {name}"));
                }
            }
        }

        validate_fp8_scales(&tensors, config.fp8_block_size)?;
        validate_bailing_layer_shapes(&config, &tensors)?;

        Ok(Self {
            root,
            config,
            shards,
            shard_names: active_relatives,
            shard_identities,
            skipped_mtp_shards,
            detected_mtp_layers,
            tensors,
        })
    }

    /// Weight payloads used by the text runtime, including packed expert banks.
    pub fn resident_bytes(&self) -> u64 {
        let bytes = self.tensors.iter().filter(|(key, _)| {
            parse_layer_index(key).is_some()
                || matches!(key.strip_prefix("model.").unwrap_or(key),
                    "word_embeddings.weight" | "embed_tokens.weight" | "norm.weight" | "lm_head.weight")
        }).map(|(_, tensor)| tensor.bytes()).fold(0, u64::saturating_add);
        // MLA absorption keeps the FP32 key and value projections beside the source weight.
        bytes.saturating_add(self.mla_expansion_bytes())
    }

    /// Cold-state weight bytes for the multimodal vision tower (`model.visual.*`)
    /// and its 2-layer projector (`linear_proj.*`).
    pub fn vision_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|(key, _)| {
                key.starts_with("model.visual.") || key.starts_with("linear_proj.")
            })
            .map(|(_, tensor)| tensor.bytes())
            .fold(0, u64::saturating_add)
    }

    pub(crate) fn mla_expansion_bytes(&self) -> u64 {
        let c = &self.config;
        (c.mla_layer_count(self.has_mtp_weights()) as u64)
            .saturating_mul(c.num_attention_heads as u64)
            .saturating_mul(c.kv_lora_rank as u64)
            .saturating_mul(c.qk_nope_head_dim.saturating_add(c.v_head_dim) as u64)
            .saturating_mul(4)
    }

    fn verify_shard(&self, index: usize, pinned: &PinnedShard) -> Result<(), String> {
        if self.shard_identities[index] != pinned.identity {
            return Err(format!("{} changed after Bailing manifest inspection", self.shard_names[index].display()));
        }
        pinned.verify().map_err(|err| err.to_string())
    }

    fn source_shard<'a>(&self, source: &'a PinnedSource, index: usize) -> Result<&'a PinnedShard, String> {
        let pinned = source.shard(&self.shard_names[index]).map_err(|err| err.to_string())?;
        self.verify_shard(index, pinned)?;
        Ok(pinned)
    }

    pub(crate) fn verify_source(&self, source: &PinnedSource) -> Result<(), String> {
        for index in 0..self.shards.len() {
            self.source_shard(source, index)?;
        }
        Ok(())
    }

    pub(crate) fn shard_reader(
        &self, index: usize, source: Option<&PinnedSource>,
    ) -> Result<ShardReader, String> {
        let path = &self.shards[index];
        let pinned = if let Some(source) = source {
            self.source_shard(source, index)?.clone()
        } else {
            let pinned = PinnedShard::open(path).map_err(|err| err.to_string())?;
            self.verify_shard(index, &pinned)?;
            pinned
        };
        ShardReader::from_pinned(pinned, path)
    }

    fn embedding_tensor(&self) -> Option<&BailingTensor> {
        if self.config.tie_word_embeddings {
            return None;
        }
        let mut candidates = self.tensors.iter().filter(|(key, _)| is_embedding(key));
        let (_, tensor) = candidates.next()?;
        (candidates.next().is_none() && tensor.dtype == "BF16"
            && tensor.shape == [self.config.vocab_size, self.config.hidden_size])
            .then_some(tensor)
    }

    pub fn embed_table_bytes(&self) -> u64 {
        self.embedding_tensor().map_or(0, BailingTensor::bytes)
    }

    pub(crate) fn open_embedding(
        &self, source: &PinnedSource, cache_bytes: usize,
    ) -> Result<Option<Box<crate::engram_stream::StreamEmbed>>, String> {
        let Some(tensor) = self.embedding_tensor() else { return Ok(None) };
        let shard = self.source_shard(source, tensor.shard_idx)?;
        crate::glm_embed::dense_bf16(shard, tensor.range.start, self.config.vocab_size,
            self.config.hidden_size, cache_bytes).map(Some).map_err(|err| err.to_string())
    }

    /// Resident weights and the maximum payload staged while assembling weight banks.
    pub fn load_peak_bytes(&self) -> u64 {
        self.load_peak_bytes_for(false)
    }

    pub fn load_peak_bytes_for(&self, streamed: bool) -> u64 {
        self.resident_bytes().saturating_sub(if streamed { self.embed_table_bytes() } else { 0 })
            .saturating_add(self.staging_bytes_for(streamed))
    }

    pub(crate) fn lm_head_packed_eligible(&self) -> bool {
        let cfg = &self.config;
        let (n, k) = (cfg.vocab_size, cfg.hidden_size);
        let mut heads = ["model.lm_head.weight", "lm_head.weight"].into_iter()
            .filter_map(|key| self.tensors.get_key_value(key));
        let Some((key, head)) = heads.next() else { return false };
        heads.next().is_none() && !cfg.tie_word_embeddings
            && n >= 32 && n.is_multiple_of(32)
            && k >= 128 && k.is_multiple_of(128) && k <= u16::MAX as usize
            && n <= u32::MAX as usize / k
            && head.dtype == "BF16" && head.shape == [n, k]
            && fp8_scale_name(&self.tensors, key).is_none()
            && ["VESPERFORGE_PACKED_HEAD", "VESPERFORGE_DSV41_PACKED_HEAD"]
                .iter()
                .all(|name| std::env::var_os(name).as_deref() != Some(std::ffi::OsStr::new("0")))
    }

    fn staging_bytes_for(&self, streamed: bool) -> u64 {
        let mut banks = BTreeMap::<_, (u64, usize)>::new();
        let mut by_shard = vec![Vec::new(); self.shards.len()];
        let mut peak = 0;
        let streamed = streamed && self.embedding_tensor().is_some();
        let packed_head = self.lm_head_packed_eligible();
        for (key, tensor) in &self.tensors {
            if streamed && is_embedding(key) {
                continue;
            }
            if let Some((layer, _, projection, _)) = parse_expert_key(key) {
                let bank = (layer, projection);
                let (bytes, count) = banks.entry(bank).or_default();
                *bytes = bytes.saturating_add(tensor.bytes());
                *count += 1;
                by_shard[tensor.shard_idx].push(bank);
            } else if parse_layer_index(key).is_some() || matches!(
                key.strip_prefix("model.").unwrap_or(key),
                "word_embeddings.weight" | "embed_tokens.weight" | "norm.weight" | "lm_head.weight"
            ) {
                // A single spine weight or packed bank and its metadata may be live on the host.
                let staged = if packed_head && matches!(key.as_str(), "lm_head.weight" | "model.lm_head.weight") {
                    self.config.vocab_size.min(4096) as u64 * self.config.hidden_size as u64 * 2
                } else {
                    tensor.bytes().saturating_mul(2)
                };
                peak = peak.max(staged);
            }
        }
        let mut active = 0_u64;
        let mut seen = BTreeSet::new();
        for bank in by_shard.into_iter().flatten() {
            let (bytes, remaining) = banks.get_mut(&bank).expect("indexed expert bank");
            if seen.insert(bank) {
                active = active.saturating_add(*bytes);
                peak = peak.max(active);
            }
            *remaining -= 1;
            if *remaining == 0 {
                active = active.saturating_sub(*bytes);
            }
        }
        peak
    }

    /// The optional full-vocabulary affine Q3-g64 draft payload, including scales and biases.
    pub fn q3_draft_head_bytes(&self) -> Option<u64> {
        if !self.has_mtp_weights() || !self.config.hidden_size.is_multiple_of(64) {
            return None;
        }
        let head = self.tensors.get("model.lm_head.weight").or_else(|| self.tensors.get("lm_head.weight"))?;
        if head.dtype != "BF16" || head.shape != [self.config.vocab_size, self.config.hidden_size] {
            return None;
        }
        let row_bytes = (self.config.hidden_size / 64) as u64 * (24 + 4);
        Some((self.config.vocab_size as u64).saturating_mul(row_bytes))
    }

    pub fn has_mtp_weights(&self) -> bool {
        self.config.num_nextn_predict_layers > 0
    }

    /// Stream source shards one by one, assemble each layer's 512 dispersed 2D experts into
    /// contiguous 3D `[num_experts, out, in]` weight and scale banks, emit completed banks
    /// immediately, and close each shard before opening the next one.
    pub fn stream_expert_banks(
        &self,
        on_bank: impl FnMut(AssembledExpertBank) -> Result<(), String>,
    ) -> Result<AssemblerStats, String> {
        crate::text::finish_steps(self.stream_expert_bank_steps(
            None,
            None::<(
                &crate::governor::WiredLimitArbiter,
                &mut Option<crate::governor::WiredLease<'_>>,
                bool,
                u64,
            )>,
            on_bank,
        ))
    }

    pub(crate) async fn stream_expert_bank_steps<'a, B: crate::governor::LimitBackend>(
        &self,
        source: Option<&PinnedSource>,
        mut cache_yield: Option<(
            &'a crate::governor::WiredLimitArbiter<B>,
            &mut Option<crate::governor::WiredLease<'a, B>>,
            bool,
            u64,
        )>,
        mut on_bank: impl FnMut(AssembledExpertBank) -> Result<(), String>,
    ) -> Result<AssemblerStats, String> {
        let mut by_shard: Vec<Vec<(usize, usize, ExpertProjection, bool, &BailingTensor)>> =
            vec![Vec::new(); self.shards.len()];
        let mut bank_expected_dims: BTreeMap<(usize, ExpertProjection), (usize, usize)> =
            BTreeMap::new();

        for (key, tensor) in &self.tensors {
            let Some((layer, expert_idx, proj, is_scale)) = parse_expert_key(key) else {
                continue;
            };
            if expert_idx >= self.config.num_experts {
                return Err(format!(
                    "expert index {expert_idx} out of bounds for {} experts in {key}",
                    self.config.num_experts
                ));
            }
            if !is_scale {
                if tensor.dtype != "F8_E4M3" || tensor.shape.len() != 2 {
                    return Err(format!(
                        "expert weight {key} must be 2D F8_E4M3, got {} {:?}",
                        tensor.dtype, tensor.shape
                    ));
                }
                let dims = (tensor.shape[0], tensor.shape[1]);
                if let Some(&prev) = bank_expected_dims.get(&(layer, proj)) {
                    if prev != dims {
                        return Err(format!(
                            "inconsistent expert shape in layer {layer} {}: expected {prev:?}, got {dims:?}",
                            proj.as_str()
                        ));
                    }
                } else {
                    bank_expected_dims.insert((layer, proj), dims);
                }
            }
            by_shard[tensor.shard_idx].push((layer, expert_idx, proj, is_scale, tensor));
        }

        let mut staging: BTreeMap<(usize, ExpertProjection), BankStaging> = BTreeMap::new();
        let mut in_flight_bytes = 0u64;
        let mut emitted_bytes = 0u64;
        let mut stats = AssemblerStats {
            shards_skipped_mtp: self.skipped_mtp_shards.len(),
            ..Default::default()
        };

        for (shard_idx, items) in by_shard.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let mut shard = self.shard_reader(shard_idx, source)?;
            stats.shards_opened += 1;
            stats.max_concurrent_shard_mmaps = stats.max_concurrent_shard_mmaps.max(1);
            let shard_bytes = shard.pinned.identity.size;
            stats.max_shard_mmap_bytes = stats.max_shard_mmap_bytes.max(shard_bytes);

            let mut bytes = Vec::new();
            for (index, &(layer, expert_idx, proj, is_scale, tensor)) in items.iter().enumerate() {
                if by_shard.len() == 1
                    && index > 0
                    && index % crate::text::LOAD_TENSORS_PER_STEP == 0
                {
                    if let Some((arbiter, cache, cooperative, ceiling_bytes)) = cache_yield.as_mut() {
                        yield_with_cache_ceiling(*arbiter, cache, *cooperative, *ceiling_bytes).await?;
                    } else {
                        crate::text::yield_load_step().await;
                    }
                }
                let bank_key = (layer, proj);
                if !staging.contains_key(&bank_key) {
                    let &(out_dim, in_dim) = bank_expected_dims.get(&bank_key).ok_or_else(|| {
                        format!("missing expert weights for layer {layer} {}", proj.as_str())
                    })?;
                    let bank = BankStaging::new(
                        self.config.num_experts,
                        out_dim,
                        in_dim,
                        self.config.fp8_block_size,
                    )?;
                    in_flight_bytes += bank.bytes_allocated();
                    stats.max_in_flight_bank_bytes =
                        stats.max_in_flight_bank_bytes.max(in_flight_bytes);
                    staging.insert(bank_key, bank);
                }

                let bank = staging.get_mut(&bank_key).expect("bank staged");
                if is_scale {
                    shard.read(tensor, &mut bytes)?;
                    let scale_rows = bank.out_dim.div_ceil(bank.block_size[0]);
                    let scale_cols = bank.in_dim.div_ceil(bank.block_size[1]);
                    let per_expert = scale_rows * scale_cols;
                    if tensor.dtype != "F32" || tensor.shape != [scale_rows, scale_cols] {
                        return Err(format!(
                            "expert scale shape mismatch in layer {layer} expert {expert_idx} {}",
                            proj.as_str()
                        ));
                    }
                    if bytes.len() != per_expert * 4 {
                        return Err(format!("truncated expert scale bytes for {}", tensor.name));
                    }
                    if bank.seen_scales[expert_idx] {
                        return Err(format!(
                            "duplicate expert scale for layer {layer} expert {expert_idx} {}",
                            proj.as_str()
                        ));
                    }
                    let dst = &mut bank.scale_inv_f32
                        [expert_idx * per_expert..(expert_idx + 1) * per_expert];
                    for (slot, chunk) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
                        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if !val.is_finite() || val <= 0.0 {
                            return Err(format!(
                                "non-finite or non-positive scale in layer {layer} expert {expert_idx} {}: {val}",
                                proj.as_str()
                            ));
                        }
                        *slot = val;
                    }
                    bank.seen_scales[expert_idx] = true;
                } else {
                    let per_expert = bank.out_dim * bank.in_dim;
                    if bank.seen_weights[expert_idx] {
                        return Err(format!(
                            "duplicate expert weight for layer {layer} expert {expert_idx} {}",
                            proj.as_str()
                        ));
                    }
                    let dst =
                        &mut bank.weight_fp8[expert_idx * per_expert..(expert_idx + 1) * per_expert];
                    shard.read_into(tensor, dst)?;
                    bank.seen_weights[expert_idx] = true;
                }
                let staged = in_flight_bytes.saturating_add(bytes.capacity() as u64);
                stats.peak_streaming_bytes = stats.peak_streaming_bytes.max(staged);
                stats.peak_retained_bytes = stats.peak_retained_bytes.max(emitted_bytes + staged);

                bank.remaining -= 1;
                if bank.remaining == 0 {
                    let finished = staging.remove(&bank_key).expect("finished bank");
                    in_flight_bytes -= finished.bytes_allocated();
                    let bank_bytes = finished.bytes_allocated();
                    let assembled = AssembledExpertBank {
                        layer,
                        projection: proj,
                        num_experts: self.config.num_experts,
                        out_dim: finished.out_dim,
                        in_dim: finished.in_dim,
                        block_size: finished.block_size,
                        weight_fp8: finished.weight_fp8,
                        scale_inv_f32: finished.scale_inv_f32,
                    };
                    on_bank(assembled)?;
                    emitted_bytes += bank_bytes;
                    stats.banks_emitted += 1;
                    stats.total_bank_bytes_emitted += bank_bytes;
                }
            }
            shard.verify_unchanged()?;
            if let Some((arbiter, cache, cooperative, ceiling_bytes)) = cache_yield.as_mut() {
                yield_with_cache_ceiling(*arbiter, cache, *cooperative, *ceiling_bytes).await?;
            } else {
                crate::text::yield_load_step().await;
            }
        }

        if let Some(((layer, proj), leftover)) = staging.into_iter().next() {
            return Err(format!(
                "incomplete expert bank for layer {layer} {}: {} tensors missing",
                proj.as_str(),
                leftover.remaining
            ));
        }

        if stats.total_bank_bytes_emitted > 0 {
            stats.peak_overhead_ratio =
                stats.peak_retained_bytes as f64 / stats.total_bank_bytes_emitted as f64;
        }
        Ok(stats)
    }
}

pub(crate) async fn yield_with_cache_ceiling<'a, B: crate::governor::LimitBackend>(
    arbiter: &'a crate::governor::WiredLimitArbiter<B>,
    cache: &mut Option<crate::governor::WiredLease<'a, B>>,
    cooperative: bool,
    ceiling_bytes: u64,
) -> Result<(), String> {
    if cooperative && let Some(mut lease) = cache.take() {
        lease.finish()?;
        crate::text::yield_load_step().await;
        *cache = Some(arbiter.cache_ceiling_lease(ceiling_bytes)?);
    } else {
        crate::text::yield_load_step().await;
    }
    Ok(())
}

fn validate_bailing_layer_shapes(
    config: &BailingConfig,
    tensors: &BTreeMap<String, BailingTensor>,
) -> Result<(), String> {
    let kv_a_rows = config.kv_lora_rank + config.qk_rope_head_dim;
    for (key, tensor) in tensors {
        if let Some((layer, tail)) = parse_layer_index(key)
            && layer < config.total_layers()
        {
            if tail == "attention.kv_a_proj_with_mqa.weight" {
                if tensor.shape != [kv_a_rows, config.hidden_size] {
                    return Err(format!(
                        "unexpected kv_a_proj_with_mqa shape in {key}: {:?}",
                        tensor.shape
                    ));
                }
            } else if tail == "attention.g_proj.weight" && config.is_mla_layer(layer) {
                let expected = [config.num_attention_heads, config.hidden_size];
                if tensor.shape != expected {
                    return Err(format!(
                        "unexpected MLA g_proj shape in {key}: expected {expected:?}, got {:?}",
                        tensor.shape
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Read one checkpoint tensor with positional I/O.
pub fn read_tensor_bytes(tensor: &BailingTensor) -> Result<Vec<u8>, String> {
    let mut shard = ShardReader::open(&tensor.path)?;
    let mut bytes = Vec::new();
    shard.read(tensor, &mut bytes)?;
    shard.verify_unchanged()?;
    Ok(bytes)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[allow(dead_code)]
    mod fixtures {
        include!("../tests/support/bailing.rs");
    }

    #[test]
    fn packed_head_budget_matches_tile_or_dense_staging() {
        const ENABLED: &str = "VESPERFORGE_PACKED_HEAD";
        const SHARED: &str = "VESPERFORGE_DSV41_PACKED_HEAD";
        const CHILD: &str = "VF_BAILING_BUDGET_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The packing controls are process-wide and other tests load models concurrently.
            for (head, shared) in [("1", "1"), ("0", "1"), ("1", "0")] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "bailing_loader::tests::packed_head_budget_matches_tile_or_dense_staging", "--nocapture"])
                    .envs([(ENABLED, head), (SHARED, shared), (CHILD, "1")])
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(output.status.success() && stdout.contains("1 passed"),
                    "{stdout}{}", String::from_utf8_lossy(&output.stderr));
            }
            return;
        }

        let fixture = fixtures::BailingFixture::new("packed-head-budget");
        let mut config = fixtures::mini_streaming_config(3, 4, 3, 1, 4);
        const N: usize = 4128;
        const K: usize = 256;
        config["text_config"]["vocab_size"] = N.into();
        fixture.write_config(&config);
        let mut shard = fixtures::SyntheticShard::new("model.safetensors");
        shard.push_bf16_zeros("lm_head.weight", &[N, K]);
        shard.push_bf16_zeros("model.word_embeddings.weight", &[N, K]);
        fixture.write_single_shard(&shard);
        let mut manifest = BailingManifest::inspect(fixture.root(), false).unwrap();

        let on = [ENABLED, SHARED].iter().all(|name| std::env::var(name).unwrap() == "1");
        let head_bytes = (N * K * 2) as u64;
        let tile_bytes = (4096 * K * 2) as u64;
        for tied in [false, true] {
            manifest.config.tie_word_embeddings = tied;
            let packed = on && !tied;
            assert_eq!(manifest.lm_head_packed_eligible(), packed);
            let staging = if packed { tile_bytes } else { 2 * head_bytes };
            let resident = manifest.resident_bytes();
            let embed = manifest.embed_table_bytes();
            assert_eq!(manifest.staging_bytes_for(false), 2 * head_bytes);
            assert_eq!(manifest.load_peak_bytes_for(false), resident + 2 * head_bytes);
            // Tied embeddings cannot stream, so they determine the peak even in streamed mode.
            let (staging, embed) = if tied { (2 * head_bytes, 0) } else { (staging, embed) };
            assert_eq!(manifest.staging_bytes_for(true), staging);
            assert_eq!(manifest.load_peak_bytes_for(true), resident - embed + staging);
        }
    }

    #[test]
    fn shard_reader_preserves_unaligned_ranges_across_chunks_and_rejects_short_files() {
        let path = std::env::temp_dir().join(format!("vf-bailing-pread-{}", std::process::id()));
        let start = 37;
        let end = SHARD_READ_CHUNK + 119;
        let payload: Vec<_> = (0..end + 37).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &payload).unwrap();
        let result = (|| -> Result<(), String> {
            let mut shard = ShardReader::open(&path)?;
            #[cfg(target_os = "macos")]
            assert_eq!(shard.scratch.0.as_ptr().addr() & SHARD_PAGE_MASK as usize, 0);
            let tensor = BailingTensor {
                name: "weights".into(),
                shard_idx: 0,
                path: path.clone(),
                dtype: "U8".into(),
                shape: vec![end - start],
                range: start as u64..end as u64,
            };
            let mut received = Vec::new();
            shard.read(&tensor, &mut received)?;
            assert_eq!(received, &payload[start..end]);
            let mut bank = vec![0; end - start];
            shard.read_into(&tensor, &mut bank)?;
            assert_eq!(bank, received);
            File::options().write(true).open(&path).unwrap().set_len(256).unwrap();
            let error = shard.read(&tensor, &mut received).unwrap_err();
            assert!(error.contains("unexpected EOF"));
            assert!(received.is_empty());
            assert!(shard.verify_unchanged().is_err());
            Ok(())
        })();
        fs::remove_file(path).unwrap();
        result.unwrap();
    }
}
