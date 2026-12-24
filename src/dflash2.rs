//! DFlash2 external draft checkpoint manifest, license gate, memory ledger, and receipt contract.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::moss_lora::{Sha256, hex_sha256};
use crate::precision::Plan;

const MAX_SAFETENSORS_HEADER: usize = 100_000_000;
const QUANT_GROUP_SIZE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DraftQuant {
    #[serde(alias = "bfloat16", alias = "BF16", alias = "Bf16")]
    Bf16,
    #[serde(alias = "Q8")]
    Q8,
    #[serde(alias = "oq4", alias = "OQ4", alias = "Q4")]
    Q4,
}

impl DraftQuant {
    pub fn bits(self) -> usize {
        match self {
            Self::Bf16 => 16,
            Self::Q8 => 8,
            Self::Q4 => 4,
        }
    }

    pub fn receipt_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8_g64_bf16_codebooks",
            Self::Q4 => "oq4_g64_bf16_codebooks",
        }
    }

    pub fn as_u8(self) -> u8 {
        match self {
            Self::Bf16 => 0,
            Self::Q8 => 1,
            Self::Q4 => 2,
        }
    }
}

impl std::str::FromStr for DraftQuant {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "q8" | "8" => Ok(Self::Q8),
            "q4" | "oq4" | "4" => Ok(Self::Q4),
            other => Err(format!(
                "invalid --draft-quant `{other}` (expected q4, q8, or bf16)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TapAdapter {
    SingleStreamPostLayer,
    NextLayerHcAttnMixed,
    PostLayerHcMean4,
    InklingUnrolled,
}

impl TapAdapter {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::SingleStreamPostLayer => 0,
            Self::NextLayerHcAttnMixed => 1,
            Self::PostLayerHcMean4 => 2,
            Self::InklingUnrolled => 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
    pub architecture: String,
    pub num_hidden_layers: usize,
    pub block_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub vocab_size: usize,
    pub valid_vocab_size: Option<usize>,
    pub mask_token_id: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    pub is_causal: bool,
    pub target_hidden_reduction: Option<TapAdapter>,
    pub final_logit_softcapping: Option<f64>,
    pub target_layer_ids: Vec<usize>,
}

impl DFlash2Config {
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    pub fn conv_proj_dim(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }

    pub fn tap_in_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    pub fn effective_valid_vocab_size(&self) -> usize {
        self.valid_vocab_size.unwrap_or(self.vocab_size)
    }

    pub fn from_json(raw: &Value) -> Result<Self, String> {
        let nested = raw.get("dflash_config").filter(|v| v.is_object());
        let get_field = |key: &str| -> Option<&Value> {
            raw.get(key)
                .filter(|v| !v.is_null())
                .or_else(|| nested.and_then(|n| n.get(key)).filter(|v| !v.is_null()))
        };
        let req_usize = |key: &str| -> Result<usize, String> {
            get_field(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("DFlash2 config missing or invalid integer `{key}`"))
        };
        let opt_usize = |key: &str, default: usize| -> Result<usize, String> {
            match get_field(key) {
                None => Ok(default),
                Some(v) => v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| format!("DFlash2 config invalid integer `{key}`")),
            }
        };
        let opt_f64 = |key: &str, default: f64| -> Result<f64, String> {
            match get_field(key) {
                None => Ok(default),
                Some(v) => v
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| format!("DFlash2 config invalid float `{key}`")),
            }
        };

        let architecture = raw
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_str)
            .unwrap_or("DFlash2DraftModel")
            .to_string();

        let target_layer_ids = get_field("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| "DFlash2 config missing `target_layer_ids` array".to_string())?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| "DFlash2 config `target_layer_ids` must hold non-negative integers".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let valid_vocab_size = get_field("valid_vocab_size")
            .or_else(|| get_field("unpadded_vocab_size"))
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| "DFlash2 config invalid `valid_vocab_size`".to_string())
            })
            .transpose()?;

        let final_logit_softcapping = get_field("final_logit_softcapping")
            .map(|v| {
                v.as_f64()
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| "DFlash2 config invalid `final_logit_softcapping`".to_string())
            })
            .transpose()?;

        let reduction = |value: &Value| match value.as_str() {
            Some("stream_mean") => Ok(TapAdapter::PostLayerHcMean4),
            Some("next_layer_mix") => Ok(TapAdapter::NextLayerHcAttnMixed),
            Some("none") => Ok(TapAdapter::SingleStreamPostLayer),
            Some(_) => Err("DFlash2 config has unknown `target_hidden_reduction`"),
            None => Err("DFlash2 config `target_hidden_reduction` must be a string"),
        };
        let top_reduction = raw.get("target_hidden_reduction").map(reduction).transpose()?;
        let nested_reduction = nested.and_then(|n| n.get("target_hidden_reduction"))
            .map(reduction).transpose()?;
        if let (Some(top), Some(nested)) = (top_reduction, nested_reduction)
            && top != nested
        {
            return Err("DFlash2 config has conflicting `target_hidden_reduction` declarations".into());
        }
        let target_hidden_reduction = top_reduction.or(nested_reduction);

        let softcap_mode = |value: &Value| match value.as_str() {
            Some("after_correction") => Ok("after_correction"),
            Some(other) => Err(format!(
                "DFlash2 config unsupported `selector_softcap_mode`: {other}"
            )),
            None => Err("DFlash2 config `selector_softcap_mode` must be a string".into()),
        };
        let top_softcap = raw.get("selector_softcap_mode").map(softcap_mode).transpose()?;
        let nested_softcap = nested
            .and_then(|n| n.get("selector_softcap_mode"))
            .map(softcap_mode)
            .transpose()?;
        if let (Some(top), Some(nested)) = (top_softcap, nested_softcap)
            && top != nested
        {
            return Err("DFlash2 config has conflicting `selector_softcap_mode` declarations".into());
        }

        let is_causal = match get_field("is_causal") {
            None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| "DFlash2 config `is_causal` must be boolean".to_string())?,
        };

        for key in ["rope_parameters", "rope_scaling"] {
            if let Some(rope_type) = get_field(key)
                .and_then(|o| o.get("rope_type"))
                .filter(|v| !v.is_null())
            {
                match rope_type.as_str() {
                    Some("default" | "none") => {}
                    _ => {
                        return Err(format!(
                            "DFlash2 config unsupported `{key}.rope_type`: {rope_type}"
                        ));
                    }
                }
            }
        }
        let rope_theta_val = get_field("rope_theta")
            .or_else(|| {
                get_field("rope_parameters")
                    .and_then(|o| o.get("rope_theta"))
                    .filter(|v| !v.is_null())
            })
            .or_else(|| {
                get_field("rope_scaling")
                    .and_then(|o| o.get("rope_theta"))
                    .filter(|v| !v.is_null())
            });
        let rope_theta = match rope_theta_val {
            None => return Err("DFlash2 config missing `rope_theta`".to_string()),
            Some(v) => v
                .as_f64()
                .filter(|n| n.is_finite() && *n > 0.0)
                .ok_or_else(|| "DFlash2 config invalid float `rope_theta`".to_string())?,
        };

        let cfg = Self {
            architecture,
            num_hidden_layers: req_usize("num_hidden_layers")?,
            block_size: opt_usize("block_size", 8)?,
            hidden_size: req_usize("hidden_size")?,
            intermediate_size: req_usize("intermediate_size")?,
            num_attention_heads: req_usize("num_attention_heads")?,
            num_key_value_heads: req_usize("num_key_value_heads")?,
            head_dim: req_usize("head_dim")?,
            sliding_window: opt_usize("sliding_window", 2048)?,
            conv_kernel_size: opt_usize("conv_kernel_size", 2)?,
            conv_group_size: opt_usize("conv_group_size", 16)?,
            selector_rank: opt_usize("selector_rank", 256)?,
            selector_top_k: opt_usize("selector_top_k", 16)?,
            vocab_size: req_usize("vocab_size")?,
            valid_vocab_size,
            mask_token_id: req_usize("mask_token_id")?,
            rope_theta,
            rms_norm_eps: opt_f64("rms_norm_eps", 1e-6)?,
            max_position_embeddings: opt_usize("max_position_embeddings", 1_048_576)?,
            is_causal,
            target_hidden_reduction,
            final_logit_softcapping,
            target_layer_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_hidden_layers == 0 || self.block_size < 2 {
            return Err("DFlash2 config requires num_hidden_layers > 0 and block_size >= 2".into());
        }
        if self.hidden_size == 0 || self.intermediate_size == 0 {
            return Err("DFlash2 config requires positive hidden_size and intermediate_size".into());
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err("DFlash2 config requires num_attention_heads divisible by num_key_value_heads".into());
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err("DFlash2 config requires positive even head_dim".into());
        }
        if self.sliding_window == 0 || self.max_position_embeddings == 0 {
            return Err("DFlash2 config requires positive sliding_window and max_position_embeddings".into());
        }
        if self.sliding_window > self.max_position_embeddings {
            return Err("DFlash2 config sliding_window exceeds max_position_embeddings".into());
        }
        if self.conv_kernel_size != 2
            || self.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(self.conv_group_size)
        {
            return Err("DFlash2 config requires conv_kernel_size == 2 and hidden_size divisible by conv_group_size".into());
        }
        if self.selector_rank == 0 || self.selector_top_k == 0 {
            return Err("DFlash2 config requires positive selector_rank and selector_top_k".into());
        }
        if self.vocab_size == 0 || self.effective_valid_vocab_size() > self.vocab_size {
            return Err("DFlash2 config has invalid vocab_size or valid_vocab_size".into());
        }
        if self.mask_token_id >= self.effective_valid_vocab_size() {
            return Err("DFlash2 config mask_token_id exceeds valid vocab range".into());
        }
        if !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err("DFlash2 config requires finite positive rope_theta and rms_norm_eps".into());
        }
        if self.target_layer_ids.is_empty() {
            return Err("DFlash2 config requires non-empty target_layer_ids".into());
        }
        let check_i32 = |name: &str, value: usize| -> Result<(), String> {
            i32::try_from(value)
                .map(|_| ())
                .map_err(|_| format!("DFlash2 config `{name}` exceeds i32 range"))
        };
        for (name, value) in [
            ("num_hidden_layers", self.num_hidden_layers),
            ("block_size", self.block_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("sliding_window", self.sliding_window),
            ("conv_kernel_size", self.conv_kernel_size),
            ("conv_group_size", self.conv_group_size),
            ("selector_rank", self.selector_rank),
            ("selector_top_k", self.selector_top_k),
            ("vocab_size", self.vocab_size),
            ("valid_vocab_size", self.effective_valid_vocab_size()),
            ("mask_token_id", self.mask_token_id),
            ("max_position_embeddings", self.max_position_embeddings),
            ("target_layer_ids.len", self.target_layer_ids.len()),
        ] {
            check_i32(name, value)?;
        }
        for &layer_id in &self.target_layer_ids {
            check_i32("target_layer_ids[]", layer_id)?;
        }
        let q_dim = self
            .num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "DFlash2 config q_dim overflow".to_string())?;
        let kv_dim = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "DFlash2 config kv_dim overflow".to_string())?;
        let tap_in_dim = self
            .target_layer_ids
            .len()
            .checked_mul(self.hidden_size)
            .ok_or_else(|| "DFlash2 config tap_in_dim overflow".to_string())?;
        let conv_proj_dim = (self.hidden_size / self.conv_group_size)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.conv_kernel_size))
            .ok_or_else(|| "DFlash2 config conv_proj_dim overflow".to_string())?;
        let ring_capacity = self
            .sliding_window
            .checked_add(self.block_size.max(16))
            .ok_or_else(|| "DFlash2 config ring_capacity overflow".to_string())?;
        for (name, value) in [
            ("q_dim", q_dim),
            ("kv_dim", kv_dim),
            ("tap_in_dim", tap_in_dim),
            ("conv_proj_dim", conv_proj_dim),
            ("ring_capacity", ring_capacity),
        ] {
            check_i32(name, value)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetArchSpec {
    pub model_type: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub hc_streams: usize,
    pub tap_layer_limit: Option<usize>,
    pub unpadded_vocab_size: Option<usize>,
}

impl TargetArchSpec {
    pub fn effective_tap_layer_limit(&self) -> usize {
        self.tap_layer_limit.unwrap_or(self.num_hidden_layers)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftMemoryBudget {
    pub weights_bytes: u64,
    pub ring_kv_bytes_per_stream: u64,
    pub tap_buf_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalDraftReceipt {
    pub enabled: bool,
    pub kind: String,
    pub architecture: String,
    pub repo_or_path: String,
    pub safetensors_sha256: String,
    pub license_spdx: String,
    pub disk_bytes: u64,
    pub resident_quant: String,
    pub resident_bytes: u64,
    pub block_size: usize,
    pub verify_steps: u64,
    pub draft_tokens: u64,
    pub accepted: u64,
    pub committed_tokens: u64,
    pub mean_acceptance_length: f64,
    pub sentinel_disabled_steps: u64,
    pub lossless_mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_plan: Option<String>,
    pub verify_plan_bits: u32,
    pub output_hash_version: u32,
    pub output_tokens_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_output_tokens_sha256: Option<String>,
}

/// Hash output streams in admission order, including each stream's sequence and token count.
pub fn output_streams_sha256(streams: &[(u64, &[u32])]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"dflash2-output-v2\0");
    hasher.update(&(streams.len() as u64).to_le_bytes());
    for &(seq, tokens) in streams {
        hasher.update(&seq.to_le_bytes());
        hasher.update(&(tokens.len() as u64).to_le_bytes());
        for &token in tokens {
            hasher.update(&token.to_le_bytes());
        }
    }
    hex_sha256(&hasher.finalize())
}

impl ExternalDraftReceipt {
    #[allow(clippy::too_many_arguments)]
    pub fn from_run(
        manifest: &DFlash2Manifest,
        quant: DraftQuant,
        resident_bytes: u64,
        verify_steps: u64,
        draft_tokens: u64,
        accepted: u64,
        _committed_tokens: u64,
        sentinel_disabled_steps: u64,
        output_streams: &[(u64, &[u32])],
        sampling_active: bool,
        plan: Plan,
    ) -> Self {
        // Verify steps commit `1 + accepted_in_step`, whereas sentinel fallback emits plain rows.
        // Keep `committed_tokens` scoped to verify steps so conservation bounds hold cleanly.
        let reported_committed = if verify_steps > 0 {
            verify_steps.saturating_add(accepted)
        } else {
            0
        };
        let mean_acceptance_length = if verify_steps > 0 {
            (reported_committed as f64) / (verify_steps as f64)
        } else {
            0.0
        };
        let decode_plan = plan.for_decode();
        let lossless_mode = match (decode_plan.is_exact(), sampling_active) {
            (true, false) => "greedy_0ulp_certified",
            (true, true) => "stochastic_unbiased_certified",
            (false, _) => "lossy_plan_verify",
        };
        Self {
            enabled: true,
            kind: "dflash2".to_string(),
            architecture: manifest.config.architecture.clone(),
            repo_or_path: manifest.dir.display().to_string(),
            safetensors_sha256: manifest.safetensors_sha256.clone().unwrap_or_default(),
            license_spdx: manifest.license_spdx.clone(),
            disk_bytes: manifest.disk_bytes,
            resident_quant: quant.receipt_tag().to_string(),
            resident_bytes,
            block_size: manifest.config.block_size,
            verify_steps,
            draft_tokens,
            accepted,
            committed_tokens: reported_committed,
            mean_acceptance_length,
            sentinel_disabled_steps,
            lossless_mode: lossless_mode.into(),
            verify_plan: (!decode_plan.is_exact())
                .then(|| format!("{:#x} ({})", decode_plan.bits(), decode_plan.names().join("|"))),
            verify_plan_bits: decode_plan.bits(),
            output_hash_version: 2,
            output_tokens_sha256: output_streams_sha256(output_streams),
            baseline_output_tokens_sha256: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Manifest {
    pub dir: PathBuf,
    pub config: DFlash2Config,
    pub license_spdx: String,
    pub safetensors_path: PathBuf,
    pub disk_bytes: u64,
    pub tensor_count: usize,
    pub safetensors_sha256: Option<String>,
}

#[derive(Deserialize)]
struct SafetensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn contains_hard_blocked_license(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    const BLOCKED: &[&str] = &[
        "cc-by-nc",
        "agpl",
        "lgpl",
        "gpl-",
        "gplv",
        "gnu general public license",
        "gnu affero",
        "bsl-1",
        "business source license",
    ];
    BLOCKED.iter().copied().find(|pat| lower.contains(pat))
}

fn contains_blocked_tag_marker(text: &str) -> Option<&'static str> {
    if let Some(hit) = contains_hard_blocked_license(text) {
        return Some(hit);
    }
    let lower = text.to_ascii_lowercase();
    ["noncommercial", "non-commercial"]
        .into_iter()
        .find(|pat| lower.contains(pat))
}

fn normalize_spdx_tag(raw: &str) -> Result<Option<&'static str>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(hit) = contains_blocked_tag_marker(trimmed) {
        return Err(format!("rejected disallowed license marker `{hit}` in `{trimmed}`"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == "apache-2.0" || lower == "apache 2.0" || lower == "apache2" {
        return Ok(Some("Apache-2.0"));
    }
    if lower == "mit" {
        return Ok(Some("MIT"));
    }
    Err(format!("unsupported license `{trimmed}`, only Apache-2.0 and MIT are permitted"))
}

fn normalize_license_link(raw: &str) -> Result<Option<&'static str>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if let Some(hit) = contains_blocked_tag_marker(trimmed) {
        return Err(format!("rejected disallowed license_link marker `{hit}` in `{trimmed}`"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("by-nc") {
        return Err(format!("rejected disallowed non-commercial license_link `{trimmed}`"));
    }
    if lower.contains("apache-2.0") || lower.contains("license-2.0") {
        return Ok(Some("Apache-2.0"));
    }
    if lower.ends_with("/mit") || lower.contains("/mit/") || lower.contains("mit-license") {
        return Ok(Some("MIT"));
    }
    Err(format!("unsupported license_link `{trimmed}`, only Apache-2.0 and MIT are permitted"))
}

fn detect_license_text(text: &str) -> Result<Option<&'static str>, String> {
    if let Some(hit) = contains_hard_blocked_license(text) {
        return Err(format!("rejected disallowed license text containing `{hit}`"));
    }
    let lower = text.to_ascii_lowercase();
    if lower.contains("apache license") && lower.contains("version 2.0") {
        return Ok(Some("Apache-2.0"));
    }
    if lower.contains("mit license")
        || lower.contains("permission is hereby granted, free of charge")
    {
        return Ok(Some("MIT"));
    }
    if lower.contains("noncommercial") || lower.contains("non-commercial") {
        return Err("rejected disallowed non-commercial license text".into());
    }
    Ok(None)
}

fn strip_yaml_scalar(s: &str) -> &str {
    s.trim().trim_matches('"').trim_matches('\'').trim()
}

fn extract_readme_frontmatter_licenses(readme: &str) -> Result<Vec<&'static str>, String> {
    let stripped = readme.strip_prefix('\u{feff}').unwrap_or(readme);
    let norm = stripped.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines = norm.lines();
    let Some(first) = lines.next() else {
        return Ok(Vec::new());
    };
    if first.trim() != "---" {
        return Ok(Vec::new());
    }

    let mut front_lines = Vec::new();
    let mut closed = false;
    for line in lines {
        if line.trim() == "---" {
            closed = true;
            break;
        }
        front_lines.push(line);
    }
    if !closed {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < front_lines.len() {
        let line = front_lines[i];
        let indent = line.len() - line.trim_start().len();
        if indent == 0
            && let Some((raw_key, raw_val)) = line.split_once(':')
        {
            let key = raw_key.trim();
            if matches!(key, "license" | "license_name" | "license_link") {
                let is_link = key == "license_link";
                let parse_item = |v: &str| -> Result<Option<&'static str>, String> {
                    if is_link {
                        normalize_license_link(v)
                    } else {
                        normalize_spdx_tag(v)
                    }
                };
                let val_trimmed = raw_val.trim();
                if val_trimmed.starts_with('[') && val_trimmed.ends_with(']') {
                    for part in val_trimmed[1..val_trimmed.len() - 1].split(',') {
                        if let Some(spdx) = parse_item(strip_yaml_scalar(part))? {
                            out.push(spdx);
                        }
                    }
                } else if !val_trimmed.is_empty() {
                    if let Some(spdx) = parse_item(strip_yaml_scalar(val_trimmed))? {
                        out.push(spdx);
                    }
                } else {
                    let mut j = i + 1;
                    while j < front_lines.len() {
                        let sub = front_lines[j];
                        let sub_trim = sub.trim();
                        if sub_trim.is_empty() || sub_trim.starts_with('#') {
                            j += 1;
                            continue;
                        }
                        if let Some(item) = sub_trim.strip_prefix('-') {
                            if let Some(spdx) = parse_item(strip_yaml_scalar(item))? {
                                out.push(spdx);
                            }
                            j += 1;
                            continue;
                        }
                        break;
                    }
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
    Ok(out)
}

fn check_json_license_field(
    obj: &Value,
    key: &str,
    src: &str,
) -> Result<Option<&'static str>, String> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let raw = val
        .as_str()
        .ok_or_else(|| format!("invalid non-string `{key}` in {src}"))?;
    normalize_spdx_tag(raw)
}

/// Mechanically verify checkpoint licensing across LICENSE, README.md, config.json, and safetensors metadata.
pub fn validate_checkpoint_license(
    license_text: Option<&str>,
    readme_text: Option<&str>,
    config_json: &Value,
    safetensors_meta: Option<&Value>,
) -> Result<String, String> {
    let mut found: Option<&'static str> = None;
    let mut record = |cand: Option<&'static str>, src: &str| -> Result<(), String> {
        if let Some(spdx) = cand {
            if let Some(prev) = found
                && prev != spdx
            {
                return Err(format!("conflicting draft licenses: {prev} vs {spdx} in {src}"));
            }
            found = Some(spdx);
        }
        Ok(())
    };

    if let Some(meta) = safetensors_meta {
        for key in ["license", "license_name"] {
            record(check_json_license_field(meta, key, "safetensors __metadata__")?, "safetensors __metadata__")?;
        }
        let meta_str = meta.to_string();
        if let Some(hit) = contains_hard_blocked_license(&meta_str) {
            return Err(format!("rejected disallowed license `{hit}` in safetensors __metadata__"));
        }
    }

    for key in ["license", "license_name"] {
        record(check_json_license_field(config_json, key, "config.json")?, "config.json")?;
    }
    if let Some(nested) = config_json.get("dflash_config").filter(|v| v.is_object()) {
        for key in ["license", "license_name"] {
            record(check_json_license_field(nested, key, "config.json.dflash_config")?, "config.json.dflash_config")?;
        }
    }

    if let Some(readme) = readme_text {
        for spdx in extract_readme_frontmatter_licenses(readme)? {
            record(Some(spdx), "README.md frontmatter")?;
        }
    }

    if let Some(lic_body) = license_text {
        let parsed = detect_license_text(lic_body)?;
        if parsed.is_none() {
            return Err("LICENSE file is neither Apache-2.0 nor MIT".into());
        }
        record(parsed, "LICENSE")?;
    }

    found
        .map(str::to_string)
        .ok_or_else(|| "missing verified Apache-2.0 or MIT license in draft checkpoint".into())
}

fn expected_tensors(cfg: &DFlash2Config) -> Vec<(String, Vec<usize>)> {
    let d = cfg.hidden_size;
    let i = cfg.intermediate_size;
    let mut list = vec![
        ("fc.weight".into(), vec![d, cfg.tap_in_dim()]),
        ("hidden_norm.weight".into(), vec![d]),
        ("norm.weight".into(), vec![d]),
        ("candidate_selector.hidden_projection.weight".into(), vec![cfg.selector_rank, d]),
        ("candidate_selector.predecessor_codebook".into(), vec![cfg.vocab_size, cfg.selector_rank]),
        ("candidate_selector.successor_codebook".into(), vec![cfg.vocab_size, cfg.selector_rank]),
    ];
    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}.");
        list.extend([
            (format!("{p}input_layernorm.weight"), vec![d]),
            (format!("{p}attention_conv.base_kernel"), vec![2, cfg.conv_kernel_size, d]),
            (format!("{p}attention_conv.kernel_projection.weight"), vec![cfg.conv_proj_dim(), d]),
            (format!("{p}self_attn.q_proj.weight"), vec![cfg.q_dim(), d]),
            (format!("{p}self_attn.k_proj.weight"), vec![cfg.kv_dim(), d]),
            (format!("{p}self_attn.v_proj.weight"), vec![cfg.kv_dim(), d]),
            (format!("{p}self_attn.o_proj.weight"), vec![d, cfg.q_dim()]),
            (format!("{p}self_attn.q_norm.weight"), vec![cfg.head_dim]),
            (format!("{p}self_attn.k_norm.weight"), vec![cfg.head_dim]),
            (format!("{p}post_attention_layernorm.weight"), vec![d]),
            (format!("{p}mlp_conv.base_kernel"), vec![2, cfg.conv_kernel_size, d]),
            (format!("{p}mlp_conv.kernel_projection.weight"), vec![cfg.conv_proj_dim(), d]),
            (format!("{p}mlp.gate_proj.weight"), vec![i, d]),
            (format!("{p}mlp.up_proj.weight"), vec![i, d]),
            (format!("{p}mlp.down_proj.weight"), vec![d, i]),
        ]);
    }
    list
}

fn read_safetensors_header(
    path: &Path,
) -> Result<(File, BTreeMap<String, Value>, Option<Value>, usize, u64), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let disk_bytes = meta.len();
    let file_len = usize::try_from(disk_bytes).map_err(|_| "safetensors file too large".to_string())?;
    if file_len < 8 {
        return Err("safetensors file smaller than 8-byte header length".into());
    }
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)
        .map_err(|e| format!("read safetensors header length: {e}"))?;
    let hdr_len = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| "invalid safetensors header length".to_string())?;
    if hdr_len == 0 || hdr_len >= MAX_SAFETENSORS_HEADER || 8 + hdr_len > file_len {
        return Err("invalid safetensors header bounds".into());
    }
    let mut json_bytes = vec![0u8; hdr_len];
    file.read_exact_at(&mut json_bytes, 8)
        .map_err(|e| format!("read safetensors header JSON: {e}"))?;
    let mut entries: BTreeMap<String, Value> =
        serde_json::from_slice(&json_bytes).map_err(|e| format!("parse safetensors header: {e}"))?;
    let st_meta = entries.remove("__metadata__");
    Ok((file, entries, st_meta, 8 + hdr_len, disk_bytes))
}

fn validate_safetensors_topology(
    cfg: &DFlash2Config,
    entries: &BTreeMap<String, Value>,
    data_start: usize,
    file_len: usize,
) -> Result<usize, String> {
    let expected = expected_tensors(cfg);
    if entries.len() != expected.len() {
        return Err(format!(
            "DFlash2 safetensors tensor count mismatch: expected {}, got {}",
            expected.len(),
            entries.len()
        ));
    }
    let mut spans: Vec<(usize, usize, &str)> = Vec::with_capacity(expected.len());
    for (name, exp_shape) in &expected {
        let raw = entries
            .get(name)
            .ok_or_else(|| format!("DFlash2 safetensors missing tensor `{name}`"))?;
        let entry: SafetensorEntry = serde_json::from_value(raw.clone())
            .map_err(|e| format!("DFlash2 safetensors invalid entry `{name}`: {e}"))?;
        if entry.dtype != "BF16" {
            return Err(format!(
                "DFlash2 safetensors `{name}` must be BF16, got `{}`",
                entry.dtype
            ));
        }
        if &entry.shape != exp_shape {
            return Err(format!(
                "DFlash2 safetensors `{name}` shape mismatch: expected {exp_shape:?}, got {:?}",
                entry.shape
            ));
        }
        let elem_count: usize = exp_shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(|| format!("tensor `{name}` element count overflow"))?;
        let exp_bytes = elem_count
            .checked_mul(2)
            .ok_or_else(|| format!("tensor `{name}` byte size overflow"))?;
        let [start, end] = entry.data_offsets;
        if !start.is_multiple_of(2)
            || end.checked_sub(start) != Some(exp_bytes)
            || data_start.checked_add(end).is_none_or(|abs_end| abs_end > file_len)
        {
            return Err(format!("DFlash2 safetensors `{name}` has invalid data_offsets"));
        }
        spans.push((start, end, name.as_str()));
    }
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for win in spans.windows(2) {
        if win[0].1 > win[1].0 {
            return Err(format!(
                "DFlash2 safetensors overlapping data_offsets between `{}` and `{}`",
                win[0].2, win[1].2
            ));
        }
    }
    Ok(expected.len())
}

#[cfg(target_os = "macos")]
struct FileSha256 {
    ctx: [u32; 26],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut u32) -> i32;
    fn CC_SHA256_Update(c: *mut u32, data: *const core::ffi::c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut u32) -> i32;
}

#[cfg(target_os = "macos")]
impl FileSha256 {
    fn new() -> Self {
        let mut ctx = [0u32; 26];
        unsafe { CC_SHA256_Init(ctx.as_mut_ptr()) };
        Self { ctx }
    }

    fn update(&mut self, data: &[u8]) {
        for chunk in data.chunks(u32::MAX as usize) {
            unsafe {
                CC_SHA256_Update(
                    self.ctx.as_mut_ptr(),
                    chunk.as_ptr().cast(),
                    chunk.len() as u32,
                );
            }
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), self.ctx.as_mut_ptr()) };
        out
    }
}

#[cfg(not(target_os = "macos"))]
type FileSha256 = Sha256;

fn sha256_opened_file_hex(file: &File, expected_bytes: u64, path: &Path) -> Result<String, String> {
    let mut hasher = FileSha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file
            .read_at(&mut buf, total)
            .map_err(|e| format!("read {} for sha256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += u64::try_from(n).map_err(|_| "sha256 byte offset overflow".to_string())?;
    }
    if total != expected_bytes {
        return Err(format!(
            "safetensors size changed while reading {}: expected {expected_bytes}, read {total}",
            path.display()
        ));
    }
    Ok(hex_sha256(&hasher.finalize()))
}

pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("open {} for sha256: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| format!("stat {} for sha256: {e}", path.display()))?;
    sha256_opened_file_hex(&file, meta.len(), path)
}

fn read_optional_utf8(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("read {}: {err}", path.display())),
    }
}

pub fn load_and_validate_manifest(dir: &Path, compute_sha256: bool) -> Result<DFlash2Manifest, String> {
    let config_bytes = fs::read(dir.join("config.json"))
        .map_err(|e| format!("read {}: {e}", dir.join("config.json").display()))?;
    let config_json: Value = serde_json::from_slice(&config_bytes)
        .map_err(|e| format!("parse config.json: {e}"))?;
    let config = DFlash2Config::from_json(&config_json)?;

    let safetensors_path = dir.join("model.safetensors");
    let (st_file, entries, st_meta, data_start, disk_bytes) = read_safetensors_header(&safetensors_path)?;
    let tensor_count = validate_safetensors_topology(
        &config,
        &entries,
        data_start,
        usize::try_from(disk_bytes).map_err(|_| "safetensors file too large".to_string())?,
    )?;

    let license_text = read_optional_utf8(&dir.join("LICENSE"))?;
    let readme_text = read_optional_utf8(&dir.join("README.md"))?;
    let license_spdx = validate_checkpoint_license(
        license_text.as_deref(),
        readme_text.as_deref(),
        &config_json,
        st_meta.as_ref(),
    )?;

    let safetensors_sha256 = if compute_sha256 {
        Some(sha256_opened_file_hex(&st_file, disk_bytes, &safetensors_path)?)
    } else {
        None
    };

    Ok(DFlash2Manifest {
        dir: dir.to_path_buf(),
        config,
        license_spdx,
        safetensors_path,
        disk_bytes,
        tensor_count,
        safetensors_sha256,
    })
}

pub fn check_target_compatibility(
    draft: &DFlash2Config,
    target: &TargetArchSpec,
) -> Result<TapAdapter, String> {
    draft.validate()?;
    if draft.hidden_size != target.hidden_size {
        return Err(format!(
            "DFlash2 hidden_size {} does not match target {}",
            draft.hidden_size, target.hidden_size
        ));
    }
    if draft.vocab_size != target.vocab_size {
        return Err(format!(
            "DFlash2 vocab_size {} does not match target {}",
            draft.vocab_size, target.vocab_size
        ));
    }
    if let Some(unpadded) = target.unpadded_vocab_size {
        if let Some(explicit_valid) = draft.valid_vocab_size
            && explicit_valid != unpadded
        {
            return Err(format!(
                "DFlash2 valid_vocab_size {explicit_valid} does not match target unpadded vocab {unpadded}"
            ));
        }
        if draft.mask_token_id >= unpadded {
            return Err(format!(
                "DFlash2 mask_token_id {} exceeds target unpadded vocab {unpadded}",
                draft.mask_token_id
            ));
        }
    }
    let tap_limit = target.effective_tap_layer_limit();
    for &lid in &draft.target_layer_ids {
        if lid >= tap_limit {
            return Err(format!(
                "DFlash2 target_layer_id {lid} exceeds target tap layer limit {tap_limit}"
            ));
        }
    }
    let adapter = match target.model_type.as_str() {
        kind if kind.starts_with("inkling2") => {
            for pair in draft.target_layer_ids.windows(2) {
                if pair[1] <= pair[0] {
                    return Err(
                        "DFlash2 target_layer_ids must be strictly increasing without duplicates"
                            .into(),
                    );
                }
            }
            TapAdapter::InklingUnrolled
        }
        "qwen4_exp" => {
            if target.hc_streams != 4 || draft.is_causal {
                return Err("Flash-Next DFlash2 requires four HC streams and a noncausal draft".into());
            }
            TapAdapter::PostLayerHcMean4
        }
        "qwen4_moe" if target.hc_streams != 4 || !draft.is_causal => {
            return Err("Qwen4-35B DFlash2 requires four HC streams and a causal draft".into());
        }
        kind if target.hc_streams > 1 && (draft.is_causal || kind == "glm5_next") => {
            for &lid in &draft.target_layer_ids {
                if lid + 1 >= tap_limit {
                    return Err(format!(
                        "DFlash2 next-layer tap {} exceeds target limit {tap_limit}",
                        lid + 1
                    ));
                }
            }
            TapAdapter::NextLayerHcAttnMixed
        }
        _ if target.hc_streams > 1 => TapAdapter::PostLayerHcMean4,
        _ => TapAdapter::SingleStreamPostLayer,
    };
    if draft.target_hidden_reduction.is_some_and(|declared| declared != adapter) {
        return Err("DFlash2 config `target_hidden_reduction` does not match target capture".into());
    }
    Ok(adapter)
}

fn quantized_matrix_bytes(out_dim: usize, in_dim: usize, quant: DraftQuant) -> Result<u64, String> {
    let overflow = || "DFlash2 memory budget overflow".to_string();
    if quant == DraftQuant::Bf16 {
        return (out_dim as u64)
            .checked_mul(in_dim as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(overflow);
    }
    let bits = quant.bits();
    let bit_width = in_dim.checked_mul(bits).ok_or_else(overflow)?;
    if !in_dim.is_multiple_of(QUANT_GROUP_SIZE) || !bit_width.is_multiple_of(32) {
        return Err(format!(
            "DFlash2 in_dim {in_dim} does not align with 64-group {bits}-bit quantization"
        ));
    }
    let packed_bytes = ((bit_width / 32) as u64).checked_mul(4).ok_or_else(overflow)?;
    let group_bytes = ((in_dim / QUANT_GROUP_SIZE) as u64).checked_mul(2).ok_or_else(overflow)?;
    let row_bytes = group_bytes
        .checked_mul(2)
        .and_then(|g| packed_bytes.checked_add(g))
        .ok_or_else(overflow)?;
    (out_dim as u64).checked_mul(row_bytes).ok_or_else(overflow)
}

pub fn estimate_memory_budget(
    cfg: &DFlash2Config,
    quant: DraftQuant,
) -> Result<DraftMemoryBudget, String> {
    cfg.validate()?;
    let overflow = || "DFlash2 memory budget overflow".to_string();
    let d = cfg.hidden_size;
    let i = cfg.intermediate_size;
    let l = cfg.num_hidden_layers as u64;

    let mut weights_bytes = quantized_matrix_bytes(d, cfg.tap_in_dim(), quant)?;
    let q_bytes = quantized_matrix_bytes(cfg.q_dim(), d, quant)?;
    let k_bytes = quantized_matrix_bytes(cfg.kv_dim(), d, quant)?;
    let v_bytes = quantized_matrix_bytes(cfg.kv_dim(), d, quant)?;
    let o_bytes = quantized_matrix_bytes(d, cfg.q_dim(), quant)?;
    let gate_up_bytes = quantized_matrix_bytes(i, d, quant)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let down_bytes = quantized_matrix_bytes(d, i, quant)?;
    let layer_q_bytes = q_bytes
        .checked_add(k_bytes)
        .and_then(|v| v.checked_add(v_bytes))
        .and_then(|v| v.checked_add(o_bytes))
        .and_then(|v| v.checked_add(gate_up_bytes))
        .and_then(|v| v.checked_add(down_bytes))
        .ok_or_else(overflow)?;
    weights_bytes = l
        .checked_mul(layer_q_bytes)
        .and_then(|v| weights_bytes.checked_add(v))
        .ok_or_else(overflow)?;

    // Non-quantized BF16 tensors: norms, conv kernels/projections, selector projections and codebooks.
    let d_u64 = d as u64;
    let rank_u64 = cfg.selector_rank as u64;
    let vocab_u64 = cfg.vocab_size as u64;
    let global_bf16_elems = d_u64
        .checked_mul(2)
        .and_then(|v| v.checked_add(rank_u64.checked_mul(d_u64)?))
        .and_then(|v| v.checked_add(vocab_u64.checked_mul(rank_u64)?.checked_mul(2)?))
        .ok_or_else(overflow)?;
    let conv_elems = (cfg.conv_kernel_size as u64)
        .checked_mul(2)
        .and_then(|v| v.checked_mul(d_u64))
        .and_then(|v| v.checked_add((cfg.conv_proj_dim() as u64).checked_mul(d_u64)?))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;
    let layer_bf16_elems = d_u64
        .checked_mul(2)
        .and_then(|v| v.checked_add(conv_elems))
        .and_then(|v| v.checked_add((cfg.head_dim as u64).checked_mul(2)?))
        .ok_or_else(overflow)?;
    let bf16_bytes = l
        .checked_mul(layer_bf16_elems)
        .and_then(|v| global_bf16_elems.checked_add(v))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;
    weights_bytes = weights_bytes.checked_add(bf16_bytes).ok_or_else(overflow)?;

    let ring_slots = (cfg.sliding_window as u64)
        .checked_add(cfg.block_size.max(16) as u64)
        .ok_or_else(overflow)?;
    let ring_kv_bytes_per_stream = 2u64
        .checked_mul(l)
        .and_then(|v| v.checked_mul(ring_slots))
        .and_then(|v| v.checked_mul(cfg.num_key_value_heads as u64))
        .and_then(|v| v.checked_mul(cfg.head_dim as u64))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;
    let tap_buf_bytes = (cfg.sliding_window as u64)
        .checked_mul(cfg.target_layer_ids.len() as u64)
        .and_then(|v| v.checked_mul(d_u64))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;

    Ok(DraftMemoryBudget {
        weights_bytes,
        ring_kv_bytes_per_stream,
        tap_buf_bytes,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    fn temp_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("vf-dflash2-rs-{tag}-{pid}-{nanos}"));
        fs::create_dir_all(&p).unwrap();
        p
    }

    pub(crate) fn qwen4_sample_config_json() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "block_size": 8,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "vocab_size": 248320,
            "mask_token_id": 248077,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1048576,
            "is_causal": true,
            "target_layer_ids": [19, 23, 27, 31, 35]
        })
    }

    fn mini_config_json() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "block_size": 8,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 2048,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
            "vocab_size": 128,
            "mask_token_id": 1,
            "rope_theta": 10000000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1048576,
            "is_causal": false,
            "target_layer_ids": [2, 6, 10, 14, 18]
        })
    }

    fn write_synthetic_safetensors(path: &Path, cfg: &DFlash2Config, meta: Option<Value>, drop_key: Option<&str>, extra_key: Option<&str>) {
        let mut header = BTreeMap::<String, Value>::new();
        if let Some(m) = meta {
            header.insert("__metadata__".into(), m);
        }
        let mut offset = 0usize;
        for (name, shape) in expected_tensors(cfg) {
            if drop_key == Some(name.as_str()) {
                continue;
            }
            let nbytes = shape.iter().product::<usize>() * 2;
            header.insert(
                name,
                json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, offset + nbytes]
                }),
            );
            offset += nbytes;
        }
        if let Some(extra) = extra_key {
            header.insert(
                extra.into(),
                json!({
                    "dtype": "BF16",
                    "shape": [cfg.vocab_size, cfg.hidden_size],
                    "data_offsets": [offset, offset + cfg.vocab_size * cfg.hidden_size * 2]
                }),
            );
            offset += cfg.vocab_size * cfg.hidden_size * 2;
        }
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut blob = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        blob.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&hdr_bytes);
        blob.resize(8 + hdr_bytes.len() + offset, 0u8);
        fs::write(path, blob).unwrap();
    }

    #[test]
    fn license_gate_rejects_cc_by_nc_and_allows_apache_and_mit() {
        let cfg_json = mini_config_json();
        assert_eq!(
            validate_checkpoint_license(
                Some("Apache License\nVersion 2.0, January 2004"),
                Some("---\nlicense: apache-2.0\n---\n"),
                &cfg_json,
                None,
            ),
            Ok("Apache-2.0".into())
        );
        assert_eq!(
            validate_checkpoint_license(
                Some("MIT License\nPermission is hereby granted, free of charge"),
                None,
                &cfg_json,
                Some(&json!({"license": "MIT"})),
            ),
            Ok("MIT".into())
        );

        let err_readme = validate_checkpoint_license(
            None,
            Some("---\nlicense: cc-by-nc-nd-4.0\n---\n"),
            &cfg_json,
            None,
        )
        .unwrap_err();
        assert!(err_readme.contains("cc-by-nc"), "{err_readme}");

        let err_meta = validate_checkpoint_license(
            Some("Apache License\nVersion 2.0"),
            None,
            &cfg_json,
            Some(&json!({"license": "CC-BY-NC-4.0"})),
        )
        .unwrap_err();
        assert!(err_meta.contains("cc-by-nc"), "{err_meta}");

        assert!(validate_checkpoint_license(None, None, &cfg_json, None).is_err());
        assert!(validate_checkpoint_license(Some("GNU General Public License"), None, &cfg_json, None).is_err());

        // README prose discussing non-commercial or cc-by-nc must not false-positive under Apache-2.0.
        assert_eq!(
            validate_checkpoint_license(
                Some("Apache License\nVersion 2.0\nCopyright 2026 Acme. All rights reserved."),
                Some(
                    "\u{feff}---\r\nlicense:\r\n  - apache-2.0\r\nlicense_link: https://www.apache.org/licenses/LICENSE-2.0\r\n---\r\n\r\nSupports commercial and non-commercial use, unlike cc-by-nc releases. All rights reserved.\r\n"
                ),
                &cfg_json,
                None,
            ),
            Ok("Apache-2.0".into())
        );

        // Frontmatter license_name and list-item cc-by-nc rejection.
        let err_lic_name = validate_checkpoint_license(
            Some("Apache License\nVersion 2.0"),
            Some("---\nlicense_name: cc-by-nc-nd-4.0\n---\n"),
            &cfg_json,
            None,
        )
        .unwrap_err();
        assert!(err_lic_name.contains("cc-by-nc"), "{err_lic_name}");

        let err_list = validate_checkpoint_license(
            None,
            Some("---\nlicense:\n  - apache-2.0\n  - cc-by-nc-4.0\n---\n"),
            &cfg_json,
            None,
        )
        .unwrap_err();
        assert!(err_list.contains("cc-by-nc"), "{err_list}");

        // Non-string non-null license in config.json / dflash_config / __metadata__ rejected.
        assert!(validate_checkpoint_license(None, None, &json!({"license": 42}), None).is_err());
        assert!(validate_checkpoint_license(None, None, &json!({"dflash_config": {"license_name": ["mit"]}}), None).is_err());
        assert!(validate_checkpoint_license(None, None, &cfg_json, Some(&json!({"license": ["MIT"]}))).is_err());
    }

    #[test]
    fn manifest_loader_validates_81_tensors_and_rejects_bad_topology_or_license() {
        let dir = temp_dir("manifest-ok");
        let cfg_val = mini_config_json();
        let cfg = DFlash2Config::from_json(&cfg_val).unwrap();
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        fs::write(dir.join("LICENSE"), "Apache License\nVersion 2.0\n").unwrap();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, Some(json!({"license": "apache-2.0"})), None, None);

        let manifest = load_and_validate_manifest(&dir, true).unwrap();
        assert_eq!(manifest.tensor_count, 81);
        assert_eq!(manifest.license_spdx, "Apache-2.0");
        assert!(manifest.safetensors_sha256.as_ref().is_some_and(|s| s.len() == 64));

        // Reject missing tensor.
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, None, Some("layers.0.mlp.up_proj.weight"), None);
        assert!(load_and_validate_manifest(&dir, false).is_err());

        // Reject extra embed_tokens tensor.
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, None, None, Some("embed_tokens.weight"));
        assert!(load_and_validate_manifest(&dir, false).is_err());

        // Reject overlapping data_offsets.
        {
            let mut header = BTreeMap::<String, Value>::new();
            let mut offset = 0usize;
            let tensors = expected_tensors(&cfg);
            for (idx, (name, shape)) in tensors.into_iter().enumerate() {
                let nbytes = shape.iter().product::<usize>() * 2;
                let s = if idx == 1 && offset >= 4 { offset - 4 } else { offset };
                header.insert(
                    name,
                    json!({"dtype": "BF16", "shape": shape, "data_offsets": [s, s + nbytes]}),
                );
                offset = s + nbytes;
            }
            let hdr_bytes = serde_json::to_vec(&header).unwrap();
            let mut blob = Vec::with_capacity(8 + hdr_bytes.len() + offset + 16);
            blob.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            blob.extend_from_slice(&hdr_bytes);
            blob.resize(8 + hdr_bytes.len() + offset + 16, 0u8);
            fs::write(dir.join("model.safetensors"), blob).unwrap();
            let overlap_err = load_and_validate_manifest(&dir, false).unwrap_err();
            assert!(overlap_err.contains("overlapping"), "{overlap_err}");
        }

        // Reject cc-by-nc in README even if LICENSE file is Apache-2.0.
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, None, None, None);
        fs::write(dir.join("README.md"), "---\nlicense: cc-by-nc-nd-4.0\n---\n").unwrap();
        let err = load_and_validate_manifest(&dir, false).unwrap_err();
        assert!(err.contains("cc-by-nc"), "{err}");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compatibility_tap_adapter_and_memory_budget_match_expected_layouts() {
        let q4_cfg = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        let q4_target = TargetArchSpec {
            model_type: "qwen4_moe".into(),
            hidden_size: 2048,
            vocab_size: 248320,
            num_hidden_layers: 40,
            max_position_embeddings: 1_048_576,
            hc_streams: 4,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        assert_eq!(
            check_target_compatibility(&q4_cfg, &q4_target),
            Ok(TapAdapter::NextLayerHcAttnMixed)
        );

        let budget_bf16 = estimate_memory_budget(&q4_cfg, DraftQuant::Bf16).unwrap();
        let budget_q4 = estimate_memory_budget(&q4_cfg, DraftQuant::Q4).unwrap();
        assert_eq!(budget_bf16.weights_bytes, 790_317_568);
        assert_eq!(budget_bf16.ring_kv_bytes_per_stream, 10_567_680);
        assert_eq!(budget_bf16.tap_buf_bytes, 41_943_040);
        assert!(budget_q4.weights_bytes < budget_bf16.weights_bytes);

        let mut bad_target = q4_target.clone();
        bad_target.num_hidden_layers = 30;
        assert!(check_target_compatibility(&q4_cfg, &bad_target).is_err());

        // Dense single-stream target.
        let mut dense_cfg = q4_cfg.clone();
        dense_cfg.is_causal = false;
        let dense_target = TargetArchSpec {
            model_type: "qwen3_5".into(),
            hidden_size: 2048,
            vocab_size: 248320,
            num_hidden_layers: 64,
            max_position_embeddings: 262_144,
            hc_streams: 1,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        assert_eq!(
            check_target_compatibility(&dense_cfg, &dense_target),
            Ok(TapAdapter::SingleStreamPostLayer)
        );

        // Inkling unrolled tap adapter.
        let mut ink_cfg = dense_cfg.clone();
        ink_cfg.vocab_size = 201_024;
        ink_cfg.valid_vocab_size = Some(200_058);
        ink_cfg.mask_token_id = 200_056;
        ink_cfg.final_logit_softcapping = Some(30.0);
        ink_cfg.target_layer_ids = vec![5, 23, 41, 48];
        let ink_target = TargetArchSpec {
            model_type: "inkling2_loop".into(),
            hidden_size: 2048,
            vocab_size: 201_024,
            num_hidden_layers: 24,
            max_position_embeddings: 1_048_576,
            hc_streams: 1,
            tap_layer_limit: Some(49),
            unpadded_vocab_size: Some(200_058),
        };
        assert_eq!(
            check_target_compatibility(&ink_cfg, &ink_target),
            Ok(TapAdapter::InklingUnrolled)
        );

        // Non-Inkling target with valid_vocab_size / softcapping must not misclassify as InklingUnrolled.
        let non_ink_target = TargetArchSpec {
            model_type: "qwen3_5".into(),
            hidden_size: 2048,
            vocab_size: 201_024,
            num_hidden_layers: 64,
            max_position_embeddings: 1_048_576,
            hc_streams: 1,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        assert_eq!(
            check_target_compatibility(&ink_cfg, &non_ink_target),
            Ok(TapAdapter::SingleStreamPostLayer)
        );

        // glm5_next with hc_streams > 1 selects NextLayerHcAttnMixed and checks lid + 1 < tap_limit.
        let mut glm_cfg = q4_cfg.clone();
        glm_cfg.is_causal = false;
        let glm_target = TargetArchSpec {
            model_type: "glm5_next".into(),
            hidden_size: 2048,
            vocab_size: 248320,
            num_hidden_layers: 40,
            max_position_embeddings: 1_048_576,
            hc_streams: 4,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        assert_eq!(
            check_target_compatibility(&glm_cfg, &glm_target),
            Ok(TapAdapter::NextLayerHcAttnMixed)
        );
        glm_cfg.target_layer_ids = vec![2, 10, 20, 30, 39];
        assert!(check_target_compatibility(&glm_cfg, &glm_target).is_err());
    }

    #[test]
    fn flash_dflash2_taps_follow_target_geometry_and_draft_causality() {
        let mut draft = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        let mut target = TargetArchSpec {
            model_type: "qwen4_exp".into(),
            hidden_size: 2560,
            vocab_size: draft.vocab_size,
            num_hidden_layers: 48,
            max_position_embeddings: 262_144,
            hc_streams: 4,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        draft.hidden_size = target.hidden_size;
        draft.target_layer_ids = vec![5, 15, 25, 35, 47];
        assert!(check_target_compatibility(&draft, &target).is_err());
        draft.is_causal = false;
        assert_eq!(check_target_compatibility(&draft, &target), Ok(TapAdapter::PostLayerHcMean4));
        target.hc_streams = 3;
        assert!(check_target_compatibility(&draft, &target).is_err());

        target.hc_streams = 4;
        target.model_type = "qwen4_moe".into();
        target.hidden_size = 2048;
        target.num_hidden_layers = 40;
        draft.hidden_size = target.hidden_size;
        draft.target_layer_ids = vec![19, 23, 27, 31, 39];
        assert!(check_target_compatibility(&draft, &target).is_err());
        draft.is_causal = true;
        assert!(check_target_compatibility(&draft, &target).is_err());
        *draft.target_layer_ids.last_mut().unwrap() = 38;
        assert_eq!(check_target_compatibility(&draft, &target), Ok(TapAdapter::NextLayerHcAttnMixed));
    }

    #[test]
    fn flash_draft_reduction_declaration_matches_target() {
        for (kind, hidden_size, is_causal, valid, conflict, adapter) in [
            ("qwen4_exp", 2560, false, "stream_mean", "next_layer_mix", TapAdapter::PostLayerHcMean4),
            ("qwen4_moe", 2048, true, "next_layer_mix", "stream_mean", TapAdapter::NextLayerHcAttnMixed),
        ] {
            let mut raw = qwen4_sample_config_json();
            raw["hidden_size"] = json!(hidden_size);
            raw["is_causal"] = json!(is_causal);
            let target = TargetArchSpec {
                model_type: kind.into(),
                hidden_size,
                vocab_size: DFlash2Config::from_json(&raw).unwrap().vocab_size,
                num_hidden_layers: 48,
                max_position_embeddings: 262_144,
                hc_streams: 4,
                tap_layer_limit: None,
                unpadded_vocab_size: None,
            };
            raw["dflash_config"] = json!({"target_hidden_reduction": valid});
            let draft = DFlash2Config::from_json(&raw).unwrap();
            assert_eq!(draft.target_hidden_reduction, Some(adapter));
            assert_eq!(check_target_compatibility(&draft, &target), Ok(adapter));

            raw["target_hidden_reduction"] = json!(conflict);
            assert!(DFlash2Config::from_json(&raw).unwrap_err().contains("conflicting"));
            raw.as_object_mut().unwrap().remove("target_hidden_reduction");
            raw["dflash_config"]["target_hidden_reduction"] = json!(conflict);
            let draft = DFlash2Config::from_json(&raw).unwrap();
            assert!(check_target_compatibility(&draft, &target).unwrap_err().contains("does not match"));
            for invalid in [json!("unknown"), json!(4), Value::Null] {
                raw["dflash_config"]["target_hidden_reduction"] = invalid;
                assert!(DFlash2Config::from_json(&raw).unwrap_err().contains("target_hidden_reduction"));
            }
        }
    }

    #[test]
    fn external_draft_receipt_json_roundtrip() {
        let receipt = ExternalDraftReceipt {
            enabled: true,
            kind: "dflash2".into(),
            architecture: "DFlash2DraftModel".into(),
            repo_or_path: "example/Qwen3.8-27B-DFlash2".into(),
            safetensors_sha256: "a".repeat(64),
            license_spdx: "Apache-2.0".into(),
            disk_bytes: 3_848_817_896,
            resident_quant: DraftQuant::Q4.receipt_tag().into(),
            resident_bytes: 1_307_516_928,
            block_size: 8,
            verify_steps: 1024,
            draft_tokens: 7168,
            accepted: 3894,
            committed_tokens: 4918,
            mean_acceptance_length: 4918.0 / 1024.0,
            sentinel_disabled_steps: 0,
            lossless_mode: "greedy_0ulp_certified".into(),
            verify_plan: None,
            verify_plan_bits: 0,
            output_hash_version: 2,
            output_tokens_sha256: output_streams_sha256(&[(0, &[10, 20, 30])]),
            baseline_output_tokens_sha256: Some(output_streams_sha256(&[(0, &[10, 20, 30])])),
        };
        let encoded = serde_json::to_string(&receipt).unwrap();
        let decoded: ExternalDraftReceipt = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, receipt);
    }

    #[test]
    fn output_streams_sha256_preserves_lane_boundaries() {
        let digest = output_streams_sha256(&[(0, &[1]), (1, &[2, 3])]);
        assert_eq!(
            digest,
            "e7f938efc87a5eef2616d8e264d837d194d74570b4c2f13f67421a3ce7a5893e"
        );
        assert_ne!(digest, output_streams_sha256(&[(0, &[1, 2]), (1, &[3])]));
    }

    #[test]
    fn draft_quant_parse_and_u8_encodings() {
        assert_eq!("q4".parse::<DraftQuant>(), Ok(DraftQuant::Q4));
        assert_eq!("oq4".parse::<DraftQuant>(), Ok(DraftQuant::Q4));
        assert_eq!("Q8".parse::<DraftQuant>(), Ok(DraftQuant::Q8));
        assert_eq!("bf16".parse::<DraftQuant>(), Ok(DraftQuant::Bf16));
        assert!("fp16".parse::<DraftQuant>().is_err());
        assert_eq!(DraftQuant::Bf16.as_u8(), 0);
        assert_eq!(DraftQuant::Q8.as_u8(), 1);
        assert_eq!(DraftQuant::Q4.as_u8(), 2);
        assert_eq!(TapAdapter::SingleStreamPostLayer.as_u8(), 0);
        assert_eq!(TapAdapter::NextLayerHcAttnMixed.as_u8(), 1);
    }

    #[test]
    fn parses_nested_rope_parameters_and_dflash_config() {
        let nested_cfg = json!({
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "block_size": 8,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": 2048,
            "vocab_size": 248320,
            "rope_parameters": {
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1048576,
            "dflash_config": {
                "mask_token_id": 248071,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "is_causal": false
            }
        });
        let parsed = DFlash2Config::from_json(&nested_cfg).unwrap();
        assert_eq!(parsed.rope_theta, 10_000_000.0);
        assert_eq!(parsed.mask_token_id, 248071);
        assert_eq!(parsed.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert!(!parsed.is_causal);

        let mut scaling_cfg = nested_cfg.clone();
        scaling_cfg.as_object_mut().unwrap().remove("rope_parameters");
        scaling_cfg["rope_scaling"] = json!({"rope_theta": 5_000_000.0, "rope_type": "none"});
        assert_eq!(DFlash2Config::from_json(&scaling_cfg).unwrap().rope_theta, 5_000_000.0);

        let mut missing_cfg = scaling_cfg.clone();
        missing_cfg.as_object_mut().unwrap().remove("rope_scaling");
        assert!(DFlash2Config::from_json(&missing_cfg).is_err());

        let mut bad_rope_type = nested_cfg.clone();
        bad_rope_type["rope_parameters"]["rope_type"] = json!("yarn");
        assert!(DFlash2Config::from_json(&bad_rope_type).is_err());

        let mut bad_scaling_type = scaling_cfg;
        bad_scaling_type["rope_scaling"]["rope_type"] = json!("linear");
        assert!(DFlash2Config::from_json(&bad_scaling_type).is_err());

        let mut bad_cfg = nested_cfg;
        bad_cfg["rope_parameters"]["rope_theta"] = json!(0.0);
        assert!(DFlash2Config::from_json(&bad_cfg).is_err());
    }

    #[test]
    fn sha256_file_hex_matches_software_sha256() {
        let dir = temp_dir("sha256-hw");
        let path = dir.join("payload.bin");
        let payload: Vec<u8> = (0..(2 * 1024 * 1024 + 137)).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &payload).unwrap();

        let mut sw = Sha256::new();
        sw.update(&payload);
        let expected = hex_sha256(&sw.finalize());
        assert_eq!(sha256_file_hex(&path).unwrap(), expected);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn external_draft_receipt_reports_commit_counts_and_verify_mode() {
        let dir = temp_dir("receipt-zero");
        let cfg_val = mini_config_json();
        let cfg = DFlash2Config::from_json(&cfg_val).unwrap();
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_val).unwrap()).unwrap();
        fs::write(dir.join("LICENSE"), "Apache License\nVersion 2.0\n").unwrap();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, None, None, None);
        let manifest = load_and_validate_manifest(&dir, true).unwrap();

        let receipt = ExternalDraftReceipt::from_run(
            &manifest,
            DraftQuant::Q4,
            1_000_000,
            0,
            0,
            0,
            9,
            3,
            &[(0, &[1, 2, 3])],
            false,
            Plan::EXACT,
        );
        assert_eq!(receipt.verify_steps, 0);
        assert_eq!(receipt.committed_tokens, 0);
        assert_eq!(receipt.mean_acceptance_length, 0.0);

        let candidate = Plan::C_QWEN_DFLASH_QMM;
        for (plan, sampled, expected_mode, expected_plan, expected_bits) in [
            (Plan::EXACT, false, "greedy_0ulp_certified", None, 0),
            (Plan::EXACT, true, "stochastic_unbiased_certified", None, 0),
            (candidate, false, "lossy_plan_verify", Some("0x80 (C_QWEN_DFLASH_QMM)"), 0x80),
            (candidate, true, "lossy_plan_verify", Some("0x80 (C_QWEN_DFLASH_QMM)"), 0x80),
        ] {
            let receipt = ExternalDraftReceipt::from_run(
                &manifest, DraftQuant::Q4, 1_000_000, 1, 7, 0, 1, 0, &[(0, &[1])], sampled, plan,
            );
            assert_eq!(receipt.lossless_mode, expected_mode);
            assert_eq!(receipt.verify_plan.as_deref(), expected_plan);
            let encoded = serde_json::to_value(&receipt).unwrap();
            assert_eq!(encoded["verify_plan_bits"], json!(expected_bits));
            assert_eq!(encoded.get("verify_plan").and_then(Value::as_str), expected_plan);
            assert_eq!(serde_json::from_value::<ExternalDraftReceipt>(encoded).unwrap(), receipt);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn inkling2_dflash2_selector_softcap_mode_and_tap_limit() {
        let mut ink_json = mini_config_json();
        ink_json["hidden_size"] = json!(2304);
        ink_json["intermediate_size"] = json!(9216);
        ink_json["num_attention_heads"] = json!(18);
        ink_json["num_key_value_heads"] = json!(6);
        ink_json["head_dim"] = json!(128);
        ink_json["vocab_size"] = json!(201_024);
        ink_json["valid_vocab_size"] = json!(200_058);
        ink_json["mask_token_id"] = json!(200_056);
        ink_json["final_logit_softcapping"] = json!(30.0);
        ink_json["selector_softcap_mode"] = json!("after_correction");
        ink_json["target_layer_ids"] = json!([5, 23, 41, 48]);
        let cfg = DFlash2Config::from_json(&ink_json).unwrap();
        assert_eq!(cfg.effective_valid_vocab_size(), 200_058);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));

        let target = TargetArchSpec {
            model_type: "inkling2_loop".into(),
            hidden_size: 2304,
            vocab_size: 201_024,
            num_hidden_layers: 24,
            max_position_embeddings: 1_048_576,
            hc_streams: 1,
            tap_layer_limit: Some(49),
            unpadded_vocab_size: Some(200_058),
        };
        assert_eq!(
            check_target_compatibility(&cfg, &target),
            Ok(TapAdapter::InklingUnrolled)
        );

        let mut short_vocab = cfg.clone();
        short_vocab.valid_vocab_size = Some(200_057);
        assert!(check_target_compatibility(&short_vocab, &target).is_err());

        let mut wide_vocab = cfg.clone();
        wide_vocab.valid_vocab_size = Some(200_059);
        assert!(check_target_compatibility(&wide_vocab, &target).is_err());

        let mut oob_mask = cfg.clone();
        oob_mask.valid_vocab_size = None;
        oob_mask.mask_token_id = 200_058;
        assert!(check_target_compatibility(&oob_mask, &target).is_err());

        let mut dup_layers = cfg.clone();
        dup_layers.target_layer_ids = vec![5, 23, 23, 48];
        assert!(check_target_compatibility(&dup_layers, &target).is_err());

        let mut rev_layers = cfg.clone();
        rev_layers.target_layer_ids = vec![5, 41, 23, 48];
        assert!(check_target_compatibility(&rev_layers, &target).is_err());

        // Non-Inkling models keep arbitrary valid tap layer order (for example Qwen [1, 0]).
        let mut qwen_rev = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        qwen_rev.is_causal = false;
        qwen_rev.target_layer_ids = vec![1, 0];
        let qwen_target = TargetArchSpec {
            model_type: "qwen3_5".into(),
            hidden_size: qwen_rev.hidden_size,
            vocab_size: qwen_rev.vocab_size,
            num_hidden_layers: 64,
            max_position_embeddings: 262_144,
            hc_streams: 1,
            tap_layer_limit: None,
            unpadded_vocab_size: None,
        };
        assert_eq!(
            check_target_compatibility(&qwen_rev, &qwen_target),
            Ok(TapAdapter::SingleStreamPostLayer)
        );

        let mut oob_cfg = cfg.clone();
        oob_cfg.target_layer_ids = vec![5, 23, 41, 49];
        assert!(check_target_compatibility(&oob_cfg, &target).is_err());

        let mut bad_mode = ink_json.clone();
        bad_mode["selector_softcap_mode"] = json!("before_correction");
        assert!(DFlash2Config::from_json(&bad_mode).is_err());

        let mut nested_bad = ink_json.clone();
        nested_bad["dflash_config"] = json!({"selector_softcap_mode": "before_correction"});
        assert!(DFlash2Config::from_json(&nested_bad).is_err());
    }

    #[test]
    fn validate_rejects_sliding_window_past_max_pos_and_i32_overflow() {
        let mut cfg = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        cfg.sliding_window = cfg.max_position_embeddings + 1;
        assert!(cfg.validate().is_err());

        let mut huge = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        huge.sliding_window = (i32::MAX as usize) + 1;
        huge.max_position_embeddings = huge.sliding_window;
        assert!(huge.validate().is_err());

        let mut ring_overflow = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        ring_overflow.sliding_window = i32::MAX as usize;
        ring_overflow.max_position_embeddings = i32::MAX as usize;
        assert!(ring_overflow.validate().is_err());

        let mut overflow = DFlash2Config::from_json(&qwen4_sample_config_json()).unwrap();
        overflow.hidden_size = 1 << 24;
        overflow.intermediate_size = 1 << 24;
        overflow.num_hidden_layers = 1 << 20;
        overflow.conv_group_size = 16;
        assert!(estimate_memory_budget(&overflow, DraftQuant::Bf16).is_err());
    }

    #[test]
    fn load_and_validate_manifest_rejects_non_utf8_license_file() {
        let dir = std::env::temp_dir().join(format!(
            "vf-dflash2-bad-license-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg_json = mini_config_json();
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json).unwrap()).unwrap();
        let cfg = DFlash2Config::from_json(&cfg_json).unwrap();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &cfg, None, None, None);
        fs::write(dir.join("LICENSE"), [0xff, 0xfe, 0xfd]).unwrap();
        let err = load_and_validate_manifest(&dir, false).unwrap_err();
        assert!(err.contains("LICENSE"), "expected LICENSE read error, got: {err}");
        let _ = fs::remove_dir_all(&dir);
    }
}
