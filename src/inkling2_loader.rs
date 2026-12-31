//! Validate and stream the text and optional draft tensors of an Inkling 2 checkpoint.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    ops::Range,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    aligned_io::{AlignedScratch, enable_nocache, pread_aligned_uninit},
    deepseek41_loader::FileIdentity,
    mapped_safetensors::{Entry, Header},
};

pub const EOS_TOKEN_ID: u32 = 200006;
const MAIN_SHARD: &str = "model-00001-of-00001.safetensors";
const MTP_SHARD: &str = "mtp.safetensors";
const NVFP4_LAYERS: usize = 20;
const KV_PAGE_ROWS: u64 = 4096;
const SWA_ROLLBACK_ROWS: u64 = 16;
pub const MTP_FOLD_CHUNK_ROWS: usize = 8192;
const LOCAL_LAYERS: [usize; 20] = [
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
];

#[derive(Clone, Debug, Deserialize)]
pub struct Inkling2Config {
    pub eos_token_id: u32,
    pub text_config: Inkling2TextConfig,
    pub mtp_config: Option<Inkling2MtpConfig>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Inkling2LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Inkling2TextConfig {
    pub model_type: String,
    pub torch_dtype: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub model_max_length: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q_bias: bool,
    pub o_bias: bool,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub rms_norm_eps: f64,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub use_value_norm_no_gamma: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f64,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub route_scale: f64,
    pub use_gate_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "sigmoid")]
    pub gate_activation: String,
    #[serde(default = "enabled")]
    pub norm_after_topk: bool,
    #[serde(default = "enabled")]
    pub inference_moe_w13_interleaved: bool,
    pub loop_config: Inkling2LoopConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Inkling2MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub torch_dtype: String,
    pub q_bias: bool,
    pub o_bias: bool,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

fn sigmoid() -> String {
    "sigmoid".into()
}

fn enabled() -> bool {
    true
}

impl Inkling2Config {
    /// Check the model identity before interpreting the Hub's generic quantization stub.
    pub fn recognizes(raw: &Value) -> bool {
        raw["model_type"].as_str() == Some("inkling2_loop")
            || raw["architectures"]
                .as_array()
                .is_some_and(|architectures| {
                    architectures
                        .iter()
                        .any(|name| name.as_str() == Some("Inkling2LoopForConditionalGeneration"))
                })
    }

    pub fn from_config(raw: &Value) -> Result<Self, String> {
        if !Self::recognizes(raw) {
            return Err("config does not identify Inkling 2".into());
        }
        let config: Self = serde_json::from_value(raw.clone())
            .map_err(|err| format!("Inkling 2 config: {err}"))?;
        let text = &config.text_config;
        let topology = &text.loop_config;
        let check_eq = |field: &str, got: &dyn std::fmt::Display, expected: &dyn std::fmt::Display| -> Result<(), String> {
            Err(format!("unsupported Inkling 2 text configuration: {field} is {got}, expected {expected}"))
        };
        for (field, value, supported) in [
            ("eos_token_id", config.eos_token_id as usize, EOS_TOKEN_ID as usize),
            ("text_config.hidden_size", text.hidden_size, 2304),
            ("text_config.num_hidden_layers", text.num_hidden_layers, 24),
            ("text_config.vocab_size", text.vocab_size, 201024),
            ("text_config.unpadded_vocab_size", text.unpadded_vocab_size, 200058),
            ("text_config.num_attention_heads", text.num_attention_heads, 24),
            ("text_config.num_key_value_heads", text.num_key_value_heads, 8),
            ("text_config.head_dim", text.head_dim, 128),
            ("text_config.swa_num_attention_heads", text.swa_num_attention_heads, 24),
            ("text_config.swa_num_key_value_heads", text.swa_num_key_value_heads, 8),
            ("text_config.swa_head_dim", text.swa_head_dim, 128),
            ("text_config.d_rel", text.d_rel, 16),
            ("text_config.rel_extent", text.rel_extent, 1024),
            ("text_config.sconv_kernel_size", text.sconv_kernel_size, 4),
            ("text_config.sliding_window_size", text.sliding_window_size, 1024),
            ("text_config.n_layers_per_attn_res_block", text.n_layers_per_attn_res_block, 6),
            ("text_config.n_routed_experts", text.n_routed_experts, 128),
            ("text_config.num_experts_per_tok", text.num_experts_per_tok, 8),
            ("text_config.n_shared_experts", text.n_shared_experts, 0),
            ("text_config.intermediate_size", text.intermediate_size, 1152),
            ("text_config.loop_config.core_start", topology.core_start, 6),
            ("text_config.loop_config.core_end", topology.core_end, 18),
            ("text_config.loop_config.num_passes", topology.num_passes, 3),
            ("text_config.loop_config.gate_rank", topology.gate_rank, 64),
        ] {
            if value != supported {
                return check_eq(field, &value, &supported).map(|()| config);
            }
        }
        if text.model_type != "inkling2_loop_text" {
            return check_eq("text_config.model_type", &text.model_type, &"inkling2_loop_text").map(|()| config);
        }
        if text.torch_dtype != "bfloat16" {
            return check_eq("text_config.torch_dtype", &text.torch_dtype, &"bfloat16").map(|()| config);
        }
        if text.local_layer_ids != LOCAL_LAYERS {
            return check_eq(
                "text_config.local_layer_ids",
                &format_args!("{:?}", text.local_layer_ids),
                &format_args!("{LOCAL_LAYERS:?}"),
            )
            .map(|()| config);
        }
        if text.model_max_length == 0 || text.model_max_length > i32::MAX as usize {
            return check_eq(
                "text_config.model_max_length",
                &text.model_max_length,
                &format_args!("1..={}", i32::MAX),
            )
            .map(|()| config);
        }
        if text.log_scaling_n_floor == 0 {
            return check_eq("text_config.log_scaling_n_floor", &text.log_scaling_n_floor, &"> 0").map(|()| config);
        }
        for (field, got, expected) in [
            ("text_config.q_bias", text.q_bias, false),
            ("text_config.o_bias", text.o_bias, false),
            ("text_config.loop_config.is_varloop", topology.is_varloop, false),
            ("text_config.tie_word_embeddings", text.tie_word_embeddings, false),
            ("text_config.norm_after_topk", text.norm_after_topk, true),
            ("text_config.inference_moe_w13_interleaved", text.inference_moe_w13_interleaved, true),
            ("text_config.use_value_norm_no_gamma", text.use_value_norm_no_gamma, true),
            ("text_config.attn_res_normalize_values", text.attn_res_normalize_values, true),
            ("text_config.use_gate_bias", text.use_gate_bias, true),
        ] {
            if got != expected {
                return check_eq(field, &got, &expected).map(|()| config);
            }
        }
        if text.gate_activation != "sigmoid" {
            return check_eq("text_config.gate_activation", &text.gate_activation, &"sigmoid").map(|()| config);
        }
        for (field, value) in [
            ("text_config.rms_norm_eps", text.rms_norm_eps),
            ("text_config.qk_l2_clip_threshold", text.qk_l2_clip_threshold),
            ("text_config.rel_l2_clip_threshold", text.rel_l2_clip_threshold),
            ("text_config.log_scaling_alpha", text.log_scaling_alpha),
            ("text_config.final_logit_softcapping", text.final_logit_softcapping),
            ("text_config.mlp_gate_softcap", text.mlp_gate_softcap),
            ("text_config.mlp_up_softcap", text.mlp_up_softcap),
            ("text_config.route_scale", text.route_scale),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return check_eq(field, &value, &"finite > 0").map(|()| config);
            }
        }
        if let Some(mtp) = &config.mtp_config {
            let mtp_err = |field: &str, got: &dyn std::fmt::Display, expected: &dyn std::fmt::Display| -> String {
                format!("unsupported Inkling 2 MTP configuration: {field} is {got}, expected {expected}")
            };
            for (field, got, expected) in [
                ("mtp_config.hidden_size", mtp.hidden_size, text.hidden_size),
                ("mtp_config.num_hidden_layers", mtp.num_hidden_layers, 3),
                ("mtp_config.num_attention_heads", mtp.num_attention_heads, text.num_attention_heads),
                ("mtp_config.num_key_value_heads", mtp.num_key_value_heads, text.num_key_value_heads),
                ("mtp_config.head_dim", mtp.head_dim, text.head_dim),
                ("mtp_config.intermediate_size", mtp.intermediate_size, 9216),
                ("mtp_config.sliding_window_size", mtp.sliding_window_size, text.sliding_window_size),
                ("mtp_config.block_size", mtp.block_size, 8),
                ("mtp_config.markov_rank", mtp.markov_rank, 256),
            ] {
                if got != expected {
                    return Err(mtp_err(field, &got, &expected));
                }
            }
            if mtp.max_position_embeddings == 0 {
                return Err(mtp_err("mtp_config.max_position_embeddings", &mtp.max_position_embeddings, &"> 0"));
            }
            if mtp.torch_dtype != "bfloat16" {
                return Err(mtp_err("mtp_config.torch_dtype", &mtp.torch_dtype, &"bfloat16"));
            }
            if mtp.q_bias {
                return Err(mtp_err("mtp_config.q_bias", &mtp.q_bias, &false));
            }
            if mtp.o_bias {
                return Err(mtp_err("mtp_config.o_bias", &mtp.o_bias, &false));
            }
            if !mtp.rms_norm_eps.is_finite() || mtp.rms_norm_eps <= 0.0 {
                return Err(mtp_err("mtp_config.rms_norm_eps", &mtp.rms_norm_eps, &"finite > 0"));
            }
            if !mtp.rope_theta.is_finite() || mtp.rope_theta <= 0.0 {
                return Err(mtp_err("mtp_config.rope_theta", &mtp.rope_theta, &"finite > 0"));
            }
            if mtp.local_layer_ids != [0, 2] {
                return Err(mtp_err("mtp_config.local_layer_ids", &format_args!("{:?}", mtp.local_layer_ids), &"[0, 2]"));
            }
            if mtp.markov_head_type != "rnn_hidden" {
                return Err(mtp_err("mtp_config.markov_head_type", &mtp.markov_head_type, &"rnn_hidden"));
            }
            if mtp.target_layer_ids != [5, 23, 41, 48] {
                return Err(mtp_err(
                    "mtp_config.target_layer_ids",
                    &format_args!("{:?}", mtp.target_layer_ids),
                    &"[5, 23, 41, 48]",
                ));
            }
        }
        Ok(config)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Format {
    F32,
    Bf16,
    Readout,
    Nvfp4,
    Mxfp8,
}

impl Format {
    fn from_group(group: &Value) -> Option<Self> {
        if ["fwd_output_dtype", "weight_scale_format"]
            .iter()
            .any(|field| !group[*field].is_null() && !group[*field].is_string())
        {
            return None;
        }
        let format = match (
            group["compute_dtype"].as_str()?,
            group["output_dtype"].as_str()?,
            group["weight_transform"].as_str()?,
            group["fwd_output_dtype"].as_str(),
            group["weight_scale_format"].as_str(),
        ) {
            ("float32", "float32", "cast", None, None) => Self::F32,
            ("bfloat16", "bfloat16", "cast", None, None) => Self::Bf16,
            ("bfloat16", "bfloat16", "cast", Some("float32"), None) => Self::Readout,
            ("nvfp4", "uint8", "nvfp4_nearest", None, Some("amax_denominator")) => Self::Nvfp4,
            ("mxfp8", "float8_e4m3fn", "mxfp8_nearest", None, None) => Self::Mxfp8,
            _ => return None,
        };
        let (block, activation) = match format {
            Self::Nvfp4 => (
                json!([1, 16]),
                json!({
                    "amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
                    "rounding": "nearest", "scale_dtype": "float8_e4m3fn",
                    "scale_selection_rule": "fouroversix_mae"
                }),
            ),
            Self::Mxfp8 => (
                json!([32, 32]),
                json!({
                    "block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest", "scale_dtype": "ue8m0"
                }),
            ),
            _ => (json!([]), Value::Null),
        };
        (group["weight_block_shape"] == block
            && group["required_activation_quantization"] == activation)
            .then_some(format)
    }
}

struct TensorSpec {
    dtype: &'static str,
    shape: Vec<usize>,
    format: Option<Format>,
}

type Layout = BTreeMap<String, TensorSpec>;

fn add(
    layout: &mut Layout,
    name: String,
    dtype: &'static str,
    shape: &[usize],
    format: Option<Format>,
) {
    let previous = layout.insert(
        name,
        TensorSpec {
            dtype,
            shape: shape.to_vec(),
            format,
        },
    );
    debug_assert!(previous.is_none());
}

fn text_layout(cfg: &Inkling2TextConfig) -> Layout {
    let mut layout = Layout::new();
    let h = cfg.hidden_size;
    let q = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let k = cfg.sconv_kernel_size;
    let topo = &cfg.loop_config;
    for (name, shape, format) in [
        ("embed.weight", &[cfg.vocab_size, h][..], Format::Bf16),
        ("unembed.weight", &[cfg.vocab_size, h], Format::Readout),
        ("embed_norm.weight", &[h], Format::Bf16),
        ("norm.weight", &[h], Format::Bf16),
        ("attn_res.output_query", &[h], Format::F32),
        (
            "middle_cycle_cross_pass_queries",
            &[2 * (topo.core_end - topo.core_start), h],
            Format::F32,
        ),
        (
            "middle_cycle_cross_pass_kv_queries",
            &[2 * (topo.core_end - topo.core_start), h],
            Format::F32,
        ),
    ] {
        let dtype = if format == Format::F32 { "F32" } else { "BF16" };
        add(
            &mut layout,
            format!("model.llm.{name}"),
            dtype,
            shape,
            Some(format),
        );
    }
    for layer in 0..cfg.num_hidden_layers {
        let local = cfg.local_layer_ids.contains(&layer);
        if layer != 0 {
            let expanded = [3, h];
            let shape = if local { &expanded[1..] } else { &expanded[..] };
            add(
                &mut layout,
                format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                "F32",
                shape,
                Some(Format::F32),
            );
        }
        add(
            &mut layout,
            format!("model.llm.attn_res.mlp_queries.{layer}"),
            "F32",
            &[h],
            Some(Format::F32),
        );
        let mut bf16 = |name: &str, shape: &[usize]| {
            add(
                &mut layout,
                format!("model.llm.layers.{layer}.{name}"),
                "BF16",
                shape,
                Some(Format::Bf16),
            );
        };
        for (name, shape) in [
            ("mlp_norm.weight", &[h][..]),
            ("attn.wq_du.weight", &[q, h]),
            ("attn.wk_dv.weight", &[kv, h]),
            ("attn.wv_dv.weight", &[kv, h]),
            (
                "attn.wr_du.weight",
                &[cfg.num_attention_heads * cfg.d_rel, h],
            ),
            ("attn.gate_attn.weight", &[q, h]),
            ("attn.attn_sink_proj.weight", &[cfg.num_attention_heads, h]),
            ("attn.wo_ud.weight", &[h, q]),
            (
                "attn.q_l2_clip.scale",
                &[cfg.num_attention_heads, cfg.head_dim],
            ),
            (
                "attn.rel_l2_clip.scale",
                &[cfg.num_attention_heads, cfg.d_rel],
            ),
            ("attn.rel_logits_proj.proj", &[cfg.d_rel, cfg.rel_extent]),
            ("attn_sconv.weight", &[h, 1, k]),
            ("mlp_sconv.weight", &[h, 1, k]),
            ("mlp.gate.weight", &[cfg.n_routed_experts, h]),
        ] {
            bf16(name, shape);
        }
        if local {
            bf16("attn_norm.weight", &[h]);
        } else {
            for proj in ["q", "k", "v"] {
                bf16(&format!("{proj}_input_norm.weight"), &[h]);
            }
        }
        for proj in ["k", "v"] {
            let prefix = format!("attn.{proj}_sconv");
            if local {
                bf16(&format!("{prefix}.weight"), &[kv, 1, k]);
            } else {
                bf16(&format!("{prefix}.static_w"), &[k, kv]);
                bf16(
                    &format!("{prefix}.weight_proj"),
                    &[k * cfg.num_key_value_heads, h],
                );
            }
        }
        if (topo.core_start..topo.core_end).contains(&layer) {
            for branch in ["attn", "k", "v", "mlp"] {
                let prefix = format!("controllers.{branch}");
                bf16(&format!("{prefix}.down_weight"), &[topo.gate_rank, 2 * h]);
                for op in ["gain", "forget"] {
                    bf16(&format!("{prefix}.{op}_weight"), &[h, topo.gate_rank]);
                }
            }
        }
        add(
            &mut layout,
            format!("model.llm.layers.{layer}.mlp.gate.bias"),
            "F32",
            &[cfg.n_routed_experts],
            Some(Format::F32),
        );
        let experts = cfg.n_routed_experts;
        let intermediate = cfg.intermediate_size;
        for (projection, rows, cols) in [("w13", 2 * intermediate, h), ("w2", h, intermediate)] {
            let name = format!("model.llm.layers.{layer}.mlp.experts.{projection}_weight");
            if layer < NVFP4_LAYERS {
                add(
                    &mut layout,
                    name.clone(),
                    "U8",
                    &[experts, rows, cols / 2],
                    Some(Format::Nvfp4),
                );
                add(
                    &mut layout,
                    format!("{name}_scale"),
                    "F8_E4M3",
                    &[experts, rows, cols / 16],
                    None,
                );
                add(&mut layout, format!("{name}_amax"), "F32", &[experts], None);
                add(
                    &mut layout,
                    format!("{name}_outer_scale_denominator"),
                    "F32",
                    &[1],
                    None,
                );
            } else {
                add(
                    &mut layout,
                    name.clone(),
                    "F8_E4M3",
                    &[experts, rows, cols],
                    Some(Format::Mxfp8),
                );
                add(
                    &mut layout,
                    format!("{name}_scale"),
                    "U8",
                    &[experts, rows, cols / 32],
                    None,
                );
            }
        }
    }
    layout
}

fn mtp_layout(cfg: &Inkling2MtpConfig, vocab: usize) -> Layout {
    let mut layout = Layout::new();
    let mut bf16 =
        |name: String, shape: &[usize]| add(&mut layout, name, "BF16", shape, Some(Format::Bf16));
    let h = cfg.hidden_size;
    let q = cfg.num_attention_heads * cfg.head_dim;
    let kv = cfg.num_key_value_heads * cfg.head_dim;
    let i = cfg.intermediate_size;
    let rank = cfg.markov_rank;
    for (name, shape) in [
        ("fuse_weight", &[4, 4][..]),
        ("mask_embed", &[h]),
        ("norm.weight", &[h]),
        ("markov_head.dflare_norm.weight", &[h]),
        ("markov_head.markov_w1.weight", &[vocab, rank]),
        ("markov_head.rnn_proj.weight", &[3 * rank, 2 * (h + rank)]),
        ("markov_head.rnn_proj.bias", &[3 * rank]),
        ("markov_head.hidden_out.weight", &[h, rank]),
        ("markov_head.hidden_out.bias", &[h]),
    ] {
        bf16(name.into(), shape);
    }
    for layer in 0..cfg.num_hidden_layers {
        for (name, shape) in [
            ("dflare_norm.weight", &[h][..]),
            ("input_layernorm.weight", &[h]),
            ("post_attention_layernorm.weight", &[h]),
            ("self_attn.q_proj.weight", &[q, h]),
            ("self_attn.o_proj.weight", &[h, q]),
            ("self_attn.k_proj.weight", &[kv, h]),
            ("self_attn.v_proj.weight", &[kv, h]),
            ("self_attn.k_proj_ctx.weight", &[kv, h]),
            ("self_attn.v_proj_ctx.weight", &[kv, h]),
            ("self_attn.q_norm.weight", &[cfg.head_dim]),
            ("self_attn.k_norm.weight", &[cfg.head_dim]),
            ("self_attn.k_norm_ctx.weight", &[cfg.head_dim]),
            ("mlp.gate_proj.weight", &[i, h]),
            ("mlp.up_proj.weight", &[i, h]),
            ("mlp.down_proj.weight", &[h, i]),
        ] {
            bf16(format!("layers.{layer}.{name}"), shape);
        }
    }
    layout
}

fn check_quant_groups(
    section: &Value,
    layout: &Layout,
    vision: bool,
) -> Result<BTreeSet<String>, String> {
    let groups = section["parameter_groups"]
        .as_array()
        .ok_or("missing Inkling 2 parameter_groups")?;
    let mut formats = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut vision_names = BTreeSet::new();
    for group in groups {
        let format = Format::from_group(group).ok_or_else(|| {
            format!(
                "unsupported Inkling 2 quantization group {}",
                group["compute_dtype"]
            )
        })?;
        if !formats.insert(format) {
            return Err(format!("duplicate Inkling 2 quantization group {format:?}"));
        }
        let names = group["tensors"]
            .as_array()
            .filter(|names| !names.is_empty())
            .ok_or("missing Inkling 2 quantization tensors")?;
        for name in names {
            let name = name
                .as_str()
                .ok_or("invalid Inkling 2 quantization tensor name")?;
            if !seen.insert(name) {
                return Err(format!("duplicate Inkling 2 quantization tensor {name}"));
            }
            if vision && name.starts_with("model.visual.") && format == Format::Bf16 {
                vision_names.insert(name.to_owned());
            } else if layout.get(name).and_then(|spec| spec.format) != Some(format) {
                return Err(format!(
                    "unsupported Inkling 2 quantization for {name}: {format:?}"
                ));
            }
        }
    }
    for (name, spec) in layout {
        if spec.format.is_some() && !seen.contains(name.as_str()) {
            return Err(format!("Inkling 2 quantization is missing {name}"));
        }
    }
    Ok(vision_names)
}

#[derive(Debug)]
pub struct Inkling2Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub range: Range<usize>,
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    identity: FileIdentity,
    tensors: Vec<Inkling2Tensor>,
}

#[derive(Debug)]
pub struct Inkling2Manifest {
    pub config: Inkling2Config,
    pub skipped_vision_tensors: usize,
    pub skipped_vision_bytes: u64,
    pub text_bytes: u64,
    pub mtp_bytes: u64,
    text_shards: Vec<Shard>,
    mtp_shard: Option<Shard>,
}

#[cfg(test)]
impl Inkling2Manifest {
    pub(crate) fn synthetic_for_budget_test(text_bytes: u64, mtp_bytes: u64) -> Self {
        let raw: Value = serde_json::from_str(&format!(
            r#"{{
                "model_type": "inkling2_loop",
                "eos_token_id": {EOS_TOKEN_ID},
                "text_config": {{
                    "model_type": "inkling2_loop_text",
                    "torch_dtype": "bfloat16",
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "model_max_length": 1048576,
                    "vocab_size": 201024,
                    "unpadded_vocab_size": 200058,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "q_bias": false,
                    "o_bias": false,
                    "d_rel": 16,
                    "rel_extent": 1024,
                    "rms_norm_eps": 1e-6,
                    "qk_l2_clip_threshold": 22.627416997969522,
                    "rel_l2_clip_threshold": 8.0,
                    "use_value_norm_no_gamma": true,
                    "log_scaling_n_floor": 8192,
                    "log_scaling_alpha": 0.1,
                    "local_layer_ids": {LOCAL_LAYERS:?},
                    "sconv_kernel_size": 4,
                    "final_logit_softcapping": 30.0,
                    "swa_head_dim": 128,
                    "swa_num_attention_heads": 24,
                    "swa_num_key_value_heads": 8,
                    "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 6,
                    "attn_res_normalize_values": true,
                    "n_routed_experts": 128,
                    "num_experts_per_tok": 8,
                    "n_shared_experts": 0,
                    "intermediate_size": 1152,
                    "mlp_gate_softcap": 4.0,
                    "mlp_up_softcap": 25.0,
                    "route_scale": 8.0,
                    "use_gate_bias": true,
                    "loop_config": {{
                        "core_start": 6,
                        "core_end": 18,
                        "num_passes": 3,
                        "gate_rank": 64,
                        "is_varloop": false
                    }}
                }}
            }}"#
        ))
        .unwrap();
        let mut config = Inkling2Config::from_config(&raw).unwrap();
        let mtp_shard = (mtp_bytes > 0).then(|| {
            config.mtp_config = Some(Inkling2MtpConfig {
                hidden_size: 2304,
                num_hidden_layers: 3,
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                intermediate_size: 9216,
                max_position_embeddings: 1_048_576,
                torch_dtype: "bfloat16".into(),
                q_bias: false,
                o_bias: false,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0, 2],
                sliding_window_size: 1024,
                block_size: 8,
                markov_rank: 256,
                markov_head_type: "rnn_hidden".into(),
                target_layer_ids: vec![5, 23, 41, 48],
            });
            Shard {
                path: PathBuf::new(),
                identity: FileIdentity {
                    dev: 0,
                    ino: 0,
                    nlink: 0,
                    size: mtp_bytes,
                    mtime_sec: 0,
                    mtime_nsec: 0,
                    ctime_sec: 0,
                    ctime_nsec: 0,
                },
                tensors: Vec::new(),
            }
        });
        Self {
            config,
            skipped_vision_tensors: 0,
            skipped_vision_bytes: 0,
            text_bytes,
            mtp_bytes,
            text_shards: Vec::new(),
            mtp_shard,
        }
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let read = || -> Result<Value, Box<dyn std::error::Error>> {
        Ok(serde_json::from_slice(&fs::read(path)?)?)
    };
    read().map_err(|err| format!("{}: {err}", path.display()))
}

fn open_shard(root: &Path, relative: &Path) -> Result<(PathBuf, File), String> {
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "invalid checkpoint shard path {}",
            relative.display()
        ));
    }
    let path = root.join(relative);
    let file = File::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    Ok((path, file))
}

#[derive(Default)]
struct Inventory {
    skipped_vision_tensors: usize,
    skipped_vision_bytes: u64,
    bytes: u64,
}

fn inspect_shard(
    root: &Path,
    name: &Path,
    layout: &mut Layout,
    vision: &mut BTreeSet<String>,
    index: Option<&BTreeMap<String, PathBuf>>,
    inventory: &mut Inventory,
) -> Result<Shard, String> {
    let (path, file) = open_shard(root, name)?;
    let identity = FileIdentity::of(&file).map_err(|err| err.to_string())?;
    let header = Header::read(&file).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut ranges = Vec::new();
    let mut tensors = Vec::new();

    for (key, value) in &header.entries {
        if index.is_some_and(|index| index.get(key).map(PathBuf::as_path) != Some(name)) {
            return Err(format!(
                "Inkling 2 index does not place {key} in {}",
                name.display()
            ));
        }
        let entry: Entry =
            serde_json::from_value(value.clone()).map_err(|err| format!("{key}: {err}"))?;
        let skip = vision.remove(key);
        let width = match entry.dtype.as_str() {
            "F32" => 4,
            "BF16" => 2,
            "U8" | "F8_E4M3" => 1,
            _ => {
                return Err(format!(
                    "unsupported Inkling 2 tensor dtype for {key}: {}",
                    entry.dtype
                ));
            }
        };
        if skip {
            if entry.dtype != "BF16" {
                return Err(format!("unexpected vision tensor dtype for {key}"));
            }
        } else {
            let spec = layout
                .remove(key)
                .ok_or_else(|| format!("unexpected Inkling 2 tensor {key}"))?;
            if spec.dtype != entry.dtype || spec.shape != entry.shape {
                return Err(format!(
                    "{key}: expected {} {:?}, got {} {:?}",
                    spec.dtype, spec.shape, entry.dtype, entry.shape
                ));
            }
        }
        let size = entry
            .shape
            .iter()
            .try_fold(width, |n: usize, d| n.checked_mul(*d))
            .filter(|size| *size > 0)
            .ok_or_else(|| format!("invalid size of {key}"))?;
        let range = header
            .range(&entry, size)
            .map_err(|err| format!("{key}: {err}"))?;
        ranges.push(range.clone());
        if skip {
            inventory.skipped_vision_tensors += 1;
            inventory.skipped_vision_bytes += size as u64;
        } else {
            inventory.bytes += size as u64;
            tensors.push(Inkling2Tensor {
                name: key.clone(),
                dtype: entry.dtype,
                shape: entry.shape,
                range,
            });
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    let mut header_length = [0; 8];
    file.read_exact_at(&mut header_length, 0)
        .map_err(|err| err.to_string())?;
    let mut end = usize::try_from(u64::from_le_bytes(header_length))
        .ok()
        .and_then(|len| len.checked_add(8))
        .ok_or("invalid checkpoint header size")?;
    for range in ranges {
        if range.start != end {
            return Err(format!(
                "overlapping or incomplete tensor data in {}",
                path.display()
            ));
        }
        end = range.end;
    }
    if end != header.file_len || FileIdentity::of(&file).map_err(|err| err.to_string())? != identity
    {
        return Err(format!(
            "invalid or changed Inkling 2 shard {}",
            path.display()
        ));
    }
    tensors.sort_unstable_by_key(|tensor| tensor.range.start);
    Ok(Shard {
        path,
        identity,
        tensors,
    })
}

impl Inkling2Manifest {
    pub fn inspect(model_dir: &Path) -> Result<Self, String> {
        let config = Inkling2Config::from_config(&read_json(&model_dir.join("config.json"))?)?;
        let quant = read_json(&model_dir.join("hf_quant_config.json"))?;
        if quant["quant_method"].as_str() != Some("inkling2") {
            return Err("hf_quant_config.json must specify quant_method inkling2".into());
        }
        let mut text = text_layout(&config.text_config);
        let mut vision = check_quant_groups(&quant["model"], &text, true)?;
        let mut mtp = config
            .mtp_config
            .as_ref()
            .map(|cfg| mtp_layout(cfg, config.text_config.vocab_size));
        match &mtp {
            Some(layout) => {
                check_quant_groups(&quant["mtp"], layout, false)?;
            }
            None if !quant["mtp"].is_null() => {
                return Err("Inkling 2 has MTP quantization without an MTP config".into());
            }
            None => {}
        }
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, PathBuf>,
        }
        let index = match fs::read(model_dir.join("model.safetensors.index.json")) {
            Ok(bytes) => Some(
                serde_json::from_slice::<Index>(&bytes)
                    .map_err(|err| format!("Inkling 2 index: {err}"))?
                    .weight_map,
            ),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("Inkling 2 index: {err}")),
        };
        let shards: BTreeSet<_> = match &index {
            Some(index) => index.values().cloned().collect(),
            None => [PathBuf::from(MAIN_SHARD)].into(),
        };
        let mut inventory = Inventory::default();
        let mut text_shards = Vec::new();
        for shard in shards {
            text_shards.push(inspect_shard(
                model_dir,
                &shard,
                &mut text,
                &mut vision,
                index.as_ref(),
                &mut inventory,
            )?);
        }
        if let Some(key) = text.keys().next().or_else(|| vision.first()) {
            return Err(format!("Inkling 2 checkpoint is missing {key}"));
        }
        let count = text_shards
            .iter()
            .map(|shard| shard.tensors.len())
            .sum::<usize>()
            + inventory.skipped_vision_tensors;
        if index.as_ref().is_some_and(|index| index.len() != count) {
            return Err("Inkling 2 index names a tensor missing from its shard".into());
        }

        let mut draft_inventory = Inventory::default();
        let mtp_shard = match model_dir.join(MTP_SHARD).symlink_metadata() {
            Ok(_) => {
                let layout = mtp
                    .as_mut()
                    .ok_or("Inkling 2 has MTP weights without an MTP config")?;
                let shard = inspect_shard(
                    model_dir,
                    Path::new(MTP_SHARD),
                    layout,
                    &mut BTreeSet::new(),
                    None,
                    &mut draft_inventory,
                )?;
                if let Some(key) = layout.keys().next() {
                    return Err(format!("Inkling 2 MTP is missing {key}"));
                }
                Some(shard)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("{MTP_SHARD}: {err}")),
        };
        Ok(Self {
            config,
            text_shards,
            mtp_shard,
            text_bytes: inventory.bytes,
            mtp_bytes: draft_inventory.bytes,
            skipped_vision_tensors: inventory.skipped_vision_tensors,
            skipped_vision_bytes: inventory.skipped_vision_bytes,
        })
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp_shard.is_some()
    }

    pub fn vision_bytes(&self) -> u64 {
        self.skipped_vision_bytes
    }

    pub(crate) fn open_embedding(&self, cache_bytes: usize) -> Result<Box<crate::engram_stream::StreamEmbed>, String> {
        let (shard, tensor) = self.text_shards.iter().find_map(|shard| {
            shard.tensors.iter().find(|t| t.name == "model.llm.embed.weight").map(|t| (shard, t))
        }).ok_or("missing Inkling 2 embedding")?;
        let pinned = crate::deepseek41_loader::PinnedShard::open(&shard.path).map_err(|e| e.to_string())?;
        MappedShard::verify_file(shard, &pinned.file)?;
        let cfg = &self.config.text_config;
        crate::glm_embed::dense_bf16(&pinned, tensor.range.start as u64,
            cfg.vocab_size, cfg.hidden_size, cache_bytes).map_err(|e| e.to_string())
    }

    pub fn embed_table_bytes(&self) -> u64 {
        let cfg = &self.config.text_config;
        cfg.vocab_size as u64 * cfg.hidden_size as u64 * 2
    }

    pub fn text_tensors(&self) -> impl Iterator<Item = &Inkling2Tensor> {
        self.text_shards.iter().flat_map(|shard| &shard.tensors)
    }

    pub fn mtp_tensors(&self) -> impl Iterator<Item = &Inkling2Tensor> {
        self.mtp_shard.iter().flat_map(|shard| &shard.tensors)
    }

    /// Open the selected shards for a load operation, keeping their descriptors pinned.
    /// The caller must keep the checkpoint files immutable until the load completes.
    pub fn with_mapped_tensors<T>(
        &self,
        with_mtp: bool,
        load: impl FnOnce(&Inkling2Mapped<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let mapped = self.map_tensors(with_mtp)?;
        let result = load(&mapped)?;
        mapped.verify()?;
        Ok(result)
    }

    pub(crate) fn map_tensors(&self, with_mtp: bool) -> Result<Inkling2Mapped<'_>, String> {
        if with_mtp && !self.has_mtp() {
            return Err("Inkling 2 MTP weights are missing".into());
        }
        let shards = self
            .text_shards
            .iter()
            .map(|shard| (shard, false))
            .chain(
                self.mtp_shard
                    .iter()
                    .filter(|_| with_mtp)
                    .map(|shard| (shard, true)),
            )
            .filter(|(shard, _)| !shard.tensors.is_empty())
            .map(|(shard, mtp)| MappedShard::open(shard, mtp))
            .collect::<Result<_, _>>()?;
        Ok(Inkling2Mapped { shards })
    }

    /// Read each tensor in shard order and lend its bytes to the callback.
    pub fn stream_tensors(
        &self,
        with_mtp: bool,
        push: impl FnMut(&Inkling2Tensor, &[u8], bool) -> Result<(), String>,
    ) -> Result<(), String> {
        self.with_mapped_tensors(with_mtp, |mapped| mapped.stream(push))
    }

    /// Transient device memory required above resident weights while folding the MTP readout
    /// in `MTP_FOLD_CHUNK_ROWS` row chunks (`native/inkling2_load.hpp`).
    pub fn mtp_fold_load_bytes(&self) -> u64 {
        let Some(mtp) = self.config.mtp_config.as_ref().filter(|_| self.has_mtp()) else {
            return 0;
        };
        let text = &self.config.text_config;
        let vocab = text.unpadded_vocab_size;
        let hidden = text.hidden_size;
        let rank = mtp.markov_rank;
        let folded_resident = (vocab * (rank * 2 + 4)) as u64;
        let chunk_rows = vocab.min(MTP_FOLD_CHUNK_ROWS);
        let chunk_fp32 =
            ((chunk_rows * hidden + hidden * (rank + 1) + chunk_rows * rank) * 4) as u64;
        if vocab > MTP_FOLD_CHUNK_ROWS {
            let tail_pad = if vocab % MTP_FOLD_CHUNK_ROWS != 0 {
                (chunk_rows * hidden * 2 + chunk_rows * (rank * 2 + 4)) as u64
            } else {
                0
            };
            chunk_fp32.saturating_add(tail_pad).max(folded_resident)
        } else {
            chunk_fp32
        }
    }

    /// Budget the maximum of load and inference peaks. The caller provides bounds for
    /// native load staging and inference workspace for its chosen batch and prefill plan.
    pub fn memory_budget(
        &self,
        context_len: usize,
        streams: usize,
        with_mtp: bool,
        scratch: Inkling2Scratch,
    ) -> Result<Inkling2MemoryBudget, String> {
        let text = &self.config.text_config;
        if context_len > text.model_max_length || streams == 0 {
            return Err("invalid Inkling 2 context or stream count".into());
        }
        let trim = ((text.vocab_size - text.unpadded_vocab_size) * text.hidden_size * 2) as u64;
        let relative_transposes =
            (text.num_hidden_layers * text.d_rel * text.rel_extent * 2) as u64;
        // Native retains each expert's derived FP32 alpha in place of its FP32 amax.
        let discarded_denominators = (2 * NVFP4_LAYERS * size_of::<f32>()) as u64;
        let mut resident = self
            .text_bytes
            .checked_sub(trim + discarded_denominators)
            .and_then(|bytes| bytes.checked_add(relative_transposes))
            .ok_or("invalid Inkling 2 weight size")?;
        let mut derived_load = 0;
        let topology = &text.loop_config;
        let mut local = text.local_layer_ids.len() as u64;
        let mut global = text.num_hidden_layers as u64 - local;
        for layer in topology.core_start..topology.core_end {
            if text.local_layer_ids.contains(&layer) {
                local += topology.num_passes as u64 - 1;
            } else {
                global += topology.num_passes as u64 - 1;
            }
        }
        let kv_width = text.num_key_value_heads * text.head_dim;
        let ring_rows = text.sliding_window_size as u64 + SWA_ROLLBACK_ROWS;
        let global_rows = (context_len as u64)
            .div_ceil(KV_PAGE_ROWS)
            .saturating_mul(KV_PAGE_ROWS)
            .min(text.model_max_length as u64);
        let conv_per_stream = (local + global)
            * ((text.hidden_size + kv_width) * 2 * (text.sconv_kernel_size - 1) * 2) as u64;
        let mut mtp_long = 0u64;
        if with_mtp {
            let mtp = self
                .config
                .mtp_config
                .as_ref()
                .filter(|_| self.has_mtp())
                .ok_or("Inkling 2 MTP weights are missing")?;
            if context_len > mtp.max_position_embeddings {
                return Err("context exceeds the Inkling 2 MTP limit".into());
            }
            let vocab = text.unpadded_vocab_size;
            let rank = mtp.markov_rank;
            // The folded readout retains BF16 weights and a FP32 bias over valid tokens.
            resident += self.mtp_bytes + (vocab * (rank * 2 + 4)) as u64;
            // Bound transient FP32 chunk casts, tail padding, and final chunk concatenation.
            derived_load = self.mtp_fold_load_bytes();
            local += mtp.local_layer_ids.len() as u64;
            mtp_long += (mtp.num_hidden_layers - mtp.local_layer_ids.len()) as u64;
        }
        const MTP_LONG_RING_ROWS: u64 = 16_384 + SWA_ROLLBACK_ROWS;
        let kv = local
            .checked_mul(ring_rows)
            .and_then(|swa| mtp_long.checked_mul(MTP_LONG_RING_ROWS)?.checked_add(swa))
            .and_then(|rings| global.checked_mul(global_rows)?.checked_add(rings))
            .and_then(|rows| rows.checked_mul((kv_width * 4) as u64))
            .and_then(|bytes| bytes.checked_mul(streams as u64))
            .ok_or("Inkling 2 KV size overflow")?;
        let sconv = conv_per_stream
            .checked_mul(streams as u64)
            .ok_or("Inkling 2 sconv size overflow")?;
        let peak = resident
            .checked_add(derived_load)
            .and_then(|n| n.checked_add(scratch.load_bytes))
            .zip(
                resident
                    .checked_add(kv)
                    .and_then(|n| n.checked_add(sconv))
                    .and_then(|n| n.checked_add(scratch.inference_bytes)),
            )
            .map(|(load, infer)| load.max(infer))
            .ok_or("Inkling 2 peak size overflow")?;
        Ok(Inkling2MemoryBudget {
            with_mtp,
            streamed_embedding: false,
            resident_bytes: resident,
            kv_bytes: kv,
            sconv_bytes: sconv,
            peak_bytes: peak,
        })
    }

    /// Explain why MTP was omitted under `wired_limit`, or `None` when it fits.
    pub fn mtp_drop_reason(
        &self,
        context_len: usize,
        streams: usize,
        wired_limit: u64,
        mtp_scratch: Inkling2Scratch,
    ) -> Result<Option<&'static str>, String> {
        if !self.has_mtp() {
            return Ok(Some("checkpoint has no MTP weights"));
        }
        let Some(mtp) = self.config.mtp_config.as_ref() else {
            return Ok(Some("checkpoint has no MTP config"));
        };
        if context_len > mtp.max_position_embeddings {
            return Ok(Some("context exceeds MTP limit"));
        }
        let draft = self.memory_budget(context_len, streams, true, mtp_scratch)?;
        if draft.peak_bytes > wired_limit {
            return Ok(Some("insufficient wired memory headroom"));
        }
        Ok(None)
    }

    /// Prefer MTP when it fits the actual wired budget for the requested lanes and context.
    pub fn admit(
        &self,
        context_len: usize,
        streams: usize,
        wired_limit: u64,
        text_scratch: Inkling2Scratch,
        mtp_scratch: Inkling2Scratch,
    ) -> Result<Inkling2MemoryBudget, String> {
        if self.has_mtp()
            && self
                .config
                .mtp_config
                .as_ref()
                .is_some_and(|mtp| context_len <= mtp.max_position_embeddings)
        {
            let draft = self.memory_budget(context_len, streams, true, mtp_scratch)?;
            if draft.peak_bytes <= wired_limit {
                return Ok(draft);
            }
        }
        let text = self.memory_budget(context_len, streams, false, text_scratch)?;
        if text.peak_bytes > wired_limit {
            return Err(format!(
                "Inkling 2 needs {} bytes for {streams} streams at {context_len} tokens, wired limit is {wired_limit}",
                text.peak_bytes
            ));
        }
        Ok(text)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Inkling2Scratch {
    /// Additional load staging beyond the FP32 folded readout workspace.
    pub load_bytes: u64,
    /// Upper bound on native inference workspace beyond the weights and caches.
    pub inference_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inkling2MemoryBudget {
    pub with_mtp: bool,
    pub streamed_embedding: bool,
    pub resident_bytes: u64,
    pub kv_bytes: u64,
    pub sconv_bytes: u64,
    pub peak_bytes: u64,
}

pub struct Inkling2Mapped<'a> {
    shards: Vec<MappedShard<'a>>,
}

impl Inkling2Mapped<'_> {
    /// Look up a tensor and read its bytes. Select the draft namespace with `mtp`.
    pub fn get(&self, name: &str, mtp: bool) -> Result<(&Inkling2Tensor, Vec<u8>), String> {
        let mut out = Vec::new();
        let tensor = self.read_into(name, mtp, &mut AlignedScratch::new(), &mut out)?;
        Ok((tensor, out))
    }

    pub(crate) fn read_into(
        &self,
        name: &str,
        mtp: bool,
        scratch: &mut AlignedScratch,
        out: &mut Vec<u8>,
    ) -> Result<&Inkling2Tensor, String> {
        for shard in self.shards.iter().filter(|shard| shard.mtp == mtp) {
            if let Some(tensor) = shard.info.tensors.iter().find(|tensor| tensor.name == name) {
                shard.read_tensor_into(tensor, scratch, out)?;
                return Ok(tensor);
            }
        }
        Err(format!("Inkling 2 tensor not mapped: {name}"))
    }

    pub(crate) fn with_tensor_fd<T>(
        &self,
        name: &str,
        mtp: bool,
        load: impl FnOnce(&Inkling2Tensor, std::os::fd::RawFd) -> Result<T, String>,
    ) -> Result<T, String> {
        for shard in self.shards.iter().filter(|shard| shard.mtp == mtp) {
            if let Some(tensor) = shard.info.tensors.iter().find(|tensor| tensor.name == name) {
                shard.verify()?;
                let result = load(tensor, shard.file.as_raw_fd());
                shard.verify()?;
                return result;
            }
        }
        Err(format!("Inkling 2 tensor not mapped: {name}"))
    }

    pub(crate) fn verify(&self) -> Result<(), String> {
        self.shards.iter().try_for_each(MappedShard::verify)
    }

    pub fn stream(
        &self,
        mut push: impl FnMut(&Inkling2Tensor, &[u8], bool) -> Result<(), String>,
    ) -> Result<(), String> {
        crate::text::finish_steps(self.stream_steps(&mut push))
    }

    pub(crate) async fn stream_steps(
        &self,
        push: impl FnMut(&Inkling2Tensor, &[u8], bool) -> Result<(), String>,
    ) -> Result<(), String> {
        self.stream_steps_filtered(|_, _| true, push).await
    }

    pub(crate) async fn stream_steps_filtered(
        &self,
        mut want: impl FnMut(&Inkling2Tensor, bool) -> bool,
        mut push: impl FnMut(&Inkling2Tensor, &[u8], bool) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut scratch = AlignedScratch::new();
        let mut out = Vec::new();
        for shard in &self.shards {
            let width = if self
                .shards
                .iter()
                .filter(|other| other.mtp == shard.mtp)
                .count()
                == 1
            {
                crate::text::LOAD_TENSORS_PER_STEP
            } else {
                shard.info.tensors.len().max(1)
            };
            for (index, tensor) in shard.info.tensors.iter().enumerate() {
                if index > 0 && index % width == 0 {
                    crate::text::yield_load_step().await;
                }
                if want(tensor, shard.mtp) {
                    shard.read_tensor_into(tensor, &mut scratch, &mut out)?;
                    push(tensor, &out, shard.mtp)?;
                }
            }
            crate::text::yield_load_step().await;
        }
        Ok(())
    }
}

struct MappedShard<'a> {
    info: &'a Shard,
    file: File,
    mtp: bool,
}

impl<'a> MappedShard<'a> {
    fn open(info: &'a Shard, mtp: bool) -> Result<Self, String> {
        let file =
            File::open(&info.path).map_err(|err| format!("{}: {err}", info.path.display()))?;
        Self::verify_file(info, &file)?;
        enable_nocache(&file, &info.path)?;
        Ok(Self { info, file, mtp })
    }

    fn verify_file(info: &Shard, file: &File) -> Result<(), String> {
        if FileIdentity::of(file).map_err(|err| err.to_string())? != info.identity {
            return Err(format!("Inkling 2 shard changed: {}", info.path.display()));
        }
        Ok(())
    }

    fn verify(&self) -> Result<(), String> {
        Self::verify_file(self.info, &self.file)
    }

    fn read_tensor_into(
        &self,
        tensor: &Inkling2Tensor,
        scratch: &mut AlignedScratch,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        self.read_tensor_into_then(tensor, scratch, out, || {})
    }

    fn read_tensor_into_then(
        &self,
        tensor: &Inkling2Tensor,
        scratch: &mut AlignedScratch,
        out: &mut Vec<u8>,
        after_read: impl FnOnce(),
    ) -> Result<(), String> {
        out.clear();
        let range = &tensor.range;
        if range.start > range.end || range.end as u64 > self.info.identity.size {
            return Err(format!(
                "Inkling 2 tensor out of shard bounds: {}",
                tensor.name
            ));
        }
        self.verify()?;
        out.try_reserve(range.len())
            .map_err(|err| format!("{}: {err}", tensor.name))?;
        let result = pread_aligned_uninit(
            &self.file,
            self.info.identity.size,
            range.start as u64,
            &mut out.spare_capacity_mut()[..range.len()],
            scratch,
        );
        after_read();
        self.verify()?;
        result.map_err(|err| format!("{}: {err}", tensor.name))?;
        // SAFETY: the successful read initialized all bytes in the requested range.
        unsafe { out.set_len(range.len()) };
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn with_unembed_fixture<T>(
    shape: [usize; 2],
    bytes: &[u8],
    load: impl FnOnce(&Inkling2Mapped<'_>, &Path) -> T,
) -> T {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RemoveFile(PathBuf);
    impl Drop for RemoveFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let name = format!(
        "vf-inkling2-unembed-{}-{}.safetensors",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let root = std::env::temp_dir();
    let path = root.join(&name);
    let mut file = File::create_new(&path).unwrap();
    let cleanup = RemoveFile(path);
    let key = "model.llm.unembed.weight";
    let header = serde_json::to_vec(&json!({
        key: { "dtype": "BF16", "shape": shape, "data_offsets": [0, bytes.len()] }
    }))
    .unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.write_all(bytes).unwrap();
    drop(file);

    let mut layout = Layout::new();
    add(
        &mut layout,
        key.into(),
        "BF16",
        &shape,
        Some(Format::Readout),
    );
    let info = inspect_shard(
        &root,
        Path::new(&name),
        &mut layout,
        &mut BTreeSet::new(),
        None,
        &mut Inventory::default(),
    )
    .unwrap();
    let mapped = Inkling2Mapped {
        shards: vec![MappedShard::open(&info, false).unwrap()],
    };
    load(&mapped, &cleanup.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_filtered_reads_match_payload_and_skip_unwanted_shards() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Inkling2Mapped<'_>>();

        const NAME: &str = "model.llm.unembed.weight";
        let payload: Vec<u8> = (0..131_072).map(|i| (i ^ (i >> 8)) as u8).collect();
        with_unembed_fixture([256, 256], &payload, |text, _| {
            with_unembed_fixture([2, 8], &[42; 32], |draft, draft_path| {
                let mapped = Inkling2Mapped {
                    shards: vec![
                        MappedShard::open(text.shards[0].info, false).unwrap(),
                        MappedShard::open(draft.shards[0].info, true).unwrap(),
                    ],
                };
                let (tensor, bytes) = mapped.get(NAME, false).unwrap();
                assert_eq!(bytes, payload);
                let mut scratch = AlignedScratch::new();
                let mut out = vec![0xff; payload.len() + 1];
                let read = mapped
                    .read_into(NAME, false, &mut scratch, &mut out)
                    .unwrap();
                assert!(std::ptr::eq(tensor, read));
                assert_eq!(out, payload);
                mapped
                    .read_into(NAME, true, &mut scratch, &mut out)
                    .unwrap();
                assert_eq!(out, [42; 32]);

                // An attempt to read the skipped tensor would fail verification.
                File::options()
                    .write(true)
                    .open(draft_path)
                    .unwrap()
                    .set_len(0)
                    .unwrap();
                let mut seen = Vec::new();
                crate::text::finish_steps(mapped.stream_steps_filtered(
                    |_, mtp| !mtp,
                    |tensor, bytes, mtp| {
                        seen.push((tensor.name.clone(), mtp));
                        assert_eq!(bytes, payload);
                        Ok(())
                    },
                ))
                .unwrap();
                assert_eq!(seen, [(NAME.to_owned(), false)]);
            });
        });
    }

    #[test]
    fn inkling2_tensor_read_rejects_shard_changes_before_and_during_read() {
        for during_read in [false, true] {
            with_unembed_fixture([2, 8], &[42; 32], |mapped, path| {
                let shard = &mapped.shards[0];
                let tensor = &shard.info.tensors[0];
                let writer = File::options().write(true).open(path).unwrap();
                let mut scratch = AlignedScratch::new();
                let mut out = vec![0xff; 64];
                let result = if during_read {
                    shard.read_tensor_into_then(tensor, &mut scratch, &mut out, || {
                        writer.set_len(tensor.range.end as u64 - 1).unwrap();
                    })
                } else {
                    writer.set_len(tensor.range.end as u64 - 1).unwrap();
                    mapped
                        .read_into(&tensor.name, false, &mut scratch, &mut out)
                        .map(|_| ())
                };
                assert!(result.unwrap_err().contains("Inkling 2 shard changed"));
                assert!(out.is_empty());
            });
        }
    }

    #[test]
    fn inkling2_with_tensor_fd_toctou_detects_shard_mutation() {
        for callback_fails in [false, true] {
            with_unembed_fixture([2, 8], &[42; 32], |mapped, path| {
                let result =
                    mapped.with_tensor_fd("model.llm.unembed.weight", false, |tensor, fd| {
                        assert_eq!(fd, mapped.shards[0].file.as_raw_fd());
                        assert_eq!(tensor.range.len(), 32);
                        fs::OpenOptions::new()
                            .write(true)
                            .open(path)
                            .unwrap()
                            .set_len(tensor.range.end as u64 - 1)
                            .unwrap();
                        if callback_fails {
                            Err("callback failed".into())
                        } else {
                            Ok(())
                        }
                    });
                assert!(result.unwrap_err().contains("Inkling 2 shard changed"));
            });
        }
    }

    #[test]
    fn inkling2_rejects_unsupported_quant_group_metadata() {
        let base = json!({
            "compute_dtype": "bfloat16",
            "output_dtype": "bfloat16",
            "weight_transform": "cast",
            "weight_block_shape": [],
            "required_activation_quantization": null,
        });
        assert_eq!(Format::from_group(&base), Some(Format::Bf16));
        for (key, value) in [
            ("fwd_output_dtype", json!(32)),
            ("weight_scale_format", json!("unknown")),
            ("weight_transform", json!("quantize")),
            ("weight_block_shape", json!([1, 32])),
            (
                "required_activation_quantization",
                json!({"format": "unknown"}),
            ),
        ] {
            let mut raw = base.clone();
            raw[key] = value;
            assert_eq!(Format::from_group(&raw), None, "{key}");
        }
    }

    #[test]
    fn inkling2_config_error_names_mismatched_field_and_values() {
        let raw: Value = serde_json::from_str(&format!(
            r#"{{
                "model_type": "inkling2_loop",
                "eos_token_id": {EOS_TOKEN_ID},
                "text_config": {{
                    "model_type": "inkling2_loop_text",
                    "torch_dtype": "bfloat16",
                    "hidden_size": 1024,
                    "num_hidden_layers": 24,
                    "model_max_length": 1048576,
                    "vocab_size": 201024,
                    "unpadded_vocab_size": 200058,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "q_bias": false,
                    "o_bias": false,
                    "d_rel": 16,
                    "rel_extent": 1024,
                    "rms_norm_eps": 1e-6,
                    "qk_l2_clip_threshold": 1.0,
                    "rel_l2_clip_threshold": 1.0,
                    "use_value_norm_no_gamma": true,
                    "log_scaling_n_floor": 1,
                    "log_scaling_alpha": 1.0,
                    "local_layer_ids": {LOCAL_LAYERS:?},
                    "sconv_kernel_size": 4,
                    "final_logit_softcapping": 30.0,
                    "swa_head_dim": 128,
                    "swa_num_attention_heads": 24,
                    "swa_num_key_value_heads": 8,
                    "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 6,
                    "attn_res_normalize_values": true,
                    "n_routed_experts": 128,
                    "num_experts_per_tok": 8,
                    "n_shared_experts": 0,
                    "intermediate_size": 1152,
                    "mlp_gate_softcap": 1.0,
                    "mlp_up_softcap": 1.0,
                    "route_scale": 1.0,
                    "use_gate_bias": true,
                    "loop_config": {{
                        "core_start": 6,
                        "core_end": 18,
                        "num_passes": 3,
                        "gate_rank": 64,
                        "is_varloop": false
                    }}
                }}
            }}"#
        ))
        .unwrap();
        let err = Inkling2Config::from_config(&raw).unwrap_err();
        assert!(err.contains("text_config.hidden_size"), "{err}");
        assert!(err.contains("1024"), "{err}");
        assert!(err.contains("2304"), "{err}");
    }
}
