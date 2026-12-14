use std::{env, ffi::OsStr, fs, io, path::Path};

use serde::Deserialize;

use crate::text::TextError;

pub(crate) const DECODE_ASYNC_INTERVAL: u32 = 8;

/// Schedule flag bit 8 (`glm_schedule::Decode::early_eval_flag`): submit after layers
/// 1, 2, 4 and 6, then every interval layers, so the GPU starts on layer 0 while the
/// host builds the rest of the step.
const DECODE_EARLY_EVAL: u32 = 1 << 8;

/// Layers between grouped decode submissions: `VESPERFORGE_GLM_DECODE_ASYNC_INTERVAL`
/// (a positive integer) or [`DECODE_ASYNC_INTERVAL`].
pub(crate) fn decode_async_interval() -> u32 {
    async_interval(env::var("VESPERFORGE_GLM_DECODE_ASYNC_INTERVAL").ok().as_deref())
}

fn async_interval(setting: Option<&str>) -> u32 {
    setting
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(DECODE_ASYNC_INTERVAL)
}

/// Front-loaded submission is on by default; `VESPERFORGE_GLM_DECODE_EARLY_EVAL=0` or an
/// explicit `VESPERFORGE_GLM_DECODE_ASYNC_INTERVAL` keeps the uniform interval.
fn early_eval_flag(early: Option<&OsStr>, interval: Option<&OsStr>) -> u32 {
    if interval.is_none() && switch(early, true) {
        DECODE_EARLY_EVAL
    } else {
        0
    }
}

#[cfg(test)]
#[test]
fn early_eval_defaults_on_unless_disabled_or_interval_pinned() {
    assert_eq!(early_eval_flag(None, None), DECODE_EARLY_EVAL);
    assert_eq!(early_eval_flag(Some(OsStr::new("1")), None), DECODE_EARLY_EVAL);
    assert_eq!(early_eval_flag(Some(OsStr::new("0")), None), 0);
    assert_eq!(early_eval_flag(None, Some(OsStr::new("8"))), 0);
    assert_eq!(early_eval_flag(Some(OsStr::new("1")), Some(OsStr::new("4"))), 0);
    assert_eq!(async_interval(None), DECODE_ASYNC_INTERVAL);
    assert_eq!(async_interval(Some("4")), 4);
    for bad in ["0", "-1", "x", ""] {
        assert_eq!(async_interval(Some(bad)), DECODE_ASYNC_INTERVAL);
    }
    // The early bit does not overlap the scheduling, MoE or G6 switches.
    assert_eq!(DECODE_EARLY_EVAL & (decode_schedule_flags(true, true, true) | 0xf8), 0);
}

fn decode_schedule_flags(defer_sparse: bool, group_layers: bool, verify: bool) -> u32 {
    u32::from(defer_sparse) | (u32::from(group_layers) << 1) | (u32::from(verify) << 2)
}

fn switch(setting: Option<&OsStr>, default: bool) -> bool {
    setting.map_or(default, |value| value == "1")
}

fn flag(name: &str, default: bool) -> bool {
    switch(env::var_os(name).as_deref(), default)
}

pub(crate) fn decode_schedule() -> u32 {
    decode_schedule_flags(
        flag("VESPERFORGE_GLM_DECODE_DEFER_SPARSE", true),
        flag("VESPERFORGE_GLM_DECODE_ASYNC_LAYERS", true),
        flag("VESPERFORGE_GLM_DECODE_VERIFY_CACHE", false),
    ) | (u32::from(flag("VESPERFORGE_GLM_DECODE_FUSED_MOE", true)) << 3)
        | (u32::from(flag("VESPERFORGE_GLM_DECODE_VERIFY_MOE", false)) << 4)
        | g6_flags(
            flag("VESPERFORGE_GLM_DECODE_FUSED_HC", true),
            flag("VESPERFORGE_GLM_DECODE_FUSED_KDA", true),
            flag("VESPERFORGE_GLM_DECODE_VERIFY_G6", false),
        )
        | early_eval_flag(
            env::var_os("VESPERFORGE_GLM_DECODE_EARLY_EVAL").as_deref(),
            env::var_os("VESPERFORGE_GLM_DECODE_ASYNC_INTERVAL").as_deref(),
        )
}

fn g6_flags(hc: bool, kda: bool, verify: bool) -> u32 {
    (u32::from(hc) << 5) | (u32::from(kda) << 6) | (u32::from(verify) << 7)
}

#[cfg(test)]
#[test]
fn g6_routes_do_not_toggle_scheduling_or_moe() {
    assert_eq!(g6_flags(false, false, false), 0);
    assert_eq!(g6_flags(true, false, false), 32);
    assert_eq!(g6_flags(false, true, false), 64);
    assert_eq!(g6_flags(true, true, true), 224);
}

pub(crate) fn sort_prefill(width: usize) -> bool {
    flag("VESPERFORGE_GLM_PREFILL_SORT_MOE", width >= 1024)
}

pub(crate) fn own_conv_tail(width: usize) -> bool {
    width > 256 || env::var_os("VESPERFORGE_GLM_PREFILL_OWN_CONV_TAIL").is_some_and(|v| v == "1")
}

pub(crate) fn indexed_prefill(width: usize) -> bool {
    (width == 1024 || width == 2048)
        && flag(
            "VESPERFORGE_GLM_PREFILL_INDEXED_NAX",
            long_indexed_prefill(),
        )
}

pub(crate) fn long_indexed_prefill() -> bool {
    flag("VESPERFORGE_GLM_PREFILL_INDEXED_NAX_LONG", false)
}

pub(crate) fn kda_prefill_prework(width: usize) -> bool {
    (width == 1024 || width == 2048) && flag("VESPERFORGE_GLM_KDA_PREFILL_PREWORK", true)
}

pub(crate) fn pair_prefill_layers(width: usize) -> bool {
    width >= 1024 && flag("VESPERFORGE_GLM_PREFILL_LAYER_PAIRS", true)
}

pub(crate) fn sparse_prefill_tiles(width: usize) -> i32 {
    let setting = env::var("VESPERFORGE_GLM_PREFILL_SPARSE_TILES").ok();
    sparse_tile_group(width, setting.as_deref())
}

fn sparse_tile_group(width: usize, setting: Option<&str>) -> i32 {
    match (width, setting) {
        (1024 | 2048, Some("2")) => 2,
        (1024 | 2048, None | Some("4")) => 4,
        _ => 1,
    }
}

#[cfg(test)]
#[test]
fn sparse_tile_group_requires_screened_width_and_bound() {
    for width in [1024, 2048] {
        assert_eq!(sparse_tile_group(width, Some("2")), 2);
        assert_eq!(sparse_tile_group(width, Some("4")), 4);
        assert_eq!(sparse_tile_group(width, None), 4);
        assert!(sort_prefill(width));
        assert!(kda_prefill_prework(width));
        assert!(pair_prefill_layers(width));
    }
    assert!(!long_indexed_prefill());
    assert_eq!(sparse_tile_group(256, Some("4")), 1);
    assert!(!kda_prefill_prework(256));
    assert!(!pair_prefill_layers(256));
    for setting in [Some("0"), Some("1"), Some("8"), Some("bad")] {
        assert_eq!(sparse_tile_group(1024, setting), 1);
    }
}

pub(crate) fn verify_conv_tail() -> bool {
    env::var_os("VESPERFORGE_GLM_PREFILL_VERIFY_CONV_TAIL").is_some_and(|v| v == "1")
}

pub(crate) fn prefill_width(setting: Option<&str>) -> usize {
    match setting {
        None | Some("1024") => 1024,
        Some("2048") => 2048,
        _ => 256,
    }
}

#[cfg(test)]
#[test]
fn prefill_width_accepts_only_screened_geometry() {
    assert_eq!(prefill_width(None), 1024);
    assert_eq!(prefill_width(Some("256")), 256);
    assert_eq!(prefill_width(Some("bad")), 256);
    assert_eq!(prefill_width(Some("1024")), 1024);
    assert_eq!(prefill_width(Some("2048")), 2048);
}

#[cfg(test)]
#[test]
fn decode_schedule_switches_are_independent() {
    assert_eq!(decode_schedule_flags(false, false, false), 0);
    assert_eq!(decode_schedule_flags(true, false, false), 1);
    assert_eq!(decode_schedule_flags(false, true, false), 2);
    assert_eq!(decode_schedule_flags(true, true, true), 7);
}

#[cfg(test)]
#[test]
fn release_switches_keep_explicit_values() {
    assert!(switch(None, true));
    assert!(!switch(None, false));
    assert!(!switch(Some(OsStr::new("0")), true));
    assert!(switch(Some(OsStr::new("1")), false));
}

#[derive(Deserialize)]
pub(crate) struct Config {
    pub text_config: Geometry,
}

#[derive(Deserialize)]
pub(crate) struct Geometry {
    model_type: String,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    first_k_dense_replace: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    index_kpool: usize,
    index_kpool_always_select_tail: bool,
    index_kpool_compress: bool,
    n_group: usize,
    norm_topk_prob: bool,
    mla_use_nope: bool,
    mhc: bool,
    tie_word_embeddings: bool,
    routed_scaling_factor: f64,
    rms_norm_eps: f64,
    hc_eps: f64,
    swiglu_limit: f64,
    layer_types: Vec<String>,
    mlp_layer_types: Vec<String>,
    indexer_types: Vec<String>,
    linear_attn_config: Linear,
}

#[derive(Deserialize)]
struct Linear {
    num_heads: usize,
    head_dim: usize,
    short_conv_kernel_size: usize,
    gate_lower_bound: f64,
}

impl Geometry {
    pub(crate) fn check(&self) -> Result<(), TextError> {
        self.check_geometry(false)
    }

    pub(crate) fn check_gguf(&self) -> Result<(), TextError> {
        self.check_geometry(true)
    }

    fn check_geometry(&self, gguf: bool) -> Result<(), TextError> {
        let linear = &self.linear_attn_config;
        let geometry = [
            (self.vocab_size, 154880),
            (self.hidden_size, 4096),
            (self.num_hidden_layers, 45),
            (self.num_attention_heads, 64),
            (self.n_routed_experts, 288),
            (self.n_shared_experts, 1),
            (self.num_experts_per_tok, 8),
            (self.hc_mult, 4),
            (self.hc_sinkhorn_iters, 20),
            (self.first_k_dense_replace, 3),
            (self.q_lora_rank, 1536),
            (self.kv_lora_rank, 512),
            (self.qk_nope_head_dim, 256),
            (self.qk_rope_head_dim, 0),
            (self.v_head_dim, 256),
            (self.index_n_heads, 32),
            (self.index_head_dim, 128),
            (self.index_topk, 2048),
            (self.index_kpool, 4),
            (self.n_group, 1),
            (linear.num_heads, 64),
            (linear.head_dim, 128),
            (linear.short_conv_kernel_size, 4),
        ];
        let layer_types = (0..45).all(|layer| {
            let attention = if layer % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            };
            let mlp = if layer < 3 { "dense" } else { "sparse" };
            self.layer_types
                .get(layer)
                .is_some_and(|kind| kind == attention)
                && self
                    .mlp_layer_types
                    .get(layer)
                    .is_some_and(|kind| kind == mlp)
                && self
                    .indexer_types
                    .get(layer)
                    .is_some_and(|kind| kind == "full")
        });
        if self.model_type != "glm5_next_text"
            || geometry.iter().any(|(got, want)| got != want)
            || !layer_types
            || !self.index_kpool_always_select_tail
            || !self.index_kpool_compress
            || !self.norm_topk_prob
            || !self.mla_use_nope
            || !self.mhc
            || (!gguf && self.tie_word_embeddings)
            || self.routed_scaling_factor != 2.5
            || self.rms_norm_eps != 1e-5
            || self.hc_eps != 1e-6
            || self.swiglu_limit != 10.0
            || linear.gate_lower_bound != -5.0
            || self.max_position_embeddings == 0
        {
            return Err(TextError::other(
                "unsupported GLM-5.3-Flash checkpoint geometry".into(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn text_tensor(name: &str) -> bool {
    text_tensor_with_mtp(name, false)
}

/// The prefixes of the NextN layer: the canonical one and the two aliases oMLX recognizes.
pub(crate) const NEXTN_PREFIXES: [&str; 3] =
    ["model.language_model.layers.45.", "language_model.model.layers.45.", "model.layers.45."];

pub(crate) fn text_tensor_with_mtp(name: &str, include_mtp: bool) -> bool {
    if include_mtp && NEXTN_PREFIXES.iter().any(|&prefix| name.starts_with(prefix)) {
        return true;
    }
    if let Some(tensor) = name.strip_prefix("model.language_model.layers.") {
        return tensor
            .split_once('.')
            .and_then(|(i, _)| i.parse::<usize>().ok())
            .is_some_and(|i| i < 45);
    }
    name.starts_with("model.language_model.embed_tokens")
        || name.starts_with("model.language_model.norm.")
        || name == "lm_head"
        || name.starts_with("lm_head.")
}

/// Match the GLM chat configured EOS IDs so a speculative pair cannot cross EOS.
pub(crate) fn mtp_eos(
    path: &Path,
    config: &serde_json::Value,
    vocab_size: usize,
) -> Result<Vec<u32>, TextError> {
    let read = |name: &str| -> Result<serde_json::Value, TextError> {
        let file = path.join(name);
        let error = |e: &dyn std::fmt::Display| TextError::other(format!("{}: {e}", file.display()));
        match fs::read(&file) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| error(&e)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(serde_json::Value::Null),
            Err(e) => Err(error(&e)),
        }
    };

    let generation = read("generation_config.json")?;
    let mut eos: Vec<u32> = Vec::new();
    for config in [&generation, config, &config["text_config"]] {
        let value = &config["eos_token_id"];
        if !value.is_null() {
            let ids = if value.is_array() {
                serde_json::from_value(value.clone())
            } else {
                serde_json::from_value(value.clone()).map(|id| vec![id])
            };
            eos = ids.map_err(|e| TextError::other(format!("invalid GLM eos_token_id: {e}")))?;
            if !eos.is_empty() {
                break;
            }
        }
    }
    if eos.is_empty() {
        let tokenizer_config = read("tokenizer_config.json")?;
        let token = &tokenizer_config["eos_token"];
        let token = token
            .as_str()
            .or_else(|| token["content"].as_str())
            .ok_or_else(|| TextError::other("GLM NextN requires a checkpoint EOS token".into()))?;
        let tokenizer = tokenizers::Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| TextError::other(format!("load tokenizer for GLM EOS: {e}")))?;
        eos.push(
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| TextError::other("GLM EOS token is missing from the vocabulary".into()))?,
        );
    }
    if eos.iter().any(|id| *id as usize >= vocab_size) {
        return Err(TextError::other("GLM EOS ID exceeds checkpoint vocabulary".into()));
    }
    Ok(eos)
}

#[cfg(test)]
#[test]
fn nextn_weights_require_explicit_opt_in() {
    assert!(text_tensor(
        "model.language_model.layers.44.input_layernorm.weight"
    ));
    for prefix in ["model.language_model", "language_model.model", "model"] {
        let nextn = format!("{prefix}.layers.45.eh_proj");
        assert!(!text_tensor(&nextn));
        assert!(text_tensor_with_mtp(&nextn, true));
        assert!(!text_tensor_with_mtp(
            &format!("{prefix}.layers.46.eh_proj"),
            true
        ));
    }
}

#[cfg(test)]
#[test]
fn geometry_accepts_contexts_beyond_one_meg() {
    let make = |context: usize| Geometry {
        model_type: "glm5_next_text".into(),
        vocab_size: 154_880,
        max_position_embeddings: context,
        hidden_size: 4096,
        num_hidden_layers: 45,
        num_attention_heads: 64,
        n_routed_experts: 288,
        n_shared_experts: 1,
        num_experts_per_tok: 8,
        hc_mult: 4,
        hc_sinkhorn_iters: 20,
        first_k_dense_replace: 3,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 256,
        qk_rope_head_dim: 0,
        v_head_dim: 256,
        index_n_heads: 32,
        index_head_dim: 128,
        index_topk: 2048,
        index_kpool: 4,
        index_kpool_always_select_tail: true,
        index_kpool_compress: true,
        n_group: 1,
        norm_topk_prob: true,
        mla_use_nope: true,
        mhc: true,
        tie_word_embeddings: false,
        routed_scaling_factor: 2.5,
        rms_norm_eps: 1e-5,
        hc_eps: 1e-6,
        swiglu_limit: 10.0,
        layer_types: (0..45)
            .map(|i| if i % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }.into())
            .collect(),
        mlp_layer_types: (0..45)
            .map(|i| if i < 3 { "dense" } else { "sparse" }.into())
            .collect(),
        indexer_types: vec!["full".into(); 45],
        linear_attn_config: Linear {
            num_heads: 64,
            head_dim: 128,
            short_conv_kernel_size: 4,
            gate_lower_bound: -5.0,
        },
    };
    assert!(make(0).check().is_err());
    for context in [1_048_576, 2_097_152, 4_194_304] {
        make(context).check().expect("positive context allowed");
        make(context).check_gguf().expect("positive GGUF context allowed");
    }
}
