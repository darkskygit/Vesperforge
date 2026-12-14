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

/// The prefixes of the NextN layer: the canonical layer, the two layer aliases oMLX recognizes
/// and the `mtp.0` roots of the mlx-vlm layout.
pub(crate) const NEXTN_PREFIXES: [&str; 7] = [
    "model.language_model.layers.45.",
    "language_model.model.layers.45.",
    "model.layers.45.",
    "language_model.mtp.0.",
    "model.language_model.mtp.0.",
    "model.mtp.0.",
    "mtp.0.",
];

const TRUNK: &str = "model.language_model.";
const NEXTN: &str = "model.language_model.layers.45.";

/// The model name of a GLM text tensor. The model reads the canonical layout
/// (`model.language_model.*`, `lm_head*`, NextN as layer 45). mlx-vlm checkpoints store the
/// trunk under `language_model.model.*` and `language_model.lm_head*`, NextN under
/// `language_model.mtp.0.*` (its block as `block.*`, its final norm as `norm`), the hyper
/// connections as `attn_hc.*` and `ffn_hc.*`, the KDA forget gate under `forget_gate.*` and
/// the joined KDA convolution as `qkv_conv.conv.*`. `None` marks a name outside the text model
/// (vision tensors) or a text name this layout does not know.
pub(crate) fn model_name(name: &str) -> Option<String> {
    if name == "lm_head" || name.starts_with("lm_head.") {
        return Some(name.to_owned());
    }
    if let Some(rest) = name.strip_prefix("language_model.lm_head")
        && (rest.is_empty() || rest.starts_with('.'))
    {
        return Some(format!("lm_head{rest}"));
    }
    for root in ["language_model.mtp.0.", "model.language_model.mtp.0.", "model.mtp.0.", "mtp.0."] {
        if let Some(rest) = name.strip_prefix(root) {
            let tail = if let Some(block) = rest.strip_prefix("block.") {
                block.to_owned()
            } else if rest == "norm" || rest.starts_with("norm.") {
                format!("shared_head.{rest}")
            } else if ["eh_proj", "enorm", "hnorm", "shared_head.norm"]
                .iter()
                .any(|part| rest == *part || rest.starts_with(&format!("{part}.")))
            {
                rest.to_owned()
            } else {
                return None;
            };
            return Some(layer_tensor(&format!("{NEXTN}{tail}")));
        }
    }
    let canonical = if let Some(rest) = name.strip_prefix("language_model.model.") {
        format!("{TRUNK}{rest}")
    } else if name.starts_with(TRUNK) {
        name.to_owned()
    } else if let Some(rest) = name.strip_prefix("model.layers.45.") {
        format!("{NEXTN}{rest}")
    } else {
        return None;
    };
    Some(layer_tensor(&canonical))
}

/// Rename the mlx-vlm parts of a canonical layer tensor name.
fn layer_tensor(name: &str) -> String {
    let Some(layer) = name.strip_prefix("model.language_model.layers.") else {
        return name.to_owned();
    };
    let Some((index, sub)) = layer.split_once('.') else {
        return name.to_owned();
    };
    let sub = if let Some(rest) = sub.strip_prefix("attn_hc.") {
        format!("hc_attn_{rest}")
    } else if let Some(rest) = sub.strip_prefix("ffn_hc.") {
        format!("hc_ffn_{rest}")
    } else if let Some(rest) = sub.strip_prefix("self_attn.forget_gate.") {
        format!("self_attn.{rest}")
    } else if let Some(rest) = sub.strip_prefix("self_attn.qkv_conv.conv.") {
        format!("self_attn.conv1d.{rest}")
    } else {
        sub.to_owned()
    };
    format!("model.language_model.layers.{index}.{sub}")
}

/// Whether `name` stores a tensor of the text model or its optional speculative layer, as
/// opposed to the vision tower.
fn text_root(name: &str) -> bool {
    !(name.starts_with("vision_model.") || name.starts_with("vision_tower.") || name.starts_with("model.visual."))
        && (name.starts_with("language_model.") || name.starts_with("model.") || name.starts_with("lm_head")
            || name.starts_with("mtp."))
}

/// Whether the canonical `name` is a tensor of the trunk, or of the NextN layer with `include_mtp`.
fn canonical_text_tensor(name: &str, include_mtp: bool) -> bool {
    if let Some(tensor) = name.strip_prefix("model.language_model.layers.") {
        return tensor
            .split_once('.')
            .and_then(|(i, _)| i.parse::<usize>().ok())
            .is_some_and(|i| i < 45 || (include_mtp && i == 45));
    }
    name.starts_with("model.language_model.embed_tokens")
        || name.starts_with("model.language_model.norm.")
        || name == "lm_head"
        || name.starts_with("lm_head.")
}

pub(crate) fn text_tensor_with_mtp(name: &str, include_mtp: bool) -> bool {
    model_name(name).is_some_and(|canonical| canonical_text_tensor(&canonical, include_mtp))
}

/// Check every tensor name of a GLM checkpoint before it loads. A text tensor must map to a
/// model name (see [`model_name`]), and no two stored tensors may map to the same name, so
/// that no text tensor is dropped or replaced unseen. `key` gives the name a stored tensor
/// loads under before the layout rename (rotated groups lose their `oqh_` prefix).
pub(crate) fn check_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
    key: impl Fn(&str) -> String,
) -> Result<(), String> {
    let mut seen = std::collections::BTreeMap::new();
    for name in names {
        if !text_root(name) {
            continue;
        }
        let Some(canonical) = model_name(&key(name)) else {
            return Err(format!("{name} is not a GLM-5.3-Flash text tensor"));
        };
        let layer = canonical
            .strip_prefix("model.language_model.layers.")
            .and_then(|rest| rest.split_once('.'))
            .map(|(index, _)| index.parse::<usize>().ok().filter(|i| *i <= 45));
        if layer == Some(None) {
            return Err(format!("{name} is not a GLM-5.3-Flash text tensor"));
        }
        if let Some(other) = seen.insert(canonical.clone(), name) {
            return Err(format!("{other} and {name} both load as {canonical}"));
        }
    }
    Ok(())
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
    for root in ["language_model.mtp.0", "model.language_model.mtp.0", "model.mtp.0", "mtp.0"] {
        for tail in ["block.mlp.gate.weight", "eh_proj.weight", "enorm.weight", "hnorm.weight", "norm.weight"] {
            let name = format!("{root}.{tail}");
            assert!(!text_tensor(&name), "{name}");
            assert!(text_tensor_with_mtp(&name, true), "{name}");
        }
    }
}

#[cfg(test)]
#[test]
fn model_name_maps_the_mlx_vlm_layout() {
    let cases = [
        ("language_model.lm_head.weight", "lm_head.weight"),
        ("language_model.lm_head", "lm_head"),
        ("lm_head.scales", "lm_head.scales"),
        ("language_model.model.embed_tokens.biases", "model.language_model.embed_tokens.biases"),
        ("language_model.model.norm.weight", "model.language_model.norm.weight"),
        ("language_model.model.layers.0.attn_hc.fn", "model.language_model.layers.0.hc_attn_fn"),
        ("language_model.model.layers.7.attn_hc.base", "model.language_model.layers.7.hc_attn_base"),
        ("language_model.model.layers.7.ffn_hc.scale", "model.language_model.layers.7.hc_ffn_scale"),
        ("language_model.model.layers.1.self_attn.forget_gate.A_log", "model.language_model.layers.1.self_attn.A_log"),
        ("language_model.model.layers.1.self_attn.forget_gate.f_a_proj.scales",
         "model.language_model.layers.1.self_attn.f_a_proj.scales"),
        ("language_model.model.layers.1.self_attn.qkv_conv.conv.weight",
         "model.language_model.layers.1.self_attn.conv1d.weight"),
        ("language_model.model.layers.1.self_attn.conv1d.weight", "model.language_model.layers.1.self_attn.conv1d.weight"),
        ("language_model.model.layers.3.self_attn.embed_q.weight", "model.language_model.layers.3.self_attn.embed_q.weight"),
        ("language_model.model.layers.3.mlp.switch_mlp.gate_proj.oqh_signs",
         "model.language_model.layers.3.mlp.switch_mlp.gate_proj.oqh_signs"),
        ("language_model.mtp.0.block.self_attn.unembed_out.weight",
         "model.language_model.layers.45.self_attn.unembed_out.weight"),
        ("language_model.mtp.0.block.mlp.switch_mlp.down_proj.weight",
         "model.language_model.layers.45.mlp.switch_mlp.down_proj.weight"),
        ("language_model.mtp.0.norm.weight", "model.language_model.layers.45.shared_head.norm.weight"),
        ("mtp.0.shared_head.norm.weight", "model.language_model.layers.45.shared_head.norm.weight"),
        ("model.mtp.0.eh_proj.scales", "model.language_model.layers.45.eh_proj.scales"),
        ("language_model.mtp.0.enorm.weight", "model.language_model.layers.45.enorm.weight"),
        ("model.layers.45.hnorm.weight", "model.language_model.layers.45.hnorm.weight"),
        ("language_model.model.layers.45.eh_proj.weight", "model.language_model.layers.45.eh_proj.weight"),
    ];
    for (name, expected) in cases {
        assert_eq!(model_name(name).as_deref(), Some(expected), "{name}");
        // Canonical names map to themselves.
        assert_eq!(model_name(expected).as_deref(), Some(expected), "{expected}");
    }
    for name in ["vision_model.blocks.0.attn.qkv.weight", "vision_tower.merger.proj.weight", "model.visual.x",
                 "language_model.mtp.0.unknown.weight", "language_model.foo", "model.norm.weight",
                 "model.layers.3.mlp.gate.weight", "mtp.1.eh_proj.weight"] {
        assert_eq!(model_name(name), None, "{name}");
    }
}

#[cfg(test)]
#[test]
fn check_names_refuses_unknown_text_tensors_and_collisions() {
    let plain = |name: &str| name.to_owned();
    let names = [
        "language_model.model.layers.0.attn_hc.fn",
        "language_model.mtp.0.norm.weight",
        "vision_model.blocks.0.attn.qkv.weight",
        "vision_tower.blocks.0.attn.qkv.weight",
        "model.visual.blocks.0.attn.qkv.weight",
    ];
    check_names(names, plain).unwrap();
    for unknown in ["language_model.foo.weight", "model.norm.weight", "mtp.0.unknown.weight",
                    "language_model.model.layers.46.mlp.gate.weight", "lm_headless.weight"] {
        let err = check_names([unknown], plain).unwrap_err();
        assert!(err.contains(unknown), "{err}");
    }
    for pair in [
        ["language_model.model.layers.0.attn_hc.fn", "model.language_model.layers.0.hc_attn_fn"],
        ["language_model.mtp.0.norm.weight", "model.language_model.layers.45.shared_head.norm.weight"],
        ["language_model.model.layers.1.self_attn.forget_gate.A_log", "language_model.model.layers.1.self_attn.A_log"],
        ["language_model.lm_head.weight", "lm_head.weight"],
    ] {
        assert!(check_names(pair, plain).unwrap_err().contains("both load as"), "{pair:?}");
    }
    // Rotated groups collide with plain groups of the same projection.
    let gate = "language_model.model.layers.3.mlp.switch_mlp.gate_proj";
    let rotated = |name: &str| crate::oqh::model_name(name).unwrap_or_else(|| name.to_owned());
    let pair = [format!("{gate}.oqh_scales"), format!("{gate}.scales")];
    assert!(check_names(pair.iter().map(String::as_str), rotated).is_err());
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
