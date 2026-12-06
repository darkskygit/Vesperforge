//! Checkpoint quantization settings from `config.json`.
//!
//! MLX checkpoints describe packed tensors under `"quantization"`. Hugging Face checkpoints
//! describe them under `"quantization_config"` with a `"quant_method"`. Both become one
//! [`Quantization`]. Formats that MLX runs as stored (`affine`, `mxfp4`, `nvfp4`, `mxfp8`)
//! load directly. Formats that it cannot run (`fp8`, `awq`, `gptq`) name a [`Source`] that
//! `quant_convert` turns into MLX tensors while the model loads.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// Packed weight encoding. The codes match `vf::QuantMode` in `native/text_weights.hpp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Affine,
    Mxfp4,
    Nvfp4,
    Mxfp8,
}

impl Mode {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "affine" => Some(Self::Affine),
            "mxfp4" => Some(Self::Mxfp4),
            "nvfp4" => Some(Self::Nvfp4),
            "mxfp8" => Some(Self::Mxfp8),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Affine => "affine",
            Self::Mxfp4 => "mxfp4",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
        }
    }

    pub(crate) fn code(self) -> i32 {
        match self {
            Self::Affine => 0,
            Self::Mxfp4 => 1,
            Self::Nvfp4 => 2,
            Self::Mxfp8 => 3,
        }
    }

    /// The fixed `(group_size, bits)` of a microscaling float mode.
    fn fixed(self) -> Option<(i32, i32)> {
        match self {
            Self::Affine => None,
            Self::Mxfp4 => Some((32, 4)),
            Self::Nvfp4 => Some((16, 4)),
            Self::Mxfp8 => Some((32, 8)),
        }
    }
}

/// One packed projection layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub group_size: i32,
    pub bits: i32,
    pub mode: Mode,
}

impl QuantSpec {
    pub const fn affine(group_size: i32, bits: i32) -> Self {
        Self { group_size, bits, mode: Mode::Affine }
    }

    /// Check that MLX has kernels for this layout.
    pub fn validate(&self) -> Result<(), String> {
        let valid = match self.mode.fixed() {
            None => {
                matches!(self.group_size, 32 | 64 | 128) && matches!(self.bits, 2 | 3 | 4 | 5 | 6 | 8)
            }
            Some(fixed) => (self.group_size, self.bits) == fixed,
        };
        if valid {
            Ok(())
        } else {
            Err(format!(
                "unsupported MLX quantization {}/{}/{}",
                self.mode.as_str(),
                self.bits,
                self.group_size
            ))
        }
    }
}

/// How the checkpoint stores packed tensors on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// MLX layout. Every tensor loads as stored.
    Mlx,
    /// `F8_E4M3` weights with `weight_scale_inv` or `weight_scale` (block, channel or tensor).
    /// `block` is `weight_block_size` when the checkpoint names one.
    Fp8 { block: Option<[i32; 2]> },
    /// AutoAWQ `qweight`, `qzeros` and `scales` in GEMM or GEMV layout.
    Awq { bits: i32, group_size: i32, gemv: bool },
    /// AutoGPTQ or GPTQModel `qweight`, `qzeros`, `scales` and optional `g_idx`.
    Gptq { bits: i32, group_size: i32, v2: bool },
    /// Hugging Face `U8` packed `mxfp4` or `nvfp4` weights that MLX reads as `U32` words.
    PackedFp4(Mode),
}

impl Source {
    /// Whether the loader must convert tensors before MLX can run them.
    pub fn needs_conversion(&self) -> bool {
        !matches!(self, Self::Mlx)
    }
}

/// Quantization settings of one checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantization {
    /// Layout of packed tensors without an override. `None` when the checkpoint is not packed.
    pub defaults: Option<QuantSpec>,
    /// Per-prefix layouts. `None` marks a module that stays unquantized.
    pub overrides: BTreeMap<String, Option<QuantSpec>>,
    pub source: Source,
    /// Hugging Face modules that the quantizer left in floating point.
    pub keep_float: Vec<String>,
}

impl Default for Quantization {
    fn default() -> Self {
        Self {
            defaults: None,
            overrides: BTreeMap::new(),
            source: Source::Mlx,
            keep_float: Vec::new(),
        }
    }
}

impl Quantization {
    /// Read `"quantization"` (MLX) or else `"quantization_config"` (Hugging Face or MLX).
    pub fn from_config(raw: &Value) -> Result<Self, String> {
        if let Some(mlx) = raw.get("quantization") {
            return Self::mlx(mlx);
        }
        match raw.get("quantization_config") {
            None | Some(Value::Null) => Ok(Self::default()),
            Some(hf) if hf.get("quant_method").is_some() => Self::hugging_face(hf),
            Some(mlx) => Self::mlx(mlx),
        }
    }

    fn mlx(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or("\"quantization\" must be an object")?;
        let mode = match object.get("mode") {
            None => Mode::Affine,
            Some(mode) => mode
                .as_str()
                .and_then(Mode::parse)
                .ok_or_else(|| format!("unsupported MLX quantization mode {mode}"))?,
        };
        let defaults = spec(object, mode, "quantization")?;
        let mut overrides = BTreeMap::new();
        for (prefix, entry) in object {
            if matches!(prefix.as_str(), "group_size" | "bits" | "mode") {
                continue;
            }
            let entry = match entry {
                Value::Bool(false) => None,
                Value::Bool(true) => Some(defaults),
                Value::Object(fields) => Some(spec(fields, mode, prefix)?),
                other => return Err(format!("invalid quantization entry {prefix}: {other}")),
            };
            overrides.insert(prefix.clone(), entry);
        }
        Ok(Self {
            defaults: Some(defaults),
            overrides,
            source: Source::Mlx,
            keep_float: Vec::new(),
        })
    }

    fn hugging_face(value: &Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or("\"quantization_config\" must be an object")?;
        let method = object
            .get("quant_method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        let keep_float = ["modules_to_not_convert", "ignore"]
            .iter()
            .filter_map(|key| object.get(*key)?.as_array())
            .flatten()
            .filter_map(|name| name.as_str().map(str::to_owned))
            .collect();
        let int = |keys: &[&str], default: Option<i64>| {
            keys.iter()
                .find_map(|key| object.get(*key)?.as_i64())
                .or(default)
                .and_then(|value| i32::try_from(value).ok())
                .ok_or_else(|| format!("{method} quantization needs {}", keys[0]))
        };
        let (defaults, source) = match method.as_str() {
            "fp8" | "fbgemm_fp8" => {
                let block = match object.get("weight_block_size") {
                    None | Some(Value::Null) => None,
                    Some(size) => {
                        let size = size
                            .as_array()
                            .filter(|size| size.len() == 2)
                            .and_then(|size| {
                                let n = i32::try_from(size[0].as_i64()?).ok()?;
                                let k = i32::try_from(size[1].as_i64()?).ok()?;
                                (n > 0 && k > 0).then_some([n, k])
                            })
                            .ok_or("invalid FP8 weight_block_size")?;
                        Some(size)
                    }
                };
                (None, Source::Fp8 { block })
            }
            "awq" => {
                let bits = int(&["bits", "w_bit"], None)?;
                let group_size = int(&["group_size", "q_group_size"], None)?;
                if object.get("zero_point").and_then(Value::as_bool) == Some(false) {
                    return Err("AWQ without zero points is not supported".into());
                }
                let version = object
                    .get("version")
                    .and_then(Value::as_str)
                    .unwrap_or("gemm")
                    .to_ascii_lowercase();
                if !matches!(version.as_str(), "gemm" | "gemv") || bits != 4 {
                    return Err(format!("unsupported AWQ layout {version} with {bits} bits"));
                }
                let gemv = version == "gemv";
                (Some(QuantSpec::affine(group_size, bits)), Source::Awq { bits, group_size, gemv })
            }
            "gptq" | "gptq_marlin" => {
                let bits = int(&["bits"], None)?;
                let group_size = int(&["group_size"], None)?;
                let format = object
                    .get("checkpoint_format")
                    .and_then(Value::as_str)
                    .unwrap_or("gptq");
                let v2 = format == "gptq_v2";
                if !matches!(bits, 2 | 4 | 8) {
                    return Err(format!("unsupported GPTQ width {bits}"));
                }
                (Some(QuantSpec::affine(group_size, bits)), Source::Gptq { bits, group_size, v2 })
            }
            "mxfp4" => {
                let spec = QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 };
                (Some(spec), Source::PackedFp4(Mode::Mxfp4))
            }
            "modelopt" => {
                let algo = object
                    .get("quant_algo")
                    .or_else(|| object.get("quantization")?.get("quant_algo"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                match algo {
                    "NVFP4" => {
                        let spec = QuantSpec { group_size: 16, bits: 4, mode: Mode::Nvfp4 };
                        (Some(spec), Source::PackedFp4(Mode::Nvfp4))
                    }
                    "FP8" => (None, Source::Fp8 { block: None }),
                    other => return Err(format!("unsupported modelopt algorithm {other:?}")),
                }
            }
            "compressed-tensors" => {
                match object.get("format").and_then(Value::as_str).unwrap_or_default() {
                    "nvfp4-pack-quantized" => {
                        let spec = QuantSpec { group_size: 16, bits: 4, mode: Mode::Nvfp4 };
                        (Some(spec), Source::PackedFp4(Mode::Nvfp4))
                    }
                    "mxfp4-pack-quantized" => {
                        let spec = QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 };
                        (Some(spec), Source::PackedFp4(Mode::Mxfp4))
                    }
                    "float-quantized" => (None, Source::Fp8 { block: None }),
                    other => return Err(format!("unsupported compressed-tensors format {other:?}")),
                }
            }
            other => return Err(format!("unsupported quantization method {other:?}")),
        };
        if let Some(defaults) = &defaults {
            defaults.validate()?;
        }
        Ok(Self { defaults, overrides: BTreeMap::new(), source, keep_float })
    }

    /// Layout of the packed tensor `prefix`: the exact override, else the override of the
    /// longest dotted ancestor, else the defaults.
    pub fn resolve(&self, prefix: &str) -> Option<QuantSpec> {
        let mut name = prefix;
        loop {
            if let Some(entry) = self.overrides.get(name) {
                return *entry;
            }
            match name.rfind('.') {
                Some(dot) => name = &name[..dot],
                None => return self.defaults,
            }
        }
    }

    /// Whether a Hugging Face quantizer left `prefix` in floating point.
    pub fn keeps_float(&self, prefix: &str) -> bool {
        self.keep_float.iter().any(|module| {
            prefix == module
                || prefix.strip_prefix(module.as_str()).is_some_and(|rest| rest.starts_with('.'))
                || prefix.ends_with(&format!(".{module}"))
                || prefix.contains(&format!(".{module}."))
        })
    }

    /// The defaults the native model starts from. Unpacked checkpoints keep the
    /// historical `64/4` so that every packed override still names its own layout.
    pub fn native_defaults(&self) -> QuantSpec {
        self.defaults.unwrap_or(QuantSpec::affine(64, 4))
    }

    /// Resolve the layout of every packed tensor the model loads, given the names of its
    /// tensors (only `.scales` names count). Routed experts stored per expert (`experts.<e>.<proj>`) also resolve their stacked
    /// `switch_mlp.<proj>` name, so the bank keeps the layout of its first expert.
    pub fn packed_layouts<'a>(
        &self,
        scales: impl IntoIterator<Item = &'a str>,
    ) -> Result<BTreeMap<String, QuantSpec>, String> {
        let mut layouts = BTreeMap::new();
        for name in scales {
            let Some(prefix) = name.strip_suffix(".scales") else {
                continue;
            };
            let spec = self
                .resolve(prefix)
                .ok_or_else(|| format!("{prefix} is packed but its quantization entry is false"))?;
            spec.validate().map_err(|err| format!("{prefix}: {err}"))?;
            layouts.insert(prefix.to_owned(), spec);
        }
        with_expert_banks(layouts)
    }
}

/// Add the stacked `switch_mlp.<proj>` name of every per-expert projection. All experts
/// of one bank must share a layout, because MLX stacks them into one tensor.
pub fn with_expert_banks(
    mut layouts: BTreeMap<String, QuantSpec>,
) -> Result<BTreeMap<String, QuantSpec>, String> {
    let mut banks: BTreeMap<String, QuantSpec> = BTreeMap::new();
    for (prefix, spec) in &layouts {
        if let Some(bank) = expert_bank(prefix) {
            match banks.get(&bank) {
                Some(first) if first != spec => {
                    return Err(format!("experts of {bank} use different quantization"));
                }
                Some(_) => {}
                None => {
                    banks.insert(bank, *spec);
                }
            }
        }
        for bank in fused_expert_banks(prefix) {
            banks.entry(bank).or_insert(*spec);
        }
    }
    for (bank, spec) in banks {
        layouts.entry(bank).or_insert(spec);
    }
    Ok(layouts)
}

fn spec(fields: &Map<String, Value>, mode: Mode, name: &str) -> Result<QuantSpec, String> {
    let mode = match fields.get("mode").and_then(Value::as_str) {
        Some(mode) => Mode::parse(mode).ok_or_else(|| format!("unsupported mode {mode} in {name}"))?,
        None => mode,
    };
    let field = |key: &str| {
        fields
            .get(key)
            .and_then(Value::as_i64)
            .and_then(|value| i32::try_from(value).ok())
    };
    let (group_size, bits) = match (field("group_size"), field("bits"), mode.fixed()) {
        (Some(group_size), Some(bits), _) => (group_size, bits),
        (group_size, bits, Some((fixed_group, fixed_bits))) => {
            (group_size.unwrap_or(fixed_group), bits.unwrap_or(fixed_bits))
        }
        _ => return Err(format!("{name} needs group_size and bits")),
    };
    Ok(QuantSpec { group_size, bits, mode })
}

/// `a.mlp.experts.7.gate_proj` becomes `a.mlp.switch_mlp.gate_proj`.
pub(crate) fn expert_bank(prefix: &str) -> Option<String> {
    let (head, rest) = prefix.split_once(".experts.")?;
    let (index, projection) = rest.split_once('.')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) || projection.contains('.') {
        return None;
    }
    Some(format!("{head}.switch_mlp.{projection}"))
}

/// 3D Hugging Face fused expert banks map to MLX `switch_mlp` projections:
/// `a.mlp.experts.gate_up_proj` expands to `switch_mlp.{gate_proj,up_proj}`,
/// and `a.mlp.experts.down_proj` maps to `switch_mlp.down_proj`.
pub(crate) fn fused_expert_banks(prefix: &str) -> Vec<String> {
    if let Some(head) = prefix.strip_suffix(".experts.gate_up_proj") {
        vec![
            format!("{head}.switch_mlp.gate_proj"),
            format!("{head}.switch_mlp.up_proj"),
        ]
    } else if let Some(head) = prefix.strip_suffix(".experts.down_proj") {
        vec![format!("{head}.switch_mlp.down_proj")]
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(raw: Value) -> Quantization {
        Quantization::from_config(&raw).unwrap()
    }

    #[test]
    fn quant_config_reads_mlx_overrides_with_false_entries() {
        let q = parse(json!({"quantization": {
            "group_size": 64, "bits": 4,
            "language_model.lm_head": {"group_size": 64, "bits": 8},
            "vision_tower": false,
            "language_model.model.layers.0.self_attn": {"group_size": 32, "bits": 6},
        }}));
        assert_eq!(q.defaults, Some(QuantSpec::affine(64, 4)));
        assert_eq!(q.resolve("vision_tower.blocks.0.attn.qkv"), None);
        assert_eq!(q.resolve("language_model.lm_head"), Some(QuantSpec::affine(64, 8)));
        assert_eq!(
            q.resolve("language_model.model.layers.0.self_attn.q_proj"),
            Some(QuantSpec::affine(32, 6))
        );
        assert_eq!(q.resolve("language_model.model.layers.1.self_attn.q_proj"), q.defaults);
    }

    #[test]
    fn quant_config_resolves_the_longest_prefix_not_the_first_match() {
        let q = parse(json!({"quantization": {
            "group_size": 64, "bits": 4,
            "a.b": {"group_size": 64, "bits": 8},
            "a.b.c": {"group_size": 32, "bits": 2},
            "a.b.cd": {"group_size": 128, "bits": 3},
        }}));
        assert_eq!(q.resolve("a.b.c.proj"), Some(QuantSpec::affine(32, 2)));
        assert_eq!(q.resolve("a.b.cd.proj"), Some(QuantSpec::affine(128, 3)));
        assert_eq!(q.resolve("a.b.e"), Some(QuantSpec::affine(64, 8)));
        assert_eq!(q.resolve("a.bc"), q.defaults);
    }

    #[test]
    fn quant_config_parses_hugging_face_methods() {
        let cases = [
            (
                json!({"quant_method": "fp8", "weight_block_size": [128, 128],
                       "modules_to_not_convert": ["lm_head"]}),
                None,
                Source::Fp8 { block: Some([128, 128]) },
            ),
            (
                json!({"quant_method": "awq", "bits": 4, "group_size": 128, "version": "GEMM",
                       "zero_point": true}),
                Some(QuantSpec::affine(128, 4)),
                Source::Awq { bits: 4, group_size: 128, gemv: false },
            ),
            (
                json!({"quant_method": "awq", "w_bit": 4, "q_group_size": 64, "version": "gemv"}),
                Some(QuantSpec::affine(64, 4)),
                Source::Awq { bits: 4, group_size: 64, gemv: true },
            ),
            (
                json!({"quant_method": "gptq", "bits": 4, "group_size": 32, "desc_act": true,
                       "checkpoint_format": "gptq_v2"}),
                Some(QuantSpec::affine(32, 4)),
                Source::Gptq { bits: 4, group_size: 32, v2: true },
            ),
            (
                json!({"quant_method": "gptq", "bits": 8, "group_size": 64}),
                Some(QuantSpec::affine(64, 8)),
                Source::Gptq { bits: 8, group_size: 64, v2: false },
            ),
            (
                json!({"quant_method": "modelopt", "quant_algo": "NVFP4"}),
                Some(QuantSpec { group_size: 16, bits: 4, mode: Mode::Nvfp4 }),
                Source::PackedFp4(Mode::Nvfp4),
            ),
            (
                json!({"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}),
                Some(QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 }),
                Source::PackedFp4(Mode::Mxfp4),
            ),
        ];
        for (config, defaults, source) in cases {
            let q = parse(json!({"quantization_config": config}));
            assert_eq!((q.defaults, q.source), (defaults, source), "{config}");
        }
        let fp8 = parse(json!({"quantization_config": {"quant_method": "fp8",
            "modules_to_not_convert": ["lm_head", "mlp.gate"]}}));
        assert!(fp8.keeps_float("lm_head"));
        assert!(fp8.keeps_float("model.layers.3.mlp.gate"));
        assert!(!fp8.keeps_float("model.layers.3.mlp.gate_proj"));
    }

    #[test]
    fn quant_config_rejects_unknown_or_invalid_layouts() {
        for raw in [
            json!({"quantization": {"group_size": 64, "bits": 4, "mode": "int3"}}),
            json!({"quantization": {"group_size": 64, "bits": 4, "x": 3}}),
            json!({"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": -1}}),
            json!({"quantization_config": {"quant_method": "bitsandbytes"}}),
            json!({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64,
                                           "version": "gemv_fast"}}),
            json!({"quantization_config": {"quant_method": "gptq", "bits": 3, "group_size": 64}}),
        ] {
            assert!(Quantization::from_config(&raw).is_err(), "{raw}");
        }
        assert!(QuantSpec::affine(16, 4).validate().is_err());
        assert!(QuantSpec { group_size: 32, bits: 4, mode: Mode::Nvfp4 }.validate().is_err());
        assert!(QuantSpec { group_size: 32, bits: 8, mode: Mode::Mxfp8 }.validate().is_ok());
    }

    #[test]
    fn quant_config_prefers_mlx_over_its_hugging_face_copy() {
        let q = parse(json!({
            "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
            "quantization_config": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
        }));
        assert_eq!(q.defaults, Some(QuantSpec { group_size: 32, bits: 4, mode: Mode::Mxfp4 }));
        assert_eq!(q.source, Source::Mlx);
        let copy = parse(json!({"quantization_config": {"group_size": 64, "bits": 8}}));
        assert_eq!(copy.defaults, Some(QuantSpec::affine(64, 8)));
        assert_eq!(parse(json!({})), Quantization::default());
    }

    #[test]
    fn quant_config_resolves_packed_layouts_and_expert_banks() {
        let q = parse(json!({"quantization": {
            "group_size": 64, "bits": 4,
            "m.layers.3.mlp.experts.0.down_proj": {"group_size": 64, "bits": 8},
            "m.layers.3.mlp.experts.1.down_proj": {"group_size": 64, "bits": 8},
            "m.layers.3.mlp.shared_experts": {"group_size": 64, "bits": 8},
            "m.layers.3.mlp.gate": false,
        }}));
        let names = [
            "m.layers.3.mlp.experts.0.down_proj.scales",
            "m.layers.3.mlp.experts.1.down_proj.scales",
            "m.layers.3.mlp.experts.0.up_proj.scales",
            "m.layers.3.mlp.shared_experts.up_proj.scales",
        ];
        let layouts = q.packed_layouts(names).unwrap();
        let eight = QuantSpec::affine(64, 8);
        assert_eq!(layouts.get("m.layers.3.mlp.switch_mlp.down_proj"), Some(&eight));
        assert_eq!(layouts.get("m.layers.3.mlp.shared_experts.up_proj"), Some(&eight));
        assert_eq!(layouts.get("m.layers.3.mlp.switch_mlp.up_proj"), q.defaults.as_ref());
        assert!(q.packed_layouts(["m.layers.3.mlp.gate.scales"]).is_err());
        let mixed = parse(json!({"quantization": {"group_size": 64, "bits": 4,
            "e.experts.1.up_proj": {"group_size": 64, "bits": 8}}}));
        assert!(mixed
            .packed_layouts(["e.experts.0.up_proj.scales", "e.experts.1.up_proj.scales"])
            .is_err());
    }

    #[test]
    fn quant_config_names_expert_banks() {
        assert_eq!(
            expert_bank("l.mlp.experts.12.gate_proj").as_deref(),
            Some("l.mlp.switch_mlp.gate_proj")
        );
        assert_eq!(expert_bank("l.mlp.experts.gate_up_proj"), None);
        assert_eq!(expert_bank("l.mlp.experts.x.gate_proj"), None);
        assert_eq!(
            fused_expert_banks("l.mlp.experts.gate_up_proj"),
            vec!["l.mlp.switch_mlp.gate_proj", "l.mlp.switch_mlp.up_proj"]
        );
        assert_eq!(
            fused_expert_banks("l.mlp.experts.down_proj"),
            vec!["l.mlp.switch_mlp.down_proj"]
        );
    }
}
