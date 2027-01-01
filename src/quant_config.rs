//! Checkpoint quantization settings from `config.json`.
//!
//! MLX checkpoints describe packed tensors under `"quantization"`. Hugging Face checkpoints
//! describe them under `"quantization_config"` with a `"quant_method"`. Both become one
//! [`Quantization`]. Formats that MLX runs as stored (`affine`, `mxfp4`, `nvfp4`, `mxfp8`)
//! load directly. Formats that it cannot run (`fp8`, `awq`, `gptq`) name a [`Source`] that
//! `quant_convert` turns into MLX tensors while the model loads.
//!
//! Version 1 of `"omlx_oqh"` lists affine expert banks with signed input rotations.
//! Their affine layouts become overrides, and the loader reads their signs.
//! Version 2 names FITQ codes, which use their own tensor layout.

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

/// One rotated projection of `"omlx_oqh"`: affine `bits` in groups of `group_size`, with
/// input columns rotated in blocks of `block`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OqhTensor {
    pub bits: i32,
    pub block: i32,
    pub group_size: i32,
}

/// A FITQ code as stored by an oQh v2 checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrellisCode {
    T2,
    T2p5,
    T3,
    T3p5,
    T4,
    T5,
    T6,
}

impl TrellisCode {
    pub const fn words_per_tile(self) -> u32 {
        match self {
            Self::T2 => 16,
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T3p5 => 28,
            Self::T4 => 32,
            Self::T5 => 40,
            Self::T6 => 48,
        }
    }
}

impl std::str::FromStr for TrellisCode {
    type Err = String;

    fn from_str(code: &str) -> Result<Self, Self::Err> {
        match code {
            "t2" => Ok(Self::T2),
            "t2p5" => Ok(Self::T2p5),
            "t3" => Ok(Self::T3),
            "t3p5" => Ok(Self::T3p5),
            "t4" => Ok(Self::T4),
            "t5" => Ok(Self::T5),
            "t6" => Ok(Self::T6),
            _ => Err(format!("unknown trellis code {code:?}")),
        }
    }
}

/// The compressed projections of a checkpoint, keyed by tensor prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OqhConfig {
    V1 { tensors: BTreeMap<String, OqhTensor> },
    V2 { tensors: BTreeMap<String, TrellisCode> },
}

impl OqhConfig {
    /// Parse the affine rotations in version 1 or the FITQ codes in version 2.
    pub(crate) fn parse(value: &Value) -> Result<Self, String> {
        let object = value.as_object().ok_or("\"omlx_oqh\" must be an object")?;
        if let Some(key) = object.keys().find(|key| !matches!(key.as_str(), "version" | "tensors")) {
            return Err(format!("unknown \"omlx_oqh\" field {key:?}"));
        }
        let version = object.get("version").ok_or("\"omlx_oqh\" needs a version")?;
        let v2 = match version.as_i64() {
            Some(1) => false,
            Some(2) => true,
            _ => return Err(format!("unsupported \"omlx_oqh\" version {version}")),
        };
        let entries = object
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or("\"omlx_oqh\" needs a tensors object")?;
        if v2 {
            let tensors = entries
                .iter()
                .map(|(prefix, entry)| {
                    let fields = entry.as_object()
                        .ok_or_else(|| format!("invalid trellis tensor entry {prefix}"))?;
                    if let Some(key) = fields.keys().find(|key| key.as_str() != "code") {
                        return Err(format!("unknown field {key:?} in trellis tensor {prefix}"));
                    }
                    let code = fields.get("code").and_then(Value::as_str)
                        .ok_or_else(|| format!("trellis tensor {prefix} needs a code"))?;
                    code.parse().map(|code| (prefix.clone(), code))
                        .map_err(|error| format!("{prefix}: {error}"))
                })
                .collect::<Result<_, _>>()?;
            return Ok(Self::V2 { tensors });
        }
        let mut tensors = BTreeMap::new();
        for (prefix, entry) in entries {
            let fields = entry
                .as_object()
                .ok_or_else(|| format!("invalid rotated tensor entry {prefix}"))?;
            if let Some(key) = fields.keys().find(|key| !matches!(key.as_str(), "bits" | "block" | "group_size")) {
                return Err(format!("unknown field {key:?} in rotated tensor {prefix}"));
            }
            let field = |key: &str| match fields.get(key) {
                None => Ok(None),
                Some(value) => value
                    .as_i64()
                    .and_then(|value| i32::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| format!("invalid {key} in rotated tensor {prefix}")),
            };
            let bits = field("bits")?.ok_or_else(|| format!("rotated tensor {prefix} needs bits"))?;
            let block = field("block")?.ok_or_else(|| format!("rotated tensor {prefix} needs block"))?;
            if !matches!(block, 64 | 128 | 256) {
                return Err(format!("unsupported rotation block {block} in {prefix}"));
            }
            if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
                return Err(format!("unsupported rotated width {bits} in {prefix}"));
            }
            let group_size = field("group_size")?.ok_or_else(|| {
                format!("rotated tensor {prefix} uses per-row scales, which are not supported")
            })?;
            if !matches!(group_size, 32 | 64 | 128) {
                return Err(format!("unsupported rotated group size {group_size} in {prefix}"));
            }
            if !is_routed_bank_projection(prefix) {
                return Err(format!("rotated tensor {prefix} is not a routed expert projection"));
            }
            tensors.insert(prefix.clone(), OqhTensor { bits, block, group_size });
        }
        Ok(Self::V1 { tensors })
    }
}

/// `<mlp>.switch_mlp.gate_proj`, `up_proj` or `down_proj`, DeepSeek
/// `<ffn>.experts.w1`, `w3` or `w2`, or Megatron `<layer>.experts.w1`, `w2`.
pub fn is_routed_expert_bank_prefix(prefix: &str) -> bool {
    is_routed_bank_projection(prefix)
}

fn is_routed_bank_projection(prefix: &str) -> bool {
    let bank = |bank: &str, projections: &[&str]| {
        projections.iter().any(|projection| {
            prefix
                .strip_suffix(projection)
                .and_then(|head| head.strip_suffix(bank))
                .is_some_and(|head| !head.is_empty() && !head.starts_with('.') && !head.ends_with('.'))
        })
    };
    bank(".switch_mlp.", &["gate_proj", "up_proj", "down_proj"])
        || bank(".ffn.experts.", &["w1", "w3", "w2"])
        || bank(".experts.", &["w1", "w2"])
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
    /// Affine rotations or FITQ projections (`"omlx_oqh"`).
    pub oqh: Option<OqhConfig>,
}

impl Default for Quantization {
    fn default() -> Self {
        Self {
            defaults: None,
            overrides: BTreeMap::new(),
            source: Source::Mlx,
            keep_float: Vec::new(),
            oqh: None,
        }
    }
}

impl Quantization {
    /// Read `"quantization"` (MLX) or else `"quantization_config"` (Hugging Face or MLX),
    /// and the rotated banks of `"omlx_oqh"`.
    pub fn from_config(raw: &Value) -> Result<Self, String> {
        let mut quantization = if let Some(mlx) = raw.get("quantization").filter(|value| !value.is_null()) {
            Self::mlx(mlx)?
        } else {
            match raw.get("quantization_config") {
                None | Some(Value::Null) => Self::default(),
                Some(hf) if hf.get("quant_method").is_some() => Self::hugging_face(hf)?,
                Some(mlx) => Self::mlx(mlx)?,
            }
        };
        if let Some(oqh) = raw.get("omlx_oqh") {
            quantization.add_oqh(OqhConfig::parse(oqh)?)?;
        }
        Ok(quantization)
    }

    /// Give every rotated projection its affine layout. A rotated checkpoint stores MLX
    /// tensors, and its `"quantization"` table must not name a rotated projection differently.
    fn add_oqh(&mut self, oqh: OqhConfig) -> Result<(), String> {
        if self.source != Source::Mlx {
            return Err("rotated expert banks need MLX tensors".into());
        }
        let OqhConfig::V1 { tensors } = &oqh else {
            self.oqh = Some(oqh);
            return Ok(());
        };
        for (prefix, tensor) in tensors {
            let spec = QuantSpec::affine(tensor.group_size, tensor.bits);
            match self.overrides.get(prefix) {
                Some(existing) if *existing != Some(spec) => {
                    return Err(format!("{prefix} has two quantization entries"));
                }
                _ => {
                    self.overrides.insert(prefix.clone(), Some(spec));
                }
            }
        }
        self.oqh = Some(oqh);
        Ok(())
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
            oqh: None,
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
        Ok(Self { defaults, overrides: BTreeMap::new(), source, keep_float, oqh: None })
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

    const L0: &str = "language_model.model.layers.0.mlp.switch_mlp";

    fn rotated(tensors: Value) -> Value {
        json!({
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            "omlx_oqh": {"version": 1, "tensors": tensors},
        })
    }

    #[test]
    fn quant_config_reads_rotated_expert_banks() {
        let q = parse(rotated(json!({
            format!("{L0}.gate_proj"): {"bits": 4, "block": 256, "group_size": 128},
            format!("{L0}.up_proj"): {"bits": 4, "block": 256, "group_size": 128},
            format!("{L0}.down_proj"): {"bits": 5, "block": 256, "group_size": 128},
            "model.layers.3.mlp.switch_mlp.down_proj": {"bits": 6, "block": 128, "group_size": 64},
        })));
        let Some(OqhConfig::V1 { tensors }) = &q.oqh else { panic!("expected v1") };
        assert_eq!(tensors.len(), 4);
        assert_eq!(
            tensors[&format!("{L0}.down_proj")],
            OqhTensor { bits: 5, block: 256, group_size: 128 }
        );
        assert_eq!(q.resolve(&format!("{L0}.gate_proj")), Some(QuantSpec::affine(128, 4)));
        assert_eq!(q.resolve(&format!("{L0}.down_proj")), Some(QuantSpec::affine(128, 5)));
        assert_eq!(q.resolve("model.layers.3.mlp.switch_mlp.down_proj"), Some(QuantSpec::affine(64, 6)));
        // The MTP head, the shared expert and the router keep their own layouts.
        assert_eq!(q.resolve("mtp.layers.0.mlp.switch_mlp.gate_proj"), q.defaults);
        assert_eq!(q.resolve("language_model.model.layers.0.mlp.shared_expert.gate_proj"), q.defaults);
        let layouts = q
            .packed_layouts([format!("{L0}.down_proj.scales").as_str(), "mtp.layers.0.mlp.switch_mlp.down_proj.scales"])
            .unwrap();
        assert_eq!(layouts[&format!("{L0}.down_proj")], QuantSpec::affine(128, 5));
        assert_eq!(layouts["mtp.layers.0.mlp.switch_mlp.down_proj"], QuantSpec::affine(64, 4));
        assert_eq!(parse(json!({"quantization": {"group_size": 64, "bits": 4}})).oqh, None);
    }

    #[test]
    fn quant_config_rejects_invalid_rotated_banks() {
        let gate = format!("{L0}.gate_proj");
        let entry = |fields: Value| rotated(json!({gate.clone(): fields}));
        let good = json!({"bits": 4, "block": 256, "group_size": 128});
        let mut cases = vec![
            ("version 2", json!({"quantization": {"group_size": 64, "bits": 4},
                "omlx_oqh": {"version": 3, "tensors": {}}})),
            ("no version", json!({"quantization": {"group_size": 64, "bits": 4},
                "omlx_oqh": {"tensors": {}}})),
            ("string version", json!({"quantization": {"group_size": 64, "bits": 4},
                "omlx_oqh": {"version": "1", "tensors": {}}})),
            ("unknown field", json!({"quantization": {"group_size": 64, "bits": 4},
                "omlx_oqh": {"version": 1, "tensors": {}, "order": 0}})),
            ("no tensors", json!({"quantization": {"group_size": 64, "bits": 4},
                "omlx_oqh": {"version": 1}})),
            ("block 32", entry(json!({"bits": 4, "block": 32, "group_size": 128}))),
            ("block 512", entry(json!({"bits": 4, "block": 512, "group_size": 128}))),
            ("bits 7", entry(json!({"bits": 7, "block": 256, "group_size": 128}))),
            ("row scales", entry(json!({"bits": 3, "block": 256}))),
            ("group 256", entry(json!({"bits": 4, "block": 256, "group_size": 256}))),
            ("entry field", entry(json!({"bits": 4, "block": 256, "group_size": 128, "rscale": true}))),
            ("dense projection", rotated(json!({
                "language_model.model.layers.0.self_attn.q_proj": good.clone()}))),
            ("dense MLP", rotated(json!({"language_model.model.layers.0.mlp.gate_proj": good.clone()}))),
            ("shared expert", rotated(json!({
                "language_model.model.layers.0.mlp.shared_expert.gate_proj": good.clone()}))),
            ("bank only", rotated(json!({L0: good.clone()}))),
            ("conflicting entry", json!({
                "quantization": {"group_size": 64, "bits": 4, gate.clone(): {"group_size": 64, "bits": 4}},
                "omlx_oqh": {"version": 1, "tensors": {gate.clone(): good.clone()}}})),
            ("converted source", json!({
                "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
                "omlx_oqh": {"version": 1, "tensors": {gate.clone(): good.clone()}}})),
        ];
        cases.push(("not an object", json!({"omlx_oqh": [1]})));
        for (label, raw) in cases {
            assert!(Quantization::from_config(&raw).is_err(), "{label}: {raw}");
        }
        let same = json!({
            "quantization": {"group_size": 64, "bits": 4, gate.clone(): {"group_size": 128, "bits": 4}},
            "omlx_oqh": {"version": 1, "tensors": {gate.clone(): good}}});
        assert!(Quantization::from_config(&same).is_ok());
    }

    #[test]
    fn trellis_codes_do_not_create_affine_overrides() {
        let codes = [("t2", 16), ("t2p5", 20), ("t3", 24), ("t3p5", 28), ("t4", 32), ("t5", 40), ("t6", 48)];
        for (code, words) in codes {
            let q = parse(json!({
                "quantization": null,
                "quantization_config": null,
                "omlx_oqh": {"version": 2, "tensors": {"layers.0.attn.wq_a": {"code": code}}}
            }));
            let Some(OqhConfig::V2 { tensors }) = q.oqh else { panic!("expected v2") };
            assert_eq!(tensors["layers.0.attn.wq_a"].words_per_tile(), words);
            assert!(q.overrides.is_empty());
            assert!(q.defaults.is_none());
        }
        let fallback = parse(json!({"quantization": null, "quantization_config": {"bits": 4, "group_size": 64}}));
        assert_eq!(fallback.defaults, Some(QuantSpec::affine(64, 4)));
        assert!(Quantization::from_config(&json!({
            "quantization_config": {"quant_method": "fp8"},
            "omlx_oqh": {"version": 2, "tensors": {"layers.0.attn.wq_a": {"code": "t6"}}}
        })).unwrap_err().contains("need MLX tensors"));
        for entry in [json!({"code": "t7"}), json!({"code": "t3", "bits": 3}), json!({})] {
            assert!(OqhConfig::parse(&json!({"version": 2, "tensors": {"layers.0.attn.wq_a": entry}})).is_err());
        }
    }

    #[test]
    fn oqh_accepts_deepseek_expert_banks_only() {
        let spec = json!({"bits": 3, "block": 256, "group_size": 64});
        for prefix in ["language_model.layers.0.ffn.experts.w1", "layers.7.ffn.experts.w3", "mtp.0.ffn.experts.w2",
                       "language_model.mtp.1.ffn.experts.w1"] {
            let parsed = OqhConfig::parse(&json!({"version": 1, "tensors": {prefix: spec.clone()}})).unwrap();
            let OqhConfig::V1 { tensors } = parsed else { panic!("expected v1") };
            assert_eq!(tensors[prefix], OqhTensor { bits: 3, block: 256, group_size: 64 }, "{prefix}");
        }
        for prefix in ["layers.0.ffn.shared_experts.w1", "layers.0.ffn.experts.w4", "layers.0.attn.wq_a",
                       ".ffn.experts.w1", "layers.0.ffn.experts.0.w1", "layers.0.ffn.engram.w1"] {
            assert!(OqhConfig::parse(&json!({"version": 1, "tensors": {prefix: spec.clone()}})).is_err(), "{prefix}");
        }
        // Per-row scales (no group size, as in oQ3h) stay refused.
        let rows = json!({"version": 1, "tensors": {"language_model.layers.0.ffn.experts.w1": {"bits": 3, "block": 256}}});
        assert!(OqhConfig::parse(&rows).unwrap_err().contains("per-row"));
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
