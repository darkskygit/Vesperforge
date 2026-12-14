//! Lossless repack of the official DeepSeek-V4.1-Flash layout into the layout Vesperforge
//! loads.
//!
//! * A dense `F8_E4M3` weight with one `F8_E8M0` exponent per 32x32 block becomes MXFP8:
//!   the same weight bytes read as `U32` words and one exponent per row and 32 columns.
//! * `attn.wo_a` becomes BF16, the decoded value of each FP8 weight, which is exact.
//! * The routed experts, one `I8` (two FP4 codes per byte, low nibble first) weight and one
//!   `F8_E8M0` exponent per 32 columns each, become one stacked MXFP4 bank per projection.
//! * Every other tensor keeps its bytes. Text tensors gain the `language_model.` prefix.
//! * Engram shards move unchanged into `engram/`, and their projection tensors are also
//!   written to the main shards.

use std::{collections::BTreeMap, fs::File, path::Path};

use super::{
    source::{ShardInfo, SourceTensor},
    writer::{SafeTensorsWriter, TensorSpec, Written},
};

const MX: usize = 32;
const CHUNK: usize = 64 * 1024 * 1024;

/// Whether `shard` holds an Engram table, which the loader streams from `engram/`.
pub(crate) fn is_engram_shard(shard: &ShardInfo) -> bool {
    shard.tensors.keys().any(|name| name.contains(".engram.embed."))
}

fn is_vision(name: &str) -> bool {
    name.starts_with("vision.")
        || name.starts_with("vision_tower.")
        || name.starts_with("aligner.")
        || matches!(name, "image_start" | "image_end" | "image_newline")
}

/// How the bytes of one output tensor come from its source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Recipe {
    /// These source byte ranges, concatenated.
    Copy(Vec<(u64, u64)>),
    /// One exponent row per output row: block row `r / 32` of the `[blocks, cols]` source.
    RowScales { start: u64, rows: usize, cols: usize },
    /// BF16 values of an FP8 weight and its 32x32 block exponents.
    Bf16 { weight: u64, scale: u64, rows: usize, cols: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutTensor {
    pub spec: TensorSpec,
    pub recipe: Recipe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepKind {
    /// Vision tower tensors of a shard, copied into their own output shard.
    Vision,
    /// Language model tensors of a shard.
    Text,
    /// The whole Engram shard, placed in `engram/`.
    Engram,
}

/// One unit of work: one output file built from one source shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub shard: String,
    pub kind: StepKind,
    /// Path of the output relative to the output root.
    pub output: String,
    pub tensors: Vec<OutTensor>,
    pub bytes: u64,
}

/// The packing of one projection, for its `config.json` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub group_size: u32,
    pub bits: u32,
    pub mode: &'static str,
}

impl Layout {
    /// MXFP4 or MXFP8 in groups of 32.
    pub(crate) fn mx(bits: u32) -> Self {
        Self { group_size: MX as u32, bits, mode: if bits == 4 { "mxfp4" } else { "mxfp8" } }
    }

    /// MLX affine in groups of 64.
    pub(crate) fn affine(bits: u32) -> Self {
        Self { group_size: 64, bits, mode: "affine" }
    }
}

/// The packing of each packed projection by output prefix.
pub(crate) type Layouts = BTreeMap<String, Layout>;

/// Rotated projections (`"omlx_oqh"`) by output prefix: their bits and rotation block, in
/// affine groups of 64.
pub(crate) type Rotations = BTreeMap<String, (u32, u32)>;

fn bytes_of(dtype: &str, shape: &[usize]) -> u64 {
    let size = match dtype {
        "BF16" | "F16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        _ => 1,
    };
    shape.iter().product::<usize>() as u64 * size
}

fn text_name(name: &str) -> String {
    if name.starts_with("language_model.") { name.to_owned() } else { format!("language_model.{name}") }
}

/// Refuse a `config.json` that is not DeepSeek-V4.1, or that already describes an MLX
/// layout, before anything is written or deleted.
fn check_config(raw: &[u8]) -> Result<(), String> {
    let config: serde_json::Value = serde_json::from_slice(raw).map_err(|err| format!("config.json: {err}"))?;
    let deepseek = [&config["model_type"], &config["text_config"]["model_type"]]
        .into_iter()
        .any(|kind| matches!(kind.as_str(), Some("deepseek_v41" | "deepseek_v41_text")));
    if !deepseek {
        return Err("config.json does not describe a DeepSeek-V4.1 checkpoint".into());
    }
    if config.get("quantization").is_some() || config.get("omlx_oqh").is_some() {
        return Err("config.json describes an MLX layout: this checkpoint is already converted".into());
    }
    output_config(raw, &Layouts::new(), &Rotations::new()).map(|_| ())
}

/// Refuse sources without any official FP8 or FP4 weight, such as a converted checkpoint.
pub(crate) fn check_upstream(shards: &[ShardInfo]) -> Result<(), String> {
    let upstream = shards.iter().any(|shard| {
        shard.tensors.iter().any(|(name, tensor)| {
            tensor.dtype == "F8_E8M0"
                && name.strip_suffix(".scale").is_some_and(|stem| {
                    shard
                        .tensors
                        .get(&format!("{stem}.weight"))
                        .is_some_and(|weight| matches!(weight.dtype.as_str(), "F8_E4M3" | "I8"))
                })
        })
    });
    if upstream {
        Ok(())
    } else {
        Err("the checkpoint holds no official FP8 or FP4 weights, so there is nothing to convert".into())
    }
}

/// Split every source shard into steps and check that each tensor converts losslessly.
pub(crate) fn plan(config: &[u8], shards: &[ShardInfo]) -> Result<(Vec<Step>, Layouts), String> {
    check_config(config)?;
    let mut steps = Vec::new();
    let mut layouts = Layouts::new();
    for shard in shards {
        let engram = is_engram_shard(shard);
        let mut text = BTreeMap::new();
        let mut vision = BTreeMap::new();
        let mut experts: BTreeMap<(String, String), BTreeMap<usize, (&SourceTensor, &SourceTensor)>> = BTreeMap::new();
        let tensor = |name: &str| shard.tensors.get(name);
        for (name, source) in &shard.tensors {
            let err = |what: &str| format!("{}: {name}: {what}", shard.name);
            if engram && name.contains(".engram.embed.") {
                continue;
            }
            if is_vision(name) {
                if source.dtype.starts_with("F8_") {
                    return Err(err("unexpected FP8 vision tensor"));
                }
                let spec = TensorSpec { name: name.clone(), dtype: dtype_name(&source.dtype)?, shape: source.shape.clone(), bytes: source.end - source.start };
                vision.insert(name.clone(), OutTensor { spec, recipe: Recipe::Copy(vec![(source.start, source.end)]) });
                continue;
            }
            if let Some(stem) = name.strip_suffix(".scale") {
                match tensor(&format!("{stem}.weight")) {
                    Some(weight) if matches!(weight.dtype.as_str(), "F8_E4M3" | "I8") => continue,
                    _ => return Err(err("exponents without an FP8 or FP4 weight")),
                }
            }
            if let Some((bank, expert, projection)) = expert_parts(name) {
                let scale = tensor(&format!("{}.scale", name.strip_suffix(".weight").unwrap()))
                    .ok_or_else(|| err("FP4 expert weight without exponents"))?;
                if source.dtype != "I8" || scale.dtype != "F8_E8M0" {
                    return Err(err("routed experts must be I8 FP4 codes with F8_E8M0 exponents"));
                }
                experts.entry((bank, projection)).or_default().insert(expert, (source, scale));
                continue;
            }
            let out = text_name(name);
            match source.dtype.as_str() {
                "F8_E4M3" => {
                    let stem = name.strip_suffix(".weight").ok_or_else(|| err("FP8 tensor is not a weight"))?;
                    let scale = tensor(&format!("{stem}.scale")).ok_or_else(|| err("FP8 weight without exponents"))?;
                    let [rows, cols] = source.shape[..] else { return Err(err("FP8 weight is not 2D")) };
                    if scale.dtype != "F8_E8M0" || scale.shape != [rows.div_ceil(MX), cols.div_ceil(MX)] || cols % MX != 0 {
                        return Err(err("FP8 weight needs one F8_E8M0 exponent per 32x32 block"));
                    }
                    let out_stem = text_name(stem);
                    if stem.ends_with(".attn.wo_a") {
                        let spec = TensorSpec { name: out, dtype: "BF16", shape: vec![rows, cols], bytes: (rows * cols * 2) as u64 };
                        text.insert(spec.name.clone(), OutTensor {
                            spec,
                            recipe: Recipe::Bf16 { weight: source.start, scale: scale.start, rows, cols },
                        });
                    } else {
                        let weight = TensorSpec { name: out, dtype: "U32", shape: vec![rows, cols / 4], bytes: (rows * cols) as u64 };
                        let scales = TensorSpec { name: format!("{out_stem}.scales"), dtype: "U8", shape: vec![rows, cols / MX], bytes: (rows * cols / MX) as u64 };
                        text.insert(weight.name.clone(), OutTensor { spec: weight, recipe: Recipe::Copy(vec![(source.start, source.end)]) });
                        text.insert(scales.name.clone(), OutTensor {
                            spec: scales,
                            recipe: Recipe::RowScales { start: scale.start, rows, cols: cols / MX },
                        });
                        layouts.insert(out_stem, Layout::mx(8));
                    }
                }
                "F8_E8M0" => return Err(err("exponents without a weight")),
                dtype => {
                    let spec = TensorSpec { name: out, dtype: dtype_name(dtype)?, shape: source.shape.clone(), bytes: source.end - source.start };
                    text.insert(spec.name.clone(), OutTensor { spec, recipe: Recipe::Copy(vec![(source.start, source.end)]) });
                }
            }
        }
        for ((bank, projection), members) in experts {
            let count = members.len();
            if members.keys().copied().ne(0..count) {
                return Err(format!("{}: {bank}: experts are not numbered 0..{count}", shard.name));
            }
            let (weight, scale) = members[&0];
            let [rows, half] = weight.shape[..] else { return Err(format!("{}: {bank}.0.{projection}: weight is not 2D", shard.name)) };
            let cols = half * 2;
            if cols % MX != 0 || scale.shape != [rows, cols / MX] {
                return Err(format!("{}: {bank}.0.{projection}: needs one exponent per 32 columns", shard.name));
            }
            if members.values().any(|(w, s)| w.shape != weight.shape || s.shape != scale.shape) {
                return Err(format!("{}: {bank}.{projection}: experts differ in shape", shard.name));
            }
            let stem = text_name(&format!("{bank}.{projection}"));
            let spec = TensorSpec { name: format!("{stem}.weight"), dtype: "U32", shape: vec![count, rows, cols / 8], bytes: (count * rows * half) as u64 };
            text.insert(spec.name.clone(), OutTensor { spec, recipe: Recipe::Copy(members.values().map(|(w, _)| (w.start, w.end)).collect()) });
            let spec = TensorSpec { name: format!("{stem}.scales"), dtype: "U8", shape: vec![count, rows, cols / MX], bytes: (count * rows * cols / MX) as u64 };
            text.insert(spec.name.clone(), OutTensor { spec, recipe: Recipe::Copy(members.values().map(|(_, s)| (s.start, s.end)).collect()) });
            layouts.insert(stem, Layout::mx(4));
        }
        for (kind, tensors, output) in [
            (StepKind::Vision, vision, format!("vision-{}", shard.name)),
            (StepKind::Text, text, shard.name.clone()),
        ] {
            if tensors.is_empty() {
                continue;
            }
            let tensors: Vec<OutTensor> = tensors.into_values().collect();
            let bytes = tensors.iter().map(|tensor| tensor.spec.bytes).sum();
            steps.push(Step { shard: shard.name.clone(), kind, output, tensors, bytes });
        }
        if engram {
            steps.push(Step {
                shard: shard.name.clone(),
                kind: StepKind::Engram,
                output: format!("engram/{}", shard.name),
                tensors: Vec::new(),
                bytes: shard.size,
            });
        }
    }
    for step in &steps {
        for tensor in &step.tensors {
            if bytes_of(tensor.spec.dtype, &tensor.spec.shape) != tensor.spec.bytes {
                return Err(format!("{}: {} has {} bytes for its shape", step.shard, tensor.spec.name, tensor.spec.bytes));
            }
        }
    }
    Ok((steps, layouts))
}

/// The static name of a SafeTensors dtype the output may carry.
pub(crate) fn dtype_name(dtype: &str) -> Result<&'static str, String> {
    Ok(match dtype {
        "BF16" => "BF16",
        "F16" => "F16",
        "F32" => "F32",
        "F64" => "F64",
        "I8" => "I8",
        "U8" => "U8",
        "I16" => "I16",
        "U16" => "U16",
        "I32" => "I32",
        "U32" => "U32",
        "I64" => "I64",
        "U64" => "U64",
        "BOOL" => "BOOL",
        other => return Err(format!("unsupported dtype {other}")),
    })
}

/// `(bank, expert, projection)` of `<bank>.<expert>.<w1|w2|w3>.weight` under `ffn.experts`.
fn expert_parts(name: &str) -> Option<(String, usize, String)> {
    let stem = name.strip_suffix(".weight")?;
    let (head, projection) = stem.rsplit_once('.')?;
    let (bank, expert) = head.rsplit_once('.')?;
    if !bank.ends_with(".ffn.experts") || !matches!(projection, "w1" | "w2" | "w3") {
        return None;
    }
    Some((bank.to_owned(), expert.parse().ok()?, projection.to_owned()))
}

fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    crate::weight_digest::read_exact_aligned_at(file, offset, buf).map_err(|err| err.to_string())
}

/// The BF16 bits of `code * 2^(exponent - 127)` for an E4M3 code and an E8M0 exponent.
pub(crate) fn fp8_to_bf16(code: u8, exponent: u8) -> Result<u16, String> {
    if code & 0x7f == 0x7f || exponent == 0xff {
        return Err("NaN in an FP8 weight".into());
    }
    let magnitude = (crate::deepseek41_loader::decode_e4m3(code & 0x7f)
        * crate::deepseek41_loader::power_of_two(i32::from(exponent) - 127)) as f32;
    if !magnitude.is_finite() {
        return Err("an FP8 weight overflows BF16".into());
    }
    Ok(crate::deepseek41_loader::to_bf16(magnitude) | (u16::from(code & 0x80) << 8))
}

/// Write the tensors of `step` from the source file at `source` to `path`.
pub(crate) fn write_step(step: &Step, source: &Path, path: &Path) -> Result<Written, String> {
    let file = File::open(source).map_err(|err| format!("{}: {err}", source.display()))?;
    let specs = step.tensors.iter().map(|tensor| tensor.spec.clone()).collect();
    let mut out = SafeTensorsWriter::create(path, specs).map_err(|err| format!("{}: {err}", path.display()))?;
    let io = |err: std::io::Error| format!("{}: {err}", path.display());
    let mut buf = vec![0u8; CHUNK];
    for tensor in &step.tensors {
        out.next_tensor().map_err(io)?;
        match &tensor.recipe {
            Recipe::Copy(ranges) => {
                for &(start, end) in ranges {
                    let mut offset = start;
                    while offset < end {
                        let take = ((end - offset) as usize).min(CHUNK);
                        read_at(&file, offset, &mut buf[..take])?;
                        out.write(&buf[..take]).map_err(io)?;
                        offset += take as u64;
                    }
                }
            }
            Recipe::RowScales { start, rows, cols } => {
                let blocks = rows.div_ceil(MX);
                let mut scales = vec![0u8; blocks * cols];
                read_at(&file, *start, &mut scales)?;
                for row in 0..*rows {
                    let block = row / MX;
                    out.write(&scales[block * cols..(block + 1) * cols]).map_err(io)?;
                }
            }
            Recipe::Bf16 { weight, scale, rows, cols } => {
                let scale_cols = cols / MX;
                let mut scales = vec![0u8; rows.div_ceil(MX) * scale_cols];
                read_at(&file, *scale, &mut scales)?;
                let chunk_rows = (CHUNK / cols).max(1);
                let mut values = Vec::with_capacity(chunk_rows * cols * 2);
                let mut row = 0;
                while row < *rows {
                    let take = chunk_rows.min(rows - row);
                    read_at(&file, weight + (row * cols) as u64, &mut buf[..take * cols])?;
                    values.clear();
                    for (index, &code) in buf[..take * cols].iter().enumerate() {
                        let (r, c) = (row + index / cols, index % cols);
                        let exponent = scales[(r / MX) * scale_cols + c / MX];
                        let bits = fp8_to_bf16(code, exponent).map_err(|err| format!("{}: {err}", tensor.spec.name))?;
                        values.extend_from_slice(&bits.to_le_bytes());
                    }
                    out.write(&values).map_err(io)?;
                    row += take;
                }
            }
        }
    }
    out.finish().map_err(io)
}

/// The output `config.json`: the source config with the FP8 quantization entry replaced by
/// the MLX layout of every packed projection.
pub(crate) fn output_config(raw: &[u8], layouts: &Layouts, rotations: &Rotations) -> Result<Vec<u8>, String> {
    let mut config: serde_json::Value = serde_json::from_slice(raw).map_err(|err| format!("config.json: {err}"))?;
    let object = config.as_object_mut().ok_or("config.json is not an object")?;
    object.remove("quantization_config");
    object.remove("quantization");
    let mut quantization = serde_json::Map::new();
    quantization.insert("group_size".into(), MX.into());
    quantization.insert("bits".into(), 8.into());
    for (prefix, layout) in layouts {
        quantization.insert(
            prefix.clone(),
            serde_json::json!({"group_size": layout.group_size, "bits": layout.bits, "mode": layout.mode}),
        );
    }
    object.insert("quantization".into(), serde_json::Value::Object(quantization));
    if !rotations.is_empty() {
        let tensors: serde_json::Map<String, serde_json::Value> = rotations
            .iter()
            .map(|(prefix, (bits, block))| {
                (prefix.clone(), serde_json::json!({"bits": bits, "block": block, "group_size": 64}))
            })
            .collect();
        object.insert("omlx_oqh".into(), serde_json::json!({"version": 1, "tensors": tensors}));
    }
    serde_json::to_vec_pretty(&config).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_to_bf16_is_exact_and_keeps_the_sign() {
        // 1.5 * 2^0 is E4M3 exponent 7, mantissa 4.
        let one_and_half = (7 << 3) | 4;
        assert_eq!(fp8_to_bf16(one_and_half, 127).unwrap(), 0x3fc0);
        assert_eq!(fp8_to_bf16(one_and_half | 0x80, 128).unwrap(), 0xc040);
        // The smallest subnormal E4M3 code is 2^-9.
        assert_eq!(fp8_to_bf16(1, 127).unwrap(), 0x3b00);
        assert_eq!(fp8_to_bf16(0, 127).unwrap(), 0);
        assert!(fp8_to_bf16(0x7f, 127).is_err());
        assert!(fp8_to_bf16(1, 0xff).is_err());
        // 448 * 2^127 does not fit in BF16.
        assert!(fp8_to_bf16(0x7e, 254).unwrap_err().contains("overflows"));
    }

    #[test]
    fn expert_names_split_into_bank_index_and_projection() {
        assert_eq!(
            expert_parts("layers.3.ffn.experts.17.w2.weight"),
            Some(("layers.3.ffn.experts".into(), 17, "w2".into()))
        );
        assert_eq!(expert_parts("layers.3.ffn.shared_experts.w2.weight"), None);
        assert_eq!(expert_parts("layers.3.ffn.experts.x.w2.weight"), None);
    }
}
