//! Header-only checkpoint catalog and exact attention output weight encoding.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    ops::Range,
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;

use crate::{
    deepseek41_engram::{COMPRESSED_VOCAB_SIZE, LAYER_IDS, PAD_ID, TABLE_ROWS, VOCAB_SIZE},
    mapped_safetensors::{Entry, Header},
    quant_config::{Mode, QuantSpec},
};

pub use crate::engram_stream::{RowExtent, RowTableReader, RowTableSpec, StreamableTableBytes};

const ENGRAM_WIDTH: usize = 256;
const MX_GROUP: usize = 32;

#[derive(Debug, Deserialize)]
pub struct DeepSeek41Yarn {
    pub rope_type: String,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: Option<i32>,
    pub beta_slow: Option<i32>,
}

#[derive(Debug, Deserialize)]
pub struct DeepSeek41Config {
    pub engram_vocab_size: u64,
    pub engram_compressed_vocab_size: u32,
    pub engram_num_embeddings: [u64; 2],
    pub engram_layer_ids: [usize; 2],
    pub engram_head_dim: usize,
    pub engram_n_heads: usize,
    pub engram_max_ngram_size: usize,
    pub engram_pad_token_id: u32,
    pub vocab_size: usize,
    pub index_n_heads: usize,
    pub rope_scaling: DeepSeek41Yarn,
    pub compress_ratios: Vec<usize>,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    #[serde(flatten)]
    pub other: BTreeMap<String, serde_json::Value>,
}

impl DeepSeek41Config {
    pub fn recognizes(raw: &serde_json::Value) -> bool {
        [&raw["text_config"]["model_type"], &raw["model_type"]]
            .into_iter()
            .any(|kind| matches!(kind.as_str(),
                Some("deepseek_v41" | "deepseek_v41_text" | "deepseek_v41_flash" | "deepseek41")))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct ConfigFile {
            text_config: DeepSeek41Config,
        }
        let config = serde_json::from_slice::<ConfigFile>(bytes)
            .map_err(|err| err.to_string())?
            .text_config;
        let model_geometry = match config.num_hidden_layers {
            40 => config.engram_vocab_size == 16_000_000
                && config.engram_compressed_vocab_size == COMPRESSED_VOCAB_SIZE
                && config.engram_num_embeddings == TABLE_ROWS
                && config.engram_layer_ids == LAYER_IDS
                && config.vocab_size == VOCAB_SIZE
                && config.index_n_heads == 32
                && config.rope_scaling.factor == 16.0
                && config.rope_scaling.original_max_position_embeddings == 65_536
                && config.compress_ratios.len() == 43,
            4 => config.engram_vocab_size >= u64::from(config.engram_compressed_vocab_size)
                && (3..=256).contains(&config.engram_compressed_vocab_size)
                && config.engram_num_embeddings.iter().all(|&rows| rows > 0)
                && config.engram_layer_ids == [0, 1]
                && config.vocab_size == 256
                && config.index_n_heads == 4
                && config.rope_scaling.factor == 4.0
                && config.rope_scaling.original_max_position_embeddings == 64
                && config.compress_ratios == [0, 2, 1, 1],
            _ => false,
        };
        if !model_geometry
            || config.engram_head_dim != ENGRAM_WIDTH
            || config.engram_n_heads != 8
            || config.engram_max_ngram_size != 4
            || config.engram_pad_token_id != PAD_ID
            || config.rope_scaling.rope_type != "yarn"
            || config.max_position_embeddings < config.rope_scaling.original_max_position_embeddings
        {
            return Err("unsupported DeepSeek V4.1 text_config geometry".into());
        }
        Ok(config)
    }
    /// Check the fixed kernel geometry against the declared production model.
    pub(crate) fn validate_native_geometry(&self) -> Result<(), String> {
        if self.num_hidden_layers == 4 {
            return Ok(());
        }
        use serde_json::json;
        for (name, expected) in [
            ("hidden_size", json!(5120)),
            ("moe_intermediate_size", json!(2304)),
            ("num_attention_heads", json!(64)),
            ("num_key_value_heads", json!(1)),
            ("head_dim", json!(512)),
            ("qk_rope_head_dim", json!(64)),
            ("q_lora_rank", json!(1280)),
            ("o_lora_rank", json!(1024)),
            ("o_groups", json!(8)),
            ("sliding_window", json!(128)),
            ("n_routed_experts", json!(384)),
            ("n_shared_experts", json!(1)),
            ("num_experts_per_tok", json!(6)),
            ("norm_topk_prob", json!(true)),
            ("kv_source_layer_ids", json!([2, 8, 14, 20])),
            ("index_source_layer_ids", json!([2, 8, 14, 20, 24, 28, 32, 36])),
            ("index_head_dim", json!(128)),
            ("index_topk", json!(512)),
            ("candidate_source_layer_id", json!(20)),
            ("candidate_topk_blocks", json!(2048)),
            ("candidate_block_size", json!(8)),
            ("hc_mult", json!(4)),
            ("hc_sinkhorn_iters", json!(20)),
            ("scoring_func", json!("sqrtsoftplus")),
            ("topk_method", json!("noaux_tc")),
            ("hidden_act", json!("silu")),
            ("attention_bias", json!(false)),
        ] {
            if self.other.get(name) != Some(&expected) {
                return Err(format!("unsupported DeepSeek text_config field {name}"));
            }
        }
        for (name, expected) in [
            ("swiglu_limit", 10.0),
            ("rms_norm_eps", 1e-20),
            ("routed_scaling_factor", 1.5),
            ("rope_theta", 10_000.0),
            ("compress_rope_theta", 160_000.0),
            ("hc_eps", 1e-6),
        ] {
            if self.other.get(name).and_then(serde_json::Value::as_f64) != Some(expected) {
                return Err(format!("unsupported DeepSeek text_config field {name}"));
            }
        }
        if self.rope_scaling.beta_fast != Some(32) || self.rope_scaling.beta_slow != Some(1)
            || self.compress_ratios[..2] != [0, 0]
            || self.compress_ratios[2..20].iter().any(|&ratio| ratio != 2)
            || self.compress_ratios[20..40].iter().any(|&ratio| ratio != 1)
        {
            return Err("unsupported DeepSeek RoPE or compression geometry".into());
        }
        Ok(())
    }

}

#[derive(Debug, Clone)]
pub struct DeepSeek41Tensor {
    /// Name as stored in this file.
    pub name: String,
    pub path: PathBuf,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub range: Range<u64>,
}

impl DeepSeek41Tensor {
    pub fn bytes(&self) -> u64 {
        self.range.end - self.range.start
    }

    fn matches(&self, dtype: &str, shape: &[usize]) -> bool {
        self.dtype == dtype && self.shape == shape
    }
}

#[derive(Debug)]
pub struct DeepSeek41Manifest {
    pub config: DeepSeek41Config,
    tensors: BTreeMap<String, DeepSeek41Tensor>,
    quant: BTreeMap<String, QuantSpec>,
    tables: [RowTableSpec; 2],
    files: Vec<PathBuf>,
    base_bytes: u64,
    table_bytes: StreamableTableBytes,
    woa8: BTreeMap<usize, u64>,
    woa8_savings: BTreeMap<usize, u64>,
}

impl DeepSeek41Manifest {
    pub fn inspect(checkpoint: &Path, include_mtp: bool) -> Result<Self, String> {
        let root = fs::canonicalize(checkpoint).map_err(|err| err.to_string())?;
        let config_path = checkpoint_file(&root, Path::new("config.json"))?;
        let config =
            DeepSeek41Config::parse(&fs::read(config_path).map_err(|err| err.to_string())?)?;
        let index = read_index(&root)?;
        let mut files: BTreeSet<_> = index.iter().flat_map(|map| map.values()).cloned().collect();
        if index.is_none() {
            list_safetensors(&root, Path::new(""), &mut files)?;
        }
        match root.join("engram").symlink_metadata() {
            Ok(_) => list_safetensors(&root, Path::new("engram"), &mut files)?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.to_string()),
        }

        let mut adopted = BTreeSet::new();
        let mut tensors = BTreeMap::new();
        let mut external = BTreeMap::new();
        let mut found = BTreeSet::new();
        for relative in files {
            if relative.extension().and_then(|ext| ext.to_str()) != Some("safetensors") {
                return Err(format!("invalid checkpoint shard {}", relative.display()));
            }
            let path = checkpoint_file(&root, &relative)?;
            let mut file =
                File::open(&path).map_err(|err| format!("{}: {err}", relative.display()))?;
            let header =
                Header::read(&mut file).map_err(|err| format!("{}: {err}", relative.display()))?;
            let sidecar = relative.starts_with("engram");
            for (name, value) in &header.entries {
                if let Some(expected) = index.as_ref().and_then(|map| map.get(name)) {
                    if expected != &relative {
                        return Err(format!("wrong shard for checkpoint tensor {name}"));
                    }
                    found.insert(name.clone());
                } else if index.is_some() && !sidecar {
                    return Err(format!("unindexed model tensor {name}"));
                }
                let key = name.strip_prefix("language_model.").unwrap_or(name);
                if !sidecar && (excluded(key) || (!include_mtp && key.starts_with("mtp."))) {
                    continue;
                }
                let entry: Entry = serde_json::from_value(value.clone())
                    .map_err(|err| format!("invalid tensor {name}: {err}"))?;
                if !sidecar && matches!(entry.dtype.as_str(), "F8_E4M3" | "F8_E8M0") {
                    return Err(format!(
                        "unpacked microscaling tensor in main shards: {name}"
                    ));
                }
                let byte_len = entry_bytes(&entry)
                    .ok_or_else(|| format!("invalid dtype or shape for {name}"))?;
                let range = header
                    .range(&entry, byte_len)
                    .map_err(|err| format!("invalid byte range for {name}: {err}"))?;
                let tensor = DeepSeek41Tensor {
                    name: name.clone(),
                    path: path.clone(),
                    dtype: entry.dtype,
                    shape: entry.shape,
                    range: range.start as u64..range.end as u64,
                };
                let selected = if sidecar { &mut external } else { &mut tensors };
                if selected.insert(key.to_owned(), tensor).is_some() {
                    return Err(format!("duplicate checkpoint tensor {key}"));
                }
                if !sidecar || key.contains(".engram.embed.") {
                    adopted.insert(root.join(&relative));
                }
            }
        }
        if let Some(index) = &index
            && let Some(name) = index.keys().find(|key| !found.contains(*key))
        {
            return Err(format!("missing checkpoint tensor {name}"));
        }

        let (tables, table_bytes) = engram_specs(&config, &tensors, &external)?;
        let quant = packed_projections(&tensors)?;
        let mut base_bytes = 0u64;
        let mut woa8_savings = BTreeMap::new();
        for (key, tensor) in &tensors {
            base_bytes = base_bytes
                .checked_add(tensor.bytes())
                .ok_or("checkpoint byte count overflows")?;
            if let Some(layer) = woa8_layer(key) {
                if layer >= config.num_hidden_layers
                    || tensor.dtype != "BF16"
                    || tensor.shape.len() != 2
                    || tensor.shape[1] % MX_GROUP != 0
                {
                    return Err(format!("invalid BF16 attention output weight {key}"));
                }
                let elements = tensor.bytes() / 2;
                woa8_savings.insert(layer, elements - elements / MX_GROUP as u64);
            }
        }
        Ok(Self {
            config,
            tensors,
            quant,
            tables,
            files: adopted.into_iter().collect(),
            base_bytes,
            table_bytes,
            woa8: BTreeMap::new(),
            woa8_savings,
        })
    }

    /// Main model tensors keyed by their name within the language model.
    pub fn tensors(&self) -> &BTreeMap<String, DeepSeek41Tensor> {
        &self.tensors
    }

    /// Layouts for tensors already packed in the checkpoint.
    pub fn quantization(&self, projection: &str) -> Option<QuantSpec> {
        self.quant.get(projection).copied()
    }

    /// Count the actual adopted layouts after re-encoding and output parity checks.
    pub fn resident_bytes(&self, woa8_enabled: bool) -> u64 {
        self.base_bytes
            - if woa8_enabled {
                self.woa8.values().sum::<u64>()
            } else {
                0
            }
    }

    /// Lower bound if every BF16 output projection can adopt the smaller layout.
    pub fn woa8_candidate_bytes(&self) -> u64 {
        self.base_bytes - self.woa8_savings.values().sum::<u64>()
    }

    pub fn streamable_table_bytes(&self) -> StreamableTableBytes {
        self.table_bytes
    }

    pub fn adopted_files(&self) -> Vec<PathBuf> {
        self.files.clone()
    }

    pub fn engram_table_specs(&self) -> [RowTableSpec; 2] {
        self.tables.clone()
    }

    /// Device bytes for weights and caller-projected execution buffers.
    pub fn device_projection_bytes(
        &self,
        woa8_enabled: bool,
        resident_tables: bool,
        runtime_bytes: u64,
    ) -> u64 {
        let tables = if resident_tables {
            self.table_bytes.resident
        } else {
            0
        };
        self.resident_bytes(woa8_enabled)
            .saturating_add(tables)
            .saturating_add(runtime_bytes)
    }

    /// Try 1x32 encodings and keep the original layer if a BF16 bit changes.
    pub fn woa8_reencode_layer(
        &self,
        layer: usize,
        bf16_bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<Woa8Encoded> {
        let weight = self
            .tensors
            .get(&format!("layers.{layer}.attn.wo_a.weight"))?;
        if !weight.matches("BF16", &[rows, cols]) || weight.bytes() != bf16_bytes.len() as u64 {
            return None;
        }
        let (weight_codes, scale_codes) = encode_woa8(bf16_bytes, cols)?;
        Some(Woa8Encoded {
            layer,
            rows,
            cols,
            weight_codes,
            scale_codes,
            source_path: weight.path.clone(),
            source_range: weight.range.clone(),
        })
    }

    /// Call after the native projection has passed stock output parity.
    pub fn adopt_woa8_layer(&mut self, encoded: &Woa8Encoded, stock_output_matches: bool) -> bool {
        let key = format!("layers.{}.attn.wo_a.weight", encoded.layer);
        let Some(weight) = self.tensors.get(&key) else {
            return false;
        };
        if weight.range != encoded.source_range || weight.path != encoded.source_path {
            return false;
        }
        if !stock_output_matches {
            self.woa8.remove(&encoded.layer);
            return false;
        }
        self.woa8
            .insert(encoded.layer, weight.bytes() - encoded.bytes());
        true
    }
}

type WeightIndex = BTreeMap<String, PathBuf>;

fn read_index(root: &Path) -> Result<Option<WeightIndex>, String> {
    let relative = Path::new("model.safetensors.index.json");
    match root.join(relative).symlink_metadata() {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.to_string()),
    }
    #[derive(Deserialize)]
    struct Index {
        weight_map: WeightIndex,
    }
    let path = checkpoint_file(root, relative)?;
    let bytes = fs::read(path).map_err(|err| err.to_string())?;
    serde_json::from_slice::<Index>(&bytes)
        .map(|index| Some(index.weight_map))
        .map_err(|err| err.to_string())
}

fn checkpoint_file(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "invalid relative checkpoint path {}",
            relative.display()
        ));
    }
    let path = root.join(relative);
    let resolved =
        fs::canonicalize(&path).map_err(|err| format!("{}: {err}", relative.display()))?;
    if !resolved.starts_with(root) || !resolved.is_file() {
        return Err(format!(
            "checkpoint file escapes root or is not a file: {}",
            relative.display()
        ));
    }
    Ok(resolved)
}

fn list_safetensors(
    root: &Path,
    relative: &Path,
    files: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|err| err.to_string())?;
    if !path.starts_with(root) {
        return Err(format!(
            "checkpoint directory escapes root: {}",
            relative.display()
        ));
    }
    for item in fs::read_dir(path).map_err(|err| err.to_string())? {
        let item = item.map_err(|err| err.to_string())?;
        let file = relative.join(item.file_name());
        if file.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            files.insert(file);
        }
    }
    Ok(())
}

fn excluded(key: &str) -> bool {
    key.starts_with("vision.")
        || key.starts_with("vision_tower.")
        || key.starts_with("aligner.")
        || matches!(key, "image_start" | "image_end" | "image_newline")
}

fn entry_bytes(entry: &Entry) -> Option<usize> {
    let size: usize = match entry.dtype.as_str() {
        "U8" | "I8" | "BOOL" | "F8_E4M3" | "F8_E8M0" => 1,
        "BF16" | "F16" | "U16" | "I16" => 2,
        "F32" | "U32" | "I32" => 4,
        "F64" | "U64" | "I64" => 8,
        _ => return None,
    };
    entry.shape.iter().try_fold(size, |bytes, &dim| {
        (dim != 0).then(|| bytes.checked_mul(dim)).flatten()
    })
}

fn woa8_layer(key: &str) -> Option<usize> {
    key.strip_prefix("layers.")?
        .strip_suffix(".attn.wo_a.weight")?
        .parse()
        .ok()
}

fn engram_specs(
    config: &DeepSeek41Config,
    main: &BTreeMap<String, DeepSeek41Tensor>,
    sidecar: &BTreeMap<String, DeepSeek41Tensor>,
) -> Result<([RowTableSpec; 2], StreamableTableBytes), String> {
    let mut tables = Vec::new();
    let mut byte_len = 0;
    let hidden = if config.num_hidden_layers == 4 { 64 } else { 5120 };
    let input = 24 * ENGRAM_WIDTH;
    let output = 5 * hidden;
    for (table_id, (layer, rows)) in config.engram_layer_ids.into_iter()
        .zip(config.engram_num_embeddings).enumerate()
    {
        let prefix = format!("layers.{layer}.engram");
        let get = |source, suffix, dtype, shape: &[usize]| {
            require_tensor(source, &format!("{prefix}.{suffix}"), dtype, shape)
        };
        get(main, "wkv.weight", "U32", &[output, input / 4])?;
        get(main, "wkv.scales", "U8", &[output, input / MX_GROUP])?;
        for (suffix, dtype, shape) in [
            ("wkv.weight", "F8_E4M3", [output, input]),
            ("wkv.scale", "F8_E8M0", [output / MX_GROUP, input / MX_GROUP]),
            ("q_weight", "BF16", [4, hidden]),
            ("k_weight", "BF16", [4, hidden]),
        ] {
            let key = format!("{prefix}.{suffix}");
            if sidecar.contains_key(&key) {
                get(sidecar, suffix, dtype, &shape)?;
            }
        }
        if main
            .keys()
            .any(|name| name.starts_with(&format!("{prefix}.embed.")))
            || main.contains_key(&format!("{prefix}.wkv.scale"))
            || sidecar.contains_key(&format!("{prefix}.wkv.scales"))
        {
            return Err(format!("unexpected Engram layout for layer {layer}"));
        }
        let rows_usize = usize::try_from(rows).map_err(|err| err.to_string())?;
        let weights = get(
            sidecar,
            "embed.weight",
            "F8_E4M3",
            &[rows_usize, ENGRAM_WIDTH],
        )?;
        let scales = get(
            sidecar,
            "embed.scale",
            "F8_E8M0",
            &[rows_usize, ENGRAM_WIDTH / MX_GROUP],
        )?;
        byte_len += weights.bytes() + scales.bytes();
        tables.push(RowTableSpec {
            table_id: table_id as u32,
            rows,
            extents: [(weights, ENGRAM_WIDTH), (scales, ENGRAM_WIDTH / MX_GROUP)]
                .map(|(tensor, bytes)| RowExtent {
                    path: tensor.path.clone(),
                    base: tensor.range.start,
                    stride: bytes as u64,
                    bytes,
                })
                .into(),
        });
    }
    Ok((
        tables.try_into().expect("two Engram tables"),
        StreamableTableBytes::same(byte_len),
    ))
}

fn require_tensor<'a>(
    source: &'a BTreeMap<String, DeepSeek41Tensor>,
    key: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<&'a DeepSeek41Tensor, String> {
    source
        .get(key)
        .filter(|tensor| tensor.matches(dtype, shape))
        .ok_or_else(|| format!("expected {key} with {dtype} shape {shape:?}"))
}

fn packed_projections(
    tensors: &BTreeMap<String, DeepSeek41Tensor>,
) -> Result<BTreeMap<String, QuantSpec>, String> {
    let mut result = BTreeMap::new();
    for (key, scale) in tensors {
        let Some(projection) = key.strip_suffix(".scales") else {
            continue;
        };
        let invalid = || format!("invalid MLX row-group layout for {projection}");
        let weight = tensors
            .get(&format!("{projection}.weight"))
            .ok_or_else(invalid)?;
        let (groups, scale_rows) = scale.shape.split_last().ok_or_else(invalid)?;
        let (words, weight_rows) = weight.shape.split_last().ok_or_else(invalid)?;
        if weight.dtype != "U32" || scale_rows != weight_rows || scale_rows.is_empty() {
            return Err(invalid());
        }
        let packed_bits = words.checked_mul(32).ok_or_else(invalid)?;
        let group_size = match scale.dtype.as_str() {
            "U8" => MX_GROUP,
            "BF16" => 64,
            _ => return Err(invalid()),
        };
        let input_cols = groups.checked_mul(group_size).ok_or_else(invalid)?;
        if input_cols == 0 || packed_bits % input_cols != 0 {
            return Err(invalid());
        }
        let bits = packed_bits / input_cols;
        let mode = match (scale.dtype.as_str(), bits) {
            ("U8", 8) => Mode::Mxfp8,
            ("U8", 4) => Mode::Mxfp4,
            ("BF16", 2 | 3) => {
                require_tensor(
                    tensors,
                    &format!("{projection}.biases"),
                    "BF16",
                    &scale.shape,
                )?;
                Mode::Affine
            }
            _ => return Err(invalid()),
        };
        let spec = QuantSpec {
            group_size: group_size as i32,
            bits: bits as i32,
            mode,
        };
        spec.validate()?;
        result.insert(projection.to_owned(), spec);
    }
    for (key, weight) in tensors {
        if let Some(projection) = key.strip_suffix(".weight")
            && weight.dtype == "U32"
            && !result.contains_key(projection)
        {
            return Err(format!("missing row-group scales for {projection}"));
        }
    }
    Ok(result)
}

/// E4M3 codes in row order and one E8M0 exponent per 32 columns.
#[derive(Debug)]
pub struct Woa8Encoded {
    layer: usize,
    rows: usize,
    cols: usize,
    weight_codes: Vec<u8>,
    scale_codes: Vec<u8>,
    source_path: PathBuf,
    source_range: Range<u64>,
}

impl Woa8Encoded {
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// View in MLX as little-endian U32 words of shape [rows, cols / 4].
    pub fn weight_codes(&self) -> &[u8] {
        &self.weight_codes
    }

    /// MLX U8 scales of shape [rows, cols / 32].
    pub fn scale_codes(&self) -> &[u8] {
        &self.scale_codes
    }

    pub fn bytes(&self) -> u64 {
        (self.weight_codes.len() + self.scale_codes.len()) as u64
    }
}

fn encode_woa8(source: &[u8], cols: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    if cols % MX_GROUP != 0 {
        return None;
    }
    let mut weights = Vec::with_capacity(source.len() / 2);
    let mut scales = Vec::with_capacity(source.len() / (2 * MX_GROUP));
    for group in source.chunks_exact(2 * MX_GROUP) {
        let bits: [u16; MX_GROUP] =
            std::array::from_fn(|col| u16::from_le_bytes([group[2 * col], group[2 * col + 1]]));
        let abs_max = bits.iter().map(|bits| bits & 0x7fff).max()?;
        if abs_max >= 0x7f80 {
            return None;
        }

        // Choose the smallest exponent whose E4M3 range covers the whole group.
        // F64 keeps both ends of the BF16 range exact while applying E8M0.
        let max = f64::from(from_bf16(abs_max));
        let mut exponent = (exponent_of(max) - 8).max(-127);
        let mut scale = power_of_two(exponent);
        if max > 448.0 * scale {
            exponent += 1;
            scale *= 2.0;
        }
        scales.push(u8::try_from(exponent + 127).ok()?);
        for bits in bits {
            let abs = f64::from(from_bf16(bits & 0x7fff));
            let code = encode_e4m3(abs / scale);
            let decoded = decode_e4m3(code) * scale;
            let sign = bits & 0x8000;
            if (to_bf16(decoded as f32) | sign) != bits {
                return None;
            }
            weights.push(code | ((sign >> 8) as u8));
        }
    }
    Some((weights, scales))
}

fn from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn exponent_of(value: f64) -> i32 {
    ((value.to_bits() >> 52) as i32) - 1023
}

fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn encode_e4m3(value: f64) -> u8 {
    let exponent = exponent_of(value);
    if exponent < -6 {
        (value * 512.0).round_ties_even() as u8
    } else {
        let mantissa = (value / power_of_two(exponent - 3)).round_ties_even() as u8;
        ((exponent + 6) as u8 * 8) + mantissa
    }
}

fn decode_e4m3(code: u8) -> f64 {
    let exponent = i32::from(code >> 3);
    let mantissa = f64::from(code & 7);
    if exponent == 0 {
        mantissa / 512.0
    } else {
        (8.0 + mantissa) * power_of_two(exponent - 10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woa8_preserves_bf16_subnormals_and_signed_zero() {
        let source: Vec<_> = [0x0001u16, 0x8040, 0x0000, 0x8000]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .cycle()
            .take(64)
            .collect();
        let (codes, scales) = encode_woa8(&source, 32).unwrap();
        assert_eq!(scales, [0]);
        assert_eq!(&codes[..4], &[8, 184, 0, 128]);
    }
}
