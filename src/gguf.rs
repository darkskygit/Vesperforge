//! GGUF metadata and tensor ranges. Tensor data is read separately during model loading.

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_char, c_void};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::{
    deepseek41_loader::PinnedShard,
    engram_stream::{EngramStreamBuilder, EngramStreamEngine, FilePool, StreamEmbed, StreamableTableBytes, TensorRange},
    ple::{self, Layout},
    text::TextError,
};

const EMBED_TENSOR: &str = "token_embd.weight";
const PLE_TENSOR: &str = "per_layer_token_embd.weight";

pub fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

struct Header {
    reader: BufReader<File>,
    length: u64,
}

impl Header {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn count(&mut self, item_size: u64) -> io::Result<u64> {
        let count = self.u64()?;
        if count > (self.length - self.reader.stream_position()?) / item_size {
            return Err(invalid("GGUF count extends past end of file"));
        }
        Ok(count)
    }

    fn string(&mut self) -> io::Result<String> {
        let size = self.count(1)?;
        let mut bytes = Vec::new();
        if self.reader.by_ref().take(size).read_to_end(&mut bytes)? as u64 != size {
            return Err(invalid("truncated GGUF string"));
        }
        String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 in GGUF string"))
    }

    fn value(&mut self, kind: u32, allow_array: bool) -> io::Result<Value> {
        Ok(match kind {
            0 => json!(u8::from_le_bytes(self.bytes()?)),
            1 => json!(i8::from_le_bytes(self.bytes()?)),
            2 => json!(u16::from_le_bytes(self.bytes()?)),
            3 => json!(i16::from_le_bytes(self.bytes()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.bytes()?)),
            6 => json!(f32::from_le_bytes(self.bytes()?)),
            7 => match self.bytes()? {
                [0] => Value::Bool(false),
                [1] => Value::Bool(true),
                _ => return Err(invalid("invalid GGUF boolean")),
            },
            8 => Value::String(self.string()?),
            9 if allow_array => {
                let element = self.u32()?;
                let width = match element {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    _ => return Err(invalid("invalid GGUF array type")),
                };
                let count = self.count(width)?;
                let values = (0..count)
                    .map(|_| self.value(element, false))
                    .collect::<io::Result<Vec<_>>>()?;
                Value::Array(values)
            }
            10 => json!(self.u64()?),
            11 => json!(i64::from_le_bytes(self.bytes()?)),
            12 => json!(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(invalid(format!("unsupported GGUF metadata type {kind}"))),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Encoding {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq4Nl = 20,
    I32 = 26,
    Bf16 = 30,
    Mxfp4 = 39,
}

impl Encoding {
    fn new(kind: u32) -> Option<Self> {
        Some(match kind {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::Iq4Nl,
            26 => Self::I32,
            30 => Self::Bf16,
            39 => Self::Mxfp4,
            _ => return None,
        })
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Iq4Nl => "IQ4_NL",
            Self::I32 => "I32",
            Self::Bf16 => "BF16",
            Self::Mxfp4 => "MXFP4",
        }
    }

    pub(crate) fn block(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 | Self::Iq4Nl => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Mxfp4 => (32, 17),
        }
    }
}

fn unsupported_type_name(kind: u32) -> &'static str {
    match kind {
        4 => "retired Q4_2",
        5 => "retired Q4_3",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        31 => "retired Q4_0_4_4",
        32 => "retired Q4_0_4_8",
        33 => "retired Q4_0_8_8",
        34 => "TQ1_0",
        35 => "TQ2_0",
        36 => "retired IQ4_NL_4_4",
        37 => "retired IQ4_NL_4_8",
        38 => "retired IQ4_NL_8_8",
        40 => "NVFP4",
        41 => "Q1_0",
        42 => "Q2_0 in upstream ggml or a non-standard/fork type",
        43 => "F8_E4M3",
        _ => "non-standard/fork type",
    }
}

#[derive(Debug)]
pub(crate) struct Tensor {
    pub(crate) name: String,
    pub(crate) dims: Vec<i32>,
    pub(crate) encoding: Encoding,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
}

#[derive(Debug)]
pub(crate) struct Shard {
    /// Opened once, with its identity taken before the header was read.
    pub(crate) pin: PinnedShard,
    pub(crate) tensors: Vec<Tensor>,
    data_offset: u64,
}

pub struct Checkpoint {
    metadata: BTreeMap<String, Value>,
    pub(crate) shards: Vec<Shard>,
    external_mtp: Option<ExternalMtp>,
}

struct ExternalMtp {
    path: PathBuf,
    trunk_layers: i32,
}

fn is_qwen4_architecture(architecture: &str) -> bool {
    matches!(architecture, "qwen4exp" | "qwen4_exp" | "qwen4moe" | "qwen4_moe" | "qwen4")
}

fn rope_interleaved(value: &Value) -> Result<bool, TextError> {
    if value.is_null() {
        return Ok(false);
    }
    value
        .as_bool()
        .ok_or_else(|| TextError::other("GGUF rope.interleaved must be a boolean".into()))
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self, TextError> {
        Self::read(path).map_err(|error| TextError::other(format!("{}: {error}", path.display())))
    }

    /// Open the main GGUF and attach a standalone Flash or Qwen4 NextN head.
    pub fn open_with_mtp(path: &Path, mtp: &Path) -> Result<Self, TextError> {
        if !is_gguf(path) {
            return Err(TextError::other(
                "--mtp-file requires a GGUF --model".into(),
            ));
        }
        let mut checkpoint = Self::open(path)?;
        checkpoint
            .attach_mtp(mtp)
            .map_err(|error| TextError::other(format!("--mtp-file {}: {error}", mtp.display())))?;
        Ok(checkpoint)
    }

    pub(crate) fn external_mtp_path(&self) -> Option<&Path> {
        self.external_mtp.as_ref().map(|mtp| mtp.path.as_path())
    }

    pub fn get(&self, key: &str) -> &Value {
        self.metadata.get(key).unwrap_or(&Value::Null)
    }

    pub fn architecture(&self) -> &str {
        self.get("general.architecture")
            .as_str()
            .unwrap_or_default()
    }

    fn read(path: &Path) -> io::Result<Self> {
        let mut metadata = BTreeMap::new();
        let mut shards = Vec::new();
        let mut names = BTreeSet::new();
        let mut unsupported = BTreeMap::new();
        let paths = shard_paths(path)?;
        for (index, path) in paths.iter().enumerate() {
            let (shard, entries) = read_shard(path, &mut unsupported)?;
            if paths.len() > 1
                && (entries.get("split.no").and_then(Value::as_u64) != Some(index as u64)
                    || entries.get("split.count").and_then(Value::as_u64)
                        != Some(paths.len() as u64))
            {
                return Err(invalid(format!(
                    "invalid GGUF split metadata in {}",
                    path.display()
                )));
            }
            if let (Some(expected), Some(actual)) = (
                metadata.get("general.architecture"),
                entries.get("general.architecture"),
            ) && expected != actual
            {
                return Err(invalid("GGUF shards declare different architectures"));
            }
            for (key, value) in entries {
                metadata.entry(key).or_insert(value);
            }
            for tensor in &shard.tensors {
                if !names.insert(tensor.name.clone()) {
                    return Err(invalid(format!("duplicate GGUF tensor {}", tensor.name)));
                }
            }
            shards.push(shard);
        }
        check_encodings(unsupported)?;
        let checkpoint = Self {
            metadata,
            shards,
            external_mtp: None,
        };
        if checkpoint.architecture().is_empty() {
            return Err(invalid("GGUF has no architecture"));
        }
        if checkpoint
            .get("split.count")
            .as_u64()
            .is_some_and(|count| count > 1 && count != paths.len() as u64)
            || checkpoint
                .get("split.tensors.count")
                .as_u64()
                .is_some_and(|count| count != names.len() as u64)
        {
            return Err(invalid("GGUF shard set is incomplete"));
        }
        Ok(checkpoint)
    }
}

fn check_encodings(unsupported: BTreeMap<u32, usize>) -> io::Result<()> {
    if unsupported.is_empty() {
        return Ok(());
    }
    let types = unsupported
        .into_iter()
        .map(|(id, count)| format!("{id} ({}): {count}", unsupported_type_name(id)))
        .collect::<Vec<_>>()
        .join(", ");
    Err(invalid(format!(
        "unsupported GGUF tensor types (tensor counts): {types}"
    )))
}

/// Return the complete ordered shard set for a GGUF checkpoint path.
pub fn shard_paths(path: &Path) -> io::Result<Vec<PathBuf>> {
    let Some((numbered, count)) = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .and_then(|name| name.rsplit_once("-of-"))
    else {
        return Ok(vec![path.to_owned()]);
    };
    let Some((base, index)) = numbered
        .rsplit_once('-')
        .filter(|(_, index)| index.len() == 5 && count.len() == 5)
    else {
        return Ok(vec![path.to_owned()]);
    };
    let (index, count) = index
        .parse::<u16>()
        .ok()
        .zip(count.parse::<u16>().ok())
        .filter(|&(index, count)| index > 0 && index <= count)
        .ok_or_else(|| invalid("invalid GGUF shard filename"))?;
    if count == 1 {
        debug_assert_eq!(index, 1);
        return Ok(vec![path.to_owned()]);
    }
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("gguf");
    Ok((1..=count)
        .map(|i| path.with_file_name(format!("{base}-{i:05}-of-{count:05}.{extension}")))
        .collect())
}

fn read_shard(
    path: &Path,
    unsupported: &mut BTreeMap<u32, usize>,
) -> io::Result<(Shard, BTreeMap<String, Value>)> {
    let pin = PinnedShard::open(path)?;
    let length = pin.identity.size;
    let mut header = Header {
        reader: BufReader::new(pin.file.try_clone()?),
        length,
    };
    if header.bytes()? != *b"GGUF" {
        return Err(invalid("invalid GGUF magic"));
    }
    match header.u32()? {
        2 | 3 => {}
        0x0300_0000 => return Err(invalid("big-endian GGUF is unsupported")),
        version => return Err(invalid(format!("unsupported GGUF version {version}"))),
    }
    let count = header.count(33)?;
    let entries = header.count(13)?;
    let mut metadata = BTreeMap::new();
    for _ in 0..entries {
        let key = header.string()?;
        let kind = header.u32()?;
        if metadata.insert(key, header.value(kind, true)?).is_some() {
            return Err(invalid("duplicate GGUF metadata key"));
        }
    }
    let align = match metadata.get("general.alignment") {
        None => 32,
        Some(value) => value
            .as_u64()
            .filter(|a| a.is_power_of_two() && *a <= u32::MAX.into())
            .ok_or_else(|| invalid("invalid GGUF alignment"))?,
    };
    let mut tensors = Vec::new();
    for _ in 0..count {
        let name = header.string()?;
        let rank = header.u32()?;
        if !(1..=4).contains(&rank) || name.is_empty() || name.as_bytes().contains(&0) {
            return Err(invalid("invalid GGUF tensor name or rank"));
        }
        let mut dims = (0..rank)
            .map(|_| {
                i32::try_from(header.u64()?)
                    .ok()
                    .filter(|&dim| dim > 0)
                    .ok_or_else(|| invalid("invalid GGUF tensor dimension"))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let kind = header.u32()?;
        let offset = header.u64()?;
        let Some(encoding) = Encoding::new(kind) else {
            *unsupported.entry(kind).or_default() += 1;
            continue;
        };
        let (block, block_bytes) = encoding.block();
        let columns = dims[0] as u64;
        if columns % block != 0 || offset % align != 0 {
            return Err(invalid(format!("misaligned GGUF tensor {name}")));
        }
        let bytes = dims[1..]
            .iter()
            .try_fold(columns / block * block_bytes, |bytes, &dim| {
                bytes
                    .checked_mul(dim as u64)
                    .ok_or_else(|| invalid("GGUF tensor size overflow"))
            })?;
        dims.reverse();
        tensors.push(Tensor {
            name,
            dims,
            encoding,
            offset,
            bytes,
        });
    }
    let data = header
        .reader
        .stream_position()?
        .checked_add(align - 1)
        .ok_or_else(|| invalid("GGUF data offset overflow"))?
        & !(align - 1);
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let mut end = data;
    for tensor in &mut tensors {
        tensor.offset = data
            .checked_add(tensor.offset)
            .filter(|&offset| offset >= end)
            .ok_or_else(|| invalid("overlapping GGUF tensor ranges"))?;
        end = tensor
            .offset
            .checked_add(tensor.bytes)
            .filter(|&end| end <= length)
            .ok_or_else(|| invalid(format!("truncated GGUF tensor {}", tensor.name)))?;
    }
    Ok((
        Shard {
            pin,
            tensors,
            data_offset: data,
        },
        metadata,
    ))
}

impl Checkpoint {
    pub fn is_glm(&self) -> bool {
        matches!(self.architecture(), "glm5-next" | "glm5_next")
    }

    pub fn is_flash_next(&self) -> bool {
        is_qwen4_architecture(self.architecture())
            && self.arch("embedding_length").as_u64() == Some(2560)
    }

    pub(crate) fn is_qwen4_moe(&self) -> bool {
        is_qwen4_architecture(self.architecture())
            && self.arch("embedding_length").as_u64() == Some(2048)
    }

    pub fn strings(&self, key: &str) -> Result<Vec<&str>, TextError> {
        self.get(key)
            .as_array()
            .ok_or_else(|| TextError::other(format!("GGUF is missing {key}")))?
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| TextError::other(format!("GGUF {key} must contain strings")))
            })
            .collect()
    }

    pub fn eos_ids(&self) -> Result<Vec<u32>, TextError> {
        let vocab = self.vocab_size()?;
        let mut ids = Vec::new();
        for key in ["eos_token_id", "eot_token_id", "eom_token_id"] {
            if let Some(value) = self.metadata.get(&format!("tokenizer.ggml.{key}")) {
                let id = value
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .filter(|&id| (id as usize) < vocab)
                    .ok_or_else(|| TextError::other(format!("invalid GGUF {key}")))?;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        if ids.is_empty() {
            return Err(TextError::other("GGUF has no EOS token".into()));
        }
        Ok(ids)
    }

    fn vocab_size(&self) -> Result<usize, TextError> {
        self.get("tokenizer.ggml.tokens")
            .as_array()
            .map(Vec::len)
            .filter(|&len| len != 0 && len <= i32::MAX as usize)
            .ok_or_else(|| TextError::other("invalid GGUF vocabulary".into()))
    }

    fn arch(&self, key: &str) -> &Value {
        self.get(&format!("{}.{key}", self.architecture()))
    }

    fn uint(&self, key: &str) -> Result<i32, TextError> {
        self.arch(key)
            .as_u64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| {
                TextError::other(format!(
                    "invalid or missing GGUF {}.{key}",
                    self.architecture()
                ))
            })
    }

    fn uint_or(&self, key: &str, default: i32) -> Result<i32, TextError> {
        if self.arch(key).is_null() {
            Ok(default)
        } else {
            self.uint(key)
        }
    }

    fn has(&self, name: &str) -> bool {
        self.shards
            .iter()
            .any(|shard| shard.tensors.iter().any(|tensor| tensor.name == name))
    }

    pub fn has_mtp(&self) -> bool {
        self.shards.iter().any(|shard| {
            shard
                .tensors
                .iter()
                .any(|tensor| tensor.name.ends_with(".nextn.eh_proj.weight"))
        })
    }

    fn trunk_layers(&self) -> Result<i32, TextError> {
        if let Some(mtp) = &self.external_mtp {
            return Ok(mtp.trunk_layers);
        }
        let count = self.uint("block_count")?;
        let draft = self.uint_or("nextn_predict_layers", i32::from(self.has_mtp()))?;
        if count <= draft || draft > 1 {
            return Err(TextError::other(
                "unsupported GGUF block count or draft depth".into(),
            ));
        }
        Ok(count - draft)
    }

    fn attach_mtp(&mut self, path: &Path) -> Result<(), TextError> {
        if !is_qwen4_architecture(self.architecture()) {
            return Err(TextError::other(
                "an external GGUF head requires Flash-Next or Qwen4 MoE".into(),
            ));
        }
        let main_shapes: BTreeMap<_, _> = self
            .shards
            .iter()
            .flat_map(|shard| &shard.tensors)
            .map(|tensor| (tensor.name.as_str(), tensor.dims.as_slice()))
            .collect();
        if self.uint_or("nextn_predict_layers", 0)? != 0
            || main_shapes
                .keys()
                .any(|name| name.starts_with("blk.") && name.contains(".nextn."))
        {
            return Err(TextError::other(
                "the main GGUF already contains an MTP head".into(),
            ));
        }
        let trunk_layers = self.trunk_layers()?;
        let path = std::path::absolute(path).map_err(|err| TextError::other(err.to_string()))?;
        let (mut shard, metadata) = (|| -> io::Result<_> {
            let mut unsupported = BTreeMap::new();
            let (shard, metadata) = read_shard(&path, &mut unsupported)?;
            check_encodings(unsupported)?;
            shard.pin.verify()?;
            Ok((shard, metadata))
        })()
        .map_err(|err| TextError::other(err.to_string()))?;
        if metadata
            .get("split.no")
            .is_some_and(|n| n.as_u64() != Some(0))
            || metadata
                .get("split.count")
                .is_some_and(|n| n.as_u64() != Some(1))
            || metadata
                .get("split.tensors.count")
                .is_some_and(|n| n.as_u64() != Some(shard.tensors.len() as u64))
        {
            return Err(TextError::other(
                "the external GGUF head must be one complete file".into(),
            ));
        }
        let architecture = metadata.get("general.architecture").unwrap_or(&Value::Null);
        let arch = architecture.as_str().unwrap_or(self.architecture());
        if (!architecture.is_null() && architecture.as_str().is_none())
            || !is_qwen4_architecture(arch)
        {
            return Err(TextError::other(
                "the external GGUF head declares an incompatible architecture".into(),
            ));
        }
        for key in [
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "attention.indexer.head_count",
            "attention.indexer.key_length",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "expert_shared_feed_forward_length",
            "hyper_connection.count",
            "hyper_connection.low_rank",
            "rope.dimension_count",
        ] {
            let base = self.arch(key);
            if !base.is_null()
                && metadata
                    .get(&format!("{arch}.{key}"))
                    .is_some_and(|v| v != base)
            {
                return Err(TextError::other(format!(
                    "external GGUF head geometry differs at {key}"
                )));
            }
        }
        let external_rope = metadata
            .get(&format!("{arch}.rope.interleaved"))
            .unwrap_or(&Value::Null);
        if rope_interleaved(self.arch("rope.interleaved"))? != rope_interleaved(external_rope)? {
            return Err(TextError::other(
                "external GGUF head geometry differs at rope.interleaved".into(),
            ));
        }

        let prefix = format!("blk.{trunk_layers}.");
        let eh_proj = format!("{prefix}nextn.eh_proj.weight");
        let hidden = self.uint("embedding_length")?;
        let combined = hidden
            .checked_mul(2)
            .ok_or_else(|| TextError::other("invalid GGUF MTP embedding width".into()))?;
        let mut names = BTreeSet::new();
        let mut imports = BTreeMap::new();
        for tensor in &shard.tensors {
            let name = tensor.name.as_str();
            let shared = matches!(
                name,
                EMBED_TENSOR | "output.weight" | "output_norm.weight"
            );
            if !names.insert(name) || (!shared && main_shapes.contains_key(name)) {
                return Err(TextError::other(format!(
                    "duplicate GGUF tensor {name}"
                )));
            }
            if shared {
                let main_shape = match main_shapes.get(name) {
                    None if name == "output.weight" => main_shapes.get(EMBED_TENSOR),
                    shape => shape,
                }
                .ok_or_else(|| {
                    TextError::other(format!(
                        "external GGUF shared tensor {name} has no main counterpart"
                    ))
                })?;
                if tensor.dims.as_slice() != *main_shape {
                    return Err(TextError::other(format!(
                        "external GGUF shared tensor {name} has shape {:?}, expected {main_shape:?}",
                        tensor.dims
                    )));
                }
                continue;
            }
            if !name.starts_with(&prefix) {
                return Err(TextError::other(format!(
                    "external GGUF tensor {} must belong to layer {trunk_layers}",
                    tensor.name
                )));
            }
            if tensor.name == eh_proj && tensor.dims.as_slice() != [hidden, combined] {
                return Err(TextError::other(format!(
                    "invalid GGUF MTP geometry for {eh_proj}"
                )));
            }
            let specs = self.import_specs(tensor, trunk_layers, true)?;
            if specs.is_empty() {
                return Err(TextError::other(format!(
                    "unsupported external GGUF tensor {}",
                    tensor.name
                )));
            }
            for spec in specs {
                if imports.insert(spec.name.clone(), spec.dims).is_some() {
                    return Err(TextError::other(format!(
                        "duplicate GGUF MTP weight {}",
                        spec.name
                    )));
                }
            }
        }
        if !names.contains(eh_proj.as_str()) {
            return Err(TextError::other(format!(
                "missing GGUF MTP tensor {eh_proj}"
            )));
        }
        if main_shapes.keys().any(|name| name.starts_with(&prefix)) {
            return Err(TextError::other(format!(
                "the main GGUF already uses layer {trunk_layers}"
            )));
        }
        self.check_external_mtp_shapes(imports)?;
        shard
            .tensors
            .retain(|tensor| tensor.name.starts_with(&prefix));
        self.shards.push(shard);
        self.external_mtp = Some(ExternalMtp { path, trunk_layers });
        Ok(())
    }

    fn check_external_mtp_shapes(
        &self,
        mut imports: BTreeMap<String, Vec<i32>>,
    ) -> Result<(), TextError> {
        let product = |a: i32, b: i32| {
            a.checked_mul(b)
                .filter(|&n| n > 0)
                .ok_or_else(|| TextError::other("invalid GGUF MTP geometry".into()))
        };
        let hidden = self.uint("embedding_length")?;
        let hc = self.uint("hyper_connection.count")?;
        let rank = self.uint("hyper_connection.low_rank")?;
        let streams = product(hidden, hc)?;
        let head = self.uint_or(
            "attention.key_length",
            self.uint("rope.dimension_count")?.saturating_mul(4),
        )?;
        let q = product(self.uint("attention.head_count")?, head)?;
        let kv = product(self.uint("attention.head_count_kv")?, head)?;
        let index = self.uint("attention.indexer.key_length")?;
        let index_q = product(self.uint("attention.indexer.head_count")?, index)?;
        let experts = self.uint("expert_count")?;
        let inner = self.uint("expert_feed_forward_length")?;
        let shared = self.uint_or("expert_shared_feed_forward_length", inner)?;
        let split_index =
            !imports.contains_key("mtp.layers.0.self_attn.indexer.index_qk_proj.weight");
        let mut check = |name: &str,
                         expected: &[i32],
                         alternate: Option<&[i32]>,
                         required: bool| {
            let name = format!("mtp.{name}");
            match imports.remove(&name) {
                Some(shape)
                    if shape.as_slice() == expected || alternate == Some(shape.as_slice()) =>
                {
                    Ok(())
                }
                Some(shape) => Err(TextError::other(format!(
                    "invalid GGUF MTP geometry for {name}: expected {expected:?}, found {shape:?}"
                ))),
                None if !required => Ok(()),
                None => Err(TextError::other(format!("missing GGUF MTP weight {name}"))),
            }
        };
        let shapes: &[(&str, &[i32])] = &[
            ("fc_embedding.weight", &[hidden, hidden]),
            ("fc_hidden.weight", &[hidden, hidden]),
            ("pre_fc_norm_embedding.weight", &[hidden]),
            ("pre_fc_norm_hidden.weight", &[streams]),
            (
                "layers.0.self_attn.q_proj.weight",
                &[product(q, 2)?, hidden],
            ),
            ("layers.0.self_attn.k_proj.weight", &[kv, hidden]),
            ("layers.0.self_attn.v_proj.weight", &[kv, hidden]),
            ("layers.0.self_attn.o_proj.weight", &[hidden, q]),
            ("layers.0.self_attn.q_norm.weight", &[head]),
            ("layers.0.self_attn.k_norm.weight", &[head]),
            ("layers.0.self_attn.indexer.q_layernorm.weight", &[index]),
            ("layers.0.self_attn.indexer.k_layernorm.weight", &[index]),
            ("layers.0.mlp.gate.weight", &[experts, hidden]),
            (
                "layers.0.mlp.switch_mlp.gate_proj.weight",
                &[experts, inner, hidden],
            ),
            (
                "layers.0.mlp.switch_mlp.up_proj.weight",
                &[experts, inner, hidden],
            ),
            (
                "layers.0.mlp.switch_mlp.down_proj.weight",
                &[experts, hidden, inner],
            ),
            (
                "layers.0.mlp.shared_expert.gate_proj.weight",
                &[shared, hidden],
            ),
            (
                "layers.0.mlp.shared_expert.up_proj.weight",
                &[shared, hidden],
            ),
            (
                "layers.0.mlp.shared_expert.down_proj.weight",
                &[hidden, shared],
            ),
            ("layers.0.mlp.shared_expert_gate.weight", &[1, hidden]),
        ];
        for &(name, shape) in shapes {
            check(name, shape, None, true)?;
        }
        let indexer = "layers.0.self_attn.indexer";
        if split_index {
            check(
                &format!("{indexer}.q_part.weight"),
                &[index_q, hidden],
                None,
                true,
            )?;
            check(
                &format!("{indexer}.k_part.weight"),
                &[index, hidden],
                None,
                true,
            )?;
        } else {
            let rows = index_q
                .checked_add(index)
                .ok_or_else(|| TextError::other("invalid GGUF MTP indexer width".into()))?;
            check(
                &format!("{indexer}.index_qk_proj.weight"),
                &[rows, hidden],
                None,
                true,
            )?;
        }
        for (site, inject) in [
            ("hyper_connection_mixer", false),
            ("layers.0.attn_hyper_connection", true),
            ("layers.0.mlp_hyper_connection", true),
        ] {
            check(
                &format!("{site}.hc_norm.weight"),
                &[streams],
                Some(&[hc, hidden]),
                true,
            )?;
            check(
                &format!("{site}.input_mix_weight_down.weight"),
                &[rank, streams],
                None,
                true,
            )?;
            check(
                &format!("{site}.input_mix_weight_up.weight"),
                &[streams, rank],
                None,
                true,
            )?;
            if inject {
                check(
                    &format!("{site}.block_inject_weight.weight"),
                    &[hc, streams],
                    None,
                    true,
                )?;
            }
        }
        for name in [
            "norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
        ] {
            check(name, &[hidden], None, false)?;
        }
        check(
            "layers.0.mlp.gate.e_score_correction_bias",
            &[experts],
            None,
            false,
        )?;
        if let Some((name, _)) = imports.first_key_value() {
            return Err(TextError::other(format!(
                "unexpected GGUF MTP weight {name}"
            )));
        }
        Ok(())
    }

    fn layers(&self, count: i32, sparse: &'static str) -> Result<Vec<&'static str>, TextError> {
        let recurrent = self.arch("attention.recurrent_layers").as_array();
        let kv = self.arch("attention.head_count_kv").as_array();
        if recurrent
            .or(kv)
            .is_some_and(|values| values.len() < count as usize)
        {
            return Err(TextError::other(
                "GGUF layer table is shorter than its block count".into(),
            ));
        }
        let interval = self.uint_or("full_attention_interval", 4)?;
        if interval == 0 {
            return Err(TextError::other("GGUF attention interval is zero".into()));
        }
        Ok((0..count)
            .map(|layer| {
                let linear = recurrent
                    .map(|values| values[layer as usize].as_bool() == Some(true))
                    .or_else(|| kv.map(|values| values[layer as usize].as_u64() == Some(0)))
                    .unwrap_or((layer + 1) % interval != 0);
                if linear { "linear_attention" } else { sparse }
            })
            .collect())
    }

    fn rms_epsilon(&self, want: f64) -> Result<f64, TextError> {
        let key = self.arch("attention.layer_norm_rms_epsilon");
        if let Some(value) = key.as_f64()
            && (value - want).abs() <= want * f64::from(f32::EPSILON)
        {
            return Ok(want);
        }
        Err(TextError::other("unsupported GGUF RMSNorm epsilon".into()))
    }

    /// Build the text engine configuration from GGUF metadata.
    pub fn config(&self) -> Result<Value, TextError> {
        let architecture = self.architecture();
        let width = self.uint("embedding_length")?;
        let layers = self.trunk_layers()?;
        let context = self.uint("context_length")?;
        if context == 0 {
            return Err(TextError::other("GGUF context length is zero".into()));
        }
        let vocab = self.vocab_size()?;
        let eos = self.eos_ids()?;
        let heads = self.uint("attention.head_count")?;
        let tied = !self.has("output.weight");
        let norm_topk = self.arch("expert_weights_norm").as_bool().unwrap_or(true);
        let quantization = json!({"group_size": 32, "bits": 4, "mode": "affine"});
        if self.is_glm() {
            let layers_types = self.layers(layers, "deepseek_sparse_attention")?;
            let dense = self.uint("leading_dense_block_count")?;
            let mlp_layers = (0..layers)
                .map(|layer| if layer < dense { "dense" } else { "sparse" })
                .collect::<Vec<_>>();
            let head_layout = self.arch("attention.indexer.types").as_array();
            let indexer_types = (0..layers as usize)
                .map(|layer| {
                    if head_layout
                        .and_then(|types| types.get(layer))
                        .and_then(Value::as_bool)
                        == Some(false)
                    {
                        "shared"
                    } else {
                        "full"
                    }
                })
                .collect::<Vec<_>>();
            let swiglu = self
                .arch("swiglu_clamp_exp")
                .get(0)
                .and_then(Value::as_f64)
                .unwrap_or(10.0);
            let f64_or = |key: &str, expected: f64| {
                self.arch(key).as_f64().map_or(expected, |value| {
                    if (value - expected).abs() <= expected.abs() * f64::from(f32::EPSILON) {
                        expected
                    } else {
                        value
                    }
                })
            };
            let mut text = json!({
                    "model_type": "glm5_next_text", "max_position_embeddings": context, "vocab_size": vocab,
                    "hidden_size": width, "num_hidden_layers": layers, "num_attention_heads": heads,
                    "n_routed_experts": self.uint("expert_count")?, "n_shared_experts": self.uint("expert_shared_count")?,
                    "num_experts_per_tok": self.uint("expert_used_count")?,
                    "hc_mult": self.uint("hyper_connection.count")?,
                    "hc_sinkhorn_iters": self.uint("hyper_connection.sinkhorn_iterations")?,
                    "first_k_dense_replace": dense, "q_lora_rank": self.uint("attention.q_lora_rank")?,
                    "kv_lora_rank": self.uint("attention.kv_lora_rank")?,
            });
            let attention = json!({
                    "qk_nope_head_dim": self.uint("attention.key_length_mla")?,
                    "qk_rope_head_dim": self.uint("rope.dimension_count")?,
                    "v_head_dim": self.uint("attention.value_length_mla")?,
                    "index_n_heads": self.uint("attention.indexer.head_count")?,
                    "index_head_dim": self.uint("attention.indexer.key_length")?,
                    "index_topk": self.uint("attention.indexer.top_k")?, "index_kpool": self.uint("attention.indexer.kpool")?,
                    "index_kpool_always_select_tail": self.arch("attention.indexer.kpool_select_tail").as_bool().unwrap_or(true),
                    "index_kpool_compress": true, "n_group": self.uint_or("expert_group_count", 1)?,
            });
            let misc = json!({
                    "norm_topk_prob": norm_topk, "mla_use_nope": true, "mhc": true, "tie_word_embeddings": tied,
                    "routed_scaling_factor": f64_or("expert_weights_scale", 2.5), "rms_norm_eps": self.rms_epsilon(1e-5)?,
                    "hc_eps": f64_or("hyper_connection.epsilon", 1e-6), "swiglu_limit": swiglu,
                    "layer_types": layers_types, "mlp_layer_types": mlp_layers, "indexer_types": indexer_types,
                    "linear_attn_config": {
                        "num_heads": heads, "head_dim": self.uint("kda.head_dim")?,
                        "short_conv_kernel_size": self.uint("ssm.conv_kernel")?,
                        "gate_lower_bound": f64_or("kda.gate_lower_bound", -5.0),
                    },
            });
            let text = text.as_object_mut().unwrap();
            text.extend(attention.as_object().unwrap().clone());
            text.extend(misc.as_object().unwrap().clone());
            return Ok(json!({"model_type":"glm5_next", "text_config":text,
                             "quantization":quantization, "eos_token_id":eos}));
        }

        let family = match architecture {
            "qwen35" | "qwen3_5" => "qwen3_5",
            arch if is_qwen4_architecture(arch) => {
                if width == 2048 {
                    "qwen4_moe"
                } else {
                    "qwen4_exp"
                }
            }
            _ => {
                return Err(TextError::other(format!(
                    "unsupported GGUF architecture {architecture}"
                )));
            }
        };
        let moe = family != "qwen3_5";
        let rotary = self.uint("rope.dimension_count")?;
        let dim = self.uint_or("attention.key_length", rotary.saturating_mul(4))?;
        let value_heads = self.uint("ssm.time_step_rank")?;
        if dim == 0 || value_heads == 0 || heads == 0 {
            return Err(TextError::other("invalid GGUF head dimensions".into()));
        }
        let rope_kind = self
            .arch("rope.scaling.type")
            .as_str()
            .filter(|&kind| kind != "none");
        let sections = match self
            .arch("rope.dimension_sections")
            .as_array()
            .map(Vec::as_slice)
        {
            Some([a, b, c]) | Some([a, b, c, Value::Number(_)]) => {
                [a.clone(), b.clone(), c.clone()]
            }
            None => [json!(11), json!(11), json!(10)],
            _ => return Err(TextError::other("invalid GGUF rotary sections".into())),
        };
        let mut text = json!({
            "model_type": format!("{family}_text"), "max_position_embeddings": context,
            "vocab_size": vocab, "hidden_size": width, "num_hidden_layers": layers,
            "num_attention_heads": heads, "num_key_value_heads": self.uint("attention.head_count_kv")?,
            "head_dim": dim, "linear_num_key_heads": self.uint("ssm.group_count")?,
            "linear_num_value_heads": value_heads, "linear_key_head_dim": self.uint("ssm.state_size")?,
            "linear_value_head_dim": self.uint("ssm.inner_size")? / value_heads,
            "linear_conv_kernel_dim": self.uint("ssm.conv_kernel")?, "norm_topk_prob": norm_topk,
            "layer_types": self.layers(layers, "full_attention")?, "rms_norm_eps": self.rms_epsilon(1e-6)?,
            "tie_word_embeddings": tied, "intermediate_size": self.arch("feed_forward_length"),
            "full_attention_interval": self.uint_or("full_attention_interval", 4)?,
            "attn_output_gate": true, "output_gate_type": "swish",
        });
        text["rope_parameters"] = json!({
                "rope_theta": self.arch("rope.freq_base"), "partial_rotary_factor": f64::from(rotary) / f64::from(dim),
                "mrope_interleaved": true, "mrope_section": sections, "rope_type": rope_kind,
                "factor": self.arch("rope.scaling.factor"),
                "original_max_position_embeddings": self.arch("rope.scaling.original_context_length"),
        });
        if moe {
            let ple = self.ple_layers()?;
            let compress = self.arch("attention.compress_ratios");
            let ratio = compress
                .as_array()
                .and_then(|values| values.iter().find_map(|v| v.as_u64().filter(|&n| n != 0)))
                .unwrap_or(4);
            let extra = json!({
                "hc_count": self.uint("hyper_connection.count")?, "hc_lowrank": self.uint("hyper_connection.low_rank")?,
                "num_experts": self.uint("expert_count")?, "num_experts_per_tok": self.uint("expert_used_count")?,
                "moe_intermediate_size": self.uint("expert_feed_forward_length")?,
                "shared_expert_intermediate_size": self.uint_or("expert_shared_feed_forward_length",
                    self.uint("expert_feed_forward_length")?)?,
                "ple_layer_ids": ple.iter().map(|i| i + 1).collect::<Vec<_>>(),
                "ngram_size": self.uint("ple.ngram_size")?, "heads_per_ngram": self.uint("ple.heads_per_ngram")?,
                "ngram_vocab_size_base": if width == 2048 { 10_000_000 } else { 20_000_000 },
                "ple_embed_dim": width, "ple_conv_kernel_size": self.uint("ple.conv_kernel")?,
                "split_ngram_parts": 128, "make_ngram_vocab_size_divisible_by": if width == 2048 { 512 } else { 128 },
                "indexer_budget": self.uint("attention.indexer.top_k")?, "indexer_compress_ratio": ratio,
                "indexer_head_dim": self.uint("attention.indexer.key_length")?, "indexer_kv_heads": 1,
                "indexer_n_heads": self.uint("attention.indexer.head_count")?,
            });
            text.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
        }
        Ok(
            json!({"model_type": family, "text_config": text, "quantization": quantization, "eos_token_id": eos}),
        )
    }

    fn ple_layers(&self) -> Result<Vec<i32>, TextError> {
        if self.arch("ple.layers").is_null() {
            return Ok(Vec::new());
        }
        self.arch("ple.layers")
            .as_array()
            .ok_or_else(|| TextError::other("invalid GGUF PLE layer list".into()))?
            .iter()
            .map(|layer| {
                layer
                    .as_u64()
                    .and_then(|layer| i32::try_from(layer).ok())
                    .filter(|&layer| layer < i32::MAX)
                    .ok_or_else(|| TextError::other("invalid GGUF PLE layer".into()))
            })
            .collect()
    }

    fn ple_head_count(&self) -> Result<usize, TextError> {
        let orders = self
            .uint("ple.ngram_size")?
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or_else(|| TextError::other("invalid GGUF ple.ngram_size".into()))?;
        let per_order = self.uint("ple.heads_per_ngram")?;
        orders
            .checked_mul(per_order)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| TextError::other("invalid GGUF PLE head count".into()))
    }

    pub(crate) fn file_bytes(&self) -> Result<u64, TextError> {
        self.shards.iter().try_fold(0u64, |sum, shard| {
            let length = shard
                .pin
                .file
                .metadata()
                .map_err(|err| TextError::other(err.to_string()))?
                .len();
            sum.checked_add(length)
                .ok_or_else(|| TextError::other("GGUF checkpoint is too large".into()))
        })
    }

    /// Visit the source tensor header entries without reading weight payloads.
    pub fn visit_tensor_encodings(&self, mut visit: impl FnMut(&str, &[i32], &'static str, u64)) {
        for tensor in self.shards.iter().flat_map(|shard| &shard.tensors) {
            visit(&tensor.name, &tensor.dims, tensor.encoding.name(), tensor.bytes);
        }
    }

    /// On-disk bytes of the opened source shards.
    pub fn source_file_bytes(&self) -> Result<u64, TextError> {
        self.file_bytes()
    }

    /// Visit the import layout before joined projections and streamed tables are installed.
    pub fn visit_import_encodings(
        &self,
        mtp: bool,
        mut visit: impl FnMut(&str, &'static str, String, u64),
    ) -> Result<(), TextError> {
        let layers = self.trunk_layers()?;
        for tensor in self.shards.iter().flat_map(|shard| &shard.tensors) {
            for spec in self.import_specs(tensor, layers, mtp)? {
                let (elements, kind) = spec.repacked_layout(tensor.encoding);
                let encoding = match kind {
                    RepackedKind::Iq4Nl => "IQ4_NL".to_owned(),
                    RepackedKind::Mxfp4 => "MXFP4".to_owned(),
                    RepackedKind::Dense { .. } if tensor.encoding == Encoding::I32 => "I32".to_owned(),
                    RepackedKind::Dense { elem_bytes: 4 } => "F32".to_owned(),
                    RepackedKind::Dense { .. } => "BF16".to_owned(),
                    RepackedKind::Affine { group, bits } => format!("affine-g{group}-b{bits}"),
                };
                visit(&spec.name, tensor.encoding.name(), encoding, repacked_bytes(kind, elements));
            }
        }
        Ok(())
    }

    /// Estimate the bytes occupied by the checkpoint after repacking.
    pub fn resident_bytes(&self) -> u64 {
        self.shards
            .iter()
            .flat_map(|shard| &shard.tensors)
            .map(Tensor::resident_bytes)
            .fold(0, u64::saturating_add)
    }

    /// Provable lower bound on the resident weight bytes imported for `mtp`, using the same
    /// import plan and per-tensor output layout rules as `native/gguf_repack.hpp` (including
    /// `Q6_K` 6-bit/g32 output heads, `F32 -> BF16` / explicit `FLOAT32` casts, and joined
    /// MLA/indexer pairs). Tied output aliases share backing buffers and add zero bytes.
    pub fn resident_bytes_for(&self, mtp: bool) -> Result<u64, TextError> {
        let layers = self.trunk_layers()?;
        let glm = self.is_glm();
        let flash = !glm && !matches!(self.architecture(), "qwen35" | "qwen3_5");
        let mut entries: BTreeMap<String, (u64, RepackedKind)> = BTreeMap::new();
        for shard in &self.shards {
            for tensor in &shard.tensors {
                for spec in self.import_specs(tensor, layers, mtp)? {
                    let (elements, kind) = spec.repacked_layout(tensor.encoding);
                    entries.insert(spec.name, (elements, kind));
                }
            }
        }
        // Account for `vf_gguf_join` (`native/gguf_repack.hpp::combine`) replacing pair entries.
        let mut total = 0u64;
        if glm || flash {
            let trunk = if glm { "model.language_model" } else { "language_model.model" };
            for layer in 0..layers + i32::from(mtp) {
                let prefix = if flash && layer == layers {
                    "mtp.layers.0.self_attn.".to_owned()
                } else {
                    format!("{trunk}.layers.{layer}.self_attn.")
                };
                let (first_key, second_key) = if glm {
                    (format!("{prefix}k_b_proj.weight"), format!("{prefix}v_b_proj.weight"))
                } else {
                    (
                        format!("{prefix}indexer.q_part.weight"),
                        format!("{prefix}indexer.k_part.weight"),
                    )
                };
                if entries.contains_key(&first_key) && entries.contains_key(&second_key) {
                    let (e1, k1) = entries.remove(&first_key).unwrap();
                    let (e2, k2) = entries.remove(&second_key).unwrap();
                    let combined_kind = if glm {
                        RepackedKind::Affine { group: 64, bits: 8 }
                    } else if matches!(k1, RepackedKind::Affine { .. } | RepackedKind::Mxfp4) && k1 == k2 {
                        k1
                    } else {
                        RepackedKind::Dense { elem_bytes: 2 }
                    };
                    total = total.saturating_add(repacked_bytes(combined_kind, e1.saturating_add(e2)));
                }
            }
        }
        for (elements, kind) in entries.into_values() {
            total = total.saturating_add(repacked_bytes(kind, elements));
        }
        Ok(total)
    }

    pub(crate) fn ple_tensor(&self) -> Option<&Tensor> {
        if !is_qwen4_architecture(self.architecture()) {
            return None;
        }
        self.shards.iter().flat_map(|shard| &shard.tensors).find(|tensor| tensor.name == PLE_TENSOR)
    }

    pub(crate) fn streamable_ple(&self) -> Result<Option<StreamablePle<'_>>, TextError> {
        if !is_qwen4_architecture(self.architecture()) {
            return Ok(None);
        }
        let Some((shard, tensor)) = self.shards.iter().find_map(|shard| {
            shard
                .tensors
                .iter()
                .find(|tensor| tensor.name == PLE_TENSOR)
                .map(|tensor| (shard, tensor))
        }) else {
            return Ok(None);
        };
        let layers = self.ple_layers()?;
        let ([layer], [rows, width]) = (layers.as_slice(), tensor.dims.as_slice()) else {
            return Err(TextError::other("invalid GGUF PLE table shape".into()));
        };
        let Some(layout) = Layout::from_gguf(*width as usize, tensor.encoding) else {
            return Ok(None);
        };
        let rows = *rows as usize;
        let layer_count = self.trunk_layers()?;
        if !rows.is_multiple_of(ple::SHARDS)
            || self.arch("embedding_length").as_u64() != Some(*width as u64 * ple::HEADS as u64)
            || *layer >= layer_count
        {
            return Err(TextError::other("invalid GGUF PLE table geometry".into()));
        }
        Ok(Some(StreamablePle {
            shard,
            tensor,
            layer: *layer as usize,
            rows,
            layout,
        }))
    }

    pub(crate) fn streamable_embed(&self) -> Option<StreamableEmbed<'_>> {
        if !self.has("output.weight") {
            return None;
        }
        let (shard, tensor) = self.shards.iter().find_map(|shard| {
            shard.tensors.iter().find(|tensor| tensor.name == EMBED_TENSOR)
                .map(|tensor| (shard, tensor))
        })?;
        let [rows, width] = tensor.dims.as_slice() else {
            return None;
        };
        let (cols, bytes) = tensor.encoding.block();
        if *rows <= 0 || *width <= 0 || !(*width as u64).is_multiple_of(cols)
            || matches!(tensor.encoding, Encoding::Mxfp4 | Encoding::F32 | Encoding::I32)
        {
            return None;
        }
        let row_bytes = i32::try_from((*width as u64 / cols) * bytes).ok()? as usize;
        Some(StreamableEmbed { shard, tensor, rows: *rows as usize, width: *width as usize, row_bytes })
    }

    pub(crate) fn streamable_table_breakdown(
        &self,
    ) -> Result<(StreamableTableBytes, StreamableTableBytes), TextError> {
        Ok((
            self.streamable_ple()?.map_or_else(StreamableTableBytes::default, |ple| ple.bytes()),
            self.streamable_embed().map_or_else(StreamableTableBytes::default, |embed| embed.bytes()),
        ))
    }

    pub(crate) fn streamable_table_bytes(&self) -> StreamableTableBytes {
        let (ple, embed) = self.streamable_table_breakdown().unwrap_or_default();
        StreamableTableBytes {
            disk: ple.disk.saturating_add(embed.disk),
            resident: ple.resident.saturating_add(embed.resident),
        }
    }
}

pub(crate) struct StreamableEmbed<'a> {
    shard: &'a Shard,
    tensor: &'a Tensor,
    rows: usize,
    width: usize,
    row_bytes: usize,
}

impl StreamableEmbed<'_> {
    fn bytes(&self) -> StreamableTableBytes {
        StreamableTableBytes { disk: self.tensor.bytes, resident: self.tensor.resident_bytes() }
    }
}

pub(crate) struct StreamablePle<'a> {
    pub(crate) shard: &'a Shard,
    pub(crate) tensor: &'a Tensor,
    pub(crate) layer: usize,
    pub(crate) rows: usize,
    pub(crate) layout: Layout,
}

impl StreamablePle<'_> {
    pub(crate) fn bytes(&self) -> StreamableTableBytes {
        StreamableTableBytes {
            disk: self.tensor.bytes,
            resident: self.tensor.resident_bytes(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RepackedKind {
    Iq4Nl,
    Mxfp4,
    Dense { elem_bytes: u64 },
    Affine { group: u64, bits: u64 },
}

fn repacked_kind(encoding: Encoding, output_head: bool, as_f32: bool) -> RepackedKind {
    match encoding {
        Encoding::Iq4Nl => RepackedKind::Iq4Nl,
        Encoding::Mxfp4 => RepackedKind::Mxfp4,
        Encoding::I32 => RepackedKind::Dense { elem_bytes: 4 },
        Encoding::F32 | Encoding::F16 | Encoding::Bf16 => {
            RepackedKind::Dense { elem_bytes: if as_f32 { 4 } else { 2 } }
        }
        Encoding::Q4_0 | Encoding::Q4_1 | Encoding::Q4K => RepackedKind::Affine { group: 32, bits: 4 },
        Encoding::Q5_0 | Encoding::Q5_1 | Encoding::Q5K => RepackedKind::Affine { group: 32, bits: 5 },
        Encoding::Q8_0 => RepackedKind::Affine { group: 32, bits: 8 },
        Encoding::Q6K if output_head => RepackedKind::Affine { group: 32, bits: 6 },
        Encoding::Q6K => RepackedKind::Affine { group: 64, bits: 8 },
    }
}

fn repacked_bytes(kind: RepackedKind, elements: u64) -> u64 {
    match kind {
        RepackedKind::Iq4Nl => (elements / 32).saturating_mul(18),
        RepackedKind::Mxfp4 => (elements / 32).saturating_mul(17),
        RepackedKind::Dense { elem_bytes } => elements.saturating_mul(elem_bytes),
        RepackedKind::Affine { group, bits } => elements
            .saturating_mul(bits)
            .saturating_div(8)
            .saturating_add((elements / group).saturating_mul(4)),
    }
}

impl Tensor {
    pub(crate) fn ple_resident_bytes(&self) -> u64 {
        let (elements, bytes) = self.encoding.block();
        repacked_bytes(repacked_kind(self.encoding, false, false), (self.bytes / bytes) * elements)
    }

    fn resident_bytes(&self) -> u64 {
        let (elements, bytes) = self.encoding.block();
        let output_block_bytes = match self.encoding {
            Encoding::F32 | Encoding::I32 => 4,
            Encoding::F16 | Encoding::Bf16 => 2,
            Encoding::Q4_0 | Encoding::Q4_1 => 20,
            Encoding::Q5_0 | Encoding::Q5_1 => 24,
            Encoding::Q8_0 => 36,
            Encoding::Q4K => 20 * 8,
            Encoding::Q5K => 24 * 8,
            Encoding::Q6K => elements + 16,
            Encoding::Iq4Nl => 18,
            Encoding::Mxfp4 => 17,
        };
        (self.bytes / bytes).saturating_mul(output_block_bytes)
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Transform {
    flags: u32,
    first_row: i32,
    first_column: i32,
    rotary: i32,
    head_stride: i32,
    gdn_keys: i32,
    gdn_values_per_key: i32,
    gdn_head_width: i32,
    gdn_skip: i32,
}

const CENTERED: u32 = 1;
const FLOAT32: u32 = 2;
const LOG_NEGATE: u32 = 4;
const CONVOLUTION: u32 = 8;
const GDN_COLUMNS: u32 = 16;

struct Import {
    name: String,
    dims: Vec<i32>,
    transform: Transform,
}

impl Import {
    fn new(name: impl Into<String>, tensor: &Tensor) -> Self {
        Self {
            name: name.into(),
            dims: tensor.dims.clone(),
            transform: Transform::default(),
        }
    }

    fn repacked_layout(&self, encoding: Encoding) -> (u64, RepackedKind) {
        let elements = self.dims.iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(u64::try_from(dim).ok()?))
            .unwrap_or_default();
        let output_head = matches!(self.name.as_str(), "lm_head.weight" | "language_model.lm_head.weight");
        let as_f32 = self.transform.flags & FLOAT32 != 0;
        (elements, repacked_kind(encoding, output_head, as_f32))
    }

    fn rows(&mut self, first: i32, count: i32) {
        let row_axis = self.dims.len() - 2;
        self.dims[row_axis] = count;
        self.transform.first_row = first;
    }
}

impl Checkpoint {
    fn import_specs(
        &self,
        tensor: &Tensor,
        layers: i32,
        mtp: bool,
    ) -> Result<Vec<Import>, TextError> {
        let specs = self.import_specs_inner(tensor, layers, mtp)?;
        if !specs.is_empty()
            && tensor.encoding == Encoding::Iq4Nl
            && !matches!(
                tensor.name.as_str(),
                EMBED_TENSOR | PLE_TENSOR
            )
        {
            return Err(TextError::other(format!(
                "unsupported GGUF IQ4_NL tensor {} (IQ4_NL is only supported for embedding lookup tables)",
                tensor.name
            )));
        }
        Ok(specs)
    }

    fn import_specs_inner(
        &self,
        tensor: &Tensor,
        layers: i32,
        mtp: bool,
    ) -> Result<Vec<Import>, TextError> {
        let glm = self.is_glm();
        let qwen = !glm;
        let flash = qwen && !matches!(self.architecture(), "qwen35" | "qwen3_5");
        let trunk = if glm {
            "model.language_model"
        } else {
            "language_model.model"
        };
        let head = if glm {
            "lm_head.weight"
        } else {
            "language_model.lm_head.weight"
        };
        let mut root = match tensor.name.as_str() {
            EMBED_TENSOR => {
                vec![Import::new(format!("{trunk}.embed_tokens.weight"), tensor)]
            }
            "output.weight" => vec![Import::new(head, tensor)],
            "output_norm.weight" if !flash => {
                vec![Import::new(format!("{trunk}.norm.weight"), tensor)]
            }
            "output_hc_norm.weight" | "output_hc_down.weight" | "output_hc_up.weight" if flash => {
                let leaf = match tensor.name.as_str() {
                    "output_hc_norm.weight" => "hc_norm.weight",
                    "output_hc_down.weight" => "input_mix_weight_down.weight",
                    _ => "input_mix_weight_up.weight",
                };
                vec![Import::new(
                    format!("{trunk}.hyper_connection_mixer.{leaf}"),
                    tensor,
                )]
            }
            "output_hc_fn.weight" | "output_hc_base.weight" | "output_hc_scale.weight" if glm => {
                vec![Import::new(
                    format!("{trunk}.{}", tensor.name.strip_suffix(".weight").unwrap()),
                    tensor,
                )]
            }
            PLE_TENSOR if flash => {
                let ple = self.ple_layers()?;
                if ple.len() != 1 || tensor.dims.len() != 2 || tensor.dims[0] % 128 != 0 {
                    return Err(TextError::other("invalid GGUF PLE table shape".into()));
                }
                let layer = ple[0];
                let size = tensor.dims[0] / 128;
                (0..128).map(|shard| {
                    let mut spec = Import::new(format!(
                        "{trunk}.layers.{layer}.ple.ple_embedding.ngram_embedding.shards.{shard}.weight"
                    ), tensor);
                    spec.rows(shard * size, size);
                    spec
                }).collect()
            }
            "rope_freqs.weight" | "output_norm.weight" => Vec::new(),
            name if name.starts_with("blk.") => {
                return self.layer_imports(tensor, trunk, layers, mtp, flash);
            }
            _ => Vec::new(),
        };
        for spec in &mut root {
            if flash && spec.name.ends_with(".hc_norm.weight") {
                spec.transform.flags |= CENTERED;
            }
            if glm && tensor.name.starts_with("output_hc_") {
                spec.transform.flags |= FLOAT32;
            }
        }
        Ok(root)
    }

    fn layer_imports(
        &self,
        tensor: &Tensor,
        trunk: &str,
        layers: i32,
        mtp: bool,
        flash: bool,
    ) -> Result<Vec<Import>, TextError> {
        let (layer, leaf) = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|name| name.split_once('.'))
            .and_then(|(layer, leaf)| Some((layer.parse::<i32>().ok()?, leaf)))
            .filter(|(layer, _)| *layer >= 0)
            .ok_or_else(|| TextError::other(format!("invalid GGUF layer tensor {}", tensor.name)))?;
        let draft = layer >= layers;
        if draft && (!mtp || layer != layers) {
            return Ok(Vec::new());
        }

        let glm = self.is_glm();
        let mtp_root = if flash { "mtp" } else { "language_model.mtp" };
        let prefix = if draft && !glm {
            format!("{mtp_root}.layers.0")
        } else {
            format!("{trunk}.layers.{layer}")
        };
        let shared = if glm {
            "shared_experts"
        } else {
            "shared_expert"
        };
        let simple = match leaf {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_post_norm.weight" | "ffn_norm.weight" | "post_attention_norm.weight" => {
                "post_attention_layernorm.weight"
            }
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_q_a.weight" => "self_attn.q_a_proj.weight",
            "attn_q_b.weight" => "self_attn.q_b_proj.weight",
            "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
            "attn_kv_b.weight" => "self_attn.kv_b_proj.weight",
            "attn_k_b.weight" => "self_attn.k_b_proj.weight",
            "attn_v_b.weight" => "self_attn.v_b_proj.weight",
            "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
            "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
            "indexer.proj.weight" => "self_attn.indexer.weights_proj.weight",
            "indexer.attn_k.weight" => "self_attn.indexer.wk.weight",
            "indexer.attn_q_b.weight" => "self_attn.indexer.wq_b.weight",
            "indexer.k_norm.weight" if glm => "self_attn.indexer.k_norm.weight",
            "indexer.k_norm.bias" if glm => "self_attn.indexer.k_norm.bias",
            "indexer.k_norm.weight" => "self_attn.indexer.k_layernorm.weight",
            "indexer.q_norm.weight" => "self_attn.indexer.q_layernorm.weight",
            "indexer.q_proj.weight" => "self_attn.indexer.q_part.weight",
            "indexer.k_proj.weight" => "self_attn.indexer.k_part.weight",
            "indexer.index_qk_proj.weight" => "self_attn.indexer.index_qk_proj.weight",
            "indexer_compressor_gate.weight" => "self_attn.indexer.index_kpool_compress_gate",
            "indexer_compressor_ape.weight" => "self_attn.indexer.index_kpool_compress_ape",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_exp_probs_b.bias" | "ffn_exp_probs_b.weight" => "mlp.gate.e_score_correction_bias",
            "ffn_gate_exps.weight" => "mlp.switch_mlp.gate_proj.weight",
            "ffn_up_exps.weight" => "mlp.switch_mlp.up_proj.weight",
            "ffn_down_exps.weight" => "mlp.switch_mlp.down_proj.weight",
            "ffn_gate_inp_shexp.weight" => "mlp.shared_expert_gate.weight",
            "hc_attn_norm.weight" => "attn_hyper_connection.hc_norm.weight",
            "hc_attn_down.weight" => "attn_hyper_connection.input_mix_weight_down.weight",
            "hc_attn_up.weight" => "attn_hyper_connection.input_mix_weight_up.weight",
            "hc_attn_inject.weight" => "attn_hyper_connection.block_inject_weight.weight",
            "hc_ffn_norm.weight" => "mlp_hyper_connection.hc_norm.weight",
            "hc_ffn_down.weight" => "mlp_hyper_connection.input_mix_weight_down.weight",
            "hc_ffn_up.weight" => "mlp_hyper_connection.input_mix_weight_up.weight",
            "hc_ffn_inject.weight" => "mlp_hyper_connection.block_inject_weight.weight",
            "ple_key.weight" => "ple.key_proj.weight",
            "ple_value.weight" => "ple.value_proj.weight",
            "ple_norm_key.weight" => "ple.norm_key.weight",
            "ple_norm_query.weight" => "ple.norm_query.weight",
            "ple_norm_conv.weight" => "ple.norm_conv.weight",
            "ple_conv1d.weight" => "ple.conv1d.weight",
            "ssm_q.weight" if glm => "self_attn.q_proj.weight",
            "ssm_k.weight" if glm => "self_attn.k_proj.weight",
            "ssm_v.weight" if glm => "self_attn.v_proj.weight",
            "ssm_conv1d_q.weight" => "self_attn.q_conv1d.weight",
            "ssm_conv1d_k.weight" => "self_attn.k_conv1d.weight",
            "ssm_conv1d_v.weight" => "self_attn.v_conv1d.weight",
            "ssm_f_a.weight" => "self_attn.f_a_proj.weight",
            "ssm_f_b.weight" => "self_attn.f_b_proj.weight",
            "ssm_g_a.weight" => "self_attn.g_a_proj.weight",
            "ssm_g_b.weight" => "self_attn.g_b_proj.weight",
            "ssm_beta.weight" if glm => "self_attn.b_proj.weight",
            "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
            "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
            "ssm_dt.bias" | "ssm_dt.weight" if glm => "self_attn.dt_bias",
            "ssm_dt.bias" | "ssm_dt.weight" => "linear_attn.dt_bias",
            "ssm_a" | "ssm_a.weight" if glm => "self_attn.A_log",
            "ssm_a" | "ssm_a.weight" => "linear_attn.A_log",
            "ssm_norm.weight" if glm => "self_attn.o_norm.weight",
            "ssm_norm.weight" => "linear_attn.norm.weight",
            "ssm_out.weight" if glm => "self_attn.o_proj.weight",
            "ssm_out.weight" => "linear_attn.out_proj.weight",
            "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
            "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
            "attn_gate.weight" => "linear_attn.in_proj_z.weight",
            "nextn.eh_proj.weight" if glm => "eh_proj.weight",
            "nextn.enorm.weight" if glm => "enorm.weight",
            "nextn.hnorm.weight" if glm => "hnorm.weight",
            "nextn.shared_head_norm.weight" if glm => "shared_head.norm.weight",
            _ => "",
        };
        let part_rows = |name: &str, first: i32, count: i32| -> Result<Import, TextError> {
            let mut spec = Import::new(format!("{prefix}.{name}"), tensor);
            if tensor.dims.len() < 2
                || first < 0
                || count <= 0
                || first
                    .checked_add(count)
                    .is_none_or(|end| end > tensor.dims[tensor.dims.len() - 2])
            {
                return Err(TextError::other(format!(
                    "invalid GGUF fused projection {}",
                    tensor.name
                )));
            }
            spec.rows(first, count);
            Ok(spec)
        };
        let mut imports = if !simple.is_empty() {
            vec![Import::new(format!("{prefix}.{simple}"), tensor)]
        } else if let Some(projection) = leaf
            .strip_prefix("ffn_")
            .and_then(|leaf| leaf.strip_suffix("_shexp.weight"))
            && matches!(projection, "gate" | "up" | "down")
        {
            vec![Import::new(
                format!("{prefix}.mlp.{shared}.{projection}_proj.weight"),
                tensor,
            )]
        } else if glm
            && matches!(
                leaf,
                "hc_attn_fn.weight"
                    | "hc_attn_base.weight"
                    | "hc_attn_scale.weight"
                    | "hc_ffn_fn.weight"
                    | "hc_ffn_base.weight"
                    | "hc_ffn_scale.weight"
            )
        {
            vec![Import::new(
                format!("{prefix}.{}", leaf.strip_suffix(".weight").unwrap()),
                tensor,
            )]
        } else if matches!(leaf, "attn_qkv_gate.weight" | "ssm_in.weight") && !glm {
            let keys = self.uint("ssm.group_count")?;
            let dim = self.uint("ssm.state_size")?;
            let qk = keys
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| TextError::other("GGUF GDN width overflow".into()))?;
            let values = self.uint("ssm.inner_size")?;
            let qkv = qk
                .checked_add(values)
                .ok_or_else(|| TextError::other("GGUF GDN width overflow".into()))?;
            vec![
                part_rows("linear_attn.in_proj_qkv.weight", 0, qkv)?,
                part_rows("linear_attn.in_proj_z.weight", qkv, values)?,
            ]
        } else if leaf == "ssm_beta_alpha.weight" && !glm {
            let heads = self.uint("ssm.time_step_rank")?;
            vec![
                part_rows("linear_attn.in_proj_b.weight", 0, heads)?,
                part_rows("linear_attn.in_proj_a.weight", heads, heads)?,
            ]
        } else if matches!(
            leaf,
            "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight"
        ) {
            let low = self.uint("hyper_connection.low_rank")?;
            let hc = self.uint("hyper_connection.count")?;
            if draft
                && flash
                && !low
                    .checked_add(hc)
                    .zip(hc.checked_mul(self.uint("embedding_length")?))
                    .is_some_and(|(rows, width)| tensor.dims.as_slice() == [rows, width])
            {
                return Err(TextError::other(format!(
                    "invalid GGUF MTP geometry for {}: expected low-rank plus inject rows and the full HC width",
                    tensor.name
                )));
            }
            let site = if leaf.starts_with("hc_attn") {
                "attn_hyper_connection"
            } else {
                "mlp_hyper_connection"
            };
            vec![
                part_rows(&format!("{site}.input_mix_weight_down.weight"), 0, low)?,
                part_rows(&format!("{site}.block_inject_weight.weight"), low, hc)?,
            ]
        } else if leaf == "ffn_gate_up_exps.weight" && tensor.dims.len() == 3 {
            // Each expert keeps its own gate and up rows.
            let inner = tensor.dims[1] / 2;
            if tensor.dims[1] % 2 != 0 {
                return Err(TextError::other(format!(
                    "invalid GGUF gate-up shape for {}",
                    tensor.name
                )));
            }
            vec![
                part_rows("mlp.switch_mlp.gate_proj.weight", 0, inner)?,
                part_rows("mlp.switch_mlp.up_proj.weight", inner, inner)?,
            ]
        } else if draft && !glm {
            match leaf {
                "nextn.eh_proj.weight"
                    if flash
                        && tensor.dims.len() == 2
                        && tensor.dims[0].checked_mul(2) == Some(tensor.dims[1]) =>
                {
                    let mut embed = Import::new(format!("{mtp_root}.fc_embedding.weight"), tensor);
                    let mut hidden = Import::new(format!("{mtp_root}.fc_hidden.weight"), tensor);
                    embed.dims[1] = tensor.dims[0];
                    hidden.dims[1] = tensor.dims[0];
                    hidden.transform.first_column = tensor.dims[0];
                    vec![embed, hidden]
                }
                "nextn.eh_proj.weight" => {
                    vec![Import::new(format!("{mtp_root}.fc.weight"), tensor)]
                }
                "nextn.enorm.weight" => vec![Import::new(
                    format!("{mtp_root}.pre_fc_norm_embedding.weight"),
                    tensor,
                )],
                "nextn.hnorm.weight" => vec![Import::new(
                    format!("{mtp_root}.pre_fc_norm_hidden.weight"),
                    tensor,
                )],
                "nextn.shared_head_norm.weight" => {
                    vec![Import::new(format!("{mtp_root}.norm.weight"), tensor)]
                }
                "nextn.hc_head_norm.weight" => vec![Import::new(
                    format!("{mtp_root}.hyper_connection_mixer.hc_norm.weight"),
                    tensor,
                )],
                "nextn.hc_head_down.weight" => vec![Import::new(
                    format!("{mtp_root}.hyper_connection_mixer.input_mix_weight_down.weight"),
                    tensor,
                )],
                "nextn.hc_head_up.weight" => vec![Import::new(
                    format!("{mtp_root}.hyper_connection_mixer.input_mix_weight_up.weight"),
                    tensor,
                )],
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        for spec in &mut imports {
            self.transform(spec, tensor, flash)?;
        }
        Ok(imports)
    }

    fn transform(&self, spec: &mut Import, tensor: &Tensor, flash: bool) -> Result<(), TextError> {
        let glm = self.is_glm();
        let name = spec.name.as_str();
        let transform = &mut spec.transform;
        if name.ends_with(".A_log") {
            transform.flags |= FLOAT32 | LOG_NEGATE;
        }
        if name.ends_with(".dt_bias")
            || (glm
                && (name.contains(".hc_")
                    || name.contains(".index_kpool_compress_")
                    || name.ends_with(".e_score_correction_bias")))
        {
            transform.flags |= FLOAT32;
        }
        if name.ends_with(".shared_expert_gate.weight") && tensor.dims.len() == 1 {
            spec.dims = vec![1, tensor.dims[0]];
        }
        if name.ends_with("conv1d.weight") {
            match tensor.dims.as_slice() {
                [rows, width] if glm => spec.dims = vec![*rows, 1, *width],
                [rows, width] => spec.dims = vec![*rows, *width, 1],
                [1, rows, 1, width] if glm => spec.dims = vec![*rows, 1, *width],
                _ => {
                    return Err(TextError::other(format!(
                        "invalid GGUF convolution shape for {}",
                        tensor.name
                    )));
                }
            }
            transform.flags |= CONVOLUTION;
        }
        if glm {
            return Ok(());
        }
        if flash
            && (name.ends_with("norm.weight") && !name.ends_with(".linear_attn.norm.weight")
                || [
                    ".ple.norm_key.weight",
                    ".ple.norm_query.weight",
                    ".ple.norm_conv.weight",
                    ".pre_fc_norm_embedding.weight",
                    ".pre_fc_norm_hidden.weight",
                ]
                .iter()
                .any(|leaf| name.ends_with(leaf)))
        {
            transform.flags |= CENTERED;
        }
        if name.contains(".self_attn.") && rope_interleaved(self.arch("rope.interleaved"))? {
            let leaf = name.rsplit_once(".self_attn.").unwrap().1;
            let width = match leaf {
                "q_proj.weight" | "k_proj.weight" | "q_norm.weight" | "k_norm.weight" => self
                    .uint_or(
                        "attention.key_length",
                        self.uint("rope.dimension_count")?.saturating_mul(4),
                    )?,
                "indexer.q_part.weight"
                | "indexer.k_part.weight"
                | "indexer.index_qk_proj.weight"
                | "indexer.q_layernorm.weight"
                | "indexer.k_layernorm.weight" => self.uint("attention.indexer.key_length")?,
                _ => 0,
            };
            if width != 0 {
                transform.rotary = self.uint("rope.dimension_count")?;
                transform.head_stride = if leaf == "q_proj.weight" {
                    width.saturating_mul(2)
                } else {
                    width
                };
            }
        }
        if name.contains(".linear_attn.") {
            let keys = self.uint("ssm.group_count")?;
            let values = self.uint("ssm.time_step_rank")?;
            if keys <= 0 || values <= 0 || values % keys != 0 {
                return Err(TextError::other("invalid GGUF GDN head grouping".into()));
            }
            if keys != values {
                let part = name.rsplit_once(".linear_attn.").unwrap().1;
                let width = self.uint("ssm.inner_size")? / values;
                let (dim, skip) = match part {
                    "in_proj_qkv.weight" | "conv1d.weight" => {
                        let skip = self
                            .uint("ssm.state_size")?
                            .checked_mul(keys)
                            .and_then(|n| n.checked_mul(2))
                            .ok_or_else(|| TextError::other("GGUF GDN width overflow".into()))?;
                        (width, skip)
                    }
                    "in_proj_z.weight" => (width, 0),
                    "in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_bias" => (1, 0),
                    "out_proj.weight" => {
                        transform.flags |= GDN_COLUMNS;
                        (width, 0)
                    }
                    _ => (0, 0),
                };
                if dim != 0 {
                    transform.gdn_keys = keys;
                    transform.gdn_values_per_key = values / keys;
                    transform.gdn_head_width = dim;
                    transform.gdn_skip = skip;
                }
            }
        }
        Ok(())
    }
}

unsafe extern "C" {
    fn vf_gguf_load_tensor(
        model: *mut c_void,
        fd: i32,
        offset: u64,
        encoding: u32,
        input: *const i32,
        input_rank: usize,
        output: *const i32,
        output_rank: usize,
        transform: *const Transform,
        name: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_gguf_join(
        model: *mut c_void,
        target: *const c_char,
        first: *const c_char,
        second: *const c_char,
        mla: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_gguf_tie_output(
        model: *mut c_void,
        head: *const c_char,
        embedding: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_gguf_cache_load_open(
        fd: i32, path: *const c_char, skip_ple: bool, skip_embed: bool,
        skip_head_key: *const c_char, skipped_head: *mut bool, output: *mut *mut c_void,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_gguf_cache_load_step(
        model: *mut c_void, handle: *mut c_void, done: *mut bool, bytes: *mut u64,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_gguf_cache_load_free(handle: *mut c_void, done: bool);
    fn vf_gguf_cache_save_open(
        model: *mut c_void, output: *mut *mut c_void, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_gguf_cache_save_write(
        handle: *mut c_void,
        path: *const c_char,
        cancelled: extern "C" fn(*const c_void) -> bool,
        cancel_ctx: *const c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_gguf_cache_save_free(handle: *mut c_void);
    fn vf_gguf_load_i64(
        model: *mut c_void,
        name: *const c_char,
        values: *const i64,
        length: i32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

impl Checkpoint {
    pub(crate) fn prepare_ple_stream(
        &self,
    ) -> Result<Option<(Box<EngramStreamEngine>, StreamableTableBytes)>, TextError> {
        let Some(ple) = self.streamable_ple()? else {
            return Ok(None);
        };
        let bytes = ple.bytes();
        let mut builder = EngramStreamBuilder::new(ple::default_cache_bytes());
        let pin = &ple.shard.pin;
        let file = usize::try_from(pin.identity.size)
            .map_err(|_| invalid("GGUF shard is too large"))
            .and_then(|len| builder.files_mut().open(pin, len))
            .map_err(|err| TextError::other(format!("open GGUF PLE table: {err}")))?;
        let ranges = ple::split_table_ranges(TensorRange {
            file,
            start: ple.tensor.offset as usize,
            row_bytes: ple.layout.total_row_bytes(),
            rows: ple.rows,
        });
        builder.add_layer(ple.layer, ple.layout, ple.rows / ple::SHARDS, ranges);
        Ok(builder.finish().map(|engine| (engine, bytes)))
    }

    pub(crate) fn prepare_embed_stream(
        &self, cache_bytes: usize,
    ) -> Result<Option<Box<StreamEmbed>>, TextError> {
        let Some(embed) = self.streamable_embed() else {
            return Ok(None);
        };
        let pin = &embed.shard.pin;
        let mut files = FilePool::default();
        let file = usize::try_from(pin.identity.size)
            .map_err(|_| invalid("GGUF shard is too large"))
            .and_then(|len| files.open(pin, len))
            .map_err(|err| TextError::other(format!("open GGUF embedding table: {err}")))?;
        let range = TensorRange {
            file, start: embed.tensor.offset as usize, row_bytes: embed.row_bytes, rows: embed.rows,
        };
        Ok(Some(StreamEmbed::new_gguf(
            files, embed.tensor.encoding, embed.width, range, embed.bytes().resident, cache_bytes,
        )))
    }

    pub(crate) fn untied_bf16_output_head(&self) -> Option<(&Shard, &Tensor, i32, i32)> {
        let (shard, tensor) = self.shards.iter().find_map(|shard| {
            shard.tensors.iter().find(|t| t.name == "output.weight").map(|t| (shard, t))
        })?;
        let &[rows, cols] = tensor.dims.as_slice() else { return None; };
        (tensor.encoding == Encoding::Bf16 && crate::text::packed_head_geometry(rows, cols))
            .then_some((shard, tensor, rows, cols))
    }

    pub(crate) fn load_output_head_tensor(&self, model: *mut c_void, mtp: bool) -> Result<(), TextError> {
        let (shard, tensor, _, _) = self.untied_bf16_output_head().expect("eligible GGUF head");
        for spec in self.import_specs(tensor, self.trunk_layers()?, mtp)? {
            Self::load_import(model, shard.pin.file.as_raw_fd(), tensor, &spec)?;
        }
        Ok(())
    }

    fn load_import(model: *mut c_void, fd: i32, tensor: &Tensor, spec: &Import) -> Result<(), TextError> {
        use crate::text::native_call;
        let name = CString::new(spec.name.as_bytes())
            .map_err(|_| TextError::other("invalid GGUF tensor name".into()))?;
        native_call(|error, cap| unsafe {
            vf_gguf_load_tensor(
                model, fd, tensor.offset, tensor.encoding as u32,
                tensor.dims.as_ptr(), tensor.dims.len(), spec.dims.as_ptr(), spec.dims.len(),
                &spec.transform, name.as_ptr(), error, cap,
            )
        })
        .map_err(|err| TextError::other(format!("GGUF tensor {}: {err}", tensor.name)))?;
        let (elements, kind) = spec.repacked_layout(tensor.encoding);
        crate::text::record_loaded_bytes(repacked_bytes(kind, elements));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn load_weights(
        &self,
        model: *mut c_void,
        mtp: bool,
        stream_ple: bool,
    ) -> Result<(), TextError> {
        crate::text::finish_steps(self.load_weight_steps(model, mtp, stream_ple, false, false))
    }

    pub(crate) async fn load_weight_steps(
        &self,
        model: *mut c_void,
        mtp: bool,
        stream_ple: bool,
        stream_embed: bool,
        skip_output_head: bool,
    ) -> Result<(), TextError> {
        use crate::text::{LOAD_TENSORS_PER_STEP, native_call, yield_load_step};
        let layers = self.trunk_layers()?;
        let glm = self.is_glm();
        let flash = !glm && !matches!(self.architecture(), "qwen35" | "qwen3_5");
        let trunk = if glm {
            "model.language_model"
        } else {
            "language_model.model"
        };
        let head = CString::new(if glm {
            "lm_head"
        } else {
            "language_model.lm_head"
        })
        .unwrap();
        let embedding = CString::new(format!("{trunk}.embed_tokens")).unwrap();

        let arbiter = crate::governor::WiredLimitArbiter::global();
        let mut cache = Some(arbiter.cache_ceiling_lease(512 << 20).map_err(TextError::other)?);
        let cooperative = crate::text::cooperative_load();
        for shard in &self.shards {
            let fd = shard.pin.file.as_raw_fd();
            // SAFETY: The open file outlives all synchronous imports.
            #[cfg(target_os = "macos")]
            if unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1) } == -1 {
                return Err(TextError::other(format!(
                    "disable cache for GGUF shard: {}",
                    io::Error::last_os_error()
                )));
            }
            for batch in shard.tensors.chunks(LOAD_TENSORS_PER_STEP) {
                crate::signal::check().map_err(|_| TextError::interrupted())?;
                for tensor in batch {
                    if (stream_ple && tensor.name == PLE_TENSOR)
                        || (stream_embed && tensor.name == EMBED_TENSOR)
                        || (skip_output_head && tensor.name == "output.weight")
                    {
                        continue;
                    }
                    for spec in self.import_specs(tensor, layers, mtp)? {
                        Self::load_import(model, fd, tensor, &spec)?;
                    }
                }
                if cooperative {
                    drop(cache.take());
                    yield_load_step().await;
                    cache = Some(arbiter.cache_ceiling_lease(512 << 20).map_err(TextError::other)?);
                }
            }
        }

        let _cache = cache;
        let join = |prefix: &str, output, first, second| {
            let names = [output, first, second]
                .map(|name| CString::new(format!("{prefix}{name}")).unwrap());
            native_call(|error, cap| unsafe {
                vf_gguf_join(
                    model,
                    names[0].as_ptr(),
                    names[1].as_ptr(),
                    names[2].as_ptr(),
                    glm,
                    error,
                    cap,
                )
            })
        };
        if flash || glm {
            for layer in 0..layers + i32::from(mtp) {
                let prefix = if flash && layer == layers {
                    "mtp.layers.0.self_attn.".to_owned()
                } else {
                    format!("{trunk}.layers.{layer}.self_attn.")
                };
                if glm {
                    join(&prefix, "kv_b_proj", "k_b_proj", "v_b_proj")?;
                } else {
                    join(
                        &prefix,
                        "indexer.index_qk_proj",
                        "indexer.q_part",
                        "indexer.k_part",
                    )?;
                }
            }
        }
        if flash {
            let ple_layers = self.ple_layers()?;
            if !ple_layers.is_empty() {
                let ple_heads = self.ple_head_count()?;
                for layer in ple_layers {
                    for (key, name, length) in [
                        ("ple.layer_multipliers", "layer_multipliers", 3),
                        ("ple.head_vocab_sizes", "ngram_heads_vocab_sizes", ple_heads),
                        ("ple.head_offsets", "ngram_heads_offsets", ple_heads),
                    ] {
                        let values = self
                            .arch(key)
                            .as_array()
                            .filter(|array| array.len() == length)
                            .ok_or_else(|| TextError::other(format!("incorrect GGUF {key} length")))?
                            .iter()
                            .map(|value| {
                                value
                                    .as_i64()
                                    .ok_or_else(|| TextError::other(format!("invalid GGUF {key}")))
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let name = CString::new(format!(
                            "{trunk}.layers.{layer}.ple.ple_embedding.{name}"
                        ))
                        .unwrap();
                        native_call(|error, cap| unsafe {
                            vf_gguf_load_i64(
                                model,
                                name.as_ptr(),
                                values.as_ptr(),
                                length as i32,
                                error,
                                cap,
                            )
                        })?;
                    }
                }
            }
        }
        if !skip_output_head {
            native_call(|error, cap| unsafe {
                vf_gguf_tie_output(model, head.as_ptr(), embedding.as_ptr(), error, cap)
            })?;
        }
        Ok(())
    }
}

impl Checkpoint {
    /// Content-addressed path for the converted SafeTensors cache of this GGUF checkpoint.
    pub fn cache_path(&self, dir: &Path, mtp: bool) -> Result<PathBuf, TextError> {
        crate::text::finish_steps(self.cache_path_steps(dir, mtp))
    }

    pub(crate) async fn cache_path_steps(&self, dir: &Path, mtp: bool) -> Result<PathBuf, TextError> {
        let external_pin = self.external_mtp.as_ref().and_then(|_| self.shards.last())
            .map(|shard| shard.pin.clone());
        let shards: Vec<_> = self.shards.iter()
            .map(|shard| (shard.pin.file.clone(), shard.data_offset))
            .collect();
        let cache = dir.to_path_buf();
        let (sizes, digests) = crate::text::load_io(crate::text::cooperative_load(), move |cancel| {
            if let Some(pin) = &external_pin {
                pin.verify()?;
            }
            let mut regions = Vec::with_capacity(shards.len());
            let mut sizes = Vec::with_capacity(shards.len());
            for (file, data_offset) in &shards {
                let len = file.metadata()?.len();
                regions.push((file.as_ref(), 0, len));
                sizes.push((len, *data_offset));
            }
            let digests = crate::weight_digest::digest_files_cancellable(&regions, Some(&cache), cancel)?;
            if let Some(pin) = &external_pin {
                pin.verify()?;
            }
            Ok((sizes, digests))
        })
        .await
        .map_err(|err| TextError::other(err.to_string()))?;
        let mut hash = crate::moss_lora::Sha256::new();
        hash.update(b"vesperforge-gguf-affine-v3");
        hash.update(&[u8::from(mtp)]);
        for ((len, data_offset), digest) in sizes.into_iter().zip(digests) {
            hash.update(&len.to_le_bytes());
            hash.update(&data_offset.to_le_bytes());
            hash.update(&digest);
        }
        if let Some(path) = self.external_mtp_path() {
            hash.update(b"external-mtp\0");
            hash.update(path.as_os_str().as_encoded_bytes());
        }
        let key = hash
            .finalize()
            .iter()
            .fold(String::with_capacity(64), |mut hex, byte| {
                use std::fmt::Write;
                write!(hex, "{byte:02x}").unwrap();
                hex
            });
        Ok(dir.join(format!("{key}.safetensors")))
    }
}

#[derive(Debug)]
pub(crate) enum CacheLoadError {
    Corrupt,
    Fatal(TextError),
}

fn cache_load_call(call: impl FnOnce(*mut c_char, usize) -> i32) -> Result<(), CacheLoadError> {
    let mut buf = [0u8; 512];
    let rc = call(buf.as_mut_ptr().cast::<c_char>(), buf.len());
    if rc == 0 {
        return Ok(());
    }
    if rc == 2 {
        return Err(CacheLoadError::Corrupt);
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let msg = String::from_utf8_lossy(&buf[..len]).into_owned();
    let err = TextError::other(if msg.is_empty() {
        format!("GGUF cache load failed with status {rc}")
    } else {
        msg
    });
    Err(CacheLoadError::Fatal(err))
}

pub(crate) async fn load_cache_steps(
    model: *mut c_void,
    path: &Path,
    pin: &PinnedShard,
    skip_ple: bool,
    skip_embed: bool,
    skip_head_key: Option<&str>,
) -> Result<bool, CacheLoadError> {
    use crate::text::{record_loaded_bytes, yield_load_step};

    struct CacheLoad {
        handle: *mut c_void,
        done: bool,
    }

    impl Drop for CacheLoad {
        fn drop(&mut self) {
            unsafe { vf_gguf_cache_load_free(self.handle, self.done) }
        }
    }

    let head = skip_head_key.map(|key| CString::new(key).expect("static head key"));
    let mut skipped_head = false;
    let path = cache_filename(path).map_err(CacheLoadError::Fatal)?;
    let mut handle = std::ptr::null_mut();
    cache_load_call(|error, cap| unsafe {
        vf_gguf_cache_load_open(
            pin.file.as_raw_fd(), path.as_ptr(), skip_ple, skip_embed,
            head.as_ref().map_or(std::ptr::null(), |key| key.as_ptr()),
            &mut skipped_head, &mut handle, error, cap,
        )
    })?;
    let mut load = CacheLoad { handle, done: false };
    loop {
        let mut bytes = 0;
        cache_load_call(|error, cap| unsafe {
            vf_gguf_cache_load_step(model, load.handle, &mut load.done, &mut bytes, error, cap)
        })?;
        record_loaded_bytes(bytes);
        if load.done {
            return Ok(skipped_head);
        }
        yield_load_step().await;
    }
}

pub(crate) fn lock_cache_key(full_cache: &Path) -> io::Result<File> {
    // Keep this inode stable for all publishers and removers of the cache variants.
    let lock = OpenOptions::new().write(true).create(true).truncate(false)
        .open(full_cache.with_extension("lock"))?;
    loop {
        match lock.lock() {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        }
        return Ok(lock);
    }
}

/// Write the converted tensors of `model` to `path` through a temporary file on the
/// cooperative background worker when loading asynchronously. `commit` runs after the temporary
/// file is synced and before the rename publishes it. Any error or cancellation removes the
/// temporary file, so a cache never names partial bytes or bytes that changed under it.
pub(crate) async fn save_cache_steps(
    model: *mut c_void,
    path: &Path,
    full_cache: &Path,
    commit: impl FnOnce() -> Result<(), TextError> + Send + 'static,
) -> Result<Option<File>, TextError> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    };
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct CacheSaveHandle(*mut c_void);
    // SAFETY: `CacheSave` holds an immutable snapshot of evaluated contiguous arrays.
    unsafe impl Send for CacheSaveHandle {}
    unsafe impl Sync for CacheSaveHandle {}
    impl Drop for CacheSaveHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { vf_gguf_cache_save_free(self.0) };
            }
        }
    }

    struct TempFile(Option<PathBuf>);
    impl Drop for TempFile {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    extern "C" fn is_cancelled(ctx: *const c_void) -> bool {
        if ctx.is_null() {
            return false;
        }
        // SAFETY: `ctx` points to `load_io`'s `AtomicBool` for the duration of the worker call.
        unsafe { &*ctx.cast::<AtomicBool>() }.load(Ordering::Relaxed)
    }

    let mut raw = std::ptr::null_mut();
    crate::text::native_call(|error, cap| unsafe {
        vf_gguf_cache_save_open(model, &mut raw, error, cap)
    })?;
    let snapshot = Arc::new(CacheSaveHandle(raw));
    let worker_snapshot = snapshot.clone();

    let parent = path.parent().expect("GGUF cache directory");
    fs::create_dir_all(parent).map_err(|err| TextError::other(err.to_string()))?;
    let temporary = loop {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".gguf-{}-{serial}.safetensors.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_) => break candidate,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(TextError::other(err.to_string())),
        }
    };
    let temp_c = cache_filename(&temporary)?;
    let dest = path.to_path_buf();
    let full_cache = full_cache.to_path_buf();
    let temp_guard = TempFile(Some(temporary));

    let saved = crate::text::load_io(crate::text::cooperative_load(), move |cancel| {
        let worker_snapshot = worker_snapshot;
        let mut temp_guard = temp_guard;
        let cancel_ctx = cancel
            .map(|flag| std::ptr::from_ref(flag).cast::<c_void>())
            .unwrap_or(std::ptr::null());
        crate::text::native_call(|error, cap| unsafe {
            vf_gguf_cache_save_write(
                worker_snapshot.0,
                temp_c.as_ptr(),
                is_cancelled,
                cancel_ctx,
                error,
                cap,
            )
        })
        .map_err(|err| {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                io::Error::new(io::ErrorKind::Interrupted, err.to_string())
            } else {
                io::Error::other(err.to_string())
            }
        })?;
        crate::weight_digest::check_cancelled(cancel)?;
        commit().map_err(|err| io::Error::other(err.to_string()))?;
        crate::weight_digest::check_cancelled(cancel)?;
        let temp_path = temp_guard.0.as_ref().expect("temp file still held");
        // Keep a descriptor to this generation across publication when it can be read back.
        let file = File::open(temp_path).ok();
        let _lock = lock_cache_key(&full_cache)?;
        crate::weight_digest::check_cancelled(cancel)?;
        fs::rename(temp_path, &dest)?;
        temp_guard.0 = None;
        if dest == full_cache {
            for extension in ["stream.safetensors", "stream-v2.safetensors"] {
                let _ = fs::remove_file(full_cache.with_extension(extension));
            }
        }
        Ok(file)
    })
    .await
    .map_err(|err| TextError::other(err.to_string()))?;
    drop(snapshot);
    Ok(saved)
}

#[cfg(test)]
pub(crate) fn save_cache(
    model: *mut c_void,
    path: &Path,
    commit: impl FnOnce() -> Result<(), TextError> + Send + 'static,
) -> Result<(), TextError> {
    crate::text::finish_steps(save_cache_steps(model, path, path, commit)).map(drop)
}

fn cache_filename(path: &Path) -> Result<CString, TextError> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| TextError::other("GGUF cache path contains a NUL byte".into()))
}

#[cfg(test)]
pub(crate) mod mtp_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const LAYERS: i32 = 2;
    const ARCH: &str = "qwen4exp";

    pub(crate) struct Fixture {
        pub(crate) dir: PathBuf,
        pub(crate) main: PathBuf,
        pub(crate) head: PathBuf,
    }

    impl Fixture {
        pub(crate) fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "vf-gguf-mtp-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            let fixture = Self {
                main: dir.join("main.gguf"),
                head: dir.join("head.gguf"),
                dir,
            };
            write(
                &fixture.main,
                &main_metadata(),
                &[("blk.0.attn_norm.weight".into(), vec![8])],
                0,
            );
            fixture.write_head(&fixture.head, 0);
            fixture
        }

        pub(crate) fn write_head(&self, path: &Path, marker: u8) {
            write(
                path,
                &[("general.architecture".into(), json!(ARCH))],
                &head_tensors(LAYERS),
                marker,
            );
        }

        pub(crate) fn write_wired_probe(&self, width: u32) -> PathBuf {
            let path = self.dir.join(format!("width-{width}.gguf"));
            write(
                &path,
                &[("general.architecture".into(), json!(ARCH)),
                  (format!("{ARCH}.embedding_length"), json!(width))],
                &[],
                0,
            );
            path
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn main_metadata() -> Vec<(String, Value)> {
        let mut metadata = [
            ("block_count", LAYERS),
            ("embedding_length", 8),
            ("context_length", 64),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("attention.indexer.head_count", 2),
            ("attention.indexer.key_length", 2),
            ("attention.indexer.top_k", 4),
            ("rope.dimension_count", 2),
            ("ssm.time_step_rank", 2),
            ("ssm.group_count", 2),
            ("ssm.state_size", 4),
            ("ssm.inner_size", 8),
            ("ssm.conv_kernel", 4),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 4),
            ("hyper_connection.count", 2),
            ("hyper_connection.low_rank", 2),
            ("ple.ngram_size", 2),
            ("ple.heads_per_ngram", 2),
            ("ple.conv_kernel", 4),
        ]
        .into_iter()
        .map(|(key, value)| (format!("{ARCH}.{key}"), json!(value)))
        .collect::<Vec<_>>();
        metadata.extend([
            ("general.architecture".into(), json!(ARCH)),
            (
                format!("{ARCH}.attention.layer_norm_rms_epsilon"),
                json!(1e-6),
            ),
            ("tokenizer.ggml.tokens".into(), json!(["a", "b"])),
            ("tokenizer.ggml.eos_token_id".into(), json!(1)),
        ]);
        metadata
    }

    fn head_tensors(layer: i32) -> Vec<(String, Vec<i32>)> {
        let shapes: &[(&str, &[i32])] = &[
            ("nextn.eh_proj.weight", &[8, 16]),
            ("nextn.enorm.weight", &[8]),
            ("nextn.hnorm.weight", &[16]),
            ("nextn.hc_head_norm.weight", &[16]),
            ("nextn.hc_head_down.weight", &[2, 16]),
            ("nextn.hc_head_up.weight", &[16, 2]),
            ("attn_q.weight", &[16, 8]),
            ("attn_k.weight", &[4, 8]),
            ("attn_v.weight", &[4, 8]),
            ("attn_output.weight", &[8, 8]),
            ("attn_q_norm.weight", &[4]),
            ("attn_k_norm.weight", &[4]),
            ("indexer.q_norm.weight", &[2]),
            ("indexer.k_norm.weight", &[2]),
            ("indexer.q_proj.weight", &[4, 8]),
            ("indexer.k_proj.weight", &[2, 8]),
            ("ffn_gate_inp.weight", &[4, 8]),
            ("ffn_gate_up_exps.weight", &[4, 8, 8]),
            ("ffn_down_exps.weight", &[4, 8, 4]),
            ("ffn_gate_shexp.weight", &[4, 8]),
            ("ffn_up_shexp.weight", &[4, 8]),
            ("ffn_down_shexp.weight", &[8, 4]),
            ("ffn_gate_inp_shexp.weight", &[8]),
            ("hc_attn_norm.weight", &[2, 8]),
            ("hc_attn_down_inject.weight", &[4, 16]),
            ("hc_attn_up.weight", &[16, 2]),
            ("hc_ffn_norm.weight", &[16]),
            ("hc_ffn_down.weight", &[2, 16]),
            ("hc_ffn_inject.weight", &[2, 16]),
            ("hc_ffn_up.weight", &[16, 2]),
        ];
        shapes
            .iter()
            .map(|(leaf, shape)| (format!("blk.{layer}.{leaf}"), shape.to_vec()))
            .collect()
    }

    fn write(
        path: &Path,
        metadata: &[(String, Value)],
        tensors: &[(String, Vec<i32>)],
        marker: u8,
    ) {
        fn string(bytes: &mut Vec<u8>, s: &str) {
            bytes.extend_from_slice(&(s.len() as u64).to_le_bytes());
            bytes.extend_from_slice(s.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata {
            string(&mut bytes, key);
            if let Some(n) = value.as_u64() {
                bytes.extend_from_slice(&4u32.to_le_bytes());
                bytes.extend_from_slice(&(n as u32).to_le_bytes());
            } else if let Some(n) = value.as_f64() {
                bytes.extend_from_slice(&12u32.to_le_bytes());
                bytes.extend_from_slice(&n.to_le_bytes());
            } else if let Some(s) = value.as_str() {
                bytes.extend_from_slice(&8u32.to_le_bytes());
                string(&mut bytes, s);
            } else if let Some(flag) = value.as_bool() {
                bytes.extend_from_slice(&7u32.to_le_bytes());
                bytes.push(u8::from(flag));
            } else {
                let values = value.as_array().unwrap();
                bytes.extend_from_slice(&9u32.to_le_bytes());
                bytes.extend_from_slice(&8u32.to_le_bytes());
                bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in values {
                    string(&mut bytes, value.as_str().unwrap());
                }
            }
        }
        let mut offset = 0usize;
        for (name, shape) in tensors {
            string(&mut bytes, name);
            bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                bytes.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&(offset as u64).to_le_bytes());
            let size = shape.iter().map(|&n| n as usize).product::<usize>() * 4;
            offset += size.next_multiple_of(32);
        }
        bytes.resize(bytes.len().next_multiple_of(32) + offset, marker);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn gguf_external_mtp_keeps_main_layers_and_tokenizer() {
        let fixture = Fixture::new();
        let base = Checkpoint::open(&fixture.main).unwrap();
        let side = Checkpoint::open(&fixture.head).unwrap();
        assert!(side.get("tokenizer.ggml.tokens").is_null());
        let merged = Checkpoint::open_with_mtp(&fixture.main, &fixture.head).unwrap();
        assert!(base.arch("nextn_predict_layers").is_null());
        assert!(!base.has_mtp());
        assert!(merged.has_mtp());
        assert_eq!(merged.trunk_layers().unwrap(), LAYERS);
        assert_eq!(merged.config().unwrap(), base.config().unwrap());
        assert_eq!(merged.strings("tokenizer.ggml.tokens").unwrap(), ["a", "b"]);
        assert_eq!(
            merged.file_bytes().unwrap(),
            base.file_bytes().unwrap() + side.file_bytes().unwrap()
        );
        assert_eq!(
            merged.resident_bytes_for(false).unwrap(),
            base.resident_bytes_for(false).unwrap()
        );
        assert!(
            merged.resident_bytes_for(true).unwrap() > merged.resident_bytes_for(false).unwrap()
        );
        let missing = fixture.dir.join("missing.gguf");
        let err = Checkpoint::open_with_mtp(&fixture.main, &missing)
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("--mtp-file") && err.contains("missing.gguf"),
            "{err}"
        );
    }

    #[test]
    fn gguf_external_mtp_validates_but_does_not_import_shared_copies() {
        let fixture = Fixture::new();
        let embedding = ("token_embd.weight".to_owned(), vec![2, 8]);
        let output = ("output.weight".to_owned(), vec![2, 8]);
        let norm = ("output_norm.weight".to_owned(), vec![8]);
        for tied in [false, true] {
            let mut main = vec![embedding.clone(), norm.clone()];
            if !tied {
                main.push(output.clone());
            }
            write(&fixture.main, &main_metadata(), &main, 0);
            fixture.write_head(&fixture.head, 0);
            let head_only = Checkpoint::open_with_mtp(&fixture.main, &fixture.head).unwrap();
            let old_bytes = head_only.file_bytes().unwrap();

            let mut tensors = head_tensors(LAYERS);
            tensors.extend([embedding.clone(), output.clone(), norm.clone()]);
            write(&fixture.head, &[], &tensors, 1);
            let merged = Checkpoint::open_with_mtp(&fixture.main, &fixture.head).unwrap();
            assert!(
                merged.shards[1]
                    .tensors
                    .iter()
                    .all(|t| t.name.starts_with("blk.2."))
            );
            assert_eq!(
                merged.shards[1].tensors.len(),
                head_only.shards[1].tensors.len()
            );
            assert_eq!(merged.shards[0].tensors.len(), main.len());
            assert!(
                merged.shards[0]
                    .tensors
                    .iter()
                    .any(|t| t.name == "token_embd.weight")
            );
            assert_eq!(merged.has("output.weight"), !tied);
            assert_eq!(merged.config().unwrap(), head_only.config().unwrap());
            assert_eq!(merged.resident_bytes(), head_only.resident_bytes());
            assert_eq!(
                merged.resident_bytes_for(true).unwrap(),
                head_only.resident_bytes_for(true).unwrap()
            );
            assert!(merged.file_bytes().unwrap() > old_bytes);
        }
    }

    #[test]
    fn gguf_external_mtp_rejects_bad_or_repeated_shared_copies() {
        let fixture = Fixture::new();
        let embedding = ("token_embd.weight".to_owned(), vec![2, 8]);
        let output = ("output.weight".to_owned(), vec![2, 8]);
        write(
            &fixture.main,
            &main_metadata(),
            &[embedding, output.clone()],
            0,
        );
        for (extra, expected) in [
            (
                vec![("output.weight".to_owned(), vec![3, 8])],
                "external GGUF shared tensor output.weight has shape [3, 8], expected [2, 8]",
            ),
            (
                vec![output.clone(), output],
                "duplicate GGUF tensor output.weight",
            ),
            (
                vec![("output_norm.weight".to_owned(), vec![8])],
                "external GGUF shared tensor output_norm.weight has no main counterpart",
            ),
            (
                vec![("unknown.weight".to_owned(), vec![8])],
                "external GGUF tensor unknown.weight must belong to layer 2",
            ),
        ] {
            let mut tensors = head_tensors(LAYERS);
            tensors.extend(extra);
            write(&fixture.head, &[], &tensors, 0);
            let err = Checkpoint::open_with_mtp(&fixture.main, &fixture.head)
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn gguf_external_mtp_rejects_wrong_layer_duplicates_missing_and_mismatched_geometry() {
        let fixture = Fixture::new();
        let good = head_tensors(LAYERS);
        let assert_error =
            |metadata: &[(String, Value)], tensors: &[(String, Vec<i32>)], want: &str| {
                write(&fixture.head, metadata, tensors, 0);
                let err = Checkpoint::open_with_mtp(&fixture.main, &fixture.head)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(err.contains(want), "{err}");
            };
        assert_error(&[], &head_tensors(LAYERS - 1), "must belong to layer 2");
        for tensor in [good[0].clone(), ("blk.0.attn_norm.weight".into(), vec![8])] {
            let mut duplicate = good.clone();
            duplicate.push(tensor);
            assert_error(&[], &duplicate, "duplicate GGUF tensor");
        }
        assert_error(&[], &good[1..], "nextn.eh_proj.weight");
        let mut missing = good.clone();
        missing.pop();
        assert_error(&[], &missing, "missing GGUF MTP weight");
        for key in [
            "nextn.eh_proj.weight",
            "attn_q.weight",
            "ffn_down_exps.weight",
        ] {
            let mut wrong = good.clone();
            wrong
                .iter_mut()
                .find(|(name, _)| name.ends_with(key))
                .unwrap()
                .1[0] += 1;
            assert_error(&[], &wrong, "invalid GGUF MTP geometry");
        }
        assert_error(
            &[(format!("{ARCH}.expert_count"), json!(8))],
            &good,
            "geometry differs at expert_count",
        );
        let mut mixed = good.clone();
        mixed.push((
            format!("blk.{LAYERS}.indexer.index_qk_proj.weight"),
            vec![6, 8],
        ));
        assert_error(&[], &mixed, "unexpected GGUF MTP weight");
        let mut embedded = main_metadata();
        embedded.push((format!("{ARCH}.nextn_predict_layers"), json!(1)));
        write(&fixture.main, &embedded, &good, 0);
        let err = Checkpoint::open_with_mtp(&fixture.main, &fixture.head)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("already contains an MTP head"), "{err}");
    }

    #[test]
    fn gguf_external_mtp_requires_matching_effective_rope_interleaving() {
        let fixture = Fixture::new();
        let rope = format!("{ARCH}.rope.interleaved");
        for main_flag in [None, Some(false), Some(true)] {
            let mut main = main_metadata();
            main.extend(main_flag.map(|flag| (rope.clone(), json!(flag))));
            write(
                &fixture.main,
                &main,
                &[("blk.0.attn_norm.weight".into(), vec![8])],
                0,
            );
            for head_flag in [None, Some(false), Some(true)] {
                let head = head_flag.map(|flag| (rope.clone(), json!(flag)));
                write(&fixture.head, head.as_slice(), &head_tensors(LAYERS), 0);
                let result = Checkpoint::open_with_mtp(&fixture.main, &fixture.head);
                if main_flag.unwrap_or(false) == head_flag.unwrap_or(false) {
                    assert!(result.is_ok(), "{main_flag:?} / {head_flag:?}");
                } else {
                    let err = result.err().unwrap().to_string();
                    assert!(
                        err.contains("geometry differs at rope.interleaved"),
                        "{err}"
                    );
                }
            }
        }
    }

    #[test]
    fn gguf_external_mtp_checks_raw_hc_shapes_before_splitting() {
        let fixture = Fixture::new();
        let head_shapes = head_tensors(LAYERS);
        let rejected = |tensors: &[(String, Vec<i32>)], label: &str| {
            write(&fixture.head, &[], tensors, 0);
            let err = Checkpoint::open_with_mtp(&fixture.main, &fixture.head)
                .err()
                .expect(label)
                .to_string();
            assert!(err.contains("invalid GGUF MTP geometry"), "{label}: {err}");
        };
        for site in ["attn", "ffn"] {
            let mut tensors = head_shapes.clone();
            let fused = format!("blk.{LAYERS}.hc_{site}_down_inject.weight");
            if site == "ffn" {
                tensors.retain(|(name, _)| {
                    !name.ends_with("hc_ffn_down.weight") && !name.ends_with("hc_ffn_inject.weight")
                });
                tensors.push((fused.clone(), vec![4, 16]));
            }
            write(&fixture.head, &[], &tensors, 0);
            assert!(Checkpoint::open_with_mtp(&fixture.main, &fixture.head).is_ok());
            for shape in [vec![5, 16], vec![3, 16], vec![4, 17], vec![1, 4, 16]] {
                tensors
                    .iter_mut()
                    .find(|(name, _)| name == &fused)
                    .unwrap()
                    .1 = shape;
                rejected(&tensors, &fused);
            }
        }
        for leaf in [
            "hc_attn_up.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
        ] {
            let mut tensors = head_shapes.clone();
            tensors
                .iter_mut()
                .find(|(name, _)| name.ends_with(leaf))
                .unwrap()
                .1[0] += 1;
            rejected(&tensors, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mock_checkpoint(arch: &str) -> Checkpoint {
        let mut metadata = BTreeMap::new();
        metadata.insert("general.architecture".into(), json!(arch));
        metadata.insert(format!("{arch}.ssm.group_count"), json!(16));
        metadata.insert(format!("{arch}.ssm.time_step_rank"), json!(32));
        metadata.insert(format!("{arch}.ssm.inner_size"), json!(4096));
        metadata.insert(format!("{arch}.ssm.state_size"), json!(128));
        Checkpoint {
            shards: Vec::new(),
            metadata,
            external_mtp: None,
        }
    }

    fn mock_tensor(name: &str, dims: &[i32]) -> Tensor {
        Tensor { name: name.into(), dims: dims.to_vec(), encoding: Encoding::F32, offset: 0, bytes: 0 }
    }

    #[test]
    fn qwen27_gguf_norms_are_never_centered_and_flash_mtp_norms_are_centered() {
        let q27 = mock_checkpoint("qwen35");
        for (name, dims) in [
            ("output_norm.weight", &[5120][..]),
            ("blk.0.attn_norm.weight", &[5120][..]),
            ("blk.0.attn_post_norm.weight", &[5120][..]),
            ("blk.0.ffn_norm.weight", &[5120][..]),
            ("blk.0.attn_q_norm.weight", &[256][..]),
            ("blk.0.attn_k_norm.weight", &[256][..]),
            ("blk.64.nextn.enorm.weight", &[5120][..]),
            ("blk.64.nextn.hnorm.weight", &[5120][..]),
            ("blk.64.nextn.shared_head_norm.weight", &[5120][..]),
        ] {
            let specs = q27.import_specs(&mock_tensor(name, dims), 64, true).unwrap();
            assert!(!specs.is_empty(), "expected import spec for {name}");
            for spec in specs {
                assert_eq!(
                    spec.transform.flags & CENTERED,
                    0,
                    "qwen35 {name} -> {} must keep 1+w without CENTERED",
                    spec.name
                );
            }
        }

        let flash = mock_checkpoint("qwen4exp");
        for (name, expect_centered) in [
            ("output_hc_norm.weight", true),
            ("blk.0.attn_norm.weight", true),
            ("blk.0.ssm_norm.weight", false),
            ("blk.48.nextn.enorm.weight", true),
            ("blk.48.nextn.hnorm.weight", true),
            ("blk.48.nextn.hc_head_norm.weight", true),
        ] {
            let specs = flash.import_specs(&mock_tensor(name, &[2048]), 48, true).unwrap();
            assert!(!specs.is_empty(), "expected import spec for {name}");
            for spec in specs {
                assert_eq!(
                    (spec.transform.flags & CENTERED) != 0,
                    expect_centered,
                    "flash {name} -> {} CENTERED mismatch",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn engram_stream_opens_iq4_nl_ple_from_a_later_gguf_shard() {
        let mut checkpoint = mock_checkpoint("qwen4exp");
        checkpoint.metadata.insert("qwen4exp.ple.layers".into(), json!([1]));
        checkpoint.metadata.insert("qwen4exp.block_count".into(), json!(2));
        checkpoint.metadata.insert("qwen4exp.embedding_length".into(), json!(2048));
        let path = std::env::temp_dir().join(format!("vf-gguf-ple-{}", std::process::id()));
        let row_bytes = 72;
        let rows = 256;
        let start = 96;
        let bytes = rows as u64 * row_bytes;
        std::fs::write(&path, vec![0; (start + bytes) as usize]).unwrap();
        let file = File::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        checkpoint.shards = vec![
            Shard { pin: PinnedShard::new(file.try_clone().unwrap()).unwrap(), tensors: Vec::new(), data_offset: 0 },
            Shard {
                pin: PinnedShard::new(file).unwrap(),
                tensors: vec![Tensor {
                    name: PLE_TENSOR.into(),
                    dims: vec![rows, 128],
                    encoding: Encoding::Iq4Nl,
                    offset: start,
                    bytes,
                }],
                data_offset: start,
            },
        ];
        let (engine, stream_bytes) = checkpoint.prepare_ple_stream().unwrap().unwrap();
        assert_eq!(stream_bytes, StreamableTableBytes::same(bytes));
        assert_eq!(checkpoint.streamable_table_bytes(), stream_bytes);
        assert_eq!(engine.table_bytes(), bytes);
        assert!(!engine.is_cache_allocated());
        let bindings = engine.bindings();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].layer_idx, 1);
        assert_eq!(bindings[0].shard_rows, 2);
        assert_eq!(bindings[0].head_width, 128);
        assert_eq!(bindings[0].group_size, 0);
        assert_eq!(bindings[0].bits, 0);
        assert_eq!(bindings[0].gguf_encoding, Some(Encoding::Iq4Nl));

        checkpoint.shards[1].tensors[0].dims[0] = 255;
        assert!(checkpoint.prepare_ple_stream().is_err());
    }

    #[test]
    fn qwen4_gguf_supports_iq4_nl_lookup_tables_16_ple_heads_and_1d_shared_gate() {
        let mut q4 = mock_checkpoint("qwen4exp");
        q4.metadata.insert("qwen4exp.ple.layers".into(), json!([1]));
        q4.metadata.insert("qwen4exp.ple.ngram_size".into(), json!(3));
        q4.metadata.insert("qwen4exp.ple.heads_per_ngram".into(), json!(8));
        assert_eq!(q4.ple_head_count().unwrap(), 16);

        let token_embd = Tensor {
            name: "token_embd.weight".into(),
            dims: vec![248320, 2048],
            encoding: Encoding::Iq4Nl,
            offset: 0,
            bytes: 248320 * (2048 / 32) * 18,
        };
        let specs = q4.import_specs(&token_embd, 40, false).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "language_model.model.embed_tokens.weight");

        let ple_embd = Tensor {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![160003584, 128],
            encoding: Encoding::Iq4Nl,
            offset: 0,
            bytes: 160003584 * (128 / 32) * 18,
        };
        let ple_specs = q4.import_specs(&ple_embd, 40, false).unwrap();
        assert_eq!(ple_specs.len(), 128);
        assert_eq!(ple_specs[0].dims, vec![1250028, 128]);
        assert_eq!(ple_specs[127].transform.first_row, 127 * 1250028);

        let gemm_iq4 = Tensor {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![256, 512, 2048],
            encoding: Encoding::Iq4Nl,
            offset: 0,
            bytes: 0,
        };
        assert!(q4.import_specs(&gemm_iq4, 40, false).is_err());

        let out_iq4 = Tensor {
            name: "output.weight".into(),
            dims: vec![248320, 2048],
            encoding: Encoding::Iq4Nl,
            offset: 0,
            bytes: 0,
        };
        assert!(q4.import_specs(&out_iq4, 40, false).is_err());

        // Skipped draft tensors (mtp = false) or unknown tensors in IQ4_NL are ignored cleanly.
        let skipped_draft_iq4 = Tensor {
            name: "blk.40.ffn_gate_exps.weight".into(),
            dims: vec![256, 512, 2048],
            encoding: Encoding::Iq4Nl,
            offset: 0,
            bytes: 0,
        };
        assert!(q4.import_specs(&skipped_draft_iq4, 40, false).unwrap().is_empty());
        assert!(q4.import_specs(&skipped_draft_iq4, 40, true).is_err());

        let shared_gate = mock_tensor("blk.0.ffn_gate_inp_shexp.weight", &[2048]);
        let gate_specs = q4.import_specs(&shared_gate, 40, false).unwrap();
        assert_eq!(gate_specs.len(), 1);
        assert_eq!(gate_specs[0].name, "language_model.model.layers.0.mlp.shared_expert_gate.weight");
        assert_eq!(gate_specs[0].dims, vec![1, 2048]);
    }

    #[test]
    fn gguf_direct_head_requires_untied_bf16_and_packable_geometry() {
        let fixture = mtp_tests::Fixture::new();
        let mut cp = mock_checkpoint("qwen35");
        cp.shards.push(Shard {
            pin: PinnedShard::open(&fixture.main).unwrap(),
            tensors: vec![mock_tensor(EMBED_TENSOR, &[32, 128])],
            data_offset: 0,
        });
        assert!(cp.untied_bf16_output_head().is_none());
        for (encoding, dims, eligible) in [
            (Encoding::Bf16, [32, 128], true),
            (Encoding::Q4K, [32, 256], false),
            (Encoding::Bf16, [31, 128], false),
            (Encoding::Bf16, [32, 127], false),
            (Encoding::Bf16, [32, 65_536], false),
            (Encoding::Bf16, [1 << 25, 128], false),
        ] {
            cp.shards[0].tensors.push(Tensor { encoding, ..mock_tensor("output.weight", &dims) });
            assert_eq!(cp.untied_bf16_output_head().is_some(), eligible, "{encoding:?} {dims:?}");
            cp.shards[0].tensors.pop();
        }
    }

    #[test]
    fn gguf_embedding_stream_falls_back_for_tied_or_ineligible_layouts() {
        let fixture = mtp_tests::Fixture::new();
        let pin = PinnedShard::open(&fixture.main).unwrap();
        for (encoding, width, untied) in [
            (Encoding::Bf16, 256, false),
            (Encoding::Mxfp4, 256, true),
            (Encoding::F32, 256, true),
            (Encoding::I32, 256, true),
            (Encoding::Q4K, 128, true),
        ] {
            let mut cp = mock_checkpoint("qwen35");
            let mut tensors = vec![Tensor {
                encoding,
                ..mock_tensor(EMBED_TENSOR, &[2, width])
            }];
            if untied {
                tensors.push(mock_tensor("output.weight", &[2, width]));
            }
            cp.shards.push(Shard { pin: pin.clone(), tensors, data_offset: 0 });
            assert!(cp.prepare_embed_stream(1024).unwrap().is_none(), "{encoding:?}");
            assert_eq!(cp.streamable_table_bytes(), StreamableTableBytes::default());
        }
    }

    #[test]
    fn streamable_ple_checks_layout_and_tracks_disk_vs_resident() {
        let path = std::env::temp_dir().join(format!("vf-gguf-ple-policy-{}", std::process::id()));
        let max_bytes = 256 * 320usize;
        std::fs::write(&path, vec![0; 96 + max_bytes]).unwrap();
        let template_file = File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let make_checkpoint = |arch: &str, width: i32, embed: u64, encoding: Encoding, rows: i32, layers: serde_json::Value, block_count: i32| {
            let mut cp = mock_checkpoint(arch);
            cp.metadata.insert(format!("{arch}.ple.layers"), layers);
            cp.metadata.insert(format!("{arch}.block_count"), json!(block_count));
            cp.metadata.insert(format!("{arch}.embedding_length"), json!(embed));
            let (block, block_bytes) = encoding.block();
            let bytes = (rows as u64) * (width as u64 / block) * block_bytes;
            cp.shards = vec![Shard {
                pin: PinnedShard::new(template_file.try_clone().unwrap()).unwrap(),
                tensors: vec![Tensor {
                    name: PLE_TENSOR.into(),
                    dims: vec![rows, width],
                    encoding,
                    offset: 96,
                    bytes,
                }],
                data_offset: 96,
            }];
            cp
        };

        // Supported streamable encodings (both disk bytes and repacked resident bytes).
        for (arch, width, embed, encoding, disk_row, res_row) in [
            ("qwen4exp", 128, 2048u64, Encoding::Iq4Nl, 72u64, 72u64),
            ("qwen4_exp", 128, 2048, Encoding::Q4_0, 72, 80),
            ("qwen4exp", 128, 2048, Encoding::Q8_0, 136, 144),
            ("qwen4exp", 160, 2560, Encoding::Iq4Nl, 90, 90),
            ("qwen4exp", 160, 2560, Encoding::Bf16, 320, 320),
            ("qwen4exp", 128, 2048, Encoding::F16, 256, 256),
            ("qwen4moe", 128, 2048, Encoding::Iq4Nl, 72, 72),
            ("qwen4_moe", 128, 2048, Encoding::Iq4Nl, 72, 72),
            ("qwen4", 128, 2048, Encoding::Iq4Nl, 72, 72),
        ] {
            let cp = make_checkpoint(arch, width, embed, encoding, 256, json!([1]), 2);
            let want = StreamableTableBytes {
                disk: 256 * disk_row,
                resident: 256 * res_row,
            };
            assert_eq!(cp.streamable_table_bytes(), want);
            let (engine, desc) = cp.prepare_ple_stream().unwrap().unwrap();
            assert_eq!(desc, want);
            assert_eq!(engine.table_bytes(), want.disk);
        }

        // Unsupported encodings and other architectures keep their tables resident.
        for (arch, encoding) in [
            ("qwen4exp", Encoding::F32),
            ("glm5-next", Encoding::Iq4Nl),
            ("qwen35", Encoding::Iq4Nl),
        ] {
            let cp = make_checkpoint(arch, 128, 2048, encoding, 256, json!([1]), 2);
            assert!(cp.streamable_ple().unwrap().is_none());
            assert!(cp.prepare_ple_stream().unwrap().is_none());
            assert_eq!(cp.streamable_table_bytes(), StreamableTableBytes::default());
        }

        // Invalid PLE geometry/shape: estimator returns 0 while loader preserves Err.
        for (rows, embed, layers, blocks) in [
            (255, 2048u64, json!([1]), 2),
            (256, 4096, json!([1]), 2),
            (256, 2048, json!([0, 1]), 2),
            (256, 2048, json!([2]), 2),
        ] {
            let cp = make_checkpoint("qwen4exp", 128, embed, Encoding::Iq4Nl, rows, layers, blocks);
            assert!(cp.streamable_ple().is_err());
            assert!(cp.prepare_ple_stream().is_err());
            assert_eq!(cp.streamable_table_bytes(), StreamableTableBytes::default());
        }
    }

    #[test]
    fn resident_bytes_for_matches_import_plan_and_toggles_draft_layer() {
        let path = std::env::temp_dir().join(format!("vf-gguf-resident-mtp-{}", std::process::id()));
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let file = File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let make_tensor = |name: &str, dims: &[i32], encoding: Encoding| -> Tensor {
            let (block, block_bytes) = encoding.block();
            let elems: u64 = dims.iter().map(|&d| d as u64).product();
            Tensor {
                name: name.into(),
                dims: dims.to_vec(),
                encoding,
                offset: 0,
                bytes: (elems / block) * block_bytes,
            }
        };

        // 1. Qwen4/Flash GGUF with trunk layer 0, skipped rope_freqs, and draft layer 40.
        let mut q4 = mock_checkpoint("qwen4exp");
        q4.metadata.insert("qwen4exp.block_count".into(), json!(40));
        let trunk_q = make_tensor("blk.0.attn_q.weight", &[256, 256], Encoding::Q4K);
        let rope_skip = make_tensor("rope_freqs.weight", &[64], Encoding::F32);
        let draft_q = make_tensor("blk.40.attn_q.weight", &[256, 256], Encoding::Q8_0);
        let draft_norm = make_tensor("blk.40.attn_norm.weight", &[256], Encoding::F32);
        // F32 attn_norm repacks to BF16 (2 B/elem, not 4 B/elem).
        let expected_trunk = (256 * 256 / 32) * 20;
        let expected_draft = (256 * 256 / 32) * 36 + 256 * 2;
        q4.shards = vec![Shard {
            pin: PinnedShard::new(file.try_clone().unwrap()).unwrap(),
            tensors: vec![trunk_q, rope_skip, draft_q, draft_norm],
            data_offset: 0,
        }];
        let without_mtp = q4.resident_bytes_for(false).unwrap();
        let with_mtp = q4.resident_bytes_for(true).unwrap();
        assert_eq!(without_mtp, expected_trunk);
        assert_eq!(with_mtp - without_mtp, expected_draft);
        assert!(q4.resident_bytes() > with_mtp, "unfiltered resident_bytes included skipped rope_freqs");

        // 2. GLM GGUF with trunk layer 0, FLOAT32 output_hc_fn, MLA k_b/v_b join, and NextN draft layer 45.
        // GGUF `block_count` includes the 1 NextN draft layer (45 trunk + 1 draft = 46).
        let mut glm = mock_checkpoint("glm5-next");
        glm.metadata.insert("glm5-next.block_count".into(), json!(46));
        let glm_trunk = make_tensor("blk.0.attn_q.weight", &[256, 256], Encoding::Q8_0);
        let glm_hc_fn = make_tensor("output_hc_fn.weight", &[4, 256], Encoding::F16);
        let glm_kb = make_tensor("blk.3.attn_k_b.weight", &[4, 64, 128], Encoding::Q4K);
        let glm_vb = make_tensor("blk.3.attn_v_b.weight", &[4, 64, 128], Encoding::Q4K);
        let glm_draft = make_tensor("blk.45.nextn.eh_proj.weight", &[256, 512], Encoding::Q4K);
        // output_hc_fn gets FLOAT32 flag -> 4 B/elem (4096 B, not 2048 B).
        // k_b + v_b join under MLA -> Q8_g64 (68 B / 64 elems) instead of Q4K (40 B / 64 elems).
        let joined_mla_elems: u64 = 2 * 4 * 64 * 128;
        let joined_mla_bytes = joined_mla_elems + (joined_mla_elems / 64) * 4;
        let glm_trunk_bytes = (256 * 256 / 32) * 36 + 4 * 256 * 4 + joined_mla_bytes;
        let glm_draft_bytes = (256 * 512 / 32) * 20;
        glm.shards = vec![Shard {
            pin: PinnedShard::new(file.try_clone().unwrap()).unwrap(),
            tensors: vec![glm_trunk, glm_hc_fn, glm_kb, glm_vb, glm_draft],
            data_offset: 0,
        }];
        assert_eq!(glm.resident_bytes_for(false).unwrap(), glm_trunk_bytes);
        assert_eq!(
            glm.resident_bytes_for(true).unwrap() - glm.resident_bytes_for(false).unwrap(),
            glm_draft_bytes
        );

        // 3. IQ4_NL draft GEMM tensor: skipped cleanly when mtp=false, rejected when mtp=true.
        q4.shards[0]
            .tensors
            .push(make_tensor("blk.40.ffn_gate_exps.weight", &[4, 64, 64], Encoding::Iq4Nl));
        assert_eq!(q4.resident_bytes_for(false).unwrap(), expected_trunk);
        assert!(q4.resident_bytes_for(true).is_err());
    }

    #[test]
    fn gguf_resident_bytes_match_native_repack_and_cache() {
        unsafe extern "C" {
            fn vf_text_model_new(
                layers: *const u8,
                layer_count: usize,
                eos: u32,
                experts_per_tok: usize,
                norm_topk_prob: bool,
                group_size: i32,
                bits: i32,
                mode: i32,
                yarn_4x: bool,
                dense_27b: bool,
                model: *mut *mut c_void,
                error: *mut c_char,
                capacity: usize,
            ) -> i32;
            fn vf_text_model_weight_bytes(model: *const c_void) -> u64;
            fn vf_text_model_free(model: *mut c_void);
        }

        let dir = std::env::temp_dir().join(format!("vf-gguf-native-nbytes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let new_model = || -> *mut c_void {
            let plan = [0u8; 4];
            let mut handle = std::ptr::null_mut();
            let mut err = [0 as c_char; 256];
            let rc = unsafe {
                vf_text_model_new(
                    plan.as_ptr(),
                    plan.len(),
                    0,
                    0,
                    false,
                    64,
                    4,
                    0,
                    false,
                    true,
                    &mut handle,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };

            assert_eq!(rc, 0);
            handle
        };

        // A cache with 65 tensors needs two polls. Abandoning it after the first poll
        // must leave the destination empty and permit a fresh load on the same thread.
        let staged_path = dir.join("staged.safetensors");
        let header = (0..65).map(|i| {
            (format!("tensor.{i}"), json!({
                "dtype": "BF16", "shape": [1], "data_offsets": [i * 2, i * 2 + 2],
            }))
        }).chain([("__metadata__".into(), json!({"vesperforge_affine": ""}))])
            .collect::<serde_json::Map<_, _>>();
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend([0; 130]);
        fs::write(&staged_path, file).unwrap();
        let staged_model = new_model();
        let staged_pin = PinnedShard::open(&staged_path).unwrap();
        let mut load = Box::pin(load_cache_steps(staged_model, &staged_path, &staged_pin, false, false, None));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(load.as_mut(), &mut context).is_pending());
        assert_eq!(unsafe { vf_text_model_weight_bytes(staged_model) }, 0);
        drop(load);
        assert_eq!(unsafe { vf_text_model_weight_bytes(staged_model) }, 0);
        crate::text::finish_steps(load_cache_steps(staged_model, &staged_path, &staged_pin, false, false, None)).unwrap();
        assert_eq!(unsafe { vf_text_model_weight_bytes(staged_model) }, 130);
        unsafe { vf_text_model_free(staged_model) };

        let write_gguf = |path: &Path, include_output: bool| {
            let mut bytes = b"GGUF".to_vec();
            let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
            let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
            let push_str = |out: &mut Vec<u8>, s: &str| {
                push_u64(out, s.len() as u64);
                out.extend_from_slice(s.as_bytes());
            };
            // Tensors:
            // - token_embd.weight: BF16 [64, 256] -> 32,768 B
            // - blk.0.attn_q.weight: F32 [64, 256] -> repacks to BF16 = 32,768 B (NOT 65,536 B!)
            // - blk.4.ffn_gate.weight: Q8_0 [64, 256] (draft) -> (16384/32)*36 = 18,432 B
            // - optional output.weight: Q6_K [64, 256] -> 6-bit/g32 = (16384/256)*224 = 14,336 B (NOT 17,408 B!)
            let embd_data = vec![0u8; 64 * 256 * 2];
            let q_f32_data = vec![0u8; 64 * 256 * 4];
            let mxfp4_data = vec![0u8; (64 * 256 / 32) * 17];
            let draft_q8_data = vec![0u8; (64 * 256 / 32) * 34];
            let out_q6k_data = vec![0u8; (64 * 256 / 256) * 210];
            let mut tensors: Vec<(&str, &[u64], u32, &[u8])> = vec![
                ("token_embd.weight", &[256, 64], 30, &embd_data),
                ("blk.0.attn_q.weight", &[256, 64], 0, &q_f32_data),
                ("blk.0.attn_k.weight", &[256, 64], 39, &mxfp4_data),
                ("blk.4.ffn_gate.weight", &[256, 64], 8, &draft_q8_data),
            ];
            if include_output {
                tensors.push(("output.weight", &[256, 64], 14, &out_q6k_data));
            }
            push_u32(&mut bytes, 3);
            push_u64(&mut bytes, tensors.len() as u64);
            push_u64(&mut bytes, 2); // 2 metadata entries
            push_str(&mut bytes, "general.architecture");
            push_u32(&mut bytes, 8);
            push_str(&mut bytes, "qwen35");
            push_str(&mut bytes, "qwen35.block_count");
            push_u32(&mut bytes, 4);
            push_u32(&mut bytes, 4);
            let mut offset = 0usize;
            for (name, dims, kind, data) in &tensors {
                push_str(&mut bytes, name);
                push_u32(&mut bytes, dims.len() as u32);
                for &d in *dims {
                    push_u64(&mut bytes, d);
                }
                push_u32(&mut bytes, *kind);
                push_u64(&mut bytes, offset as u64);
                offset += data.len().next_multiple_of(32);
            }
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            for (_, _, _, data) in &tensors {
                bytes.extend_from_slice(data);
                bytes.resize(bytes.len().next_multiple_of(32), 0);
            }
            std::fs::write(path, bytes).unwrap();
        };

        // Case A: untied Q6_K output.weight + F32 attn_q + Q8_0 draft, direct import & cache hit.
        let untied_path = dir.join("untied.gguf");
        write_gguf(&untied_path, true);
        let cp = Checkpoint::open(&untied_path).unwrap();
        let expected_mxfp4: u64 = 64 * 256 / 32 * 17;
        let expected_no_mtp: u64 = 32_768 + 32_768 + 14_336 + expected_mxfp4;
        let expected_draft: u64 = 18_432;
        assert_eq!(cp.resident_bytes_for(false).unwrap(), expected_no_mtp);
        assert_eq!(cp.resident_bytes_for(true).unwrap(), expected_no_mtp + expected_draft);
        // Old source-encoding estimate would have overcounted Q6_K (17,408 vs 14,336) and F32 (65,536 vs 32,768).
        assert!(cp.resident_bytes() > expected_no_mtp + expected_draft);

        for (mtp, want) in [(false, expected_no_mtp), (true, expected_no_mtp + expected_draft)] {
            let m = new_model();
            cp.load_weights(m, mtp, false).unwrap();
            let direct_nbytes = unsafe { vf_text_model_weight_bytes(m) };
            assert_eq!(direct_nbytes, want, "direct native nbytes mismatch for mtp={mtp}");
            let cache_file = dir.join(format!("untied-mtp-{mtp}.safetensors"));
            save_cache(m, &cache_file, || Ok(())).unwrap();
            unsafe { vf_text_model_free(m) };

            let cached_m = new_model();
            crate::text::finish_steps(load_cache_steps(cached_m, &cache_file, &PinnedShard::open(&cache_file).unwrap(), false, false, None)).unwrap();
            let cached_nbytes = unsafe { vf_text_model_weight_bytes(cached_m) };
            assert_eq!(cached_nbytes, want, "cached native nbytes mismatch for mtp={mtp}");
            unsafe { vf_text_model_free(cached_m) };
        }

        // Case B: tied output head (no output.weight) -> tie_output shares Array, deduplicated to 0 extra bytes.
        let tied_path = dir.join("tied.gguf");
        write_gguf(&tied_path, false);
        let tied_cp = Checkpoint::open(&tied_path).unwrap();
        let expected_tied_no_mtp: u64 = 32_768 + 32_768 + expected_mxfp4;
        assert_eq!(tied_cp.resident_bytes_for(false).unwrap(), expected_tied_no_mtp);
        let m = new_model();
        tied_cp.load_weights(m, false, false).unwrap();
        let tied_nbytes = unsafe { vf_text_model_weight_bytes(m) };
        assert_eq!(tied_nbytes, expected_tied_no_mtp, "tied lm_head must be deduplicated");
        unsafe { vf_text_model_free(m) };

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gguf_reports_all_unsupported_types_across_shards() {
        let dir = std::env::temp_dir().join(format!("vf-gguf-types-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let shards = [
            dir.join("types-00001-of-00002.gguf"),
            dir.join("types-00002-of-00002.gguf"),
        ];
        let push_str = |out: &mut Vec<u8>, value: &str| {
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        };
        for (shard, kinds) in [[23u32, 18, 42], [23u32, 22, 100]].into_iter().enumerate() {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&3u64.to_le_bytes());
            bytes.extend_from_slice(&2u64.to_le_bytes());
            for (key, value) in [("split.no", shard as u32), ("split.count", 2)] {
                push_str(&mut bytes, key);
                bytes.extend_from_slice(&4u32.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for (index, kind) in kinds.into_iter().enumerate() {
                push_str(&mut bytes, &format!("tensor_{shard}_{index}"));
                bytes.extend_from_slice(&2u32.to_le_bytes());
                bytes.extend_from_slice(&256u64.to_le_bytes());
                bytes.extend_from_slice(&1u64.to_le_bytes());
                bytes.extend_from_slice(&kind.to_le_bytes());
                bytes.extend_from_slice(&0u64.to_le_bytes());
            }
            std::fs::write(&shards[shard], bytes).unwrap();
        }
        let error = Checkpoint::read(&shards[0]).err().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(error.to_string(), concat!(
            "unsupported GGUF tensor types (tensor counts): 18 (IQ3_XXS): 1, ",
            "22 (IQ2_S): 1, 23 (IQ4_XS): 2, ",
            "42 (Q2_0 in upstream ggml or a non-standard/fork type): 1, ",
            "100 (non-standard/fork type): 1",
        ));
    }

    #[test]
    fn gguf_maps_post_attention_norm_for_trunk_and_mtp_draft() {
        let dir = std::env::temp_dir().join(format!("vf-gguf-post-attn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen35_mtp.gguf");
        let mut bytes = b"GGUF".to_vec();
        let push_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |out: &mut Vec<u8>, v: u64| out.extend_from_slice(&v.to_le_bytes());
        let push_str = |out: &mut Vec<u8>, s: &str| {
            push_u64(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        };
        let norm_data = vec![0u8; 64 * 4];
        let tensors: Vec<(&str, &[u64], u32, &[u8])> = vec![
            ("blk.0.post_attention_norm.weight", &[64], 0, &norm_data),
            ("blk.4.post_attention_norm.weight", &[64], 0, &norm_data),
        ];
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, tensors.len() as u64);
        push_u64(&mut bytes, 2);
        push_str(&mut bytes, "general.architecture");
        push_u32(&mut bytes, 8);
        push_str(&mut bytes, "qwen35");
        push_str(&mut bytes, "qwen35.block_count");
        push_u32(&mut bytes, 4);
        push_u32(&mut bytes, 4);
        let mut offset = 0usize;
        for (name, dims, kind, data) in &tensors {
            push_str(&mut bytes, name);
            push_u32(&mut bytes, dims.len() as u32);
            for &d in *dims {
                push_u64(&mut bytes, d);
            }
            push_u32(&mut bytes, *kind);
            push_u64(&mut bytes, offset as u64);
            offset += data.len().next_multiple_of(32);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        for (_, _, _, data) in &tensors {
            bytes.extend_from_slice(data);
            bytes.resize(bytes.len().next_multiple_of(32), 0);
        }
        std::fs::write(&path, bytes).unwrap();

        let cp = Checkpoint::open(&path).unwrap();
        let names: Vec<String> = cp.shards[0]
            .tensors
            .iter()
            .flat_map(|t| cp.import_specs(t, 4, true).unwrap())
            .map(|s| s.name)
            .collect();
        assert_eq!(
            names,
            vec![
                "language_model.model.layers.0.post_attention_layernorm.weight",
                "language_model.mtp.layers.0.post_attention_layernorm.weight",
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cooperative_save_cache_yields_to_device_and_cleans_temp_on_cancel() {
        use std::sync::mpsc::sync_channel;

        unsafe extern "C" {
            fn vf_text_model_new(
                layers: *const u8,
                layer_count: usize,
                eos: u32,
                experts_per_tok: usize,
                norm_topk_prob: bool,
                group_size: i32,
                bits: i32,
                mode: i32,
                yarn_4x: bool,
                dense_27b: bool,
                model: *mut *mut c_void,
                error: *mut c_char,
                capacity: usize,
            ) -> i32;
            fn vf_text_model_free(model: *mut c_void);
        }

        let dir = std::env::temp_dir().join(format!("vf-gguf-coop-save-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let make_model = || {
            let plan = [0u8; 4];
            let mut handle = std::ptr::null_mut();
            let mut err = [0 as c_char; 256];
            let rc = unsafe {
                vf_text_model_new(
                    plan.as_ptr(),
                    plan.len(),
                    0,
                    0,
                    false,
                    64,
                    4,
                    0,
                    false,
                    true,
                    &mut handle,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, 0);
            let vals = [1i64; 8];
            let name = CString::new("tensor.weight").unwrap();
            crate::text::native_call(|e, c| unsafe {
                vf_gguf_load_i64(handle, name.as_ptr(), vals.as_ptr(), vals.len() as i32, e, c)
            })
            .unwrap();
            handle
        };

        let model = make_model();
        let dest = dir.join("saved.safetensors");
        let (entered_tx, entered_rx) = sync_channel(0);
        let (release_tx, release_rx) = sync_channel(0);

        let mut loader = crate::text::TextModelLoader::new_for_test({
            let dest = dest.clone();
            async move {
                save_cache_steps(model, &dest, &dest, move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(())
                })
                .await?;
                unreachable!("cancelled save must not complete")
            }
        });
        let (poll, waiting_io) = crate::text::poll_load_io(|| loader.step());
        assert!(poll.is_pending() && waiting_io, "save_cache_steps must yield with waiting_io=true");
        entered_rx.recv().unwrap();
        assert!(
            fs::read_dir(&dir)
                .unwrap()
                .any(|entry| entry.unwrap().path().extension().is_some_and(|ext| ext == "tmp")),
            "temporary file must exist before cancellation"
        );

        drop(loader);
        release_tx.send(()).unwrap();
        // Wait for the detached save worker to unlink the .tmp file on cancellation.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while fs::read_dir(&dir).unwrap().next().is_some() {
            assert!(
                std::time::Instant::now() < deadline,
                "cancelled save left temporary file behind"
            );
            std::thread::yield_now();
        }
        assert!(!dest.exists());

        // Normal cooperative save yields with waiting_io=true and publishes atomically.
        let mut ok_loader = crate::text::TextModelLoader::new_for_test({
            let dest = dest.clone();
            async move {
                save_cache_steps(model, &dest, &dest, || Ok(())).await?;
                Err(TextError::other("done".into()))
            }
        });
        let mut saw_waiting = false;
        loop {
            let (poll, waiting) = crate::text::poll_load_io(|| ok_loader.step());
            saw_waiting |= waiting;
            if poll.is_ready() {
                break;
            }
        }
        assert!(saw_waiting);
        assert!(dest.is_file());
        let entries: Vec<_> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(entries.into_iter().collect::<BTreeSet<_>>(), BTreeSet::from([
            dest.with_extension("lock"), dest,
        ]));

        unsafe { vf_text_model_free(model) };
        let _ = fs::remove_dir_all(&dir);
    }
}
