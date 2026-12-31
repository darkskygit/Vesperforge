//! Load-time conversion of Hugging Face packed checkpoints (`fp8`, `awq`, `gptq`, packed
//! `nvfp4` and `mxfp4`) into MLX tensors.
//!
//! The reader opens every shard with `F_NOCACHE` and reads one projection at a time through
//! a bounded page-aligned slab straight into MLX host-visible memory, so neither the page
//! cache nor a second copy of the checkpoint grows during the load. Each projection is
//! converted on the GPU and handed on before the next one is read. Experts stored one by one
//! convert one by one, and the model stacks each bank after the load.
//!
//! With a cache directory the converted tensors land in MLX SafeTensors shards. Each shard
//! is written to a `.part` file, synced and renamed, and a `READY` marker commits the
//! directory. Later loads read that directory as a plain MLX checkpoint.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    ffi::{CString, c_char, c_void},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    str::FromStr,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

use serde_json::{Value, json};

use crate::{
    moss_lora::{PristineSource, SafetensorsTensorMeta, Sha256, hex_sha256},
    quant_config::{Mode, QuantSpec, Quantization, Source, with_expert_banks},
    quantize::writer::{self, FileLock},
    session_cache::PinnedSource,
    weight_digest::{self, RegionKey},
};

/// MLX keeps at most this many freed bytes cached while a checkpoint converts.
const CACHE_LIMIT: u64 = 512 << 20;

/// A cache shard is written once its converted tensors reach this size.
fn cache_shard_bytes(host_bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    if host_bytes == 0 || host_bytes > 64 * GIB {
        2 * GIB
    } else if host_bytes > 32 * GIB {
        GIB
    } else {
        512 << 20
    }
}

/// MLX NVFP4 global scales are the tensor amplitude: `F8E4M3_MAX * F4E2M1_MAX` times the
/// per-tensor scale that ModelOpt stores.
const NVFP4_AMPLITUDE: f32 = 448.0 * 6.0;

static QUIET: AtomicBool = AtomicBool::new(false);

/// Silence non-error CLI status lines emitted by weight conversion and streaming.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::Release);
}

pub(crate) fn is_quiet() -> bool {
    QUIET.load(Ordering::Acquire)
}

fn note_auto_target(target: Target, picked: Target, host_bytes: u64) {
    #[cfg(not(test))]
    if target == Target::Auto && picked != Target::Bf16 && !is_quiet() {
        eprintln!(
            "vesperforge: note: convert-target=auto selected {} (host {:.1} GiB)",
            picked.name(),
            host_bytes as f64 / (1u64 << 30) as f64
        );
    }
    #[cfg(test)]
    let _ = (target, picked, host_bytes, is_quiet());
}

/// Layout for weights that the converter must decode to floating point (`fp8`, and
/// `gptq` with activation-order groups).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// Pick the widest layout whose weights fit in half of the host memory.
    Auto,
    /// Keep BF16.
    Bf16,
    /// MLX affine 8-bit, group 64.
    Q8,
    /// MLX affine 4-bit, group 64, for routed experts and 8-bit, group 64, elsewhere.
    Oq4,
}

impl FromStr for Target {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "q8" => Ok(Self::Q8),
            "oq4" => Ok(Self::Oq4),
            _ => Err(format!("unknown conversion target {value:?}: use auto, bf16, q8 or oq4")),
        }
    }
}

impl Target {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Oq4 => "oq4",
        }
    }

    /// The layout of one decoded weight with `columns` inputs. Rows whose width does not
    /// fill whole 64-wide groups stay BF16.
    fn spec(self, prefix: &str, columns: usize) -> Option<QuantSpec> {
        if columns % 64 != 0 {
            return None;
        }
        match self {
            Self::Auto | Self::Bf16 => None,
            Self::Q8 => Some(QuantSpec::affine(64, 8)),
            Self::Oq4 if prefix.contains(".experts.") || prefix.contains(".switch_mlp.") => {
                Some(QuantSpec::affine(64, 4))
            }
            Self::Oq4 => Some(QuantSpec::affine(64, 8)),
        }
    }

    fn decoded_bytes(self, elements: u64, expert: bool, quantizable: bool) -> u64 {
        if !quantizable {
            return elements.saturating_mul(2);
        }
        match self {
            Self::Auto | Self::Bf16 => elements.saturating_mul(2),
            Self::Q8 => elements.saturating_add(elements / 16),
            Self::Oq4 if expert => (elements / 2).saturating_add(elements / 16),
            Self::Oq4 => elements.saturating_add(elements / 16),
        }
    }

    fn known_bytes(self, sizes: &Sizes) -> u64 {
        match self {
            Self::Auto | Self::Bf16 => sizes.kept.saturating_add(sizes.decoded.saturating_mul(2)),
            Self::Q8 => sizes
                .kept
                .saturating_add(sizes.decoded)
                .saturating_add(sizes.decoded / 16),
            Self::Oq4 => {
                let experts = sizes.decoded_experts.min(sizes.decoded);
                let dense = sizes.decoded.saturating_sub(experts);
                sizes
                    .kept
                    .saturating_add(dense)
                    .saturating_add(dense / 16)
                    .saturating_add(experts / 2)
                    .saturating_add(experts / 16)
            }
        }
    }

    /// Upper-bound resident weight bytes for a resolved conversion target, used by `Auto`
    /// layout selection. GPTQ layers with `g_idx` are mutually exclusive between contiguous
    /// packed output and dense/repacked output (never both).
    fn estimated_bytes(self, sizes: &Sizes) -> u64 {
        sizes.ambiguous_gptq.iter().fold(self.known_bytes(sizes), |acc, layer| {
            let decoded = self.decoded_bytes(layer.elements, layer.expert, layer.quantizable);
            acc.saturating_add(layer.packed_bytes.max(decoded))
        })
    }

    /// Provable header-only lower bound on post-conversion resident weight bytes for `self`.
    /// Unambiguous layers (kept, AWQ, FP4, FP8, GPTQ without `g_idx`) contribute their exact
    /// output bytes; GPTQ layers carrying `g_idx` contribute `min(packed, decoded)` so pre-load
    /// admission never rejects a checkpoint that fits after inspecting `g_idx`.
    fn minimum_bytes(self, sizes: &Sizes) -> u64 {
        sizes.ambiguous_gptq.iter().fold(self.known_bytes(sizes), |acc, layer| {
            let decoded = self.decoded_bytes(layer.elements, layer.expert, layer.quantizable);
            acc.saturating_add(layer.packed_bytes.min(decoded))
        })
    }

    /// Resolve `Auto` from the resident size of each candidate layout.
    fn pick(self, sizes: &Sizes, host_bytes: u64) -> Self {
        if self != Self::Auto {
            return self;
        }
        let budget = host_bytes / 2;
        if Self::Bf16.estimated_bytes(sizes) <= budget {
            Self::Bf16
        } else if Self::Q8.estimated_bytes(sizes) <= budget {
            Self::Q8
        } else {
            Self::Oq4
        }
    }
}

/// Conversion settings from the command line or the daemon configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub target: Target,
    pub cache: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self { target: Target::Auto, cache: None }
    }
}

/// A GPTQ projection carrying `g_idx` whose header alone cannot distinguish contiguous
/// packed output from activation-order dense/repacked output.
struct AmbiguousGptq {
    packed_bytes: u64,
    elements: u64,
    expert: bool,
    quantizable: bool,
}

/// Weight bytes before the decode target is known.
#[derive(Default)]
struct Sizes {
    /// Output bytes whose size does not depend on the decode target (kept tensors, AWQ/FP4,
    /// GPTQ without `g_idx`, and non-64-aligned FP8 weights that stay BF16).
    kept: u64,
    /// Elements of 64-aligned weights that always decode to floating point (FP8).
    decoded: u64,
    /// Elements of `decoded` weights that `Oq4` quantizes to 4-bit (routed experts).
    decoded_experts: u64,
    /// GPTQ projections with `g_idx`, mutually exclusive between packed and decoded outputs.
    ambiguous_gptq: Vec<AmbiguousGptq>,
}

enum Job {
    Keep { source: String, output: String },
    Awq { prefix: String, output: String },
    Gptq { prefix: String, output: String },
    Fp8 { prefix: String, weight: String, output: String, scale: String },
    Fp4 { prefix: String, output: String, weight: String, scales: String, global: Option<Global> },
}

/// How a checkpoint stores the NVFP4 tensor scale.
enum Global {
    /// ModelOpt `weight_scale_2`: the dequantized weight is `code * scale * value`.
    Multiply(String),
    /// compressed-tensors `weight_global_scale`: the weight is `code * scale / value`.
    Divide(String),
}

struct Located<'a> {
    shard: usize,
    meta: &'a SafetensorsTensorMeta,
}

fn normalized_ple_name(name: &str) -> Option<String> {
    let (prefix, part) = name.split_once(".ngram_embedding.shard_")?;
    let (index, suffix) = part.split_once('.')?;
    if index.is_empty() || suffix.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let digits = index.trim_start_matches('0');
    let index = if digits.is_empty() { "0" } else { digits };
    Some(format!("{prefix}.ngram_embedding.shards.{index}.{suffix}"))
}

fn mtp_suffix(name: &str) -> Option<&str> {
    crate::text::DENSE_MTP_ROOTS.iter().find_map(|root| name.strip_prefix(root))
}

/// The MLX name of a Hugging Face tensor that the model accepts, if any.
fn canonical(name: &str, accepts: &dyn Fn(&str) -> bool) -> Option<String> {
    let ple = normalized_ple_name(name);
    let name = ple.as_deref().unwrap_or(name);
    if let Some(rest) = mtp_suffix(name) {
        let output = format!("language_model.mtp.{rest}");
        if accepts(&output) {
            return Some(output);
        }
        return accepts(name).then(|| name.to_owned());
    }
    if accepts(name) {
        return Some(name.to_owned());
    }
    let candidates = [
        name.strip_prefix("model.language_model.").map(|rest| format!("language_model.model.{rest}")),
        name.strip_prefix("model.").map(|rest| format!("language_model.model.{rest}")),
        name.starts_with("lm_head").then(|| format!("language_model.{name}")),
    ];
    candidates.into_iter().flatten().find(|candidate| accepts(candidate))
}

/// Header-only check for unquantized Hugging Face SafeTensors checkpoints whose tensor names
/// (`model.language_model.*`, `model.layers.*`, `lm_head.*`, `mtp.*`), 3D fused routed experts
/// (`experts.{gate_up_proj,down_proj}`) or PyTorch `[C, 1, K]` conv1d weights need translation
/// before native MLX execution. Native MLX checkpoints return `false` with zero payload I/O.
pub(crate) fn needs_hf_normalization(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    is_glm: bool,
) -> Result<bool, String> {
    Ok(Reader::pinned(source)?.needs_hf_normalization(accepts, is_glm, normalization_candidate(quant)))
}

fn normalization_candidate(quant: &Quantization) -> bool {
    quant.defaults.is_none() && quant.overrides.is_empty()
}

/// Tensors that only quantized activations use. MLX runs BF16 activations.
fn activation_scale(name: &str) -> bool {
    [".input_scale", ".k_scale", ".v_scale", ".input_global_scale", ".input_zero_point"]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

struct Reader {
    shards: Vec<PristineSource>,
    files: Vec<String>,
    versions: Vec<RegionKey>,
}

impl Reader {
    fn open(path: &Path) -> Result<Self, String> {
        Self::pinned(&PinnedSource::open(path).map_err(|err| format!("{}: {err}", path.display()))?)
    }

    /// Read the shards that the index names through the descriptors of `source`.
    fn pinned(source: &PinnedSource) -> Result<Self, String> {
        let path = source.root();
        let files = if let Some(index) = source.index() {
            let raw: Value = serde_json::from_slice(index)
                .map_err(|err| format!("{}: {err}", path.join("model.safetensors.index.json").display()))?;
            let map = raw
                .get("weight_map")
                .and_then(Value::as_object)
                .ok_or("index has no weight_map")?;
            let mut files: Vec<String> =
                map.values().filter_map(|file| file.as_str().map(str::to_owned)).collect();
            files.sort();
            files.dedup();
            files
        } else {
            vec!["model.safetensors".into()]
        };
        let mut shards = Vec::with_capacity(files.len());
        let mut versions = Vec::with_capacity(files.len());
        for name in &files {
            let shard = Path::new(name);
            if shard.components().count() != 1
                || shard.extension().and_then(|ext| ext.to_str()) != Some("safetensors")
            {
                return Err(format!("invalid checkpoint shard name {name:?}"));
            }
            let shard = path.join(shard);
            let file = source
                .shard(&shard)
                .and_then(|pinned| pinned.file.try_clone())
                .map_err(|err| format!("{}: {err}", shard.display()))?;
            versions.push(file_version(&file, &shard)?);
            shards.push(PristineSource::from_file(shard, file).map_err(|err| err.to_string())?);
        }
        Ok(Self { shards, files, versions })
    }

    fn regions(&self) -> Vec<(&File, u64, u64)> {
        self.shards.iter().map(|source| {
            let header = source.header();
            (source.file(), header.data_start, header.file_len)
        }).collect()
    }

    fn verify_versions(&self) -> Result<(), String> {
        for (source, version) in self.shards.iter().zip(&self.versions) {
            if file_version(source.file(), source.path())? != *version {
                return Err(format!("{}: checkpoint shard changed during conversion", source.path().display()));
            }
        }
        Ok(())
    }

    fn needs_hf_normalization(
        &self,
        accepts: &dyn Fn(&str) -> bool,
        is_glm: bool,
        unquantized: bool,
    ) -> bool {
        let tensors = self.tensors();
        tensors.iter().any(|(&name, located)| {
            let ple_alias = normalized_ple_name(name).is_some();
            let dense_head = mtp_suffix(name) == Some("fc.weight");
            ((ple_alias || dense_head || (unquantized && !accepts(name)))
                && canonical(name, accepts).is_some_and(|output| output != name))
                || (unquantized && (name.contains(".experts.gate_up_proj")
                    || name.contains(".experts.down_proj")
                    || (!is_glm
                        && name.ends_with("conv1d.weight")
                        && located.meta.shape.len() == 3
                        && located.meta.shape[1] == 1
                        && located.meta.shape[2] > 1)))
        })
    }

    fn tensors(&self) -> BTreeMap<&str, Located<'_>> {
        let mut all = BTreeMap::new();
        for (shard, source) in self.shards.iter().enumerate() {
            for (name, meta) in &source.header().tensors {
                all.insert(name.as_str(), Located { shard, meta });
            }
        }
        all
    }

    /// Read `name` into a staged MLX tensor called `staged`.
    fn stage(&self, batch: &Batch, tensors: &BTreeMap<&str, Located<'_>>, name: &str, staged: &str)
        -> Result<(), String> {
        let located = tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let code = dtype_code(&located.meta.raw_dtype)
            .ok_or_else(|| format!("unsupported dtype {} for {name}", located.meta.raw_dtype))?;
        let shape: Vec<i64> = located.meta.shape.iter().map(|&dim| dim as i64).collect();
        let bytes = (located.meta.file_offset_end - located.meta.file_offset_start) as usize;
        let staged = cstring(staged)?;
        let mut data = std::ptr::null_mut();
        call(|err, cap| unsafe {
            vf_quant_stage(batch.0, staged.as_ptr(), code, shape.as_ptr(), shape.len(), &mut data, err, cap)
        })?;
        // SAFETY: MLX allocated `bytes` writable host-visible bytes for this staged tensor
        // and keeps them until the batch converts or clears it.
        let out = unsafe { std::slice::from_raw_parts_mut(data, bytes) };
        self.shards[located.shard]
            .read_tensor_into(name, out)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn scalar(&self, tensors: &BTreeMap<&str, Located<'_>>, name: &str) -> Result<f32, String> {
        let located = tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if located.meta.raw_dtype != "F32" || located.meta.shape.iter().product::<usize>() != 1 {
            return Err(format!("{name} must hold one F32 value"));
        }
        let mut bytes = [0u8; 4];
        self.shards[located.shard].read_tensor_into(name, &mut bytes).map_err(|err| err.to_string())?;
        Ok(f32::from_le_bytes(bytes))
    }
}

fn file_version(file: &File, path: &Path) -> Result<RegionKey, String> {
    let meta = file.metadata().map_err(|err| format!("{}: {err}", path.display()))?;
    Ok(RegionKey::from_metadata(&meta, 0, meta.len()))
}

fn dtype_code(raw: &str) -> Option<i32> {
    Some(match raw {
        "U8" | "F8_E4M3" | "BOOL" => 0,
        "I8" => 1,
        "I32" => 2,
        "U32" => 3,
        "F16" => 4,
        "BF16" => 5,
        "F32" => 6,
        "I64" => 7,
        _ => return None,
    })
}

/// The conversion plan for one checkpoint.
struct Plan {
    jobs: Vec<(usize, Job)>,
    sizes: Sizes,
}

fn plan(quant: &Quantization, reader: &Reader, accepts: &dyn Fn(&str) -> bool) -> Result<Plan, String> {
    let mut outputs = BTreeMap::new();
    for name in reader.shards.iter().flat_map(|shard| shard.header().tensors.keys()) {
        if let Some(output) = canonical(name, accepts) {
            match outputs.entry(output) {
                Entry::Vacant(entry) => { entry.insert(name); }
                Entry::Occupied(entry) => {
                    return Err(format!("tensor names {} and {name} normalize to {}", entry.get(), entry.key()));
                }
            }
        }
    }
    let tensors = &reader.tensors();
    let has = |name: &str| tensors.contains_key(name);
    let mut consumed = std::collections::BTreeSet::new();
    let mut jobs = Vec::new();
    let mut sizes = Sizes::default();
    let bytes = |name: &str| {
        tensors.get(name).map_or(0, |t| t.meta.file_offset_end - t.meta.file_offset_start)
    };
    let output = |prefix: &str| {
        canonical(&format!("{prefix}.weight"), accepts)
            .map(|name| name.trim_end_matches(".weight").to_owned())
    };
    for (&name, located) in tensors {
        let shard = located.shard;
        let job = match &quant.source {
            Source::Awq { .. } | Source::Gptq { .. } => name.strip_suffix(".qweight").and_then(|prefix| {
                let out = output(prefix)?;
                let qweight_name = format!("{prefix}.qweight");
                let scales_name = format!("{prefix}.scales");
                let g_idx_name = format!("{prefix}.g_idx");
                let mut members = vec![qweight_name.clone(), format!("{prefix}.qzeros"), scales_name.clone()];
                members.push(g_idx_name.clone());
                let qweight_bytes = bytes(&qweight_name);
                let packed_bytes = packed_affine_bytes(&quant.source, tensors, &qweight_name, &scales_name, qweight_bytes);
                consumed.extend(members);
                Some(match quant.source {
                    Source::Awq { .. } => {
                        sizes.kept = sizes.kept.saturating_add(packed_bytes);
                        Job::Awq { prefix: prefix.into(), output: out }
                    }
                    Source::Gptq { bits, .. } => {
                        if has(&g_idx_name) {
                            let elements = (qweight_bytes.saturating_mul(8)) / bits as u64;
                            let columns = located.meta.shape.first().copied().unwrap_or(0) * 32 / bits as usize;
                            sizes.ambiguous_gptq.push(AmbiguousGptq {
                                packed_bytes,
                                elements,
                                expert: out.contains(".experts.") || out.contains(".switch_mlp."),
                                quantizable: columns % 64 == 0,
                            });
                        } else {
                            sizes.kept = sizes.kept.saturating_add(packed_bytes);
                        }
                        Job::Gptq { prefix: prefix.into(), output: out }
                    }
                    _ => unreachable!(),
                })
            }),
            Source::Fp8 { .. } if located.meta.raw_dtype == "F8_E4M3" => {
                let fp8_target = name.strip_suffix(".weight").map(|prefix| (prefix, false)).or_else(|| {
                    (name.ends_with(".experts.gate_up_proj") || name.ends_with(".experts.down_proj"))
                        .then_some((name, true))
                });
                fp8_target.and_then(|(prefix, bare)| {
                    let out = output(prefix)?;
                    let suffixes: &[&str] = if bare {
                        &["_scale_inv", "_scale", ".weight_scale_inv", ".weight_scale"]
                    } else {
                        &[".weight_scale_inv", ".weight_scale"]
                    };
                    let scale = suffixes
                        .iter()
                        .map(|suffix| format!("{prefix}{suffix}"))
                        .find(|scale| has(scale))?;
                    let elements = located.meta.shape.iter().product::<usize>() as u64;
                    let columns = *located.meta.shape.last().unwrap_or(&0);
                    if columns % 64 == 0 {
                        sizes.decoded = sizes.decoded.saturating_add(elements);
                        if out.contains(".experts.") || out.contains(".switch_mlp.") {
                            sizes.decoded_experts = sizes.decoded_experts.saturating_add(elements);
                        }
                    } else {
                        sizes.kept = sizes.kept.saturating_add(elements.saturating_mul(2));
                    }
                    consumed.insert(name.to_owned());
                    consumed.insert(scale.clone());
                    Some(Job::Fp8 { prefix: prefix.into(), weight: name.into(), output: out, scale })
                })
            }
            Source::PackedFp4(_) => fp4_job(name, tensors, accepts).map(|(job, members)| {
                sizes.kept += members.iter().map(|m| bytes(m)).sum::<u64>();
                consumed.extend(members);
                job
            }),
            _ => None,
        };
        if let Some(job) = job {
            jobs.push((shard, job));
        }
    }
    for (&name, located) in tensors {
        if consumed.contains(name) || activation_scale(name) {
            continue;
        }
        let Some(output) = canonical(name, accepts) else {
            continue;
        };
        if located.meta.raw_dtype == "F8_E4M3" {
            return Err(format!("FP8 tensor {name} has no scale"));
        }
        sizes.kept += bytes(name);
        jobs.push((located.shard, Job::Keep { source: name.to_owned(), output }));
    }
    // Read each shard front to back.
    jobs.sort_by_key(|(shard, _)| *shard);
    Ok(Plan { jobs, sizes })
}

/// The scale rows of a packed projection must match the configured group size.
fn check_groups(
    tensors: &BTreeMap<&str, Located<'_>>,
    prefix: &str,
    columns: usize,
    group_size: i32,
) -> Result<(), String> {
    let groups = tensors
        .get(format!("{prefix}.scales").as_str())
        .and_then(|scales| scales.meta.shape.first().copied())
        .ok_or_else(|| format!("missing tensor {prefix}.scales"))?;
    if groups == 0 || columns != groups * group_size as usize {
        return Err(format!("{prefix} does not use group size {group_size}"));
    }
    Ok(())
}

/// Exact resident output bytes of a contiguous packed AWQ or GPTQ projection:
/// U32 `weight` (same byte length as `qweight`) plus BF16 `scales` and `biases` `[N, G]`.
fn packed_affine_bytes(
    source: &Source,
    tensors: &BTreeMap<&str, Located<'_>>,
    qweight_name: &str,
    scales_name: &str,
    qweight_bytes: u64,
) -> u64 {
    let ng = match source {
        Source::Awq { group_size, gemv: true, .. } if *group_size > 0 => {
            tensors.get(qweight_name).map_or(0, |t| {
                let n = t.meta.shape.first().copied().unwrap_or(0) as u64;
                let k = (t.meta.shape.get(1).copied().unwrap_or(0) as u64).saturating_mul(8);
                n.saturating_mul(k / *group_size as u64)
            })
        }
        _ => tensors
            .get(scales_name)
            .map_or(0, |t| t.meta.shape.iter().product::<usize>() as u64),
    };
    qweight_bytes.saturating_add(ng.saturating_mul(4))
}

fn fp4_job(
    name: &str,
    tensors: &BTreeMap<&str, Located<'_>>,
    accepts: &dyn Fn(&str) -> bool,
) -> Option<(Job, Vec<String>)> {
    let has = |name: &str| tensors.contains_key(name);
    let (prefix, weight) = if let Some(prefix) = name.strip_suffix(".weight_packed") {
        (prefix, name.to_owned())
    } else {
        let prefix = name.strip_suffix(".weight")?;
        (tensors.get(name)?.meta.raw_dtype == "U8").then_some((prefix, name.to_owned()))?
    };
    let scales = format!("{prefix}.weight_scale");
    if !has(&scales) {
        return None;
    }
    let output = canonical(&format!("{prefix}.weight"), accepts)?
        .trim_end_matches(".weight")
        .to_owned();
    let global = [
        (format!("{prefix}.weight_scale_2"), true),
        (format!("{prefix}.weight_global_scale"), false),
    ]
    .into_iter()
    .find(|(name, _)| has(name))
    .map(|(name, multiply)| if multiply { Global::Multiply(name) } else { Global::Divide(name) });
    let mut members = vec![weight.clone(), scales.clone()];
    if let Some(Global::Multiply(name) | Global::Divide(name)) = &global {
        members.push(name.clone());
    }
    Some((Job::Fp4 { prefix: prefix.into(), output, weight, scales, global }, members))
}

/// One staging area for the native converter.
struct Batch(*mut c_void);

impl Batch {
    fn new() -> Result<Self, String> {
        let handle = unsafe { vf_quant_batch_new() };
        if handle.is_null() {
            return Err("could not allocate a conversion batch".into());
        }
        Ok(Self(handle))
    }

    fn clear(&self) {
        unsafe { vf_quant_clear(self.0) };
    }

    fn bytes(&self) -> u64 {
        unsafe { vf_quant_output_bytes(self.0) }
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        unsafe { vf_quant_batch_free(self.0) };
    }
}

/// Layouts of the converted packed tensors, stacked expert banks included.
pub(crate) type Layouts = BTreeMap<String, QuantSpec>;

async fn run(
    reader: &Reader,
    quant: &Quantization,
    plan: Plan,
    target: Target,
    sink: &mut dyn FnMut(&Batch, bool) -> Result<(), String>,
) -> Result<Layouts, String> {
    let tensors = reader.tensors();
    let arbiter = crate::governor::WiredLimitArbiter::global();
    let mut limit = Some(arbiter.cache_ceiling_lease(CACHE_LIMIT)?);
    let cooperative = crate::text::cooperative_load();
    let batch = Batch::new()?;
    let mut layouts = Layouts::new();
    let total = plan.jobs.len();
    let mut jobs = plan.jobs.into_iter().enumerate().peekable();
    let mut in_step = 0;
    let width = crate::text::LOAD_TENSORS_PER_STEP / 4;
    while let Some((done, (shard, job))) = jobs.next() {
        match job {
            Job::Keep { source, output } => {
                reader.stage(&batch, &tensors, &source, &source)?;
                if let Some(prefix) = source.strip_suffix(".scales")
                    && matches!(quant.source, Source::Mlx)
                {
                    let spec = quant.resolve(prefix)
                        .ok_or_else(|| format!("{prefix} is packed but its quantization entry is false"))?;
                    spec.validate().map_err(|err| format!("{prefix}: {err}"))?;
                    let key = output.strip_suffix(".scales").unwrap_or(&output);
                    layouts.insert(key.to_owned(), spec);
                }
                let (source, output) = (cstring(&source)?, cstring(&output)?);
                call(|err, cap| unsafe {
                    vf_quant_keep(batch.0, source.as_ptr(), output.as_ptr(), err, cap)
                })?;
            }
            Job::Awq { prefix, output } => {
                for part in ["qweight", "qzeros", "scales"] {
                    let name = format!("{prefix}.{part}");
                    reader.stage(&batch, &tensors, &name, &name)?;
                }
                let Source::Awq { bits, group_size, gemv } = quant.source else { unreachable!() };
                if !gemv {
                    let rows = tensors[format!("{prefix}.qweight").as_str()].meta.shape[0];
                    check_groups(&tensors, &prefix, rows, group_size)?;
                }
                let (p, o) = (cstring(&prefix)?, cstring(&output)?);
                call(|err, cap| unsafe {
                    vf_quant_awq(batch.0, p.as_ptr(), o.as_ptr(), bits, group_size, gemv, err, cap)
                })?;
                layouts.insert(output, QuantSpec::affine(group_size, bits));
            }
            Job::Gptq { prefix, output } => {
                for part in ["qweight", "qzeros", "scales", "g_idx"] {
                    let name = format!("{prefix}.{part}");
                    if part != "g_idx" || tensors.contains_key(name.as_str()) {
                        reader.stage(&batch, &tensors, &name, &name)?;
                    }
                }
                let Source::Gptq { bits, group_size, v2 } = quant.source else { unreachable!() };
                let columns = tensors[format!("{prefix}.qweight").as_str()].meta.shape[0] * 32
                    / bits as usize;
                check_groups(&tensors, &prefix, columns, group_size)?;
                let dense = target.spec(&output, columns);
                let (dg, db) = dense.map_or((0, 0), |spec| (spec.group_size, spec.bits));
                let (p, o) = (cstring(&prefix)?, cstring(&output)?);
                let mut contiguous = true;
                call(|err, cap| unsafe {
                    vf_quant_gptq(batch.0, p.as_ptr(), o.as_ptr(), bits, v2, dg, db, &mut contiguous, err, cap)
                })?;
                if contiguous {
                    layouts.insert(output, QuantSpec::affine(group_size, bits));
                } else if let Some(spec) = dense {
                    layouts.insert(output, spec);
                }
            }
            Job::Fp8 { prefix, weight, output, scale } => {
                reader.stage(&batch, &tensors, &weight, &format!("{prefix}.weight"))?;
                reader.stage(&batch, &tensors, &scale, &format!("{prefix}.weight_scale"))?;
                let Source::Fp8 { block } = quant.source else { unreachable!() };
                let [bn, bk] = block.unwrap_or([128, 128]);
                let columns = *tensors[weight.as_str()].meta.shape.last().unwrap_or(&0);
                let spec = target.spec(&output, columns);
                let (g, b) = spec.map_or((0, 0), |spec| (spec.group_size, spec.bits));
                let (p, o) = (cstring(&prefix)?, cstring(&output)?);
                call(|err, cap| unsafe {
                    vf_quant_fp8(batch.0, p.as_ptr(), o.as_ptr(), bn, bk, g, b, err, cap)
                })?;
                if let Some(spec) = spec {
                    layouts.insert(output, spec);
                }
            }
            Job::Fp4 { prefix, output, weight, scales, global } => {
                reader.stage(&batch, &tensors, &weight, &format!("{prefix}.weight"))?;
                reader.stage(&batch, &tensors, &scales, &format!("{prefix}.scales"))?;
                let amplitude = match &global {
                    None => 0.0,
                    Some(Global::Multiply(name)) => reader.scalar(&tensors, name)? * NVFP4_AMPLITUDE,
                    Some(Global::Divide(name)) => NVFP4_AMPLITUDE / reader.scalar(&tensors, name)?,
                };
                let Source::PackedFp4(mode) = quant.source else { unreachable!() };
                if mode == Mode::Mxfp4 && global.is_some() {
                    return Err(format!("MXFP4 tensor {prefix} has an NVFP4 global scale"));
                }
                let (p, o) = (cstring(&prefix)?, cstring(&output)?);
                call(|err, cap| unsafe { vf_quant_fp4(batch.0, p.as_ptr(), o.as_ptr(), amplitude, err, cap) })?;
                let spec = quant.defaults.ok_or("packed FP4 checkpoint without a layout")?;
                layouts.insert(output, spec);
            }
        }
        sink(&batch, done + 1 == total)?;
        in_step += 1;
        if jobs
            .peek()
            .is_some_and(|(_, (next, _))| *next != shard || in_step == width)
        {
            if cooperative {
                drop(limit.take());
                crate::text::yield_load_step().await;
                limit = Some(arbiter.cache_ceiling_lease(CACHE_LIMIT)?);
            }
            in_step = 0;
        }
    }
    drop(limit);
    with_expert_banks(layouts)
}

/// Provable header-only lower bound on the post-conversion resident weight bytes of a
/// Hugging Face SafeTensors checkpoint, filtered by the same `accepts` predicate and target
/// selection model as conversion.
/// Returns `Ok(None)` when the checkpoint does not require load-time conversion.
pub fn estimated_resident_bytes(
    path: &Path,
    raw_config: &Value,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
) -> Result<Option<u64>, String> {
    if crate::inkling2_loader::Inkling2Config::recognizes(raw_config)
        || crate::ernie55_loader::Ernie55Config::recognizes(raw_config)
        || crate::deepseek41_loader::DeepSeek41Config::recognizes(raw_config)
        || crate::bailing_loader::BailingConfig::recognizes(raw_config)
    {
        return Ok(None);
    }
    let quant = Quantization::from_config(raw_config)?;
    let reader = if quant.source.needs_conversion() {
        Reader::open(path)?
    } else {
        let reader = Reader::open(path)?;
        let is_glm = raw_config.get("model_type").and_then(Value::as_str) == Some("glm5_next");
        if !reader.needs_hf_normalization(accepts, is_glm, normalization_candidate(&quant)) {
            return Ok(None);
        }
        reader
    };
    let plan = plan(&quant, &reader, accepts)?;
    let picked = target.pick(&plan.sizes, host_bytes);
    Ok(Some(picked.minimum_bytes(&plan.sizes)))
}

/// Convert `path` while loading, hand each converted projection to `adopt`, and return the
/// converted layouts, the resolved conversion target and the total adopted tensor bytes.
#[cfg(test)]
pub(crate) fn stream(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    adopt: &mut dyn FnMut(*mut c_void) -> Result<(), String>,
) -> Result<(Layouts, Target, u64), String> {
    stream_with_limit(source, quant, accepts, target, host_bytes, None, adopt)
        .map_err(|err| err.to_string())
}

#[cfg(test)]
pub(crate) fn stream_with_limit(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    hard_limit_bytes: Option<u64>,
    adopt: &mut dyn FnMut(*mut c_void) -> Result<(), String>,
) -> Result<(Layouts, Target, u64), crate::text::TextError> {
    crate::text::finish_steps(stream_steps(
        source,
        quant,
        accepts,
        target,
        host_bytes,
        hard_limit_bytes,
        |_, _| Ok(()),
        adopt,
    ))
}

pub(crate) async fn stream_steps(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    hard_limit_bytes: Option<u64>,
    before_weights: impl FnOnce(u64, u64) -> Result<(), crate::text::TextError>,
    adopt: &mut dyn FnMut(*mut c_void) -> Result<(), String>,
) -> Result<(Layouts, Target, u64), crate::text::TextError> {
    let mut loaded_bytes = 0u64;
    let mut limit_error: Option<String> = None;
    let mut sink = |batch: &Batch, _last: bool| {
        let bytes = batch.bytes();
        let next = loaded_bytes.saturating_add(bytes);
        if let Some(limit) = hard_limit_bytes
            && next > limit
        {
            let msg = format!(
                "Converted resident weights ({:.2} GiB) exceed the wired model limit ({:.2} GiB)",
                next as f64 / (1u64 << 30) as f64,
                limit as f64 / (1u64 << 30) as f64,
            );
            limit_error = Some(msg.clone());
            batch.clear();
            return Err(msg);
        }
        adopt(batch.as_ptr())?;
        loaded_bytes = next;
        crate::text::record_loaded_bytes(bytes);
        batch.clear();
        Ok(())
    };
    let reader = Reader::pinned(source).map_err(crate::text::TextError::other)?;
    let plan = plan(quant, &reader, accepts).map_err(crate::text::TextError::other)?;
    let picked = target.pick(&plan.sizes, host_bytes);
    let ple_bytes = reader.shards.iter().flat_map(|shard| &shard.header().tensors)
        .filter(|(name, _)| name.contains(".ple.ple_embedding.ngram_embedding.")
            && canonical(name, accepts).is_some_and(|output| crate::ple::is_table_tensor(&output)))
        .map(|(_, meta)| meta.file_offset_end - meta.file_offset_start)
        .fold(0u64, u64::saturating_add);
    before_weights(picked.minimum_bytes(&plan.sizes), ple_bytes)?;
    note_auto_target(target, picked, host_bytes);
    let layouts = match run(&reader, quant, plan, picked, &mut sink).await {
        Ok(layouts) => layouts,
        Err(err) => {
            return if let Some(msg) = limit_error {
                Err(crate::text::TextError::wired_admission(msg))
            } else {
                Err(crate::text::TextError::other(err))
            };
        }
    };
    Ok((layouts, picked, loaded_bytes))
}

fn hash_optional_str(hasher: &mut Sha256, value: Option<&str>) {
    match value {
        Some(text) => {
            hasher.update(&[1]);
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        None => hasher.update(&[0]),
    }
}

fn hash_job(hasher: &mut Sha256, job: &Job) {
    match job {
        Job::Keep { source, output } => {
            hasher.update(&[0]);
            hash_optional_str(hasher, Some(source));
            hash_optional_str(hasher, Some(output));
        }
        Job::Awq { prefix, output } => {
            hasher.update(&[1]);
            hash_optional_str(hasher, Some(prefix));
            hash_optional_str(hasher, Some(output));
        }
        Job::Gptq { prefix, output } => {
            hasher.update(&[2]);
            hash_optional_str(hasher, Some(prefix));
            hash_optional_str(hasher, Some(output));
        }
        Job::Fp8 { prefix, weight, output, scale } => {
            hasher.update(&[3]);
            hash_optional_str(hasher, Some(prefix));
            hash_optional_str(hasher, Some(weight));
            hash_optional_str(hasher, Some(output));
            hash_optional_str(hasher, Some(scale));
        }
        Job::Fp4 { prefix, output, weight, scales, global } => {
            hasher.update(&[4]);
            hash_optional_str(hasher, Some(prefix));
            hash_optional_str(hasher, Some(output));
            hash_optional_str(hasher, Some(weight));
            hash_optional_str(hasher, Some(scales));
            match global {
                None => hasher.update(&[0]),
                Some(Global::Multiply(name)) => {
                    hasher.update(&[1]);
                    hash_optional_str(hasher, Some(name));
                }
                Some(Global::Divide(name)) => {
                    hasher.update(&[2]);
                    hash_optional_str(hasher, Some(name));
                }
            }
        }
    }
}

/// Source files and conversion plan bound to one cache key.
struct CacheInput<'a> {
    reader: Reader,
    config: Value,
    quant: &'a Quantization,
    plan: Plan,
    picked: Target,
    digests: Vec<[u8; 32]>,
    key: String,
    shard_bytes: u64,
}

impl<'a> CacheInput<'a> {
    async fn open(
        source: &PinnedSource,
        quant: &'a Quantization,
        accepts: &dyn Fn(&str) -> bool,
        target: Target,
        host_bytes: u64,
        cache: &Path,
    ) -> Result<Self, String> {
        let config_bytes = source.config();
        let config: Value = serde_json::from_slice(config_bytes).map_err(|err| err.to_string())?;
        if !config.is_object() || Quantization::from_config(&config)? != *quant {
            return Err("checkpoint quantization config changed before conversion".into());
        }
        let index = source.index();
        let reader = Reader::pinned(source)?;
        let plan = plan(quant, &reader, accepts)?;
        let digests = weight_digest::digest_files_steps(&reader.regions(), Some(cache), false)
            .await
            .map_err(|err| err.to_string())?;
        reader.verify_versions()?;
        let picked = target.pick(&plan.sizes, host_bytes);
        note_auto_target(target, picked, host_bytes);
        let key = cache_key(&reader, config_bytes, index, &plan, &digests, accepts, target, picked, host_bytes);
        Ok(Self {
            reader, config, quant, plan, picked, digests, key,
            shard_bytes: cache_shard_bytes(host_bytes),
        })
    }
}

fn cache_key(
    reader: &Reader,
    config: &[u8],
    index: Option<&[u8]>,
    plan: &Plan,
    digests: &[[u8; 32]],
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    picked: Target,
    host_bytes: u64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"vf-quant-cache-v4\0");
    hasher.update(target.name().as_bytes());
    hasher.update(&[0]);
    hasher.update(picked.name().as_bytes());
    hasher.update(&[0]);
    if target == Target::Auto {
        hasher.update(&host_bytes.to_le_bytes());
    }
    hasher.update(&(config.len() as u64).to_le_bytes());
    hasher.update(config);
    if let Some(index) = index {
        hasher.update(&[1]);
        hasher.update(&(index.len() as u64).to_le_bytes());
        hasher.update(index);
    } else {
        hasher.update(&[0]);
    }
    for ((file, source), digest) in reader.files.iter().zip(&reader.shards).zip(digests) {
        hasher.update(file.as_bytes());
        hasher.update(&[0]);
        let header = source.header();
        hasher.update(&header.file_len.to_le_bytes());
        hasher.update(&header.data_start.to_le_bytes());
        for (name, meta) in &header.tensors {
            hasher.update(name.as_bytes());
            hasher.update(&[0]);
            hasher.update(meta.raw_dtype.as_bytes());
            hasher.update(&[0]);
            for dim in &meta.shape {
                hasher.update(&(*dim as u64).to_le_bytes());
            }
            hasher.update(&meta.file_offset_start.to_le_bytes());
            hasher.update(&meta.file_offset_end.to_le_bytes());
            hasher.update(&[u8::from(accepts(name))]);
            hash_optional_str(&mut hasher, canonical(name, accepts).as_deref());
        }
        hasher.update(digest);
    }
    hasher.update(&plan.sizes.kept.to_le_bytes());
    hasher.update(&plan.sizes.decoded.to_le_bytes());
    hasher.update(&(plan.jobs.len() as u64).to_le_bytes());
    for (shard, job) in &plan.jobs {
        hasher.update(&(*shard as u64).to_le_bytes());
        hash_job(&mut hasher, job);
    }
    hex_sha256(&hasher.finalize())
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), String> {
    writer::write_atomic(path, bytes).map_err(|err| format!("{}: {err}", path.display()))
}

/// The MLX `config.json` of a converted checkpoint.
fn converted_config(raw: &Value, layouts: &Layouts) -> Value {
    let mut config = raw.clone();
    let object = config.as_object_mut().expect("config.json is an object");
    object.remove("quantization_config");
    object.remove("quantization");
    if !layouts.is_empty() {
        // Every packed tensor names its own layout, so the defaults never apply.
        let mut quantization = serde_json::Map::new();
        quantization.insert("group_size".into(), json!(64));
        quantization.insert("bits".into(), json!(4));
        for (prefix, spec) in layouts {
            quantization.insert(
                prefix.clone(),
                json!({"group_size": spec.group_size, "bits": spec.bits, "mode": spec.mode.as_str()}),
            );
        }
        object.insert("quantization".into(), Value::Object(quantization));
    }
    config
}

const STAGING_MARKER: &str = ".vf-quant-staging";
const STAGING_MAGIC: &str = "vf-quant-staging-v1";

struct TempWork {
    dir: Option<PathBuf>,
    _lock: Option<FileLock>,
}

impl TempWork {
    fn create(cache: &Path, key: &str) -> Result<Self, String> {
        static WORK_SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        loop {
            let seq = WORK_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = cache.join(format!("{key}.partial.{pid}.{seq}"));
            match fs::create_dir(&dir) {
                Ok(()) => {
                    let mut guard = Self { dir: Some(dir.clone()), _lock: None };
                    let marker = dir.join(STAGING_MARKER);
                    // Acquire the exclusive flock before writing the staging magic so a
                    // concurrent sweeper never sees an unlocked directory with a valid marker.
                    let mut lock = FileLock::try_acquire_new(&marker)
                        .map_err(|err| format!("{}: {err}", marker.display()))?;
                    lock.file_mut()
                        .write_all(format!("{STAGING_MAGIC}\n{pid}\n{seq}\n").as_bytes())
                        .and_then(|()| writer::full_sync(lock.file()))
                        .map_err(|err| format!("{}: {err}", marker.display()))?;
                    writer::sync_dir(&dir).map_err(|err| format!("{}: {err}", dir.display()))?;
                    writer::sync_dir(cache).map_err(|err| format!("{}: {err}", cache.display()))?;
                    guard._lock = Some(lock);
                    return Ok(guard);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(format!("{}: {err}", dir.display())),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.as_deref().expect("work directory active")
    }

    fn keep(&mut self) {
        self.dir = None;
        self._lock = None;
    }
}

impl Drop for TempWork {
    fn drop(&mut self) {
        if let Some(dir) = self.dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
        self._lock = None;
    }
}

fn is_valid_staging_dir_name(name: &str) -> bool {
    let Some((key, rest)) = name.split_once(".partial.") else {
        return false;
    };
    if key.len() != 64 || !key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return false;
    }
    let Some((pid_str, seq_str)) = rest.split_once('.') else {
        return false;
    };
    if pid_str.is_empty()
        || !pid_str.bytes().all(|b| b.is_ascii_digit())
        || pid_str.starts_with('0')
        || pid_str.parse::<libc::pid_t>().ok().filter(|&p| p > 0).is_none()
    {
        return false;
    }
    !seq_str.is_empty()
        && seq_str.bytes().all(|b| b.is_ascii_digit())
        && (seq_str.len() == 1 || !seq_str.starts_with('0'))
        && seq_str.parse::<u64>().is_ok()
}

fn lock_if_abandoned_staging(dir: &Path) -> Option<FileLock> {
    let marker = dir.join(STAGING_MARKER);
    let meta = fs::symlink_metadata(&marker).ok()?;
    if !meta.file_type().is_file() || meta.len() <= STAGING_MAGIC.len() as u64 || meta.len() > 4096 {
        return None;
    }
    let mut lock = FileLock::try_acquire_existing(&marker).ok()?;
    let mut buf = Vec::new();
    if lock.file_mut().take(4096).read_to_end(&mut buf).is_err() {
        return None;
    }
    (buf.split(|&b| b == b'\n').next() == Some(STAGING_MAGIC.as_bytes())).then_some(lock)
}

/// Remove abandoned `{key}.partial.{pid}.{seq}` staging directories whose name, staging
/// marker file and released `flock` confirm no converter owns them.
fn sweep_stale_partials(cache: &Path) {
    let Ok(entries) = fs::read_dir(cache) else { return };
    let mut removed = false;
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(text) = name.to_str() else { continue };
        if !is_valid_staging_dir_name(text) {
            continue;
        }
        let Some(_lock) = lock_if_abandoned_staging(&entry.path()) else {
            continue;
        };
        if fs::remove_dir_all(entry.path()).is_ok() {
            removed = true;
        }
    }
    if removed {
        let _ = writer::sync_dir(cache);
    }
}

/// Return the MLX checkpoint directory for `path`, converting it into `cache` first when
/// no committed conversion exists there.
pub fn cached(
    path: &Path,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    cache: &Path,
) -> Result<PathBuf, String> {
    let source = PinnedSource::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    cached_pinned(&source, quant, accepts, target, host_bytes, cache)
}

/// Like [`cached`], using explicit conversion [`Options`].
pub fn cached_with_options(
    path: &Path,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    options: &Options,
    host_bytes: u64,
) -> Result<Option<PathBuf>, String> {
    let Some(cache) = options.cache.as_deref() else {
        return Ok(None);
    };
    cached(path, quant, accepts, options.target, host_bytes, cache).map(Some)
}

/// Like [`cached`], reading the checkpoint through the descriptors of `source`.
pub(crate) fn cached_pinned(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    cache: &Path,
) -> Result<PathBuf, String> {
    crate::text::finish_steps(cached_pinned_steps(
        source, quant, accepts, target, host_bytes, cache,
    ))
}

pub(crate) async fn cached_pinned_steps(
    source: &PinnedSource,
    quant: &Quantization,
    accepts: &dyn Fn(&str) -> bool,
    target: Target,
    host_bytes: u64,
    cache: &Path,
) -> Result<PathBuf, String> {
    let input = CacheInput::open(source, quant, accepts, target, host_bytes, cache).await?;
    cache_input_steps(input, cache).await
}

#[cfg(test)]
fn cache_input(input: CacheInput<'_>, cache: &Path) -> Result<PathBuf, String> {
    crate::text::finish_steps(cache_input_steps(input, cache))
}

async fn cache_input_steps(input: CacheInput<'_>, cache: &Path) -> Result<PathBuf, String> {
    let CacheInput { reader, config, quant, plan, picked, digests, key, shard_bytes } = input;
    let done = cache.join(&key);
    if done.join("READY").is_file() {
        return Ok(done);
    }
    fs::create_dir_all(cache).map_err(|err| format!("{}: {err}", cache.display()))?;
    sweep_stale_partials(cache);
    let mut work_guard = TempWork::create(cache, &key)?;
    let work = work_guard.path().to_path_buf();
    let mut weight_map = BTreeMap::new();
    let mut shard = 0usize;
    let mut flush = |batch: &Batch, last: bool| -> Result<(), String> {
        if batch.bytes() < shard_bytes && !last {
            return Ok(());
        }
        shard += 1;
        let name = format!("model-{shard:05}.safetensors");
        let file = work.join(&name);
        let target = cstring(&file.to_string_lossy())?;
        call(|err, cap| unsafe { vf_quant_save(batch.0, target.as_ptr(), err, cap) })?;
        writer::sync_dir(&work).map_err(|err| format!("{}: {err}", work.display()))?;
        for tensor in crate::moss_lora::SafetensorsHeader::read(&file)
            .map_err(|err| err.to_string())?
            .tensors
            .into_keys()
        {
            match weight_map.entry(tensor) {
                Entry::Vacant(entry) => { entry.insert(Value::String(name.clone())); }
                Entry::Occupied(entry) => return Err(format!("duplicate converted tensor {}", entry.key())),
            }
        }
        batch.clear();
        Ok(())
    };
    let layouts = run(&reader, quant, plan, picked, &mut flush).await?;
    // The digest checks the payload. The file version also catches a write that was
    // undone after conversion read the changed bytes.
    let verified = weight_digest::digest_files_steps(&reader.regions(), None, true)
        .await
        .map_err(|err| err.to_string())?;
    if verified != digests {
        return Err("checkpoint shard payload changed during conversion".into());
    }
    reader.verify_versions()?;
    let index = json!({"metadata": {"conversion_target": picked.name()}, "weight_map": weight_map});
    write_synced(&work.join("model.safetensors.index.json"), index.to_string().as_bytes())?;
    let config = converted_config(&config, &layouts);
    write_synced(&work.join("config.json"), config.to_string().as_bytes())?;
    write_synced(&work.join("READY"), key.as_bytes())?;
    if done.join("READY").is_file() {
        return Ok(done);
    }
    match fs::rename(&work, &done) {
        Ok(()) => {
            writer::sync_dir(cache).map_err(|err| format!("{}: {err}", cache.display()))?;
            let _ = fs::remove_file(done.join(STAGING_MARKER));
            let _ = writer::sync_dir(&done);
            work_guard.keep();
            Ok(done)
        }
        Err(err) => {
            if done.join("READY").is_file() {
                Ok(done)
            } else {
                Err(format!("{}: {err}", done.display()))
            }
        }
    }
}

fn cstring(value: &str) -> Result<CString, String> {
    CString::new(value).map_err(|_| format!("name contains NUL: {value:?}"))
}

fn call(f: impl FnOnce(*mut c_char, usize) -> i32) -> Result<(), String> {
    let mut error = [0u8; 1024];
    if f(error.as_mut_ptr().cast(), error.len()) == 0 {
        return Ok(());
    }
    let end = error.iter().position(|&byte| byte == 0).unwrap_or(error.len());
    Err(String::from_utf8_lossy(&error[..end]).into_owned())
}

unsafe extern "C" {
    fn vf_quant_batch_new() -> *mut c_void;
    fn vf_quant_batch_free(batch: *mut c_void);
    fn vf_quant_stage(
        batch: *mut c_void, name: *const c_char, dtype: i32, shape: *const i64, ndim: usize,
        data: *mut *mut u8, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_quant_keep(
        batch: *mut c_void, staged: *const c_char, output: *const c_char, error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_quant_awq(
        batch: *mut c_void, prefix: *const c_char, output: *const c_char, bits: i32,
        group_size: i32, gemv: bool, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_quant_gptq(
        batch: *mut c_void, prefix: *const c_char, output: *const c_char, bits: i32, v2: bool,
        dense_group: i32, dense_bits: i32, contiguous: *mut bool, error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn vf_quant_fp8(
        batch: *mut c_void, prefix: *const c_char, output: *const c_char, block_n: i32,
        block_k: i32, group_size: i32, bits: i32, error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_quant_fp4(
        batch: *mut c_void, prefix: *const c_char, output: *const c_char, global_scale: f32,
        error: *mut c_char, capacity: usize,
    ) -> i32;
    fn vf_quant_save(batch: *mut c_void, path: *const c_char, error: *mut c_char, capacity: usize) -> i32;
    fn vf_quant_output_bytes(batch: *mut c_void) -> u64;
    fn vf_quant_clear(batch: *mut c_void);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_shard_bytes_scales_by_host_memory() {
        let gib = 1u64 << 30;
        for (host, expected) in [
            (0, 2 * gib),
            (1, gib / 2),
            (16 * gib, gib / 2),
            (32 * gib, gib / 2),
            (32 * gib + 1, gib),
            (64 * gib, gib),
            (64 * gib + 1, 2 * gib),
            (u64::MAX, 2 * gib),
        ] {
            assert_eq!(cache_shard_bytes(host), expected, "host bytes {host}");
        }
    }

    #[test]
    fn quant_target_picks_the_widest_layout_that_fits_half_the_host() {
        let gib = 1u64 << 30;
        let sizes = Sizes {
            kept: 4 * gib,
            decoded: 27 * gib,
            decoded_experts: 0,
            ambiguous_gptq: Vec::new(),
        };
        assert_eq!(Target::Auto.pick(&sizes, 256 * gib), Target::Bf16);
        assert_eq!(Target::Auto.pick(&sizes, 96 * gib), Target::Q8);
        assert_eq!(Target::Auto.pick(&sizes, 32 * gib), Target::Oq4);
        assert_eq!(Target::Q8.pick(&sizes, 256 * gib), Target::Q8);
    }

    #[test]
    fn quant_target_specs_follow_the_recipe() {
        assert_eq!(Target::Bf16.spec("a.q_proj", 4096), None);
        assert_eq!(Target::Q8.spec("a.q_proj", 4096), Some(QuantSpec::affine(64, 8)));
        assert_eq!(Target::Q8.spec("a.q_proj", 100), None);
        assert_eq!(Target::Oq4.spec("a.mlp.experts.3.up_proj", 512), Some(QuantSpec::affine(64, 4)));
        assert_eq!(Target::Oq4.spec("a.mlp.shared_experts.up_proj", 512), Some(QuantSpec::affine(64, 8)));
        assert!("int4".parse::<Target>().is_err());
        assert_eq!("oq4".parse::<Target>(), Ok(Target::Oq4));
    }

    #[test]
    fn quant_canonical_names_map_hugging_face_prefixes() {
        let accepts = |name: &str| name.starts_with("language_model.");
        assert_eq!(
            canonical("model.layers.0.mlp.down_proj.weight", &accepts).as_deref(),
            Some("language_model.model.layers.0.mlp.down_proj.weight")
        );
        assert_eq!(
            canonical("model.language_model.norm.weight", &accepts).as_deref(),
            Some("language_model.model.norm.weight")
        );
        assert_eq!(canonical("lm_head.weight", &accepts).as_deref(), Some("language_model.lm_head.weight"));
        assert_eq!(canonical("visual.blocks.0.weight", &accepts), None);
        assert!(activation_scale("model.layers.0.self_attn.q_proj.input_scale"));
    }

    #[test]
    fn quant_converted_config_lists_every_packed_layout() {
        let raw = json!({"model_type": "x", "quantization_config": {"quant_method": "fp8"}});
        let mut layouts = Layouts::new();
        layouts.insert("language_model.lm_head".into(), QuantSpec::affine(64, 8));
        let config = converted_config(&raw, &layouts);
        assert!(config.get("quantization_config").is_none());
        let q = Quantization::from_config(&config).unwrap();
        assert_eq!(q.resolve("language_model.lm_head"), Some(QuantSpec::affine(64, 8)));
        let bf16 = converted_config(&raw, &Layouts::new());
        assert_eq!(Quantization::from_config(&bf16).unwrap(), Quantization::default());
    }

    /// Synthetic Hugging Face checkpoints that convert end to end through the cache.
    mod end_to_end {
        use super::super::*;
        use crate::moss_lora::{bf16_to_f32, f16_to_f32};

        struct Tensor {
            name: String,
            dtype: &'static str,
            shape: Vec<usize>,
            data: Vec<u8>,
        }

        fn tensor(name: &str, dtype: &'static str, shape: &[usize], data: Vec<u8>) -> Tensor {
            Tensor { name: name.into(), dtype, shape: shape.to_vec(), data }
        }

        fn write_shard(path: &Path, tensors: &[Tensor]) {
            let mut header = serde_json::Map::new();
            let mut offset = 0usize;
            for t in tensors {
                header.insert(t.name.clone(), json!({"dtype": t.dtype, "shape": t.shape,
                    "data_offsets": [offset, offset + t.data.len()]}));
                offset += t.data.len();
            }
            let mut json = Value::Object(header).to_string().into_bytes();
            while json.len() % 8 != 0 {
                json.push(b' ');
            }
            let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
            bytes.extend(json);
            for t in tensors {
                bytes.extend(&t.data);
            }
            fs::write(path, bytes).unwrap();
        }

        fn write_checkpoint(dir: &Path, config: Value, shards: Vec<Vec<Tensor>>) {
            let _ = fs::remove_dir_all(dir);
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("config.json"), config.to_string()).unwrap();
            let mut map = serde_json::Map::new();
            for (i, shard) in shards.iter().enumerate() {
                let name = format!("model-{:05}-of-{:05}.safetensors", i + 1, shards.len());
                write_shard(&dir.join(&name), shard);
                for t in shard {
                    map.insert(t.name.clone(), Value::String(name.clone()));
                }
            }
            fs::write(dir.join("model.safetensors.index.json"),
                      json!({"weight_map": map}).to_string()).unwrap();
        }

        struct Random(u64);
        impl Random {
            fn next(&mut self) -> u32 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (self.0 >> 33) as u32
            }
        }

        fn bf16_bits(value: f32) -> u16 {
            let bits = value.to_bits();
            ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
        }

        fn words(values: &[u32]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn halves(values: &[u16]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn floats(values: &[f32]) -> Vec<u8> {
            values.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        /// Read every converted tensor of a committed cache directory.
        fn read_cache(dir: &Path) -> BTreeMap<String, (String, Vec<usize>, Vec<u8>)> {
            assert!(dir.join("READY").is_file());
            let index: Value = serde_json::from_slice(&fs::read(dir.join("model.safetensors.index.json")).unwrap()).unwrap();
            let mut out = BTreeMap::new();
            for (name, file) in index["weight_map"].as_object().unwrap() {
                let source = PristineSource::open(dir.join(file.as_str().unwrap())).unwrap();
                let tensor = source.read_tensor(name).unwrap();
                let meta = &source.header().tensors[name];
                out.insert(name.clone(), (meta.raw_dtype.clone(), tensor.shape, tensor.data));
            }
            out
        }

        fn scratch(name: &str) -> PathBuf {
            std::env::temp_dir().join(format!("vf-quant-{name}-{}", std::process::id()))
        }

        fn accepts(name: &str) -> bool {
            name.starts_with("language_model.")
        }

        const GIB: u64 = 1 << 30;

        #[test]
        fn cache_key_invariant_across_shard_thresholds() {
            let dir = scratch("threshold-source");
            let cache = scratch("threshold-cache");
            let name = "language_model.model.embed_tokens.weight";
            write_checkpoint(&dir, json!({}), vec![vec![
                tensor(name, "BF16", &[1, 2], halves(&[0x3f80, 0x4000])),
            ]]);
            let source = PinnedSource::open(&dir).unwrap();
            let quant = Quantization::default();
            let open = |host_bytes| {
                crate::text::finish_steps(CacheInput::open(
                    &source, &quant, &accepts, Target::Bf16, host_bytes, &cache,
                )).unwrap()
            };
            let small = open(16 * GIB);
            let medium = open(64 * GIB);
            let large = open(128 * GIB);
            assert!(small.shard_bytes < medium.shard_bytes && medium.shard_bytes < large.shard_bytes);
            assert_eq!(small.key, medium.key);
            assert_eq!(medium.key, large.key);
            fs::remove_dir_all(dir).unwrap();
            fs::remove_dir_all(cache).unwrap();
        }

        #[test]
        fn multi_shard_flush_produces_valid_index_and_no_part_leftovers() {
            let dir = scratch("multi-shard-source");
            let cache = scratch("multi-shard-cache");
            let names = [
                "language_model.model.embed_tokens.weight",
                "language_model.model.norm.weight",
            ];
            let payloads = [halves(&[0x3f80, 0x4000]), halves(&[0x4040, 0x4080])];
            write_checkpoint(&dir, json!({}), vec![vec![
                tensor(names[0], "BF16", &[2], payloads[0].clone()),
                tensor(names[1], "BF16", &[2], payloads[1].clone()),
            ]]);
            let source = PinnedSource::open(&dir).unwrap();
            let quant = Quantization::default();
            let mut input = crate::text::finish_steps(CacheInput::open(
                &source, &quant, &accepts, Target::Bf16, 64 * GIB, &cache,
            )).unwrap();
            input.shard_bytes = 4;
            let done = cache_input(input, &cache).unwrap();
            let index: Value = serde_json::from_slice(
                &fs::read(done.join("model.safetensors.index.json")).unwrap(),
            ).unwrap();
            let map = index["weight_map"].as_object().unwrap();
            assert_eq!(map.len(), names.len());
            assert_ne!(map[names[0]], map[names[1]]);
            let actual = read_cache(&done);
            for (name, bytes) in names.into_iter().zip(payloads) {
                assert_eq!(actual[name], ("BF16".to_owned(), vec![2], bytes));
            }
            for entry in fs::read_dir(&done).unwrap() {
                assert!(!entry.unwrap().file_name().to_string_lossy().contains(".part"));
            }
            fs::remove_dir_all(dir).unwrap();
            fs::remove_dir_all(cache).unwrap();
        }

        #[test]
        fn cache_flush_preserves_zero_byte_tensors() {
            let first = "language_model.model.embed_tokens.weight";
            let tail = "language_model.model.norm.weight";
            let bytes = halves(&[0x3f80, 0x4000]);
            for (case, first_shape, first_bytes, tail_shard) in [
                ("zero-tail", vec![2], bytes.clone(), "model-00002.safetensors"),
                ("all-zero", vec![0], Vec::new(), "model-00001.safetensors"),
            ] {
                let dir = scratch(case);
                let cache = dir.join("cache");
                write_checkpoint(&dir, json!({}), vec![vec![
                    tensor(first, "BF16", &first_shape, first_bytes.clone()),
                    tensor(tail, "BF16", &[0], Vec::new()),
                ]]);
                let source = PinnedSource::open(&dir).unwrap();
                let quant = Quantization::default();
                let mut input = crate::text::finish_steps(CacheInput::open(
                    &source, &quant, &accepts, Target::Bf16, 16 * GIB, &cache,
                )).unwrap();
                input.shard_bytes = 4;
                let done = cache_input(input, &cache).unwrap();
                let index: Value = serde_json::from_slice(
                    &fs::read(done.join("model.safetensors.index.json")).unwrap(),
                ).unwrap();
                assert_eq!(index["weight_map"], json!({
                    (first): "model-00001.safetensors",
                    (tail): tail_shard,
                }), "{case}");
                let actual = read_cache(&done);
                assert_eq!(actual[first], ("BF16".to_owned(), first_shape, first_bytes), "{case}");
                assert_eq!(actual[tail], ("BF16".to_owned(), vec![0], Vec::new()), "{case}");
                fs::remove_dir_all(dir).unwrap();
            }
        }

        #[test]
        fn quant_convert_end_to_end_awq_experts_across_shards_and_float16() {
            let (n, k, group) = (64usize, 256usize, 64usize);
            let mut random = Random(7);
            let slot = [0u32, 4, 1, 5, 2, 6, 3, 7];
            let mut expected = Vec::new();
            let mut shards = Vec::new();
            for expert in 0..2 {
                let codes: Vec<u32> = (0..n * k).map(|_| random.next() & 15).collect();
                let zeros: Vec<u32> = (0..n * k / group).map(|_| [0, 1, 2, 4, 8][random.next() as usize % 5]).collect();
                let scales: Vec<u16> = (0..n * k / group).map(|i| bf16_bits(0.002 + i as f32 * 1e-5)).collect();
                let mut qweight = vec![0u32; k * n / 8];
                for col in 0..k {
                    for row in 0..n {
                        qweight[col * n / 8 + row / 8] |= codes[row * k + col] << (4 * slot[row % 8]);
                    }
                }
                let mut qzeros = vec![0u32; k / group * n / 8];
                for g in 0..k / group {
                    for row in 0..n {
                        qzeros[g * n / 8 + row / 8] |= zeros[g * n + row] << (4 * slot[row % 8]);
                    }
                }
                let mut mlx = vec![0u32; n * k / 8];
                for row in 0..n {
                    for col in 0..k {
                        mlx[(row * k + col) / 8] |= codes[row * k + col] << (4 * (col % 8));
                    }
                }
                let mut biases = vec![0u16; n * k / group];
                let mut mlx_scales = vec![0u16; n * k / group];
                for g in 0..k / group {
                    for row in 0..n {
                        let s = bf16_to_f32(scales[g * n + row]);
                        mlx_scales[row * (k / group) + g] = scales[g * n + row];
                        biases[row * (k / group) + g] = bf16_bits(-s * zeros[g * n + row] as f32);
                    }
                }
                expected.push((words(&mlx), halves(&mlx_scales), halves(&biases)));
                let p = format!("model.layers.0.mlp.experts.{expert}.down_proj");
                shards.push(vec![
                    tensor(&format!("{p}.qweight"), "I32", &[k, n / 8], words(&qweight)),
                    tensor(&format!("{p}.qzeros"), "I32", &[k / group, n / 8], words(&qzeros)),
                    tensor(&format!("{p}.scales"), "BF16", &[k / group, n], halves(&scales)),
                ]);
            }
            let norm: Vec<u16> = (0..64).map(|i| 0x3c00 + i * 37).collect();
            shards[1].push(tensor("model.norm.weight", "F16", &[64], halves(&norm)));
            shards[1].push(tensor("visual.patch.weight", "F16", &[4], halves(&norm[..4])));
            let dir = scratch("awq");
            write_checkpoint(&dir, json!({"model_type": "synthetic", "quantization_config":
                {"quant_method": "awq", "bits": 4, "group_size": group, "version": "gemm"}}), shards);
            let raw: Value = serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
            let quant = Quantization::from_config(&raw).unwrap();
            let cache = scratch("awq-cache");
            let _ = fs::remove_dir_all(&cache);
            let out = cached(&dir, &quant, &accepts, Target::Auto, 64 * GIB, &cache).unwrap();
            let tensors = read_cache(&out);
            for (expert, (weight, scales, biases)) in expected.iter().enumerate() {
                let p = format!("language_model.model.layers.0.mlp.experts.{expert}.down_proj");
                assert_eq!(&tensors[&format!("{p}.weight")].2, weight);
                assert_eq!(tensors[&format!("{p}.weight")].1, vec![n, k / 8]);
                assert_eq!(&tensors[&format!("{p}.scales")].2, scales);
                assert_eq!(&tensors[&format!("{p}.biases")].2, biases);
            }
            let (dtype, _, data) = &tensors["language_model.model.norm.weight"];
            assert_eq!(dtype, "BF16");
            let converted: Vec<u16> = data.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let rounded: Vec<u16> = norm.iter().map(|&h| bf16_bits(f16_to_f32(h))).collect();
            assert_eq!(converted, rounded);
            assert!(!tensors.keys().any(|name| name.contains("visual")));
            let config: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
            let cached_quant = Quantization::from_config(&config).unwrap();
            let bank = "language_model.model.layers.0.mlp.switch_mlp.down_proj";
            assert_eq!(cached_quant.resolve(bank), Some(QuantSpec::affine(64, 4)));

            // A second load reuses the committed directory without converting again.
            let shard = fs::read_dir(&out).unwrap().map(|e| e.unwrap().path())
                .find(|p| p.extension().is_some_and(|e| e == "safetensors")).unwrap();
            let before = fs::metadata(&shard).unwrap().modified().unwrap();
            let again = cached(&dir, &quant, &accepts, Target::Auto, 64 * GIB, &cache).unwrap();
            assert_eq!(again, out);
            assert_eq!(fs::metadata(&shard).unwrap().modified().unwrap(), before);
            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }

        fn fp8_value(code: u8) -> f32 {
            let exponent = (code >> 3) & 15;
            let mantissa = (code & 7) as f32;
            let value = if exponent == 0 {
                mantissa / 512.0
            } else {
                (1.0 + mantissa / 8.0) * 2f32.powi(exponent as i32 - 7)
            };
            if code & 0x80 != 0 { -value } else { value }
        }

        #[test]
        fn quant_convert_end_to_end_fp8_blocks_to_each_target() {
            let (n, k) = (192usize, 256usize);
            let mut random = Random(11);
            let codes: Vec<u8> = (0..n * k).map(|_| {
                let code = random.next() as u8;
                if code & 0x7f == 0x7f { code ^ 1 } else { code }
            }).collect();
            let scales: Vec<f32> = (0..4).map(|i| 0.01 + i as f32 * 0.003).collect();
            let shards = vec![vec![
                tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[n, k], codes.clone()),
                tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[2, 2], floats(&scales)),
                tensor("model.layers.0.self_attn.q_proj.input_scale", "F32", &[1], floats(&[1.0])),
                tensor("lm_head.weight", "BF16", &[4, 64], halves(&[0x3f80; 256])),
            ]];
            let dir = scratch("fp8");
            write_checkpoint(&dir, json!({"model_type": "synthetic", "quantization_config":
                {"quant_method": "fp8", "weight_block_size": [128, 128]}}), shards);
            let raw: Value = serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
            let quant = Quantization::from_config(&raw).unwrap();
            let prefix = "language_model.model.layers.0.self_attn.q_proj";
            let cache = scratch("fp8-cache");
            let _ = fs::remove_dir_all(&cache);
            for (target, expect) in [
                (Target::Bf16, None),
                (Target::Q8, Some(QuantSpec::affine(64, 8))),
                (Target::Oq4, Some(QuantSpec::affine(64, 8))),
            ] {
                let out = cached(&dir, &quant, &accepts, target, 64 * GIB, &cache).unwrap();
                let tensors = read_cache(&out);
                assert!(!tensors.keys().any(|name| name.ends_with("input_scale")));
                let config: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
                let layout = Quantization::from_config(&config).unwrap();
                match expect {
                    None => {
                        let (dtype, shape, data) = &tensors[&format!("{prefix}.weight")];
                        assert_eq!((dtype.as_str(), shape.as_slice()), ("BF16", [n, k].as_slice()));
                        for (i, pair) in data.chunks(2).enumerate() {
                            let (row, col) = (i / k, i % k);
                            let scale = scales[(row / 128) * 2 + col / 128];
                            let want = bf16_bits(fp8_value(codes[i]) * scale);
                            assert_eq!(u16::from_le_bytes([pair[0], pair[1]]), want, "element {i}");
                        }
                        assert_eq!(layout, Quantization::default());
                    }
                    Some(spec) => {
                        assert_eq!(tensors[&format!("{prefix}.weight")].1, vec![n, k * spec.bits as usize / 32]);
                        assert!(tensors.contains_key(&format!("{prefix}.biases")));
                        assert_eq!(layout.resolve(prefix), Some(spec));
                    }
                }
            }
            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn quant_convert_end_to_end_streams_gptq_and_nvfp4_into_batches() {
            let (n, k, group) = (32usize, 128usize, 32usize);
            let mut random = Random(5);
            let qweight: Vec<u32> = (0..k / 8 * n).map(|_| random.next()).collect();
            let qzeros: Vec<u32> = (0..k / group * n / 8).map(|_| 0x7777_7777).collect();
            let scales: Vec<u16> = (0..k / group * n).map(|_| 0x3c00).collect();
            let shuffled: Vec<u32> = (0..k as u32).map(|i| (i * 7 % k as u32) / group as u32).collect();
            let packed: Vec<u8> = (0..n * k / 2).map(|_| random.next() as u8).collect();
            let fp4_scales: Vec<u8> = (0..n * k / 16).map(|_| 0x38).collect();
            let shards = vec![vec![
                tensor("model.layers.0.mlp.up_proj.qweight", "I32", &[k / 8, n], words(&qweight)),
                tensor("model.layers.0.mlp.up_proj.qzeros", "I32", &[k / group, n / 8], words(&qzeros)),
                tensor("model.layers.0.mlp.up_proj.scales", "F16", &[k / group, n], halves(&scales)),
                tensor("model.layers.0.mlp.up_proj.g_idx", "I32", &[k], words(&shuffled)),
                tensor("model.layers.0.mlp.down_proj.qweight", "I32", &[k / 8, n], words(&qweight)),
                tensor("model.layers.0.mlp.down_proj.qzeros", "I32", &[k / group, n / 8], words(&qzeros)),
                tensor("model.layers.0.mlp.down_proj.scales", "F16", &[k / group, n], halves(&scales)),
            ]];
            let dir = scratch("gptq");
            write_checkpoint(&dir, json!({"quantization_config":
                {"quant_method": "gptq", "bits": 4, "group_size": group, "desc_act": true}}), shards);
            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap()).unwrap();
            let mut adopted = 0;
            let (layouts, _, loaded_bytes) = stream(&PinnedSource::open(&dir).unwrap(), &quant, &accepts, Target::Bf16, 64 * GIB, &mut |batch| {
                assert!(!batch.is_null());
                adopted += 1;
                Ok(())
            }).unwrap();
            assert!(loaded_bytes > 0);
            assert_eq!(adopted, 2);
            // Activation order decodes to BF16. Ordered groups stay packed and lossless.
            assert_eq!(layouts.get("language_model.model.layers.0.mlp.up_proj"), None);
            assert_eq!(layouts.get("language_model.model.layers.0.mlp.down_proj"), Some(&QuantSpec::affine(32, 4)));

            let fp4 = vec![vec![
                tensor("model.layers.0.mlp.gate_proj.weight", "U8", &[n, k / 2], packed),
                tensor("model.layers.0.mlp.gate_proj.weight_scale", "F8_E4M3", &[n, k / 16], fp4_scales),
                tensor("model.layers.0.mlp.gate_proj.weight_scale_2", "F32", &[], floats(&[0.5])),
            ]];
            write_checkpoint(&dir, json!({"quantization_config":
                {"quant_method": "modelopt", "quant_algo": "NVFP4"}}), fp4);
            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap()).unwrap();
            let cache = scratch("fp4-cache");
            let _ = fs::remove_dir_all(&cache);
            let out = cached(&dir, &quant, &accepts, Target::Auto, 64 * GIB, &cache).unwrap();
            let tensors = read_cache(&out);
            let p = "language_model.model.layers.0.mlp.gate_proj";
            assert_eq!(tensors[&format!("{p}.weight")].0, "U32");
            assert_eq!(tensors[&format!("{p}.weight")].1, vec![n, k / 8]);
            assert_eq!(tensors[&format!("{p}.scales")].0, "U8");
            let (_, _, global) = &tensors[&format!("{p}.global_scale")];
            assert_eq!(f32::from_le_bytes(global[..4].try_into().unwrap()), 0.5 * NVFP4_AMPLITUDE);
            let config: Value = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
            assert_eq!(Quantization::from_config(&config).unwrap().resolve(p),
                       Some(QuantSpec { group_size: 16, bits: 4, mode: Mode::Nvfp4 }));
            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn official_ple_shards_normalize_with_and_without_cache() {
            let dir = scratch("ple-alias");
            let cache = scratch("ple-alias-cache");
            let source_prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding";
            let prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding";
            let shards: Vec<Vec<Tensor>> = (0..2).map(|shard| {
                (shard * 64..(shard + 1) * 64).map(|i| {
                    let root = if shard == 0 { source_prefix } else { prefix };
                    tensor(&format!("{root}.shard_{i}.weight"), "BF16", &[1, 2],
                           halves(&[0x3f80 + i, 0x4000 + i]))
                }).collect()
            }).collect();
            write_checkpoint(&dir, json!({}), shards);
            let expected: BTreeMap<_, _> = (0..128).map(|i| {
                (format!("{prefix}.shards.{i}.weight"),
                 ("BF16".to_owned(), vec![1, 2], halves(&[0x3f80 + i, 0x4000 + i])))
            }).collect();
            let quant = Quantization::default();
            let source = PinnedSource::open(&dir).unwrap();
            assert!(needs_hf_normalization(&source, &quant, &accepts, false).unwrap());
            assert_eq!(
                canonical(&format!("{prefix}.shard_007.scales"), &accepts).as_deref(),
                Some(format!("{prefix}.shards.7.scales").as_str())
            );
            for name in [
                format!("{prefix}.shard_-1.weight"),
                format!("{prefix}.shard_+1.weight"),
                format!("{prefix}.shard_１.weight"),
                format!("{prefix}.shard_1a.weight"),
                format!("{prefix}.shard_.weight"),
                format!("{prefix}.shard_1."),
                "language_model.model.layers.0.ple.other_embedding.shard_1.weight".into(),
            ] {
                assert_eq!(canonical(&name, &accepts).as_deref(), Some(name.as_str()));
            }
            let mut observed = BTreeMap::new();
            let saved = dir.join("direct.safetensors");
            let key = cstring(saved.to_str().unwrap()).unwrap();
            let (layouts, _, bytes) = stream(&source, &quant, &accepts, Target::Bf16, GIB, &mut |batch| {
                call(|err, cap| unsafe { vf_quant_save(batch, key.as_ptr(), err, cap) })?;
                let out = PristineSource::open(&saved).unwrap();
                for (name, meta) in &out.header().tensors {
                    let tensor = out.read_tensor(name).unwrap();
                    assert!(observed.insert(name.clone(), (meta.raw_dtype.clone(), tensor.shape, tensor.data)).is_none());
                }
                Ok(())
            }).unwrap();
            assert!(layouts.is_empty());
            assert_eq!(bytes, 128 * 4);
            assert_eq!(observed, expected);
            let out = cached_pinned(&source, &quant, &accepts, Target::Bf16, GIB, &cache).unwrap();
            assert_eq!(read_cache(&out), expected);
            assert_eq!(cached_pinned(&source, &quant, &accepts, Target::Bf16, GIB, &cache).unwrap(), out);

            let collision = scratch("ple-alias-collision");
            write_checkpoint(&collision, json!({}), vec![
                vec![tensor(&format!("{prefix}.shard_127.weight"), "BF16", &[1, 1], halves(&[0x3f80]))],
                vec![tensor(&format!("{prefix}.shards.127.weight"), "BF16", &[1, 1], halves(&[0x4000]))],
            ]);
            let source = PinnedSource::open(&collision).unwrap();
            assert!(needs_hf_normalization(&source, &quant, &accepts, false).unwrap());
            let error = stream(&source, &quant, &accepts, Target::Bf16, GIB, &mut |_| {
                panic!("ambiguous tensors must fail before adoption")
            }).unwrap_err();
            assert!(error.contains(&format!("normalize to {prefix}.shards.127.weight")));
            assert_eq!(
                cached_pinned(&source, &quant, &accepts, Target::Bf16, GIB, &cache).unwrap_err(),
                error
            );
            assert_eq!(fs::read_dir(&cache).unwrap().filter_map(Result::ok)
                .filter(|entry| entry.path().join("READY").is_file()).count(), 1);
            for path in [dir, cache, collision] {
                fs::remove_dir_all(path).unwrap();
            }
        }

        #[test]
        fn mtp_alias_collision_across_shards_fails_before_loading_or_caching() {
            let dir = scratch("mtp-alias-collision");
            let cache = scratch("mtp-alias-cache");
            let config = json!({"model_type": "qwen3_5"});
            let alias = "model.language_model.mtp.fc.weight";
            let native = "language_model.mtp.fc.weight";
            let accept = crate::text::checkpoint_accepts(&config, true);
            let reject = crate::text::checkpoint_accepts(&config, false);
            assert_eq!(canonical(alias, &accept).as_deref(), Some(native));
            assert_eq!(canonical(alias, &reject), None);
            for other in [native, alias] {
                write_checkpoint(&dir, config.clone(), vec![
                    vec![
                        tensor(alias, "BF16", &[1, 1], halves(&[0x3f80])),
                        tensor("language_model.model.norm.weight", "BF16", &[1], halves(&[0x3f80])),
                    ],
                    vec![tensor(other, "BF16", &[1, 1], halves(&[0x4000]))],
                ]);
                let source = PinnedSource::open(&dir).unwrap();
                let quant = Quantization::default();
                assert!(needs_hf_normalization(&source, &quant, &accept, false).unwrap());
                let error = stream(&source, &quant, &accept, Target::Bf16, GIB, &mut |_| {
                    panic!("ambiguous tensors must fail before adoption")
                }).unwrap_err();
                assert_eq!(error, format!("tensor names {alias} and {other} normalize to {native}"));
                assert_eq!(cached_pinned(&source, &quant, &accept, Target::Bf16, GIB, &cache).unwrap_err(), error);
                assert!(!cache.exists());
            }
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn ple_name_normalization_preserves_mlx_affine_layouts() {
            let dir = scratch("ple-affine-alias");
            let cache = scratch("ple-affine-cache");
            let prefix = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding";
            let alias = format!("{prefix}.shard_0");
            let normalized = format!("{prefix}.shards.0");
            let raw = json!({"quantization": {
                "bits": 4, "group_size": 64,
                (alias.clone()): {"bits": 8, "group_size": 32}
            }});
            write_checkpoint(&dir, raw.clone(), vec![vec![
                tensor(&format!("{alias}.weight"), "U32", &[1, 8], words(&[0x12345678; 8])),
                tensor(&format!("{alias}.scales"), "BF16", &[1, 1], halves(&[0x3c00])),
                tensor(&format!("{alias}.biases"), "BF16", &[1, 1], halves(&[0xbc00])),
            ]]);
            let quant = Quantization::from_config(&raw).unwrap();
            let source = PinnedSource::open(&dir).unwrap();
            assert!(needs_hf_normalization(&source, &quant, &accepts, false).unwrap());
            let (layouts, _, bytes) = stream(&source, &quant, &accepts, Target::Bf16, GIB, &mut |_| Ok(())).unwrap();
            assert_eq!(layouts, BTreeMap::from([(normalized.clone(), QuantSpec::affine(32, 8))]));
            assert_eq!(bytes, 36);
            let out = cached_pinned(&source, &quant, &accepts, Target::Bf16, GIB, &cache).unwrap();
            let tensors = read_cache(&out);
            assert_eq!(tensors[&format!("{normalized}.weight")].2, words(&[0x12345678; 8]));
            let config = serde_json::from_slice(&fs::read(out.join("config.json")).unwrap()).unwrap();
            assert_eq!(Quantization::from_config(&config).unwrap().resolve(&normalized),
                       Some(QuantSpec::affine(32, 8)));
            for path in [dir, cache] {
                fs::remove_dir_all(path).unwrap();
            }
        }

        #[test]
        fn unquantized_hf_detection_and_bare_fp8_3d_experts_plan() {
            let dir = scratch("hf-unquant");
            let shards = vec![vec![
                tensor("model.language_model.layers.0.linear_attn.conv1d.weight", "BF16", &[8, 1, 4], halves(&vec![0u16; 32])),
                tensor("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16", &[2, 16, 64], halves(&vec![0u16; 2 * 16 * 64])),
                tensor("mtp.fc.weight", "BF16", &[64, 128], halves(&vec![0u16; 64 * 128])),
            ]];
            write_checkpoint(&dir, json!({}), shards);
            let accepts_mtp = |name: &str| accepts(name) || name.starts_with("language_model.mtp.");
            assert!(needs_hf_normalization(&PinnedSource::open(&dir).unwrap(), &Quantization::default(), &accepts_mtp, false).unwrap());
            assert_eq!(canonical("mtp.fc.weight", &accepts_mtp).as_deref(), Some("language_model.mtp.fc.weight"));
            assert_eq!(
                estimated_resident_bytes(&dir, &json!({}), &accepts_mtp, Target::Bf16, 64 * GIB).unwrap(),
                Some((32 + 2 * 16 * 64 + 64 * 128) * 2),
            );

            let fp8_dir = scratch("hf-fp8-3d");
            let fp8_shards = vec![vec![
                tensor("model.language_model.layers.0.mlp.experts.gate_up_proj", "F8_E4M3", &[2, 128, 64], vec![0u8; 2 * 128 * 64]),
                tensor("model.language_model.layers.0.mlp.experts.gate_up_proj_scale_inv", "F32", &[2, 1, 1], floats(&[1.0, 1.0])),
                tensor("model.language_model.layers.0.mlp.experts.down_proj", "F8_E4M3", &[2, 64, 64], vec![0u8; 2 * 64 * 64]),
                tensor("model.language_model.layers.0.mlp.experts.down_proj_scale_inv", "F32", &[2, 1, 1], floats(&[1.0, 1.0])),
            ]];
            write_checkpoint(
                &fp8_dir,
                json!({"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}),
                fp8_shards,
            );
            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(fp8_dir.join("config.json")).unwrap()).unwrap(),
            ).unwrap();
            let (layouts, _, loaded_bytes) = stream(&PinnedSource::open(&fp8_dir).unwrap(), &quant, &accepts, Target::Oq4, 64 * GIB, &mut |_| Ok(())).unwrap();
            assert!(loaded_bytes > 0);
            assert_eq!(
                layouts.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj"),
                Some(&QuantSpec::affine(64, 4))
            );
            assert_eq!(
                layouts.get("language_model.model.layers.0.mlp.switch_mlp.up_proj"),
                Some(&QuantSpec::affine(64, 4))
            );
            assert_eq!(
                layouts.get("language_model.model.layers.0.mlp.switch_mlp.down_proj"),
                Some(&QuantSpec::affine(64, 4))
            );
            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&fp8_dir);
        }

        #[test]
        fn quant_convert_cache_distinguishes_isomorphic_weights_and_accepts_filters() {
            let (n, k) = (128usize, 128usize);
            let codes_a = vec![0x38u8; n * k];
            let mut codes_b = codes_a.clone();
            codes_b[n * k / 2 + 17] ^= 0x11;
            let scales = floats(&[0.01]);
            let mtp_weight = halves(&vec![0x3c00u16; 64 * 128]);
            let make_shards = |codes: Vec<u8>| {
                vec![vec![
                    tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[n, k], codes),
                    tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1, 1], scales.clone()),
                    tensor("mtp.fc.weight", "BF16", &[64, 128], mtp_weight.clone()),
                ]]
            };
            let cfg = json!({"model_type": "synthetic", "quantization_config":
                {"quant_method": "fp8", "weight_block_size": [128, 128]}});
            let dir_a = scratch("iso-a");
            let dir_b = scratch("iso-b");
            write_checkpoint(&dir_a, cfg.clone(), make_shards(codes_a.clone()));
            write_checkpoint(&dir_b, cfg, make_shards(codes_b.clone()));
            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(dir_a.join("config.json")).unwrap()).unwrap(),
            )
            .unwrap();
            let cache = scratch("iso-cache");
            let _ = fs::remove_dir_all(&cache);

            let accepts_base = |name: &str| name.starts_with("language_model.model.");
            let out_a = cached(&dir_a, &quant, &accepts_base, Target::Bf16, 64 * GIB, &cache).unwrap();
            let out_b = cached(&dir_b, &quant, &accepts_base, Target::Bf16, 64 * GIB, &cache).unwrap();
            assert_ne!(out_a, out_b, "isomorphic weight edits must not collide in quant cache");

            let tensors_a = read_cache(&out_a);
            let tensors_b = read_cache(&out_b);
            let q_name = "language_model.model.layers.0.self_attn.q_proj.weight";
            assert_ne!(tensors_a[q_name].2, tensors_b[q_name].2);
            assert!(!tensors_a.contains_key("language_model.mtp.fc.weight"));

            let accepts_mtp = |name: &str| accepts_base(name) || name.starts_with("language_model.mtp.");
            let out_a_mtp = cached(&dir_a, &quant, &accepts_mtp, Target::Bf16, 64 * GIB, &cache).unwrap();
            assert_ne!(out_a_mtp, out_a, "distinct accepts filters must not share quant cache");
            let tensors_a_mtp = read_cache(&out_a_mtp);
            assert!(tensors_a_mtp.contains_key("language_model.mtp.fc.weight"));
            assert_eq!(tensors_a_mtp[q_name].2, tensors_a[q_name].2);

            let _ = fs::remove_dir_all(&dir_a);
            let _ = fs::remove_dir_all(&dir_b);
            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn quant_convert_concurrent_cold_cache_preserves_published_dir() {
            use std::os::unix::fs::MetadataExt;
            use std::sync::{Arc, Barrier};

            let (n, k) = (128usize, 128usize);
            let codes: Vec<u8> = (0..n * k).map(|i| ((i * 29) as u8) & 0x7e).collect();
            let shards = vec![vec![
                tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[n, k], codes),
                tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1, 1], floats(&[0.02])),
            ]];
            let dir = scratch("race");
            write_checkpoint(
                &dir,
                json!({"model_type": "synthetic", "quantization_config":
                    {"quant_method": "fp8", "weight_block_size": [128, 128]}}),
                shards,
            );
            let quant = Arc::new(
                Quantization::from_config(
                    &serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap(),
                )
                .unwrap(),
            );
            let cache = scratch("race-cache");
            let _ = fs::remove_dir_all(&cache);

            let workers = 6usize;
            let barrier = Arc::new(Barrier::new(workers));
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let dir = dir.clone();
                    let cache = cache.clone();
                    let quant = quant.clone();
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        barrier.wait();
                        cached(&dir, &quant, &accepts, Target::Q8, 64 * GIB, &cache)
                    })
                })
                .collect();

            let mut outputs = Vec::with_capacity(workers);
            for handle in handles {
                outputs.push(handle.join().unwrap().unwrap());
            }
            let published = &outputs[0];
            assert!(outputs.iter().all(|path| path == published));
            assert!(published.join("READY").is_file());
            assert!(!published.join(STAGING_MARKER).exists());
            let published_ino = fs::metadata(published).unwrap().ino();
            let tensors = read_cache(published);
            assert!(tensors.contains_key("language_model.model.layers.0.self_attn.q_proj.weight"));

            let leftovers: Vec<_> = fs::read_dir(&cache)
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| entry.file_name().to_string_lossy().contains(".partial"))
                .collect();
            assert!(leftovers.is_empty(), "stale partial directories remained: {leftovers:?}");

            // Another call after publication never replaces or deletes the published inode.
            let again = cached(&dir, &quant, &accepts, Target::Q8, 64 * GIB, &cache).unwrap();
            assert_eq!(again, *published);
            assert_eq!(fs::metadata(&again).unwrap().ino(), published_ino);

            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn quant_convert_cold_cache_never_publishes_replaced_shard_under_original_key() {
            let dir = scratch("replace-source");
            let cache = scratch("replace-cache");
            let _ = fs::remove_dir_all(&cache);
            let name = "language_model.model.embed_tokens.weight";
            let original = halves(&[0x3f80, 0x4000]);
            let replacement = halves(&[0x4040, 0x4080]);
            let cfg = json!({"model_type": "synthetic", "max_position_embeddings": 4096});
            write_checkpoint(&dir, cfg, vec![vec![tensor(name, "BF16", &[1, 2], original.clone())]]);
            let quant = Quantization::default();
            let input = crate::text::finish_steps(CacheInput::open(&PinnedSource::open(&dir).unwrap(), &quant, &accepts, Target::Bf16, 64 * GIB, &cache)).unwrap();
            let done = cache.join(&input.key);

            let next = dir.join("replacement.safetensors");
            write_shard(&next, &[tensor(name, "BF16", &[1, 2], replacement.clone())]);
            fs::rename(next, dir.join("model-00001-of-00001.safetensors")).unwrap();
            match cache_input(input, &cache) {
                Ok(published) => {
                    assert_eq!(published, done);
                    assert_eq!(read_cache(&published)[name].2, original);
                }
                Err(error) => {
                    assert!(error.contains("checkpoint shard changed"), "{error}");
                    assert!(!done.exists());
                }
            }

            let current = cached(&dir, &quant, &accepts, Target::Bf16, 64 * GIB, &cache).unwrap();
            assert_ne!(current, done);
            assert_eq!(read_cache(&current)[name].2, replacement);
            fs::remove_dir_all(dir).unwrap();
            fs::remove_dir_all(cache).unwrap();
        }

        #[test]
        fn quant_convert_cold_cache_rejects_in_place_shard_write_and_cleans_staging() {
            use std::os::unix::fs::FileExt;

            let dir = scratch("overwrite-source");
            let cache = scratch("overwrite-cache");
            let _ = fs::remove_dir_all(&cache);
            let name = "language_model.model.embed_tokens.weight";
            write_checkpoint(&dir, json!({}), vec![vec![
                tensor(name, "BF16", &[1, 2], halves(&[0x3f80, 0x4000])),
            ]]);
            let quant = Quantization::default();
            let input = crate::text::finish_steps(CacheInput::open(&PinnedSource::open(&dir).unwrap(), &quant, &accepts, Target::Bf16, 64 * GIB, &cache)).unwrap();
            let done = cache.join(&input.key);

            let source = &input.reader.shards[0];
            let writer = fs::OpenOptions::new().write(true).open(source.path()).unwrap();
            writer.write_all_at(&halves(&[0x4040, 0x4080]), source.header().data_start).unwrap();
            writer.sync_all().unwrap();

            let err = cache_input(input, &cache).unwrap_err();
            assert!(err.contains("checkpoint shard payload changed"), "{err}");
            assert!(!done.exists());
            assert!(fs::read_dir(&cache).unwrap().all(|entry| !entry.unwrap().path().is_dir()));
            fs::remove_dir_all(dir).unwrap();
            fs::remove_dir_all(cache).unwrap();
        }

        #[test]
        fn quant_convert_cache_key_catches_interior_byte_edit_and_mtime_rollback() {
            use std::io::{Seek, SeekFrom};
            use std::os::unix::fs::MetadataExt;

            // Single > 8 MiB tensor whose interior 5 MiB offset sits far from shard edges.
            let (rows, cols) = (256usize, 40_960usize);
            let dir = scratch("large-edit");
            let cache = scratch("large-edit-cache");
            let _ = fs::remove_dir_all(&cache);
            let cfg = json!({
                "model_type": "synthetic",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
            });
            let codes = vec![0x38u8; rows * cols];
            let scales = floats(&vec![0.01; (rows / 128) * (cols / 128)]);
            let shards = vec![vec![
                tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[rows, cols], codes),
                tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[rows / 128, cols / 128], scales),
            ]];
            write_checkpoint(&dir, cfg, shards);

            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap(),
            )
            .unwrap();
            let baseline = crate::text::finish_steps(CacheInput::open(&PinnedSource::open(&dir).unwrap(), &quant, &accepts, Target::Bf16, 64 * GIB, &cache)).unwrap().key;

            let shard_path = dir.join("model-00001-of-00001.safetensors");
            let header = crate::moss_lora::SafetensorsHeader::read(&shard_path).unwrap();
            let before = fs::metadata(&shard_path).unwrap();
            let old_mtime = before.modified().unwrap();
            let old_ctime = (before.ctime(), before.ctime_nsec());

            // Modify 1 byte at ~5 MiB inside the tensor data region and restore old mtime.
            let target_offset = header.data_start + 5 * 1024 * 1024 + 37;
            let mut file = fs::OpenOptions::new().read(true).write(true).open(&shard_path).unwrap();
            file.seek(SeekFrom::Start(target_offset)).unwrap();
            file.write_all(&[0x38 ^ 0x01]).unwrap();
            file.flush().unwrap();
            file.set_modified(old_mtime).unwrap();
            drop(file);

            let after = fs::metadata(&shard_path).unwrap();
            assert_eq!((after.mtime(), after.mtime_nsec()), (before.mtime(), before.mtime_nsec()));
            assert_ne!((after.ctime(), after.ctime_nsec()), old_ctime);

            let edited = crate::text::finish_steps(CacheInput::open(&PinnedSource::open(&dir).unwrap(), &quant, &accepts, Target::Bf16, 64 * GIB, &cache)).unwrap().key;
            assert_ne!(edited, baseline);

            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn sweep_stale_partials_uses_flock_and_reclaims_pid_reused_dirs() {
            let cache = scratch("sweep-ownership");
            let _ = fs::remove_dir_all(&cache);
            fs::create_dir_all(&cache).unwrap();

            let key_a = "0".repeat(64);
            let key_b = "1".repeat(64);
            let live_pid = std::process::id();

            // A staging directory carrying a live PID but without an active flock simulates
            // PID reuse after a crash and must be reclaimed.
            let abandoned_reused_pid = cache.join(format!("{key_a}.partial.{live_pid}.900"));
            let no_marker = cache.join(format!("{key_b}.partial.{live_pid}.901"));
            let bad_key = cache.join(format!("not-hex-key.partial.{live_pid}.902"));
            let bad_seq = cache.join(format!("{key_a}.partial.{live_pid}.badseq"));
            let symlink_marker = cache.join(format!("{key_a}.partial.{live_pid}.903"));
            let wrong_magic = cache.join(format!("{key_a}.partial.{live_pid}.904"));

            for dir in [
                &abandoned_reused_pid,
                &no_marker,
                &bad_key,
                &bad_seq,
                &symlink_marker,
                &wrong_magic,
            ] {
                fs::create_dir_all(dir).unwrap();
            }

            let valid_body = format!("{STAGING_MAGIC}\n{live_pid}\n900\n");
            fs::write(abandoned_reused_pid.join(STAGING_MARKER), &valid_body).unwrap();
            fs::write(bad_key.join(STAGING_MARKER), &valid_body).unwrap();
            fs::write(bad_seq.join(STAGING_MARKER), &valid_body).unwrap();
            fs::write(wrong_magic.join(STAGING_MARKER), "other-tool-v1\n").unwrap();

            let outside_marker = cache.join("outside-marker");
            fs::write(&outside_marker, &valid_body).unwrap();
            std::os::unix::fs::symlink(&outside_marker, symlink_marker.join(STAGING_MARKER)).unwrap();

            // Active TempWork holds an exclusive flock on its staging marker and must survive.
            let active_work = TempWork::create(&cache, &key_a).unwrap();
            let active_path = active_work.path().to_path_buf();

            sweep_stale_partials(&cache);

            assert!(!abandoned_reused_pid.exists(), "unlocked staging dir must be reclaimed even if PID is reused");
            assert!(active_path.is_dir(), "flock-held staging dir must stay");
            assert!(no_marker.is_dir(), "unmarked partial dir must stay");
            assert!(bad_key.is_dir(), "non-hex key dir must stay");
            assert!(bad_seq.is_dir(), "non-numeric seq dir must stay");
            assert!(symlink_marker.is_dir(), "symlink marker dir must stay");
            assert!(wrong_magic.is_dir(), "foreign marker dir must stay");

            // Simulate a crash by releasing the lock without deleting the directory.
            let mut leaked = active_work;
            leaked.keep();
            assert!(active_path.is_dir());
            sweep_stale_partials(&cache);
            assert!(!active_path.exists(), "released staging dir must be reclaimed on next sweep");

            // Atomic write leaves no stray .part file and replaces existing contents cleanly.
            let target = cache.join("config.json");
            write_synced(&target, b"{\"v\":1}").unwrap();
            write_synced(&target, b"{\"v\":2}").unwrap();
            assert_eq!(fs::read(&target).unwrap(), b"{\"v\":2}");
            assert!(!writer::part_path(&target).exists());

            let _ = fs::remove_dir_all(&cache);
        }

        #[test]
        fn gptq_resident_estimate_and_stream_match_ordered_unordered_no_gidx_and_accepts() {
            // 1. Exact header math at 4096x4096 4-bit group 128 F16 scales:
            // packed = 8.000 MiB qweight + 0.250 MiB BF16 scales + 0.250 MiB BF16 biases = 8.500 MiB.
            // dense BF16 = 32.000 MiB. Old double-count was 40.328 MiB; old no-g_idx was 8.313 MiB.
            let (n_big, k_big, g_big) = (4096usize, 4096usize, 128usize);
            let groups_big = k_big / g_big;
            let qweight_big = (k_big / 8) * n_big * 4;
            let scales_big = groups_big * n_big * 2;
            let qzeros_big = groups_big * (n_big / 8) * 4;
            let g_idx_big = k_big * 4;
            let packed_big = qweight_big as u64 + (groups_big * n_big * 4) as u64;
            assert_eq!(packed_big, 8_912_896); // 8.500 MiB
            let dense_big = (n_big * k_big * 2) as u64;
            assert_eq!(dense_big, 33_554_432); // 32.000 MiB
            let old_no_gidx = (qweight_big + scales_big + qzeros_big) as u64;
            assert_eq!(old_no_gidx, 8_716_288); // 8.313 MiB
            let old_with_gidx = old_no_gidx + g_idx_big as u64 + dense_big;
            assert_eq!(old_with_gidx, 42_287_104); // 40.328 MiB

            // 2. Real MLX conversion (`stream`) at 256x256 4-bit group 64 across all three g_idx
            // cases, plus an unaccepted vision_tower GPTQ tensor that must not pollute Auto pick
            // or pre-load sizing.
            let (n, k, group) = (256usize, 256usize, 64usize);
            let groups = k / group;
            let qw_bytes = vec![0u8; (k / 8) * n * 4];
            let qz_bytes = vec![0u8; groups * (n / 8) * 4];
            let sc_bytes = vec![0u8; groups * n * 2];
            let ordered_gidx: Vec<u8> = (0..k as i32)
                .flat_map(|i| (i / group as i32).to_le_bytes())
                .collect();
            let unordered_gidx: Vec<u8> = (0..k as i32)
                .flat_map(|i| ((groups as i32 - 1) - (i / group as i32)).to_le_bytes())
                .collect();
            let cfg = json!({
                "model_type": "qwen3_5",
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": group,
                    "desc_act": true
                }
            });
            let quant = Quantization::from_config(&cfg).unwrap();
            let model_accepts = crate::text::checkpoint_accepts(&cfg, false);
            let expected_packed = qw_bytes.len() as u64 + (groups * n * 4) as u64;
            let expected_bf16 = (n * k * 2) as u64;
            let expected_q8 = (n * k) as u64 + (n * k) as u64 / 16;

            for (case, gidx, expected_stream_bf16, expected_stream_q8) in [
                ("ordered", Some(ordered_gidx.as_slice()), expected_packed, expected_packed),
                ("unordered", Some(unordered_gidx.as_slice()), expected_bf16, expected_q8),
                ("no-gidx", None, expected_packed, expected_packed),
            ] {
                let mut items = vec![
                    tensor("model.layers.0.self_attn.q_proj.qweight", "I32", &[k / 8, n], qw_bytes.clone()),
                    tensor("model.layers.0.self_attn.q_proj.qzeros", "I32", &[groups, n / 8], qz_bytes.clone()),
                    tensor("model.layers.0.self_attn.q_proj.scales", "F16", &[groups, n], sc_bytes.clone()),
                    // Unaccepted multimodal weight that must be ignored by `model_accepts`.
                    tensor("vision_tower.blocks.0.q_proj.qweight", "I32", &[k / 8, n], qw_bytes.clone()),
                    tensor("vision_tower.blocks.0.q_proj.qzeros", "I32", &[groups, n / 8], qz_bytes.clone()),
                    tensor("vision_tower.blocks.0.q_proj.scales", "F16", &[groups, n], sc_bytes.clone()),
                ];
                if let Some(g) = gidx {
                    items.push(tensor("model.layers.0.self_attn.q_proj.g_idx", "I32", &[k], g.to_vec()));
                    items.push(tensor("vision_tower.blocks.0.q_proj.g_idx", "I32", &[k], g.to_vec()));
                }
                let dir = scratch(&format!("gptq-size-{case}"));
                write_checkpoint(&dir, cfg.clone(), vec![items]);

                // Pre-load estimate is exact packed bytes (and provable lower bound for unordered),
                // strictly excluding the unaccepted vision_tower layer.
                let est_bf16 = estimated_resident_bytes(&dir, &cfg, &*model_accepts, Target::Bf16, 64 * GIB)
                    .unwrap()
                    .unwrap();
                assert_eq!(est_bf16, expected_packed, "case={case} bf16 estimate");

                let est_q8 = estimated_resident_bytes(&dir, &cfg, &*model_accepts, Target::Q8, 64 * GIB)
                    .unwrap()
                    .unwrap();
                assert_eq!(est_q8, expected_packed, "case={case} q8 estimate");

                // Actual adopted bytes from real MLX conversion.
                let (_, _, loaded_bf16) =
                    stream(&PinnedSource::open(&dir).unwrap(), &quant, &*model_accepts, Target::Bf16, 64 * GIB, &mut |_| Ok(())).unwrap();
                assert_eq!(loaded_bf16, expected_stream_bf16, "case={case} bf16 adopted bytes");
                assert!(est_bf16 <= loaded_bf16, "case={case} pre-load lower bound must never exceed adopted");

                let (_, _, loaded_q8) =
                    stream(&PinnedSource::open(&dir).unwrap(), &quant, &*model_accepts, Target::Q8, 64 * GIB, &mut |_| Ok(())).unwrap();
                assert_eq!(loaded_q8, expected_stream_q8, "case={case} q8 adopted bytes");
                assert!(est_q8 <= loaded_q8, "case={case} q8 pre-load lower bound must never exceed adopted");

                // Auto selection sees ONLY accepted tensors and never double-counts kept + decoded.
                let reader = Reader::open(&dir).unwrap();
                let filtered = plan(&quant, &reader, &*model_accepts).unwrap();
                let upper = Target::Bf16.estimated_bytes(&filtered.sizes);
                let expected_upper = if gidx.is_some() { expected_bf16 } else { expected_packed };
                assert_eq!(upper, expected_upper, "case={case} Auto upper bound must be mutually exclusive");
                // Host budget = 2 * upper admits Bf16 only because vision_tower was excluded.
                assert_eq!(Target::Auto.pick(&filtered.sizes, upper * 2), Target::Bf16, "case={case}");

                let _ = fs::remove_dir_all(&dir);
            }
        }

        #[test]
        fn stream_hard_limit_rejects_unordered_gptq_before_adopt_and_uncapped_succeeds() {
            let (n, k, group) = (4096usize, 4096usize, 128usize);
            let groups = k / group;
            let qweight = vec![0u8; (k / 8) * n * 4];
            let qzeros = vec![0u8; groups * (n / 8) * 4];
            let scales = vec![0u8; groups * n * 2];
            let unordered_gidx: Vec<u8> = (0..k as i32)
                .flat_map(|i| ((groups as i32 - 1) - (i / group as i32)).to_le_bytes())
                .collect();
            let cfg = json!({
                "model_type": "qwen3_5",
                "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": group, "desc_act": true}
            });
            let quant = Quantization::from_config(&cfg).unwrap();
            let model_accepts = crate::text::checkpoint_accepts(&cfg, false);
            let dir = scratch("gptq-hard-limit");
            write_checkpoint(
                &dir,
                cfg.clone(),
                vec![vec![
                    tensor("model.layers.0.self_attn.q_proj.qweight", "I32", &[k / 8, n], qweight),
                    tensor("model.layers.0.self_attn.q_proj.qzeros", "I32", &[groups, n / 8], qzeros),
                    tensor("model.layers.0.self_attn.q_proj.scales", "F16", &[groups, n], scales),
                    tensor("model.layers.0.self_attn.q_proj.g_idx", "I32", &[k], unordered_gidx),
                ]],
            );
            let source = PinnedSource::open(&dir).unwrap();
            let pre_load = estimated_resident_bytes(&dir, &cfg, &*model_accepts, Target::Bf16, 64 * GIB)
                .unwrap()
                .unwrap();
            // Cap lies above the 8.5 MiB packed lower bound and below the 32 MiB decoded BF16 output.
            let cap = 16 * 1024 * 1024;
            assert!(pre_load < cap);
            let mut adopt_calls = 0usize;
            let err = stream_with_limit(
                &source,
                &quant,
                &*model_accepts,
                Target::Bf16,
                64 * GIB,
                Some(cap),
                &mut |_| {
                    adopt_calls += 1;
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(err.is_wired_admission(), "expected wired_admission error, got: {err}");
            assert_eq!(adopt_calls, 0, "over-limit batch must fail before adopt");

            // Uncapped load succeeds and reports the full decoded BF16 bytes.
            let (_, _, loaded) = stream_with_limit(
                &source,
                &quant,
                &*model_accepts,
                Target::Bf16,
                64 * GIB,
                None,
                &mut |_| {
                    adopt_calls += 1;
                    Ok(())
                },
            )
            .unwrap();
            assert!(adopt_calls > 0);
            assert_eq!(loaded, (n * k * 2) as u64);
            let _ = fs::remove_dir_all(&dir);
        }

        #[test]
        fn fp8_plan_ignores_unaccepted_vision_fp8_with_scale_and_rejects_unscaled_text_fp8() {
            let cfg = json!({
                "model_type": "qwen3_5",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
            });
            let model_accepts = crate::text::checkpoint_accepts(&cfg, false);

            // 1. Accepted text FP8 + unaccepted vision_tower FP8 (with scale): must succeed and
            //    count only the accepted text tensor.
            let dir_ok = scratch("fp8-vision-filter-ok");
            write_checkpoint(
                &dir_ok,
                cfg.clone(),
                vec![vec![
                    tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[128, 128], vec![0u8; 128 * 128]),
                    tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1, 1], floats(&[1.0])),
                    tensor("vision_tower.blocks.0.proj.weight", "F8_E4M3", &[256, 256], vec![0u8; 256 * 256]),
                    tensor("vision_tower.blocks.0.proj.weight_scale_inv", "F32", &[2, 2], floats(&[1.0; 4])),
                ]],
            );
            let est = estimated_resident_bytes(&dir_ok, &cfg, &*model_accepts, Target::Bf16, 64 * GIB)
                .unwrap()
                .unwrap();
            assert_eq!(est, (128 * 128 * 2) as u64);
            let load = crate::load_policy::ModelLoad::Plain;
            for (target, bytes) in [(Target::Bf16, 128 * 128 * 2), (Target::Q8, 128 * 128 * 17 / 16)] {
                assert_eq!(
                    crate::load_policy::planned_resident_weight_bytes(
                        &dir_ok, load, target, 1, None, 64 * GIB, GIB,
                    ).unwrap(),
                    bytes,
                );
            }
            let _ = fs::remove_dir_all(&dir_ok);

            // 2. Accepted text FP8 missing its scale must still error.
            let dir_bad = scratch("fp8-text-missing-scale");
            write_checkpoint(
                &dir_bad,
                cfg.clone(),
                vec![vec![
                    tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[128, 128], vec![0u8; 128 * 128]),
                ]],
            );
            let err = estimated_resident_bytes(&dir_bad, &cfg, &*model_accepts, Target::Bf16, 64 * GIB)
                .unwrap_err();
            assert!(err.contains("has no scale"), "unexpected error: {err}");
            let _ = fs::remove_dir_all(&dir_bad);
        }

        #[test]
        fn explicit_options_isolate_distinct_targets_for_same_source_weights() {
            let (n, k) = (128usize, 128usize);
            let codes: Vec<u8> = (0..n * k).map(|i| ((i * 17) as u8) & 0x7e).collect();
            let dir = scratch("explicit-opts");
            let cache = scratch("explicit-opts-cache");
            let _ = fs::remove_dir_all(&cache);
            let cfg = json!({
                "model_type": "synthetic",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}
            });
            write_checkpoint(
                &dir,
                cfg,
                vec![vec![
                    tensor("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", &[n, k], codes),
                    tensor("model.layers.0.self_attn.q_proj.weight_scale_inv", "F32", &[1, 1], floats(&[0.02])),
                ]],
            );
            let quant = Quantization::from_config(
                &serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap(),
            )
            .unwrap();
            let opts_q8 = Options { target: Target::Q8, cache: Some(cache.clone()) };
            let opts_bf16 = Options { target: Target::Bf16, cache: Some(cache.clone()) };
            let opts_stream = Options { target: Target::Oq4, cache: None };

            assert_eq!(cached_with_options(&dir, &quant, &accepts, &opts_stream, 64 * GIB).unwrap(), None);
            let q8_dir = cached_with_options(&dir, &quant, &accepts, &opts_q8, 64 * GIB).unwrap().unwrap();
            let bf16_dir = cached_with_options(&dir, &quant, &accepts, &opts_bf16, 64 * GIB).unwrap().unwrap();
            assert_ne!(q8_dir, bf16_dir);
            assert!(q8_dir.join("READY").is_file());
            assert!(bf16_dir.join("READY").is_file());

            let _ = fs::remove_dir_all(&dir);
            let _ = fs::remove_dir_all(&cache);
        }
    }

}
