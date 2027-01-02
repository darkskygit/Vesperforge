//! 6-step PDD scheduler, checkpoint detection and Staged sequential lifecycle
//! driver for `MiniMax-H3-Image`.

use std::error::Error;
use std::ffi::{CString, OsStr, c_char, c_void};
use std::fs::{self, File};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;

use crate::h3_cond::TOKEN_TAG_TEXT;
use crate::weight_digest::{CHUNK_BYTES, StreamHasher};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const MAX_CONFIG_JSON_BYTES: u64 = 1024 * 1024;
const H3_MIN_DIM: i32 = 32;
const H3_MAX_DIM: i32 = 4096;
const H3_MAX_TOKENS: usize = 4096;

/// Official 6-step PDD sigma schedule for MiniMax-H3-Image (`pdd_config.json`).
pub const H3_PDD_SIGMAS: [f32; 7] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];

pub use crate::image_manifest::ImageModelKind;

/// One PDD denoising step after FP32 round-trip of sigma.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H3PddStep {
    pub step_index: usize,
    pub t_k: f32,
    pub sigma_eff_k: f32,
    pub sigma_eff_next: f32,
    pub dt: f32,
}

/// Computes the FP32 round-trip PDD schedule:
/// `t_k = f32(1 - f32(sigma_k))`, `sigma_eff_k = 1 - t_k`,
/// `dt_k = sigma_eff_k - sigma_eff_{k+1}`.
pub fn h3_pdd_schedule(sigmas: &[f32]) -> Result<Vec<H3PddStep>> {
    if sigmas.len() < 2
        || sigmas.first() != Some(&1.0)
        || sigmas.last() != Some(&0.0)
        || sigmas
            .windows(2)
            .any(|pair| !pair[0].is_finite() || !pair[1].is_finite() || pair[0] <= pair[1])
    {
        return Err(
            "Invalid H3 sigma schedule (expected finite decreasing values from 1.0 to 0.0)".into(),
        );
    }
    let t_vals: Vec<f32> = sigmas.iter().map(|&s| 1.0f32 - s).collect();
    let s_eff: Vec<f32> = t_vals.iter().map(|&t| 1.0f32 - t).collect();
    let mut steps = Vec::with_capacity(sigmas.len() - 1);
    for k in 0..(sigmas.len() - 1) {
        steps.push(H3PddStep {
            step_index: k,
            t_k: t_vals[k],
            sigma_eff_k: s_eff[k],
            sigma_eff_next: s_eff[k + 1],
            dt: s_eff[k] - s_eff[k + 1],
        });
    }
    Ok(steps)
}

fn read_small_json(path: &Path) -> Option<String> {
    if path.extension() != Some(OsStr::new("json")) {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_CONFIG_JSON_BYTES {
        return None;
    }
    fs::read_to_string(path).ok()
}

/// Detects whether a checkpoint root or explicit component paths belong to
/// `MiniMax-H3-Image`, `Anima`, or `MOSS-Image`, falling back to `MossImage`
/// when the root does not match a structured manifest.
pub fn detect_image_checkpoint(
    model_root: &Path,
    transformer: Option<&Path>,
    text_encoder: Option<&Path>,
    vae: Option<&Path>,
) -> ImageModelKind {
    crate::image_manifest::detect_image_checkpoint_with_components(
        model_root,
        transformer,
        text_encoder,
        vae,
    )
    .unwrap_or(ImageModelKind::MossImage)
}

/// Resolved component paths for a Diffusers or Comfy single-file `MiniMax-H3-Image` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3CheckpointPaths {
    pub text_encoder: PathBuf,
    pub transformer: PathBuf,
    pub vae: PathBuf,
    pub tokenizer: PathBuf,
}

fn has_h3_diffusers_layout(model_root: &Path, transformer: Option<&Path>) -> bool {
    if transformer.is_some_and(Path::is_dir) {
        return true;
    }
    if model_root.join("transformer_diffusers").is_dir() {
        return true;
    }
    model_root.is_dir()
        && (model_root.join("modular_model_index.json").is_file()
            || model_root.join("model_index.json").is_file())
        && !model_root.join("diffusion_models").is_dir()
        && !model_root.join("split_files/diffusion_models").is_dir()
}

pub fn resolve_h3_paths(
    model_root: &Path,
    transformer: Option<PathBuf>,
    text_encoder: Option<PathBuf>,
    vae: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
) -> std::result::Result<H3CheckpointPaths, String> {
    let force_single_file =
        model_root.is_file() || transformer.as_deref().is_some_and(Path::is_file);
    let is_diffusers = !force_single_file
        && (model_root.is_dir() || transformer.as_deref().is_some_and(Path::is_dir))
        && has_h3_diffusers_layout(model_root, transformer.as_deref());

    if is_diffusers {
        let diffusers_root: PathBuf =
            if model_root.is_dir() && has_h3_diffusers_layout(model_root, None) {
                model_root.to_path_buf()
            } else if let Some(tf_parent) = transformer
                .as_deref()
                .filter(|p| p.is_dir())
                .and_then(Path::parent)
            {
                tf_parent.to_path_buf()
            } else {
                model_root.to_path_buf()
            };
        let tf_path = transformer.unwrap_or_else(|| diffusers_root.join("transformer_diffusers"));
        let te_path = text_encoder.unwrap_or_else(|| diffusers_root.join("text_encoder"));
        let vae_path = vae.unwrap_or_else(|| diffusers_root.join("vae_diffusers"));
        let tok_path = match tokenizer {
            Some(path) if path.is_dir() => path.join("tokenizer.json"),
            Some(path) => path,
            None => diffusers_root.join("tokenizer/tokenizer.json"),
        };
        crate::image_manifest::check_h3_component_weights_supported(
            &tf_path, &te_path, &vae_path,
        )?;
        return Ok(H3CheckpointPaths {
            text_encoder: te_path,
            transformer: tf_path,
            vae: vae_path,
            tokenizer: tok_path,
        });
    }

    if !model_root.exists() && transformer.is_none() {
        return Err(format!(
            "MiniMax-H3-Image checkpoint path does not exist: {}",
            model_root.display()
        ));
    }

    let search_roots =
        crate::image_manifest::comfy_search_roots(model_root, transformer.as_deref());

    let tf_path = match transformer {
        Some(path) => path,
        None if model_root.is_file() => model_root.to_path_buf(),
        None => crate::image_manifest::find_h3_transformer(&search_roots)?,
    };
    if !tf_path.is_file() {
        return Err(format!(
            "Missing MiniMax-H3-Image transformer file: {}",
            tf_path.display()
        ));
    }
    if !crate::image_manifest::is_h3_safetensors(&tf_path) {
        return Err(format!(
            "Safetensors file is not a MiniMax-H3-Image checkpoint: {}",
            tf_path.display()
        ));
    }
    crate::image_manifest::check_h3_dit_weight_supported(&tf_path)?;

    let te_path = match text_encoder {
        Some(path) => {
            if !path.is_file() && !path.is_dir() {
                return Err(format!(
                    "Missing MiniMax-H3-Image text encoder path: {}",
                    path.display()
                ));
            }
            path
        }
        None => crate::image_manifest::find_h3_text_encoder(&search_roots, &tf_path)?,
    };
    crate::image_manifest::check_h3_text_encoder_weight_supported(&te_path)?;

    let vae_path = match vae {
        Some(path) => {
            if !path.is_file() && !path.is_dir() {
                return Err(format!(
                    "Missing MiniMax-H3-Image VAE path: {}",
                    path.display()
                ));
            }
            path
        }
        None => crate::image_manifest::find_h3_vae(&search_roots)?,
    };
    crate::image_manifest::check_h3_vae_weight_supported(&vae_path)?;

    let tok_path =
        crate::image_manifest::resolve_h3_tokenizer_path(tokenizer.as_deref(), &search_roots)?;

    Ok(H3CheckpointPaths {
        text_encoder: te_path,
        transformer: tf_path,
        vae: vae_path,
        tokenizer: tok_path,
    })
}

/// Official 24-channel `latents_mean` from `MiniMax-H3-Image` `vae_diffusers/config.json`.
pub const H3_OFFICIAL_LATENTS_MEAN: [f32; 24] = [
    0.858_090_34,
    -0.960_659_15,
    1.066_164,
    -0.509_032_55,
    -0.272_758_2,
    -1.367_541_4,
    -0.255_325_5,
    -0.269_075_54,
    -0.537_684_1,
    -0.046_409_73,
    0.665_737_03,
    0.196_901_28,
    -0.546_060_8,
    -0.403_534_2,
    -0.236_830_25,
    0.259_284_53,
    -0.301_339_45,
    0.211_341_99,
    -1.120_684_9,
    0.358_193_34,
    -0.042_251_438,
    0.260_483,
    0.228_640_93,
    0.705_603_2,
];

/// Official 24-channel `latents_std` from `MiniMax-H3-Image` `vae_diffusers/config.json`.
pub const H3_OFFICIAL_LATENTS_STD: [f32; 24] = [
    1.222_377_4,
    1.276_726_4,
    1.683_177_5,
    1.754_945_5,
    1.563_621_6,
    2.194_143_5,
    0.965_313_8,
    1.056_988_6,
    0.841_948_9,
    0.772_995_3,
    1.895_593_8,
    0.946_841_84,
    0.799_680_95,
    0.449_889,
    0.719_74,
    0.693_629_3,
    2.961_095,
    2.769_42,
    3.049_618_5,
    2.108_805_4,
    3.276_226_3,
    3.162_735_7,
    2.281_681_3,
    2.612_784_4,
];

#[derive(Deserialize)]
struct VaeConfigStats {
    latents_mean: Option<Vec<f32>>,
    latents_std: Option<Vec<f32>>,
}

/// Reads 24-channel `latents_mean` and `latents_std` from `config.json`.
/// When `vae_path` is a single file with no sibling `config.json`, falls back
/// to the official 24-channel `MiniMax-H3-Image` statistics. Directory paths
/// and present `config.json` files are strictly validated fail-closed.
pub fn load_vae_latent_stats(vae_path: &Path) -> Result<([f32; 24], [f32; 24])> {
    let is_single_file = vae_path.is_file();
    let config_path = if vae_path.is_dir() {
        vae_path.join("config.json")
    } else if is_single_file {
        vae_path
            .parent()
            .ok_or("VAE path has no parent directory for config.json")?
            .join("config.json")
    } else {
        return Err(format!("Missing H3 VAE path {}", vae_path.display()).into());
    };
    if is_single_file && matches!(fs::symlink_metadata(&config_path), Err(err) if err.kind() == io::ErrorKind::NotFound) {
        return Ok((H3_OFFICIAL_LATENTS_MEAN, H3_OFFICIAL_LATENTS_STD));
    }
    let text = read_small_json(&config_path)
        .ok_or_else(|| format!("Missing or unreadable H3 VAE config {}", config_path.display()))?;
    let parsed: VaeConfigStats = serde_json::from_str(&text)?;
    let (Some(mean), Some(std)) = (parsed.latents_mean, parsed.latents_std) else {
        return Err(format!(
            "Missing latents_mean or latents_std in {}",
            config_path.display()
        )
        .into());
    };
    if mean.len() != 24 || std.len() != 24 {
        return Err(format!(
            "Expected 24-channel latents_mean and latents_std in {}, got {} and {}",
            config_path.display(),
            mean.len(),
            std.len()
        )
        .into());
    }
    if mean.iter().any(|v| !v.is_finite()) || std.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(format!(
            "Invalid non-finite or non-positive latent statistics in {}",
            config_path.display()
        )
        .into());
    }
    let mut mean_arr = [0.0f32; 24];
    let mut std_arr = [1.0f32; 24];
    mean_arr.copy_from_slice(&mean);
    std_arr.copy_from_slice(&std);
    Ok((mean_arr, std_arr))
}

pub struct H3ImageRequest<'a> {
    pub text_encoder: &'a Path,
    pub transformer: &'a Path,
    pub vae: &'a Path,
    pub output: &'a Path,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub token_ids: &'a [u32],
    pub token_tags: &'a [i32],
    pub sigmas: &'a [f32],
    pub width: i32,
    pub height: i32,
    pub seed: u64,
}

/// Request parameters for stateful `H3Run` execution without an on-disk output path.
pub struct H3RunRequest<'a> {
    pub text_encoder: &'a Path,
    pub transformer: &'a Path,
    pub vae: &'a Path,
    pub noise_file: Option<&'a Path>,
    pub dump_stages_dir: Option<&'a Path>,
    pub token_ids: &'a [u32],
    pub token_tags: &'a [i32],
    pub sigmas: &'a [f32],
    pub width: i32,
    pub height: i32,
    pub seed: u64,
    pub adaln_precomputed: Option<&'a H3AdalnPrecomputed>,
}

/// Cache ceiling applied per tick during H3 loading, preparation, warming, and VAE decode.
pub const H3_LOAD_CACHE_CEILING_BYTES: u64 = 512 << 20;

/// Active lifecycle stage of a stepped `H3Run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum H3RunStage {
    EncodeText = 0,
    PrepareDit = 1,
    WarmResidentDit = 2,
    DenoiseStep = 3,
    DecodeVae = 4,
    Done = 5,
}

/// Progress snapshot returned before and after each `H3Run::advance` yield.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct H3RunStep {
    pub stage: H3RunStage,
    pub step_index: u32,
    pub total_steps: u32,
    pub width: u32,
    pub height: u32,
    pub done: bool,
}

/// Host-resident RGB8 output frame exported after `DecodeVae` reaches `Done`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3Rgb8Frame {
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
    pub step: H3RunStep,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct H3ImageReceipt {
    pub total_seconds: f64,
    pub encode_seconds: f64,
    pub denoise_seconds: f64,
    pub decode_seconds: f64,
    pub steps: usize,
}

#[repr(C)]
struct NativeH3ShardIdentity {
    name: *const c_char,
    device: u64,
    inode: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

#[repr(C)]
struct NativeH3RunRequest {
    text_encoder: *const c_char,
    transformer: *const c_char,
    vae: *const c_char,
    noise_file: *const c_char,
    dump_stages_dir: *const c_char,
    token_ids: *const u32,
    token_count: usize,
    token_tags: *const i32,
    sigmas: *const f32,
    sigma_count: usize,
    latents_mean: *const f32,
    latents_std: *const f32,
    width: i32,
    height: i32,
    seed: u64,
    adaln_cache_dir: *const c_char,
    adaln_weight_digest: *const u8,
    adaln_shards: *const NativeH3ShardIdentity,
    adaln_shard_count: usize,
}

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3ShardSnapshot {
    pub(crate) name: CString,
    pub(crate) device: u64,
    pub(crate) inode: u64,
    pub(crate) size: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
}

/// Precomputed H3 DiT weight digest and shard identity snapshot for AdaLN caching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3AdalnPrecomputed {
    pub cache_dir: Option<PathBuf>,
    pub weight_digest: [u8; 32],
    pub shards: Vec<H3ShardSnapshot>,
}

impl H3ShardSnapshot {
    fn from_metadata(name: CString, meta: &fs::Metadata) -> Self {
        Self {
            name,
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

/// Set `VESPERFORGE_H3_ADALN_CACHE=0` to disable in-memory and on-disk H3 AdaLN
/// table caching for A/B runs.
fn h3_adaln_cache_enabled() -> bool {
    parse_adaln_cache_flag(std::env::var_os("VESPERFORGE_H3_ADALN_CACHE").as_deref())
}

fn parse_adaln_cache_flag(value: Option<&OsStr>) -> bool {
    !matches!(value, Some(raw) if raw == OsStr::new("0"))
}

fn collect_safetensors_shards(path: &Path) -> io::Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("H3 DiT path does not exist: {}", path.display()),
        ));
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let candidate = entry.path();
        if candidate.is_file() && candidate.extension() == Some(OsStr::new("safetensors")) {
            files.push(candidate);
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No .safetensors files found in {}", path.display()),
        ));
    }
    Ok(files)
}

/// Computes a content digest over the H3 DiT `.safetensors` shard headers and
/// tensor payloads, returning both the 32-byte digest and the exact POSIX
/// identity snapshot of each hashed shard. Checks `cancel` between shards and chunks.
pub fn h3_transformer_weight_digest_with_shards_cancellable(
    transformer: &Path,
    cache_dir: Option<&Path>,
    cancel: Option<&AtomicBool>,
) -> io::Result<([u8; 32], Vec<H3ShardSnapshot>)> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "H3 weight digest cancelled",
        ));
    }
    let shards = collect_safetensors_shards(transformer)?;
    let mut opened = Vec::with_capacity(shards.len());
    let mut snapshots = Vec::with_capacity(shards.len());
    let mut header_blobs = Vec::with_capacity(shards.len());
    let mut sizes = Vec::with_capacity(shards.len());
    let mut data_starts = Vec::with_capacity(shards.len());

    for shard_path in &shards {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "H3 weight digest cancelled",
            ));
        }
        let file = File::open(shard_path)?;
        let meta = file.metadata()?;
        let size = meta.len();
        if size < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Truncated safetensors shard {}", shard_path.display()),
            ));
        }
        let file_name = shard_path.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Missing file name for {}", shard_path.display()),
            )
        })?;
        let c_name = CString::new(file_name.as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("NUL byte in shard name {}", shard_path.display()),
            )
        })?;
        let mut header_len_buf = [0u8; 8];
        file.read_exact_at(&mut header_len_buf, 0)?;
        let header_len = u64::from_le_bytes(header_len_buf);
        if header_len == 0
            || header_len > MAX_SAFETENSORS_HEADER_BYTES
            || header_len > size.saturating_sub(8)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid safetensors header in {}", shard_path.display()),
            ));
        }
        let header_len_usize = usize::try_from(header_len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Safetensors header too large in {}", shard_path.display()),
            )
        })?;
        let mut json = Vec::new();
        json.try_reserve_exact(header_len_usize).map_err(|_| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("Cannot allocate safetensors header buffer for {}", shard_path.display()),
            )
        })?;
        json.resize(header_len_usize, 0);
        let mut offset = 8u64;
        for chunk in json.chunks_mut(CHUNK_BYTES) {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "H3 weight digest cancelled",
                ));
            }
            file.read_exact_at(chunk, offset)?;
            offset += chunk.len() as u64;
        }
        let parsed: serde_json::Value = serde_json::from_slice(&json)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        if !parsed.is_object() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid safetensors header JSON in {}", shard_path.display()),
            ));
        }
        let data_start = 8u64.saturating_add(header_len);
        snapshots.push(H3ShardSnapshot::from_metadata(c_name, &meta));
        opened.push(file);
        header_blobs.push(json);
        sizes.push(size);
        data_starts.push(data_start);
    }

    let spans: Vec<(&File, u64, u64)> = opened
        .iter()
        .zip(data_starts.iter().zip(sizes.iter()))
        .map(|(file, (&start, &end))| (file, start, end))
        .collect();
    let payload_digests =
        crate::weight_digest::digest_files_cancellable(&spans, cache_dir, cancel)?;

    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "H3 weight digest cancelled",
        ));
    }

    // Confirm no shard changed while hashing.
    for (file, snap) in opened.iter().zip(snapshots.iter()) {
        let after = H3ShardSnapshot::from_metadata(snap.name.clone(), &file.metadata()?);
        if &after != snap {
            return Err(io::Error::other("H3 DiT shard changed during weight digest"));
        }
    }

    let mut hasher = StreamHasher::new();
    hasher.update(b"vesperforge/h3-adaln-weights/v1\0");
    for (((shard_path, header_json), (&size, &data_start)), payload_sha256) in shards
        .iter()
        .zip(header_blobs.iter())
        .zip(sizes.iter().zip(data_starts.iter()))
        .zip(payload_digests.iter())
    {
        let name = shard_path.file_name().unwrap_or_default();
        hasher.update(name.as_bytes());
        hasher.update(&[0]);
        hasher.update(&size.to_le_bytes());
        hasher.update(&(header_json.len() as u64).to_le_bytes());
        hasher.update(header_json);
        hasher.update(&data_start.to_le_bytes());
        hasher.update(&size.to_le_bytes());
        hasher.update(payload_sha256);
    }
    Ok((hasher.finalize(), snapshots))
}

/// Computes a precomputed AdaLN cache key payload off the device thread.
pub fn prepare_h3_adaln_precomputed(
    transformer: &Path,
    cancel: Option<&AtomicBool>,
) -> io::Result<Option<H3AdalnPrecomputed>> {
    if !h3_adaln_cache_enabled() {
        return Ok(None);
    }
    let root_cache = crate::paths::default_cache_dir()
        .ok()
        .filter(|dir| crate::paths::prepare_cache_dir(dir).is_ok());
    let (weight_digest, shards) = h3_transformer_weight_digest_with_shards_cancellable(
        transformer,
        root_cache.as_deref(),
        cancel,
    )?;
    let cache_dir = root_cache.and_then(|dir| {
        let sub = dir.join("h3-adaln");
        crate::paths::prepare_cache_dir(&sub).ok()?;
        Some(sub)
    });
    Ok(Some(H3AdalnPrecomputed {
        cache_dir,
        weight_digest,
        shards,
    }))
}

#[cfg(test)]
pub(crate) fn h3_transformer_weight_digest_with_shards(
    transformer: &Path,
    cache_dir: Option<&Path>,
) -> io::Result<([u8; 32], Vec<H3ShardSnapshot>)> {
    h3_transformer_weight_digest_with_shards_cancellable(transformer, cache_dir, None)
}

#[cfg(test)]
pub(crate) fn h3_transformer_weight_digest(
    transformer: &Path,
    cache_dir: Option<&Path>,
) -> io::Result<[u8; 32]> {
    h3_transformer_weight_digest_with_shards(transformer, cache_dir).map(|(digest, _)| digest)
}

unsafe extern "C" {
    fn vf_h3_run_new(
        req: *const NativeH3RunRequest,
        out_run: *mut *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_h3_run_new_synthetic_for_test(
        req: *const NativeH3RunRequest,
        enc_layers: i32,
        dit_layers: i32,
        out_run: *mut *mut c_void,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_h3_run_step(
        run: *mut c_void,
        out_step: *mut H3RunStep,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_h3_run_take_rgb8(
        run: *mut c_void,
        out_data: *mut *mut u8,
        out_len: *mut usize,
        out_width: *mut u32,
        out_height: *mut u32,
        out_step: *mut H3RunStep,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_h3_free_u8_buf(ptr: *mut u8);
    fn vf_h3_run_write_png(
        run: *mut c_void,
        output_path: *const c_char,
        out_receipt: *mut H3ImageReceipt,
        error: *mut c_char,
        error_cap: usize,
    ) -> i32;
    fn vf_h3_run_free(run: *mut c_void);
}

fn c_path(path: &Path) -> Result<CString> {
    Ok(CString::new(path.as_os_str().as_bytes())?)
}

fn c_error_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Stateful staged `MiniMax-H3-Image` run yielding at stage boundaries and per PDD step.
pub struct H3Run {
    ptr: NonNull<c_void>,
    last_step: H3RunStep,
}

impl Drop for H3Run {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated by `vf_h3_run_new` and is owned exclusively by `self`.
        unsafe { vf_h3_run_free(self.ptr.as_ptr()) };
    }
}

impl H3Run {
    pub fn new(request: &H3RunRequest<'_>) -> Result<Self> {
        Self::new_inner(request, None)
    }

    #[doc(hidden)]
    pub fn new_synthetic_for_test(
        request: &H3RunRequest<'_>,
        enc_layers: i32,
        dit_layers: i32,
    ) -> Result<Self> {
        Self::new_inner(request, Some((enc_layers, dit_layers)))
    }

    fn new_inner(request: &H3RunRequest<'_>, synth: Option<(i32, i32)>) -> Result<Self> {
        let steps = h3_pdd_schedule(request.sigmas)?;
        if steps.len() != H3_PDD_SIGMAS.len() - 1 {
            return Err("MiniMax-H3-Image requires the 6-step PDD schedule (7 sigma values)".into());
        }
        if request.token_ids.is_empty()
            || request.token_ids.len() > H3_MAX_TOKENS
            || request.token_ids.len() != request.token_tags.len()
        {
            return Err("H3 token_ids and token_tags must have 1 to 4096 matching entries".into());
        }
        if request.token_tags.iter().any(|&tag| tag != TOKEN_TAG_TEXT) {
            return Err(
                "MiniMax-H3-Image text-to-image requires all token_tags to be text (1)".into(),
            );
        }
        if [request.width, request.height]
            .into_iter()
            .any(|n| !(H3_MIN_DIM..=H3_MAX_DIM).contains(&n) || n % 32 != 0)
        {
            return Err(
                "MiniMax-H3-Image width and height must be multiples of 32 from 32 to 4096".into(),
            );
        }

        let (latents_mean, latents_std) = load_vae_latent_stats(request.vae)?;
        let text_encoder = c_path(request.text_encoder)?;
        let transformer = c_path(request.transformer)?;
        let vae = c_path(request.vae)?;
        let noise_file = request.noise_file.map(c_path).transpose()?;
        let dump_dir = request.dump_stages_dir.map(c_path).transpose()?;

        let (adaln_cache_dir, adaln_weight_digest, adaln_shard_snapshots): (
            Option<CString>,
            Option<[u8; 32]>,
            &[H3ShardSnapshot],
        ) = match request.adaln_precomputed {
            Some(pre) if h3_adaln_cache_enabled() => {
                let dir = pre.cache_dir.as_deref().and_then(|p| c_path(p).ok());
                (dir, Some(pre.weight_digest), pre.shards.as_slice())
            }
            _ => (None, None, &[]),
        };

        let native_shards: Vec<NativeH3ShardIdentity> = adaln_shard_snapshots
            .iter()
            .map(|s| NativeH3ShardIdentity {
                name: s.name.as_ptr(),
                device: s.device,
                inode: s.inode,
                size: s.size,
                mtime_sec: s.mtime_sec,
                mtime_nsec: s.mtime_nsec,
                ctime_sec: s.ctime_sec,
                ctime_nsec: s.ctime_nsec,
            })
            .collect();

        let native_req = NativeH3RunRequest {
            text_encoder: text_encoder.as_ptr(),
            transformer: transformer.as_ptr(),
            vae: vae.as_ptr(),
            noise_file: noise_file.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            dump_stages_dir: dump_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            token_ids: request.token_ids.as_ptr(),
            token_count: request.token_ids.len(),
            token_tags: request.token_tags.as_ptr(),
            sigmas: request.sigmas.as_ptr(),
            sigma_count: request.sigmas.len(),
            latents_mean: latents_mean.as_ptr(),
            latents_std: latents_std.as_ptr(),
            width: request.width,
            height: request.height,
            seed: request.seed,
            adaln_cache_dir: adaln_cache_dir.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            adaln_weight_digest: adaln_weight_digest.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
            adaln_shards: if native_shards.is_empty() {
                ptr::null()
            } else {
                native_shards.as_ptr()
            },
            adaln_shard_count: native_shards.len(),
        };

        let mut raw_run = ptr::null_mut();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `native_req` borrows local CStrings and slices only during run creation,
        // which copies all inputs into the native `H3Run`.
        let rc = unsafe {
            match synth {
                Some((enc_layers, dit_layers)) => vf_h3_run_new_synthetic_for_test(
                    &native_req,
                    enc_layers,
                    dit_layers,
                    &mut raw_run,
                    error_buf.as_mut_ptr().cast(),
                    error_buf.len(),
                ),
                None => vf_h3_run_new(
                    &native_req,
                    &mut raw_run,
                    error_buf.as_mut_ptr().cast(),
                    error_buf.len(),
                ),
            }
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        let ptr = NonNull::new(raw_run).ok_or("null H3 run handle")?;
        Ok(Self {
            ptr,
            last_step: H3RunStep {
                stage: H3RunStage::EncodeText,
                step_index: 0,
                total_steps: steps.len() as u32,
                width: request.width as u32,
                height: request.height as u32,
                done: false,
            },
        })
    }

    pub fn advance(&mut self) -> Result<H3RunStep> {
        self.advance_with_arbiter(crate::governor::WiredLimitArbiter::global())
    }

    /// Advances one tick while scoping the 512 MiB cache ceiling lease strictly to this tick.
    pub fn advance_with_arbiter<B: crate::governor::LimitBackend>(
        &mut self,
        arbiter: &crate::governor::WiredLimitArbiter<B>,
    ) -> Result<H3RunStep> {
        let cache_ceiling = match self.last_step.stage {
            H3RunStage::EncodeText
            | H3RunStage::PrepareDit
            | H3RunStage::WarmResidentDit
            | H3RunStage::DecodeVae => Some(H3_LOAD_CACHE_CEILING_BYTES),
            H3RunStage::DenoiseStep | H3RunStage::Done => None,
        };
        let mut cache_lease = cache_ceiling
            .map(|limit| arbiter.cache_ceiling_lease(limit))
            .transpose()?;

        let mut step = self.last_step;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` is a live `H3Run` handle and `step` is valid writable memory.
        let rc = unsafe {
            vf_h3_run_step(
                self.ptr.as_ptr(),
                &mut step,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if let Some(mut lease) = cache_lease.take() {
            let _ = lease.finish();
        }
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        self.last_step = step;
        Ok(step)
    }

    pub fn step(&self) -> H3RunStep {
        self.last_step
    }

    pub fn take_rgb8(&mut self) -> Result<H3Rgb8Frame> {
        let mut raw_data = ptr::null_mut();
        let mut len = 0usize;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut step = self.last_step;
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` is live and all out-pointers are valid for the call duration.
        let rc = unsafe {
            vf_h3_run_take_rgb8(
                self.ptr.as_ptr(),
                &mut raw_data,
                &mut len,
                &mut width,
                &mut height,
                &mut step,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        let rgb8 = if len == 0 {
            Vec::new()
        } else {
            // SAFETY: on success `raw_data` points to `len` initialized bytes allocated by `new uint8_t[]`.
            unsafe { std::slice::from_raw_parts(raw_data, len) }.to_vec()
        };
        // SAFETY: `raw_data` was allocated by `vf_h3_run_take_rgb8` and is freed with `vf_h3_free_u8_buf`.
        unsafe { vf_h3_free_u8_buf(raw_data) };
        self.last_step = step;
        Ok(H3Rgb8Frame {
            width,
            height,
            rgb8,
            step,
        })
    }

    pub fn write_png(&mut self, output: &Path) -> Result<H3ImageReceipt> {
        let c_out = c_path(output)?;
        let mut receipt = H3ImageReceipt::default();
        let mut error_buf = vec![0u8; 1024];
        // SAFETY: `self.ptr` is live, `c_out` is NUL-terminated, and `receipt` is writable.
        let rc = unsafe {
            vf_h3_run_write_png(
                self.ptr.as_ptr(),
                c_out.as_ptr(),
                &mut receipt,
                error_buf.as_mut_ptr().cast(),
                error_buf.len(),
            )
        };
        if rc != 0 {
            return Err(c_error_string(&error_buf).into());
        }
        Ok(receipt)
    }
}

/// Runs the Staged sequential MiniMax-H3-Image pipeline natively on Apple MLX.
pub fn generate_h3_image(request: &H3ImageRequest<'_>) -> Result<H3ImageReceipt> {
    let adaln_precomputed = prepare_h3_adaln_precomputed(request.transformer, None)
        .ok()
        .flatten();
    let run_req = H3RunRequest {
        text_encoder: request.text_encoder,
        transformer: request.transformer,
        vae: request.vae,
        noise_file: request.noise_file,
        dump_stages_dir: request.dump_stages_dir,
        token_ids: request.token_ids,
        token_tags: request.token_tags,
        sigmas: request.sigmas,
        width: request.width,
        height: request.height,
        seed: request.seed,
        adaln_precomputed: adaln_precomputed.as_ref(),
    };
    let mut run = H3Run::new(&run_req)?;
    loop {
        let step = run.advance()?;
        if step.done {
            break;
        }
    }
    run.write_png(request.output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3_cond::TOKEN_TAG_VISUAL;

    #[test]
    fn pdd_schedule_matches_six_step_fp32_roundtrip() {
        let steps = h3_pdd_schedule(&H3_PDD_SIGMAS).unwrap();
        assert_eq!(steps.len(), 6);
        assert_eq!(steps[0].t_k, 0.0);
        assert_eq!(steps[0].sigma_eff_k, 1.0);
        assert_eq!(steps[5].sigma_eff_next, 0.0);
        for step in &steps {
            assert!(step.dt > 0.0);
        }
        let total_dt: f32 = steps.iter().map(|s| s.dt).sum();
        assert!((total_dt - 1.0).abs() < 1e-6);
    }

    #[test]
    fn checkpoint_detection_ignores_non_json_weight_files_and_validates_vae_stats() {
        let pid = std::process::id();
        let tmp = std::env::temp_dir().join(format!("vf_test_h3_detect_diffusers_{pid}"));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("transformer_diffusers")).unwrap();
        fs::create_dir_all(tmp.join("text_encoder")).unwrap();
        fs::create_dir_all(tmp.join("vae_diffusers")).unwrap();
        fs::write(
            tmp.join("modular_model_index.json"),
            r#"{"_class_name": "MiniMaxH3ImageModularPipeline"}"#,
        )
        .unwrap();
        assert_eq!(
            detect_image_checkpoint(&tmp, None, None, None),
            ImageModelKind::MinimaxH3Image
        );
        let paths = resolve_h3_paths(&tmp, None, None, None, None).unwrap();
        assert_eq!(paths.transformer, tmp.join("transformer_diffusers"));
        assert_eq!(paths.vae, tmp.join("vae_diffusers"));

        // Missing vae_diffusers/config.json must fail closed rather than fall back to identity.
        assert!(load_vae_latent_stats(&paths.vae).is_err());

        let mean: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let std: Vec<f32> = (0..24).map(|i| 1.0 + i as f32 * 0.05).collect();
        fs::write(
            tmp.join("vae_diffusers/config.json"),
            serde_json::json!({"latents_mean": mean, "latents_std": std}).to_string(),
        )
        .unwrap();
        let (loaded_mean, loaded_std) = load_vae_latent_stats(&paths.vae).unwrap();
        assert!((loaded_mean[5] - 0.5).abs() < 1e-6);
        assert!((loaded_std[4] - 1.2).abs() < 1e-6);

        // Single-file Comfy VAE without sibling config.json falls back to official 24-ch stats.
        let single_dir = tmp.join("comfy_single_vae");
        fs::create_dir_all(&single_dir).unwrap();
        let single_vae = single_dir.join("h3_vae_fp16.safetensors");
        fs::write(&single_vae, b"placeholder").unwrap();
        let (fb_mean, fb_std) = load_vae_latent_stats(&single_vae).unwrap();
        assert_eq!(fb_mean, H3_OFFICIAL_LATENTS_MEAN);
        assert_eq!(fb_std, H3_OFFICIAL_LATENTS_STD);

        // Single-file VAE with a sibling config.json still reads and validates that config.json.
        fs::write(
            single_dir.join("config.json"),
            serde_json::json!({"latents_mean": mean, "latents_std": std}).to_string(),
        )
        .unwrap();
        let (override_mean, override_std) = load_vae_latent_stats(&single_vae).unwrap();
        assert!((override_mean[5] - 0.5).abs() < 1e-6);
        assert!((override_std[4] - 1.2).abs() < 1e-6);

        // Invalid sibling config.json next to a single-file VAE must fail closed.
        fs::write(single_dir.join("config.json"), r#"{"latents_mean": [0.0]}"#).unwrap();
        assert!(load_vae_latent_stats(&single_vae).is_err());

        // Dangling symlink config.json next to a single-file VAE must fail closed, not fall back.
        let _ = fs::remove_file(single_dir.join("config.json"));
        std::os::unix::fs::symlink(
            single_dir.join("missing.json"),
            single_dir.join("config.json"),
        )
        .unwrap();
        assert!(load_vae_latent_stats(&single_vae).is_err());

        let _ = fs::remove_dir_all(&tmp);

        // Passing a .safetensors file path to --transformer must never read its contents.
        let moss_tmp = std::env::temp_dir().join(format!("vf_test_moss_detect_{pid}"));
        let _ = fs::remove_dir_all(&moss_tmp);
        fs::create_dir_all(moss_tmp.join("DiffusionModels")).unwrap();
        let weight_file = moss_tmp.join("DiffusionModels/moss_image_sft_bf16.safetensors");
        fs::write(&weight_file, b"MiniMaxH3 pdd 5376 fake binary header").unwrap();
        assert_eq!(
            detect_image_checkpoint(&moss_tmp, Some(&weight_file), None, None),
            ImageModelKind::MossImage
        );
        let _ = fs::remove_dir_all(&moss_tmp);
    }

    #[test]
    fn generate_h3_image_rejects_invalid_bounds_and_visual_tags() {
        let p = Path::new("/nonexistent");
        let base = H3ImageRequest {
            text_encoder: p,
            transformer: p,
            vae: p,
            output: p,
            noise_file: None,
            dump_stages_dir: None,
            token_ids: &[1, 2],
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
            sigmas: &H3_PDD_SIGMAS,
            width: 1024,
            height: 1024,
            seed: 42,
        };
        let bad_tags = H3ImageRequest {
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_VISUAL],
            ..base
        };
        assert!(generate_h3_image(&bad_tags).is_err());

        let bad_dim = H3ImageRequest { width: 4128, ..base };
        assert!(generate_h3_image(&bad_dim).is_err());

        let bad_sigmas = H3ImageRequest {
            sigmas: &[1.0, 0.5, 0.0],
            ..base
        };
        assert!(generate_h3_image(&bad_sigmas).is_err());
    }

    #[test]
    fn h3_run_new_rejects_invalid_inputs_and_missing_vae_stats() {
        assert_eq!(std::mem::size_of::<H3RunStep>(), 24);
        assert_eq!(std::mem::align_of::<H3RunStep>(), 4);
        assert_eq!(H3RunStage::EncodeText as i32, 0);
        assert_eq!(H3RunStage::PrepareDit as i32, 1);
        assert_eq!(H3RunStage::WarmResidentDit as i32, 2);
        assert_eq!(H3RunStage::DenoiseStep as i32, 3);
        assert_eq!(H3RunStage::DecodeVae as i32, 4);
        assert_eq!(H3RunStage::Done as i32, 5);

        let p = Path::new("/nonexistent");
        let base = H3RunRequest {
            text_encoder: p,
            transformer: p,
            vae: p,
            noise_file: None,
            dump_stages_dir: None,
            token_ids: &[1, 2],
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_TEXT],
            sigmas: &H3_PDD_SIGMAS,
            width: 1024,
            height: 1024,
            seed: 42,
            adaln_precomputed: None,
        };
        assert!(H3Run::new(&base).is_err());

        let bad_tags = H3RunRequest {
            token_tags: &[TOKEN_TAG_TEXT, TOKEN_TAG_VISUAL],
            ..base
        };
        assert!(H3Run::new(&bad_tags).is_err());

        let bad_dim = H3RunRequest { width: 4128, ..base };
        assert!(H3Run::new(&bad_dim).is_err());

        let bad_sigmas = H3RunRequest {
            sigmas: &[1.0, 0.5, 0.0],
            ..base
        };
        assert!(H3Run::new(&bad_sigmas).is_err());
    }

    #[test]
    fn adaln_cache_env_flag_disables_only_on_zero() {
        assert!(parse_adaln_cache_flag(None));
        assert!(parse_adaln_cache_flag(Some(OsStr::new(""))));
        assert!(parse_adaln_cache_flag(Some(OsStr::new("1"))));
        assert!(!parse_adaln_cache_flag(Some(OsStr::new("0"))));
    }

    #[test]
    fn transformer_weight_digest_detects_edit_and_populates_sidecar() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("vf_test_h3_adaln_digest_{pid}"));
        let _ = fs::remove_dir_all(&root);
        let shards_dir = root.join("transformer_diffusers");
        let cache_dir = root.join("cache");
        fs::create_dir_all(&shards_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let write_shard = |path: &Path, payload: &[u8]| {
            let header = serde_json::json!({
                "w": {
                    "dtype": "U8",
                    "shape": [payload.len()],
                    "data_offsets": [0, payload.len()]
                }
            })
            .to_string();
            let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
            bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(payload);
            fs::write(path, bytes).unwrap();
        };

        let shard0 = shards_dir.join("model-00001-of-00002.safetensors");
        let shard1 = shards_dir.join("model-00002-of-00002.safetensors");
        write_shard(&shard0, &[0x11u8; 64]);
        write_shard(&shard1, &[0x22u8; 64]);

        let d1 = h3_transformer_weight_digest(&shards_dir, Some(&cache_dir)).unwrap();
        let d2 = h3_transformer_weight_digest(&shards_dir, Some(&cache_dir)).unwrap();
        assert_eq!(d1, d2);
        assert!(cache_dir.join(".vf-weight-digests-v1").is_file());

        // Single-file path also works and differs from the 2-shard directory digest.
        let single = h3_transformer_weight_digest(&shard0, Some(&cache_dir)).unwrap();
        assert_ne!(single, d1);

        // Editing one payload byte changes the digest.
        let mut modified = [0x22u8; 64];
        modified[31] ^= 0x01;
        write_shard(&shard1, &modified);
        let d3 = h3_transformer_weight_digest(&shards_dir, Some(&cache_dir)).unwrap();
        assert_ne!(d3, d1);

        // Oversized safetensors header_len is rejected before allocation.
        let bad_header = root.join("oversized.safetensors");
        let mut bogus = Vec::with_capacity(16);
        bogus.extend_from_slice(&(MAX_SAFETENSORS_HEADER_BYTES + 1).to_le_bytes());
        bogus.extend_from_slice(&[0u8; 8]);
        fs::write(&bad_header, bogus).unwrap();
        let err = h3_transformer_weight_digest(&bad_header, Some(&cache_dir)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Pre-set cancel flag interrupts hashing deterministically.
        let cancelled = AtomicBool::new(true);
        let cancel_err = h3_transformer_weight_digest_with_shards_cancellable(
            &shards_dir,
            Some(&cache_dir),
            Some(&cancelled),
        )
        .unwrap_err();
        assert_eq!(cancel_err.kind(), io::ErrorKind::Interrupted);

        // Shard identity snapshot detects mutation on disk.
        let (_, snaps_before) =
            h3_transformer_weight_digest_with_shards(&shards_dir, Some(&cache_dir)).unwrap();
        let mut modified2 = [0x22u8; 64];
        modified2[0] ^= 0x80;
        write_shard(&shard1, &modified2);
        let (_, snaps_after) =
            h3_transformer_weight_digest_with_shards(&shards_dir, Some(&cache_dir)).unwrap();
        assert_ne!(snaps_before, snaps_after);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_h3_paths_comfy_dir_filters_pe_and_requires_tokenizer() {
        let pid = std::process::id();
        let root = std::env::temp_dir().join(format!("vf_test_h3_comfy_resolve_{pid}"));
        let _ = fs::remove_dir_all(&root);

        let write_st = |path: &Path, entries: &[(&str, &str, &[u64], &[u8])]| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let mut payload = Vec::new();
            let mut json = String::from("{");
            for (idx, (k, dt, shape, data)) in entries.iter().enumerate() {
                if idx > 0 {
                    json.push(',');
                }
                let start = payload.len();
                payload.extend_from_slice(data);
                let end = payload.len();
                let shape_s = shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                json.push_str(&format!(
                    "\"{k}\":{{\"dtype\":\"{dt}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
                ));
            }
            json.push('}');
            let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(json.as_bytes());
            bytes.extend_from_slice(&payload);
            fs::write(path, bytes).unwrap();
        };

        let i8_q = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
        let embed_q = br#"{"format":"int8_tensorwise"}"#;
        let tf = root.join("diffusion_models/minimax_h3_int8.safetensors");
        let te = root.join("text_encoders/qwen3_vl_int8.safetensors");
        let pe = root.join("text_encoders/qwen3.8_27b_pe_bf16.safetensors");
        let vae = root.join("vae/minimax_h3_vae_fp16.safetensors");
        write_st(
            &tf,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.comfy_quant", "U8", &[i8_q.len() as u64], i8_q),
                ("blocks.0.attn.qkv_proj.input_scale", "F32", &[], &[0u8; 4]),
                ("blocks.0.attn.comfy_attention.config", "U8", &[2], b"{}"),
            ],
        );
        write_st(
            &te,
            &[
                ("model.language_model.embed_tokens.weight", "I8", &[1024, 256], &[0u8; 4]),
                ("model.language_model.embed_tokens.weight_scale", "F32", &[1024, 1], &[0u8; 4]),
                (
                    "model.language_model.embed_tokens.comfy_quant",
                    "U8",
                    &[embed_q.len() as u64],
                    embed_q,
                ),
                ("model.language_model.layers.0.self_attn.q_proj.weight", "I8", &[256, 256], &[0u8; 4]),
                ("model.language_model.layers.0.self_attn.q_proj.weight_scale", "F32", &[256, 1], &[0u8; 4]),
                (
                    "model.language_model.layers.0.self_attn.q_proj.comfy_quant",
                    "U8",
                    &[i8_q.len() as u64],
                    i8_q,
                ),
            ],
        );
        // PE model contains linear_attn and must NOT be selected as the H3 text encoder.
        write_st(
            &pe,
            &[
                ("model.language_model.embed_tokens.weight", "BF16", &[1024, 256], &[0u8; 4]),
                ("model.language_model.layers.0.linear_attn.in_proj.weight", "BF16", &[256, 256], &[0u8; 4]),
            ],
        );
        write_st(&vae, &[("post_quant_conv.weight", "F16", &[24, 24, 1, 1], &[0u8; 4])]);

        // Missing tokenizer produces a clear --tokenizer error.
        let tok_err = resolve_h3_paths(&root, None, None, None, None).unwrap_err();
        assert!(tok_err.contains("--tokenizer"), "{tok_err}");

        // Adding tokenizer/tokenizer.json resolves Comfy directory cleanly and skips PE file.
        let tok = root.join("tokenizer/tokenizer.json");
        fs::create_dir_all(tok.parent().unwrap()).unwrap();
        fs::write(&tok, "{}").unwrap();
        let resolved = resolve_h3_paths(&root, None, None, None, None).unwrap();
        assert_eq!(resolved.transformer, tf);
        assert_eq!(resolved.text_encoder, te);
        assert_eq!(resolved.vae, vae);
        assert_eq!(resolved.tokenizer, tok);

        // Single-file mode rooted at the transformer file resolves sibling components too.
        let single = resolve_h3_paths(&tf, None, None, None, None).unwrap();
        assert_eq!(single, resolved);

        // Bare relative filename ("h3.safetensors") searches current directory "." via comfy_search_roots.
        let bare_roots = crate::image_manifest::comfy_search_roots(Path::new("h3.safetensors"), None);
        assert!(bare_roots.contains(&PathBuf::from(".")), "{bare_roots:?}");

        // Passing a directory containing two complete Comfy single-file checkpoints fails closed.
        let tf2 = root.join("diffusion_models/minimax_h3_bf16.safetensors");
        write_st(
            &tf2,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "BF16", &[256, 256], &[0u8; 4]),
            ],
        );
        let dup_dir_err = resolve_h3_paths(
            &root,
            Some(root.join("diffusion_models")),
            Some(te.clone()),
            Some(vae.clone()),
            Some(tok.clone()),
        )
        .unwrap_err();
        assert!(
            dup_dir_err.contains("Multiple") && dup_dir_err.contains("--transformer"),
            "{dup_dir_err}"
        );
        let _ = fs::remove_file(&tf2);

        // Passing a w4a8 transformer fails closed.
        let bad_w4a8 = root.join("diffusion_models/h3_w4a8_test.safetensors");
        write_st(
            &bad_w4a8,
            &[
                ("adaln_t_table", "F32", &[1024, 8], &[0u8; 4]),
                ("video_patch_proj.weight", "F32", &[5376, 96], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight", "I8", &[256, 128], &[0u8; 4]),
                ("blocks.0.attn.qkv_proj.weight_codebook", "F32", &[16], &[0u8; 4]),
            ],
        );
        let w4a8_err =
            resolve_h3_paths(&root, Some(bad_w4a8), None, None, None).unwrap_err();
        assert!(w4a8_err.contains("asym_w4a8_int8"), "{w4a8_err}");

        let _ = fs::remove_dir_all(&root);
    }
}
