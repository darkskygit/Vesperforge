//! Immutable multi-model specifications, POSIX disk fingerprints, and in-process
//! memory calibration buckets.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vesperforge::deepseek41_loader::{DeepSeek41Config, DeepSeek41ShardIndex};
use vesperforge::governor::DualGateBudget;
use vesperforge::h3_image::{H3CheckpointPaths, resolve_h3_paths};
use vesperforge::image_manifest::{
    AnimaPaths, ImageModelKind, Krea2Paths, detect_image_checkpoint_with_components,
    resolve_anima_paths, resolve_krea2_paths,
};
use vesperforge::moss_lora::SafetensorsDType;
use vesperforge::precision::PrecisionMode;

use crate::backend::{Fault, Memory, Result};
use crate::config::{Config, ModelEntryConfig, ModelKindConfig, ResidencyModeConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Text,
    Image,
    Upscale,
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Upscale => "upscale",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyMode {
    Auto,
    ResidentDit,
    StagedStreaming,
}

impl From<ResidencyModeConfig> for ResidencyMode {
    fn from(value: ResidencyModeConfig) -> Self {
        match value {
            ResidencyModeConfig::Auto => Self::Auto,
            ResidencyModeConfig::ResidentDit => Self::ResidentDit,
            ResidencyModeConfig::Staged => Self::StagedStreaming,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementKind {
    Estimated,
    Measured,
}

/// POSIX file metadata key matching `vesperforge::weight_digest::RegionKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileRegionKey {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

impl FileRegionKey {
    pub fn from_path(path: &Path) -> std::io::Result<Self> {
        let meta = fs::metadata(path)?;
        Ok(Self::from_metadata(&meta))
    }

    pub fn from_metadata(meta: &fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

/// Snapshot of on-disk checkpoint files used to detect in-place weight swaps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskFingerprint {
    pub root: PathBuf,
    pub entries: Vec<(PathBuf, FileRegionKey)>,
    pub weights_digest: String,
    components: Vec<PathBuf>,
    draft_components: Vec<PathBuf>,
    deepseek41_index: Option<DeepSeek41ShardIndex>,
}

impl DiskFingerprint {
    pub fn capture(root: &Path) -> std::io::Result<Self> {
        Self::capture_components(root, Vec::new())
    }

    fn capture_components(root: &Path, components: Vec<PathBuf>) -> std::io::Result<Self> {
        Self::capture_components_with_draft(root, components, Vec::new())
    }

    fn capture_components_with_draft(
        root: &Path,
        components: Vec<PathBuf>,
        draft_components: Vec<PathBuf>,
    ) -> std::io::Result<Self> {
        let mut source_keys = Vec::new();
        let mut deepseek41_index = None;
        if root.is_dir() {
            let config_path = root.join("config.json");
            let config_key = optional_metadata(&config_path)?
                .as_ref()
                .map(FileRegionKey::from_metadata);
            if config_key.is_some() {
                let config = fs::read(&config_path).map_err(|err| path_error(&config_path, err))?;
                if serde_json::from_slice(&config)
                    .is_ok_and(|config| DeepSeek41Config::recognizes(&config))
                {
                    let index = root.join("model.safetensors.index.json");
                    let key = optional_metadata(&index)?
                        .as_ref()
                        .map(FileRegionKey::from_metadata);
                    source_keys.push((index, key));
                    deepseek41_index =
                        Some(DeepSeek41ShardIndex::read(root).map_err(io::Error::other)?);
                }
            }
            source_keys.push((config_path, config_key));
        }
        let entries = Self::collect_keys(
            root,
            &components,
            &draft_components,
            deepseek41_index.as_ref(),
        )?;
        let mut hasher = Sha256::new();
        for (path, key) in &entries {
            hasher.update(path.to_string_lossy().as_bytes());
            hasher.update(key.size.to_le_bytes());
            // Hash a bounded prefix plus metadata so large checkpoints stay fast
            // while still catching in-place content or header replacements.
            let mut file = File::open(path).map_err(|err| path_error(path, err))?;
            let mut buf = vec![0u8; (key.size as usize).min(64 * 1024)];
            if !buf.is_empty() {
                file.read_exact(&mut buf).map_err(|err| path_error(path, err))?;
                hasher.update(&buf);
            }
            hasher.update(key.ino.to_le_bytes());
            hasher.update(key.ctime_sec.to_le_bytes());
            hasher.update(key.ctime_nsec.to_le_bytes());
        }
        for (path, before) in source_keys {
            let after = optional_metadata(&path)?
                .as_ref()
                .map(FileRegionKey::from_metadata);
            if before != after {
                return Err(io::Error::other(format!(
                    "Checkpoint changed while reading {}",
                    path.display()
                )));
            }
        }
        let digest = hex_encode(&hasher.finalize());
        Ok(Self {
            root: root.to_path_buf(),
            entries,
            weights_digest: digest,
            components,
            draft_components,
            deepseek41_index,
        })
    }

    /// Check whether any tracked checkpoint file changed on disk using `stat` metadata
    /// alone, avoiding file reads and SHA-256 unless metadata actually diverged.
    pub fn has_changed(&self) -> bool {
        let Ok(current) = Self::collect_keys(
            &self.root,
            &self.components,
            &self.draft_components,
            self.deepseek41_index.as_ref(),
        ) else {
            return true;
        };
        current != self.entries
    }

    fn collect_tracked_paths(
        root: &Path,
        directories: &mut HashSet<(u64, u64)>,
        deepseek41_index: Option<&DeepSeek41ShardIndex>,
    ) -> io::Result<Vec<PathBuf>> {
        let mut files = Vec::new();
        let meta = fs::metadata(root).map_err(|err| path_error(root, err))?;
        if meta.is_file() {
            let path = root.canonicalize()?;
            if vesperforge::gguf::is_gguf(&path) {
                let shards = vesperforge::gguf::shard_paths(&path)?;
                if shards.len() > 1 {
                    return Ok(shards);
                }
            }
            files.push(root.to_path_buf());
            return Ok(files);
        }
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected a checkpoint file or directory at {}", root.display()),
            ));
        }
        if let Some(index) = deepseek41_index {
            files.extend(index.checkpoint_paths(root).map_err(io::Error::other)?);
        }
        for sub in [
            "",
            "engram",
            "transformer",
            "transformer_diffusers",
            "text_encoder",
            "text_conditioner",
            "vae",
            "vae_diffusers",
            "tokenizer",
            "tokenizer-compat",
            "t5_tokenizer",
            "diffusion_models",
            "text_encoders",
            "DiffusionModels",
            "TextEncoders",
            "VAE",
            "split_files",
            "split_files/diffusion_models",
            "split_files/text_encoders",
            "split_files/vae",
            "split_files/tokenizer",
            "split_files/t5_tokenizer",
            "DiffusionModels/MOSS-Image-SFT/tokenizer",
            "diffusion_models/MOSS-Image-SFT/tokenizer",
        ] {
            if deepseek41_index.is_some() && sub == "engram" {
                continue;
            }
            let subdir = root.join(sub);
            if let Some(meta) = optional_metadata(&subdir)?
                && meta.is_dir()
                && directories.insert((meta.dev(), meta.ino()))
            {
                Self::collect_dir_paths(&subdir, &mut files, deepseek41_index.is_none())?;
            }
        }
        Ok(files)
    }

    fn collect_dir_paths(dir: &Path, out: &mut Vec<PathBuf>, include_weights: bool) -> io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name == "config.json"
                || name == "tokenizer.json"
                || name == "tokenizer_config.json"
                || name == "generation_config.json"
                || name == "chat_template.jinja"
                || name == "tiktoken.model"
                || name == "spiece.model"
                || name == "model_index.json"
                || name == "modular_model_index.json"
                || name.ends_with(".safetensors.index.json")
                || (include_weights
                    && (name.ends_with(".safetensors")
                        || name.ends_with(".gguf")
                        || name.ends_with(".pth")))
            {
                out.push(path);
            }
        }
        Ok(())
    }

    fn collect_keys(
        root: &Path,
        components: &[PathBuf],
        draft_components: &[PathBuf],
        deepseek41_index: Option<&DeepSeek41ShardIndex>,
    ) -> io::Result<Vec<(PathBuf, FileRegionKey)>> {
        let mut directories = HashSet::new();
        let mut files = Self::collect_tracked_paths(root, &mut directories, deepseek41_index)?;
        for path in components {
            let meta = fs::metadata(path).map_err(|err| path_error(path, err))?;
            if meta.is_dir() {
                if directories.insert((meta.dev(), meta.ino())) {
                    Self::collect_dir_paths(path, &mut files, true)?;
                }
            } else {
                files.push(path.clone());
            }
        }
        for path in draft_components {
            let meta = fs::metadata(path).map_err(|err| path_error(path, err))?;
            if meta.is_dir() {
                if directories.insert((meta.dev(), meta.ino())) {
                    Self::collect_dir_paths(path, &mut files, true)?;
                }
                for name in ["LICENSE", "README.md"] {
                    let candidate = path.join(name);
                    if optional_metadata(&candidate)?.is_some() {
                        files.push(candidate);
                    }
                }
            } else {
                files.push(path.clone());
            }
        }
        files.sort();
        files.dedup();
        let mut identities = HashSet::new();
        let mut entries = Vec::with_capacity(files.len());
        for path in files {
            let meta = file_metadata(&path)?;
            if identities.insert((meta.dev(), meta.ino())) {
                entries.push((path, FileRegionKey::from_metadata(&meta)));
            }
        }
        Ok(entries)
    }

}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// In-process calibration bucket key. Never persisted to SQLite in V1.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CalibrationKey {
    pub model_id: String,
    pub weights_digest: String,
    pub precision: String,
    pub convert_target: String,
}

impl CalibrationKey {
    pub fn from_spec(spec: &ModelSpec) -> Self {
        Self {
            model_id: spec.id.clone(),
            weights_digest: spec.weights_digest.clone(),
            precision: format!("{:?}", spec.precision),
            convert_target: spec.convert_target.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibrationEntry {
    pub resident_wired_bytes: u64,
    pub resident_peak_bytes: u64,
    pub load_peak_wired_bytes: u64,
    pub load_peak_bytes: u64,
    pub measured_load_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimaDitMeta {
    pub streamable: bool, pub num_layers: u32, pub hidden_size: u64, pub ffn_size: u64, pub head_dim: u64,
    pub non_streamable_bytes: u64, pub cross_kv_bytes: u64, pub rope_1024_bytes: u64,
    pub max_released_cross_kv_layer: u64, pub stream_floor_no_rope_bytes: u64,
    pub layer_streamable: Vec<u64>,
}

impl AnimaDitMeta {
    pub(crate) fn wired_for_resident_layers(&self, r: u32) -> u64 {
        let (n, r) = (self.num_layers as usize, r as usize);
        if r == 0 { return self.stream_floor_no_rope_bytes.saturating_add(self.rope_1024_bytes); }
        if r >= n || n > self.layer_streamable.len() { return u64::MAX; }
        let (layers, suffix) = (&self.layer_streamable[..n], &self.layer_streamable[r..n]);
        let prefix = layers[..r].iter().fold(0u64, |a, &b| a.saturating_add(b));
        let suffix_win = if suffix.len() == 1 { suffix[0] }
            else { suffix.windows(2).map(|w| w[0].saturating_add(w[1])).max().unwrap_or(0) };
        self.non_streamable_bytes.saturating_add(self.cross_kv_bytes).saturating_add(self.rope_1024_bytes)
            .saturating_add(prefix).saturating_add(suffix_win.max(self.max_released_cross_kv_layer))
    }
}

/// Per-component weight sizes for image models used to compute streaming envelopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageComponentProfile {
    pub text_encoder_bytes: u64,
    /// Bytes in the total that native inference can read as token rows from disk.
    pub text_encoder_embed_bytes: u64,
    /// Lower bound on the bytes native counts when deciding whether to stream layers.
    pub text_encoder_layer_bytes: u64,
    pub text_encoder_streamable: bool,
    pub transformer_bytes: u64,
    pub transformer_convrot_savings_bytes: u64,
    pub transformer_convrot_max_block_bytes: u64,
    pub transformer_streamable: bool,
    pub transformer_stream_floor_bytes: u64,
    pub transformer_stream_activation_floor_bytes: u64,
    pub transformer_lora_merge_scratch_bytes: u64,
    pub vae_bytes: u64,
    pub aux_stage_bytes: u64,
    pub vae_coresident_with_transformer: bool,
    pub explicit_lane_override: bool,
    pub explicit_wired_override: bool,
    pub explicit_peak_override: bool,
    pub explicit_lane_base: bool,
    pub anima_dit: Option<AnimaDitMeta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnimaResidentLayers { Exact(u32), ForceResident, OutOfRange { requested: u32, num_layers: u32 }, Invalid }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamingEnvOverrides {
    pub te_force_resident: bool,
    pub te_embed_force_resident: bool,
    pub dit_force_resident: bool,
    pub dit_convrot_force_bf16: bool,
    pub anima_resident_layers: Option<AnimaResidentLayers>,
}

pub(crate) fn parse_anima_resident_layers_env(val: Option<&str>, num_layers: Option<u32>) -> Option<AnimaResidentLayers> {
    let s = val.filter(|v| !v.is_empty())?;
    let parsed = (s.len() <= 6 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse::<u32>().ok()).flatten();
    Some(match (parsed, num_layers) {
        (Some(0), _) => AnimaResidentLayers::Exact(0),
        (Some(r), Some(n)) if r < n => AnimaResidentLayers::Exact(r),
        (Some(r), Some(n)) if r == n => AnimaResidentLayers::ForceResident,
        (Some(r), Some(n)) => AnimaResidentLayers::OutOfRange { requested: r, num_layers: n },
        (Some(_), None) => AnimaResidentLayers::ForceResident,
        (None, _) => AnimaResidentLayers::Invalid,
    })
}

impl StreamingEnvOverrides {
    fn from_env(family: &str, profile: &ImageComponentProfile, precision: PrecisionMode) -> Self {
        Self::from_env_with_nax(family, profile, precision, vesperforge::moss::w8a8_nax_available)
    }

    fn from_env_with_nax(
        family: &str,
        profile: &ImageComponentProfile,
        precision: PrecisionMode,
        nax_available: impl FnOnce() -> bool,
    ) -> Self {
        // Set the corresponding embed control to 0 to load the full token table.
        let (te_env, te_embed_env) = if profile.vae_coresident_with_transformer {
            (
                "VESPERFORGE_MOSS_TEXT_STREAM",
                "VESPERFORGE_MOSS_TEXT_EMBED_STREAM",
            )
        } else {
            (
                "VESPERFORGE_IMAGE_TEXT_STREAM",
                "VESPERFORGE_IMAGE_TEXT_EMBED_STREAM",
            )
        };
        let te_force_resident = std::env::var(te_env).ok().as_deref() == Some("0");
        let te_embed_force_resident = std::env::var(te_embed_env).ok().as_deref() == Some("0");
        let anima_resident_layers = (family == "anima").then(|| {
            parse_anima_resident_layers_env(
                std::env::var("VESPERFORGE_ANIMA_RESIDENT_LAYERS").ok().as_deref(),
                profile.anima_dit.as_ref().map(|m| m.num_layers),
            )
        }).flatten();
        let dit_env = match family {
            "h3-image" => Some("VESPERFORGE_H3_RESIDENT_LAYERS"),
            "krea2" => Some("VESPERFORGE_KREA2_RESIDENT_LAYERS"),
            "moss-image" => Some("VESPERFORGE_MOSS_RESIDENT_LAYERS"),
            _ => None,
        };
        let dit_force_resident = matches!(
            anima_resident_layers,
            Some(AnimaResidentLayers::ForceResident | AnimaResidentLayers::OutOfRange { .. } | AnimaResidentLayers::Invalid)
        ) || dit_env.is_some_and(|var| {
                std::env::var(var)
                    .ok()
                    .is_some_and(|v| !v.is_empty() && v != "0")
            });
        // Set either native control to 0 to disable online W8A8 conversion.
        let dit_convrot_force_bf16 = profile.transformer_convrot_savings_bytes > 0
            && (precision == PrecisionMode::Exact
                || std::env::var("VESPERFORGE_MOSS_W8A8").ok().as_deref() == Some("0")
                || std::env::var("VESPERFORGE_MOSS_BF16_FUSED").ok().as_deref() == Some("0")
                || !nax_available());
        Self {
            te_force_resident,
            te_embed_force_resident,
            dit_force_resident,
            dit_convrot_force_bf16,
            anima_resident_layers,
        }
    }
}

/// Mirror the native MOSS DiT resident budget (`native/moss_dit.cpp`).
pub(crate) fn moss_dit_resident_budget_bytes(working_set_bytes: u64) -> u64 {
    if working_set_bytes == 0 {
        return 0;
    }
    const TWO_GIB: u64 = 2 << 30;
    let pct70 = if working_set_bytes <= u64::MAX / 70 {
        (working_set_bytes * 70) / 100
    } else {
        (working_set_bytes / 100) * 70
    };
    let reserve_cap = if working_set_bytes > TWO_GIB {
        working_set_bytes - TWO_GIB
    } else {
        working_set_bytes / 2
    };
    pct70.min(reserve_cap)
}

pub(crate) fn image_streaming_resident_budget_bytes(metal_cap_bytes: u64) -> u64 {
    if metal_cap_bytes == 0 { return 0; }
    const GIB: u64 = 1 << 30;
    let (w10, w12, w16, w21) = (10 * GIB, 12 * GIB, 16 * GIB, 21 * GIB);
    let (b10, b12, b16, b21) = ((w10 / 100) * 75, (w12 / 10) * 7, 12 * GIB, (w21 / 100) * 88);
    let lerp = |x: u64, x0: u64, x1: u64, y0: u64, y1: u64, up: bool| -> u64 {
        let span = u128::from(x1 - x0);
        y0 + ((u128::from(x - x0) * u128::from(y1 - y0) + if up { span - 1 } else { 0 }) / span) as u64
    };
    if metal_cap_bytes <= w10 { (metal_cap_bytes / 100) * 75 }
    else if metal_cap_bytes <= w12 { lerp(metal_cap_bytes, w10, w12, b10, b12, false) }
    else if metal_cap_bytes <= w16 { lerp(metal_cap_bytes, w12, w16, b12, b16, false) }
    else if metal_cap_bytes < w21 { lerp(metal_cap_bytes, w16, w21, b16, b21, true) }
    else { (metal_cap_bytes / 100) * 88 }
}
pub(crate) fn anima_dit_resident_budget_bytes(working_set_bytes: u64) -> u64 {
    if working_set_bytes == 0 { return 0; }
    const GIB: u64 = 1 << 30;
    let pct = |x: u64, num: u64, den: u64| ((u128::from(x) * u128::from(num)) / u128::from(den)) as u64;
    let lerp = |x: u64, x0: u64, x1: u64, y0: u64, y1: u64| -> u64 {
        y0 + ((u128::from(x - x0) * u128::from(y1 - y0)) / u128::from(x1 - x0)) as u64
    };
    let (w10, w12, w16, w21) = (10 * GIB, 12 * GIB, 16 * GIB, 21 * GIB);
    let (b10, b12, b16, b21) = (pct(w10, 75, 100), pct(w12, 7, 10), pct(w16, 3, 4), pct(w21, 88, 100));
    if working_set_bytes <= w10 { pct(working_set_bytes, 75, 100) }
    else if working_set_bytes <= w12 { lerp(working_set_bytes, w10, w12, b10, b12) }
    else if working_set_bytes <= w16 { lerp(working_set_bytes, w12, w16, b12, b16) }
    else if working_set_bytes < w21 { lerp(working_set_bytes, w16, w21, b16, b21) }
    else { pct(working_set_bytes, 88, 100) }
}
pub(crate) fn anima_dit_activation_bytes(image_rows: u64, hidden: u64, ffn_size: u64) -> u64 {
    image_rows.saturating_mul(hidden.saturating_mul(20).saturating_add(ffn_size.saturating_mul(6))).saturating_add(512 << 20)
}
pub(crate) fn anima_dit_rope_bytes(image_rows: u64, head_dim: u64) -> u64 {
    image_rows.saturating_mul((head_dim / 6).saturating_mul(2)).saturating_mul(8)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StagedImageStages { pub non_dit: Memory, pub aux: Memory, pub dit: Memory }

pub(crate) fn staged_image_stages_with_overrides(
    profile: &ImageComponentProfile,
    budget: &DualGateBudget,
    native_working_set_bytes: Option<u64>,
    overrides: StreamingEnvOverrides,
) -> StagedImageStages {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let disable_streaming = native_working_set_bytes == Some(0);
    let effective_ws = match native_working_set_bytes {
        Some(hw_ws) if hw_ws > 0 => hw_ws.max(budget.metal_cap_bytes),
        Some(_) => 0,
        None => budget.metal_cap_bytes,
    };
    let stream_budget = image_streaming_resident_budget_bytes(effective_ws);
    let te_budget = if profile.vae_coresident_with_transformer { (effective_ws / 100) * 88 } else { stream_budget };
    let (mut non_dit, mut aux, mut dit_stage) = (Memory::default(), Memory::default(), Memory::default());

    let te = if disable_streaming || overrides.te_embed_force_resident { profile.text_encoder_bytes }
        else { profile.text_encoder_bytes.saturating_sub(profile.text_encoder_embed_bytes) };
    if te > 0 {
        let te_floor = te.min((te / 8).saturating_add(GIB));
        let te_wired = if profile.text_encoder_streamable && !disable_streaming && !overrides.te_force_resident
            && profile.text_encoder_layer_bytes.saturating_add(GIB) > te_budget { te_floor } else { te };
        non_dit = non_dit.max(Memory { wired: te_wired, peak: te_wired.saturating_add((te_wired / 4).clamp(64 * MIB, GIB)) });
    }
    if profile.vae_coresident_with_transformer {
        let convrot = !disable_streaming && !overrides.dit_convrot_force_bf16 && profile.transformer_convrot_savings_bytes > 0;
        let dit_stream = !convrot && profile.transformer_streamable && !disable_streaming && !overrides.dit_force_resident;
        let eff = if convrot { profile.transformer_bytes.saturating_sub(profile.transformer_convrot_savings_bytes) }
            else if dit_stream {
                let d = profile.transformer_bytes;
                let floor = if profile.transformer_stream_floor_bytes > 0 { profile.transformer_stream_floor_bytes.min(d) }
                    else { d.min((d / 5).saturating_add(1536 * MIB)) };
                d.min(moss_dit_resident_budget_bytes(effective_ws).max(floor))
            } else { profile.transformer_bytes };
        let s2_wired = eff.saturating_add(profile.vae_bytes);
        if s2_wired > 0 {
            let scratch = if convrot { profile.transformer_convrot_max_block_bytes.saturating_mul(4) } else { 0 };
            dit_stage = Memory { wired: s2_wired, peak: s2_wired.saturating_add((s2_wired / 4).clamp(64 * MIB, 2 * GIB).max(scratch)) };
        }
    } else if profile.transformer_streamable {
        if profile.transformer_bytes > 0 {
            let dit = profile.transformer_bytes;
            let dit_wired = match overrides.anima_resident_layers {
                Some(AnimaResidentLayers::Exact(r)) => profile.anima_dit.as_ref().map(|m| m.wired_for_resident_layers(r).min(dit))
                    .unwrap_or_else(|| if r == 0 && profile.transformer_stream_floor_bytes > 0 { profile.transformer_stream_floor_bytes.min(dit) } else { dit }),
                Some(AnimaResidentLayers::ForceResident | AnimaResidentLayers::OutOfRange { .. } | AnimaResidentLayers::Invalid) => dit,
                None if disable_streaming || overrides.dit_force_resident => dit,
                None => {
                    let dit_floor = if profile.transformer_stream_floor_bytes > 0 { profile.transformer_stream_floor_bytes.min(dit) }
                        else { dit.min((dit / 5).saturating_add(1536 * MIB)) };
                    let cap = if profile.anima_dit.is_some() { anima_dit_resident_budget_bytes(effective_ws) } else { stream_budget };
                    dit.min(cap.max(dit_floor))
                }
            };
            let dit_margin = (dit_wired / 4).clamp(64 * MIB, 2 * GIB).max(profile.transformer_stream_activation_floor_bytes);
            dit_stage = Memory { wired: dit_wired, peak: dit_wired.saturating_add(dit_margin) };
        }
    } else if profile.transformer_bytes > 0 {
        let d = profile.transformer_bytes;
        dit_stage = Memory { wired: d, peak: d.saturating_add((d / 3).max(64 * MIB)) };
    }
    if !profile.vae_coresident_with_transformer && profile.vae_bytes > 0 {
        let s = profile.vae_bytes;
        non_dit = non_dit.max(Memory { wired: s, peak: s.saturating_add((s / 3).max(64 * MIB)) });
    }
    if profile.aux_stage_bytes > 0 {
        let s = profile.aux_stage_bytes;
        aux = Memory { wired: s, peak: s.saturating_add((s / 3).max(64 * MIB)) };
    }
    StagedImageStages { non_dit, aux, dit: dit_stage }
}

pub(crate) fn staged_image_streaming_memory_with_overrides(
    profile: &ImageComponentProfile,
    budget: &DualGateBudget,
    native_working_set_bytes: Option<u64>,
    overrides: StreamingEnvOverrides,
) -> Memory {
    let stages = staged_image_stages_with_overrides(profile, budget, native_working_set_bytes, overrides);
    let combined = stages.non_dit.max(stages.aux).max(stages.dit);
    let wired = combined.wired.max(64 << 20);
    Memory { wired, peak: combined.peak.max(wired) }
}

/// Immutable specification of a registered model in the server catalog.
#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub id: String,
    pub kind: ModelKind,
    pub family: String,
    pub path: PathBuf,
    pub max_position_embeddings: u64,
    pub weights_digest: String,
    pub disk_fingerprint: Option<DiskFingerprint>,
    pub precision: PrecisionMode,
    pub convert_target: String,
    pub quant_cache_dir: Option<PathBuf>,
    pub residency_mode: ResidencyMode,
    pub preload: bool,
    pub pinned: bool,
    pub idle_ttl_ms: u64,
    pub switch_aging_ms: u64,
    pub queue_wait_timeout_ms: u64,
    pub load_timeout_ms: u64,
    pub min_residency_override_ms: Option<u64>,
    pub estimate_available: bool,
    pub full_wired_bytes: u64,
    pub full_peak_bytes: u64,
    pub min_wired_bytes: u64,
    pub min_peak_bytes: u64,
    pub load_peak_wired_bytes: u64,
    pub load_peak_bytes: u64,
    pub l1_reclaimable_bytes: u64,
    pub lane_base_bytes: u64,
    pub lane_bytes_per_token: u64,
    pub lane_reserve_tokens: u64,
    pub default_for: Vec<String>,
    pub image_profile: Option<ImageComponentProfile>,
}

impl ModelSpec {
    pub fn full_memory(&self) -> Memory {
        Memory {
            wired: self.full_wired_bytes,
            peak: self.full_peak_bytes,
        }
    }

    pub fn min_memory(&self) -> Memory {
        Memory {
            wired: self.min_wired_bytes,
            peak: self.min_peak_bytes,
        }
    }

    pub fn load_peak_memory(&self) -> Memory {
        Memory {
            wired: self.load_peak_wired_bytes,
            peak: self.load_peak_bytes,
        }
    }

    /// Static preload memory envelope `(wired, peak)` checked at startup.
    pub fn static_preload_memory(&self) -> (u64, u64) {
        let resident = if self.l1_reclaimable_bytes > 0 {
            self.min_memory()
        } else {
            self.full_memory()
        };
        (
            self.load_peak_wired_bytes.max(resident.wired),
            self.load_peak_bytes.max(resident.peak),
        )
    }

    /// Resolve `ResidencyMode::Auto` for image models against the configured budget.
    pub fn effective_residency_mode(&self, budget: &DualGateBudget) -> ResidencyMode {
        if self.kind != ModelKind::Image {
            return ResidencyMode::ResidentDit;
        }
        match self.residency_mode {
            ResidencyMode::ResidentDit => ResidencyMode::ResidentDit,
            ResidencyMode::StagedStreaming => ResidencyMode::StagedStreaming,
            ResidencyMode::Auto => {
                if self.pinned {
                    return ResidencyMode::ResidentDit;
                }
                let abundant_policy =
                    budget.policy_cap_bytes >= self.full_peak_bytes.saturating_mul(2);
                let abundant_metal =
                    budget.metal_cap_bytes >= self.full_wired_bytes.saturating_mul(2);
                if abundant_policy && abundant_metal {
                    ResidencyMode::ResidentDit
                } else {
                    ResidencyMode::StagedStreaming
                }
            }
        }
    }

    /// Lane memory to charge for a request that asks for `requested`. An upscale lane depends on
    /// the checkpoint alone. A job prepares its later stages before their checkpoints refresh, so
    /// this spec replaces the memory such a stage asks for.
    pub(crate) fn request_lane_memory(&self, requested: Memory) -> Memory {
        match self.kind {
            ModelKind::Upscale => self.image_lane_memory(ResidencyMode::ResidentDit),
            ModelKind::Image | ModelKind::Text => requested,
        }
    }

    /// Per-request GPU working memory beyond persistent model weights.
    pub fn image_lane_memory(&self, effective: ResidencyMode) -> Memory {
        match self.kind {
            ModelKind::Image if effective == ResidencyMode::StagedStreaming => Memory {
                wired: self.full_wired_bytes,
                peak: self
                    .full_peak_bytes
                    .max(self.full_wired_bytes)
                    .max(self.lane_base_bytes),
            },
            ModelKind::Image => Memory {
                wired: self.lane_base_bytes,
                peak: self
                    .lane_base_bytes
                    .max(self.full_peak_bytes.saturating_sub(self.full_wired_bytes)),
            },
            ModelKind::Upscale => Memory {
                wired: self.lane_base_bytes,
                peak: self.lane_base_bytes.saturating_mul(2),
            },
            ModelKind::Text => Memory {
                wired: self.lane_base_bytes,
                peak: self.lane_base_bytes,
            },
        }
    }

    /// Per-request GPU working memory beyond persistent model weights,
    /// accounting for streaming budgets in `StagedStreaming` residency.
    pub fn image_lane_memory_for_budget(
        &self,
        effective: ResidencyMode,
        budget: Option<&DualGateBudget>,
    ) -> Memory {
        self.image_lane_memory_for_budget_with_working_set(effective, budget, None)
    }

    /// Like [`Self::image_lane_memory_for_budget`], using the host's native Metal working set
    /// when known (`Some(0)` disables streaming reduction to stay fail-closed).
    pub fn image_lane_memory_for_budget_with_working_set(
        &self,
        effective: ResidencyMode,
        budget: Option<&DualGateBudget>,
        native_working_set_bytes: Option<u64>,
    ) -> Memory {
        self.image_lane_memory_for_budget_with_working_set_and_precision(
            effective, budget, native_working_set_bytes, self.precision,
        )
    }

    /// Compute the staged image envelope for the precision used by this request.
    pub fn image_lane_memory_for_budget_with_working_set_and_precision(
        &self,
        effective: ResidencyMode,
        budget: Option<&DualGateBudget>,
        native_working_set_bytes: Option<u64>,
        precision: PrecisionMode,
    ) -> Memory {
        if self.kind == ModelKind::Image
            && effective == ResidencyMode::StagedStreaming
            && let Some(profile) = &self.image_profile
            && !profile.explicit_lane_override
            && let Some(budget) = budget
        {
            let mut mem = staged_image_streaming_memory_with_overrides(
                profile,
                budget,
                native_working_set_bytes,
                StreamingEnvOverrides::from_env(&self.family, profile, precision),
            );
            if profile.explicit_lane_base {
                mem.peak = mem.peak.max(self.lane_base_bytes);
            }
            return mem;
        }
        self.image_lane_memory(effective)
    }

    pub(crate) fn staged_image_stages(&self, budget: &DualGateBudget, native_ws: Option<u64>) -> StagedImageStages {
        if let Some(profile) = &self.image_profile {
            let overrides = StreamingEnvOverrides::from_env(&self.family, profile, self.precision);
            return staged_image_stages_with_overrides(profile, budget, native_ws, overrides);
        }
        StagedImageStages { non_dit: self.image_lane_memory(ResidencyMode::StagedStreaming), aux: Memory::default(), dit: Memory::default() }
    }

    pub fn from_config_entry(
        id: &str,
        entry: &ModelEntryConfig,
        config: &Config,
    ) -> Result<Self> {
        let path = entry
            .path
            .clone()
            .or_else(|| entry.transformer.clone())
            .ok_or_else(|| Fault::new("invalid_config", format!("Model `{id}` requires a path")))?;
        Self::inspect_config_entry(id, entry, config, path)
    }

    fn inspect_config_entry(
        id: &str,
        entry: &ModelEntryConfig,
        config: &Config,
        path: PathBuf,
    ) -> Result<Self> {
        let (kind, family) = infer_kind_and_family(&path, entry);
        if entry.draft_model.is_some() && kind != ModelKind::Text {
            return Err(Fault::new(
                "invalid_config",
                format!("Model `{id}` supports draft_model only for text models"),
            ));
        }
        let staged = StagedImagePaths::resolve(&family, &path, entry)
            .map_err(|err| Fault::new("invalid_config", format!("Model `{id}`: {err}")))?;
        if staged.is_some() && entry.residency_mode == ResidencyModeConfig::ResidentDit {
            return Err(Fault::new("invalid_config", format!("Model `{id}` requires staged residency")));
        }
        let inspect_error = |err| {
            Fault::new("invalid_config", format!("Cannot inspect model `{id}`: {err}"))
        };
        let disk_fingerprint = if let Some(paths) = &staged {
            Some(
                DiskFingerprint::capture_components(&path, paths.components())
                    .map_err(inspect_error)?,
            )
        } else if optional_metadata(&path).map_err(inspect_error)?.is_some() {
            let mut components = Vec::new();
            if kind == ModelKind::Image {
                let cfg = entry.to_image_model_config(id)?;
                for (component, explicit) in [
                    (cfg.transformer, &entry.transformer),
                    (cfg.text_encoder, &entry.text_encoder),
                    (cfg.vae, &entry.vae),
                    (cfg.tokenizer, &entry.tokenizer),
                ] {
                    if explicit.is_some()
                        || optional_metadata(&component).map_err(inspect_error)?.is_some()
                    {
                        components.push(component);
                    }
                }
            }
            let mut draft_components = Vec::new();
            if kind == ModelKind::Text
                && let Some(draft_dir) = &entry.draft_model
            {
                draft_components.push(draft_dir.clone());
            }
            Some(
                DiskFingerprint::capture_components_with_draft(&path, components, draft_components)
                    .map_err(inspect_error)?,
            )
        } else if cfg!(test) {
            // Synthetic backends can register a checkpoint path without disk files.
            None
        } else {
            return Err(inspect_error(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Checkpoint path does not exist: {}", path.display()),
            )));
        };
        let weights_digest = disk_fingerprint
            .as_ref()
            .map(|fp| fp.weights_digest.clone())
            .unwrap_or_else(|| format!("synthetic-{id}"));
        let HeaderEstimate {
            max_position_embeddings: max_pos,
            wired_bytes: mut est_wired,
            peak_bytes: mut est_peak,
            lane_base_bytes: est_lane_base,
            lane_bytes_per_token: est_lane_per_tok,
            l1_reclaimable_bytes: l1_reclaimable,
            image_profile,
        } = inspect_header_estimates(&path, kind, entry, staged.as_ref(), disk_fingerprint.as_ref())
            .map_err(inspect_error)?;
        let mut draft_lane_base = 0u64;
        if kind == ModelKind::Text
            && let Some(draft_dir) = &entry.draft_model
            && disk_fingerprint.is_some()
        {
            let (_, target) = vesperforge::text::TextModel::probe_dflash2_target(&path)
                .map_err(|err| Fault::new("invalid_config", format!("Model `{id}`: {err}")))?;
            let manifest = vesperforge::dflash2::load_and_validate_manifest(draft_dir, false)
                .map_err(|err| Fault::new("invalid_config", format!("Model `{id}`: {err}")))?;
            vesperforge::dflash2::check_target_compatibility(&manifest.config, &target)
                .map_err(|err| Fault::new("invalid_config", format!("Model `{id}`: {err}")))?;
            let quant = entry.draft_quant.unwrap_or(vesperforge::dflash2::DraftQuant::Q4);
            let draft_budget = vesperforge::dflash2::estimate_memory_budget(&manifest.config, quant)
                .map_err(|err| Fault::new("invalid_config", format!("Model `{id}`: {err}")))?;
            est_wired = est_wired.saturating_add(draft_budget.weights_bytes);
            est_peak = est_peak.saturating_add(draft_budget.weights_bytes);
            draft_lane_base = draft_budget
                .ring_kv_bytes_per_stream
                .saturating_add(draft_budget.tap_buf_bytes);
        }
        let full_wired = est_wired;
        let full_peak = est_peak.max(full_wired);
        let min_wired = full_wired.saturating_sub(l1_reclaimable);
        let min_peak = full_peak.saturating_sub(l1_reclaimable);
        let load_staging = if kind == ModelKind::Text {
            (full_wired / 16).min(2 << 30)
        } else {
            0
        };
        Ok(Self {
            id: id.to_owned(),
            kind,
            family,
            path,
            max_position_embeddings: max_pos,
            weights_digest,
            disk_fingerprint,
            precision: entry.precision,
            convert_target: entry.convert_target.clone().unwrap_or_else(|| "auto".into()),
            quant_cache_dir: entry.quant_cache_dir.clone(),
            residency_mode: if staged.is_some() {
                ResidencyMode::StagedStreaming
            } else {
                entry.residency_mode.into()
            },
            preload: entry.preload.unwrap_or(config.defaults.preload),
            pinned: entry.pin.unwrap_or(config.defaults.pin),
            idle_ttl_ms: entry
                .idle_ttl_seconds
                .unwrap_or(config.defaults.idle_ttl_seconds)
                .saturating_mul(1000),
            switch_aging_ms: entry
                .switch_aging_ms
                .unwrap_or(config.defaults.switch_aging_ms),
            queue_wait_timeout_ms: entry
                .queue_wait_timeout_ms
                .unwrap_or(config.defaults.queue_wait_timeout_ms),
            load_timeout_ms: entry
                .load_timeout_ms
                .unwrap_or(config.defaults.load_timeout_ms),
            min_residency_override_ms: entry
                .min_residency_ms
                .or(config.defaults.min_residency_ms),
            estimate_available: true,
            full_wired_bytes: full_wired,
            full_peak_bytes: full_peak,
            min_wired_bytes: min_wired,
            min_peak_bytes: min_peak,
            load_peak_wired_bytes: full_wired.saturating_add(load_staging),
            load_peak_bytes: full_peak.saturating_add(load_staging),
            l1_reclaimable_bytes: l1_reclaimable,
            lane_base_bytes: entry
                .lane_base_bytes
                .unwrap_or(est_lane_base)
                .saturating_add(draft_lane_base),
            lane_bytes_per_token: entry.lane_bytes_per_token.unwrap_or(est_lane_per_tok),
            lane_reserve_tokens: entry.lane_reserve_tokens.unwrap_or(4096),
            default_for: entry.default_for.clone(),
            image_profile,
        })
    }
}

pub enum StagedImagePaths {
    Anima(AnimaPaths),
    Krea2(Krea2Paths),
    H3(H3CheckpointPaths),
}

impl StagedImagePaths {
    pub fn resolve(family: &str, path: &Path, entry: &ModelEntryConfig) -> std::result::Result<Option<Self>, String> {
        let transformer = entry.transformer.as_deref();
        let text_encoder = entry.text_encoder.as_deref();
        let vae = entry.vae.as_deref();
        let tokenizer = entry.tokenizer.as_deref();
        match family {
            "anima" => resolve_anima_paths(
                path, transformer, text_encoder, vae, tokenizer, entry.t5_tokenizer.as_deref(),
            ).map(Self::Anima).map(Some),
            "krea2" => resolve_krea2_paths(path, transformer, text_encoder, vae, tokenizer, None)
                .map(Self::Krea2).map(Some),
            "h3-image" => resolve_h3_paths(
                path, entry.transformer.clone(), entry.text_encoder.clone(),
                entry.vae.clone(), entry.tokenizer.clone(),
            ).map(Self::H3).map(Some),
            _ => Ok(None),
        }
    }

    fn weight_components(&self) -> Vec<&Path> {
        match self {
            Self::Anima(p) => [&p.text_encoder, &p.transformer, &p.vae]
                .into_iter().map(PathBuf::as_path)
                .chain(p.text_conditioner.as_deref()).collect(),
            Self::Krea2(p) => vec![&p.text_encoder, &p.transformer, &p.vae],
            Self::H3(p) => vec![&p.text_encoder, &p.transformer, &p.vae],
        }
    }

    fn components(&self) -> Vec<PathBuf> {
        let mut paths: Vec<_> = self.weight_components().into_iter().map(Path::to_path_buf).collect();
        match self {
            Self::Anima(p) => paths.extend([p.qwen_tokenizer.clone(), p.t5_tokenizer.clone()]),
            Self::Krea2(p) => paths.push(p.tokenizer.clone()),
            Self::H3(p) => paths.push(p.tokenizer.clone()),
        }
        paths
    }
}

fn infer_kind_and_family(path: &Path, entry: &ModelEntryConfig) -> (ModelKind, String) {
    if matches!(entry.kind, ModelKindConfig::Auto | ModelKindConfig::Image)
        && let Ok(image) = detect_image_checkpoint_with_components(
            path, entry.transformer.as_deref(), entry.text_encoder.as_deref(), entry.vae.as_deref(),
        )
    {
        let family = match image {
            ImageModelKind::MinimaxH3Image => "h3-image",
            other => other.as_str(),
        };
        return (ModelKind::Image, family.into());
    }
    match entry.kind {
        ModelKindConfig::Text => (ModelKind::Text, "text".into()),
        ModelKindConfig::Image => (ModelKind::Image, "image".into()),
        ModelKindConfig::Upscale => (ModelKind::Upscale, "upscale".into()),
        ModelKindConfig::MossImage => (ModelKind::Image, "moss-image".into()),
        ModelKindConfig::Anima => (ModelKind::Image, "anima".into()),
        ModelKindConfig::Krea2 => (ModelKind::Image, "krea2".into()),
        ModelKindConfig::H3Image => (ModelKind::Image, "h3-image".into()),
        ModelKindConfig::Auto => {
            if path.is_file()
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| {
                        e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("pth")
                    })
            {
                (ModelKind::Upscale, "upscale".into())
            } else if entry.transformer.is_some()
                || entry.vae.is_some()
                || entry.text_encoder.is_some()
                || (path.join("transformer").is_dir() && path.join("vae").is_dir())
            {
                (ModelKind::Image, "moss-image".into())
            } else {
                let family = fs::read(path.join("config.json"))
                    .ok()
                    .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
                    .and_then(|val| {
                        val["model_type"]
                            .as_str()
                            .or_else(|| val["text_config"]["model_type"].as_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "text".into());
                (ModelKind::Text, family)
            }
        }
    }
}

struct HeaderEstimate {
    max_position_embeddings: u64,
    wired_bytes: u64,
    peak_bytes: u64,
    lane_base_bytes: u64,
    lane_bytes_per_token: u64,
    l1_reclaimable_bytes: u64,
    image_profile: Option<ImageComponentProfile>,
}

fn inspect_header_estimates(
    path: &Path,
    kind: ModelKind,
    entry: &ModelEntryConfig,
    staged: Option<&StagedImagePaths>,
    fingerprint: Option<&DiskFingerprint>,
) -> io::Result<HeaderEstimate> {
    let explicit_wired_override = entry.lane_wired_bytes.is_some();
    let explicit_peak_override = entry.lane_peak_bytes.is_some();
    let explicit_lane_override = explicit_wired_override || explicit_peak_override;
    let explicit_lane_base = entry.lane_base_bytes.is_some();
    if let Some(paths) = staged {
        let (
            text_encoder_path, text_encoder_filter, text_encoder_disk_bytes, transformer_bytes,
            vae_bytes, aux_stage_bytes, transformer_streamable, transformer_stream_floor_bytes,
            transformer_stream_activation_floor_bytes, transformer_lora_merge_scratch_bytes,
            anima_dit,
        ) = match paths {
            StagedImagePaths::H3(p) => (
                p.text_encoder.as_path(),
                Some(TextEncoderFilter::Qwen3 { keep_layers: 50, keep_final_norm: false }),
                directory_weight_bytes(&p.text_encoder)?, directory_weight_bytes(&p.transformer)?,
                directory_weight_bytes(&p.vae)?, 0, true, 0, 0, 0, None,
            ),
            StagedImagePaths::Krea2(p) => (
                p.text_encoder.as_path(),
                Some(TextEncoderFilter::Qwen3 { keep_layers: 35, keep_final_norm: false }),
                directory_weight_bytes(&p.text_encoder)?, directory_weight_bytes(&p.transformer)?,
                directory_weight_bytes(&p.vae)?, 0, true, 0, 0, 0, None,
            ),
            StagedImagePaths::Anima(p) => {
                let scan = inspect_anima_transformer(&p.transformer)?.unwrap_or_default();
                let mut dit_disk = anima_transformer_disk_bytes(&p.transformer)?;
                let aux = match &p.text_conditioner {
                    Some(c) => directory_weight_bytes(c)?.saturating_add(inspect_anima_conditioner_scale_overhead(c)?),
                    None => {
                        if scan.embedded_adapter_bytes > 0 { dit_disk = dit_disk.saturating_sub(scan.embedded_adapter_disk_bytes); }
                        scan.embedded_adapter_bytes
                    }
                };
                let dit_bytes = dit_disk.saturating_add(scan.resident_scale_overhead_bytes).max(scan.full_resident_bytes);
                (
                    p.text_encoder.as_path(), None, directory_weight_bytes(&p.text_encoder)?, dit_bytes,
                    directory_weight_bytes(&p.vae)?, aux, scan.streamable,
                    if scan.streamable { scan.stream_floor_bytes.min(dit_bytes) } else { 0 },
                    if scan.streamable { scan.activation_floor_bytes } else { 0 },
                    scan.max_lora_merge_scratch_bytes, scan.anima_dit,
                )
            }
        };
        let weights = text_encoder_disk_bytes
            .max(transformer_bytes)
            .max(vae_bytes)
            .max(aux_stage_bytes);
        let disk_bytes = text_encoder_disk_bytes
            .saturating_add(transformer_bytes)
            .saturating_add(vae_bytes)
            .saturating_add(aux_stage_bytes);
        let wired = entry.lane_wired_bytes.unwrap_or(weights.max(64 << 20));
        let margin = (wired / 3).max(64 << 20);
        let peak = entry.lane_peak_bytes.unwrap_or_else(|| wired.saturating_add(margin));
        let (
            text_encoder_bytes,
            text_encoder_embed_bytes,
            text_encoder_layer_bytes,
            text_encoder_streamable,
        ) = match text_encoder_filter {
            Some(filter) => match inspect_text_encoder_weights(text_encoder_path, filter)? {
                Some(scan) => (
                    scan.kept,
                    scan.streamable_embed_bytes,
                    scan.layer_bytes,
                    true,
                ),
                None => (text_encoder_disk_bytes, 0, 0, false),
            },
            None => (
                text_encoder_disk_bytes,
                inspect_anima_streamable_embed_bytes(text_encoder_path)?
                    .min(text_encoder_disk_bytes),
                0,
                false,
            ),
        };
        let image_profile = (disk_bytes > 0).then_some(ImageComponentProfile {
            text_encoder_bytes,
            text_encoder_embed_bytes,
            text_encoder_layer_bytes,
            text_encoder_streamable,
            transformer_bytes,
            transformer_convrot_savings_bytes: 0,
            transformer_convrot_max_block_bytes: 0,
            transformer_streamable,
            transformer_stream_floor_bytes,
            transformer_stream_activation_floor_bytes,
            transformer_lora_merge_scratch_bytes,
            vae_bytes,
            aux_stage_bytes,
            vae_coresident_with_transformer: false,
            explicit_lane_override,
            explicit_wired_override,
            explicit_peak_override,
            explicit_lane_base,
            anima_dit,
        });
        return Ok(HeaderEstimate {
            max_position_embeddings: 0,
            wired_bytes: wired,
            peak_bytes: peak,
            lane_base_bytes: 0,
            lane_bytes_per_token: 0,
            l1_reclaimable_bytes: 0,
            image_profile,
        });
    }
    Ok(match kind {
        ModelKind::Image => {
            let paths = vesperforge::image_manifest::resolve_moss_weight_paths(
                path,
                entry.transformer.clone(),
                entry.text_encoder.clone(),
                entry.vae.clone(),
            );
            let transformer_disk_bytes = directory_weight_bytes(&paths.transformer)?;
            let scan = if transformer_disk_bytes > 0 {
                inspect_moss_transformer(&paths.transformer)?.unwrap_or_default()
            } else {
                MossTransformerScan::default()
            };
            let transformer_bytes =
                transformer_disk_bytes.saturating_add(scan.resident_scale_overhead_bytes);
            let vae_bytes = directory_weight_bytes(&paths.vae)?;
            let disk_bytes = transformer_bytes.saturating_add(vae_bytes);
            let text_enc_bytes = directory_weight_bytes(&paths.text_encoder)?;
            let wired = entry.lane_wired_bytes.unwrap_or_else(|| {
                if disk_bytes > 0 {
                    disk_bytes.max(64 << 20)
                } else {
                    24 << 30
                }
            });
            let margin = (wired / 3).max(64 << 20);
            let peak = entry.lane_peak_bytes.unwrap_or_else(|| {
                if disk_bytes > 0 {
                    wired
                        .saturating_add(text_enc_bytes)
                        .saturating_add(margin)
                } else {
                    (33 << 30).max(wired.saturating_add(text_enc_bytes).saturating_add(margin))
                }
            });
            let lane_base = peak
                .saturating_sub(wired)
                .max(text_enc_bytes)
                .max((64 << 20).min(wired));
            let (
                text_encoder_bytes,
                text_encoder_embed_bytes,
                text_encoder_layer_bytes,
                text_encoder_streamable,
            ) = if disk_bytes > 0 {
                match inspect_text_encoder_weights(&paths.text_encoder, TextEncoderFilter::Moss)? {
                    Some(scan) => (
                        scan.kept,
                        scan.streamable_embed_bytes,
                        scan.layer_bytes,
                        true,
                    ),
                    None => (text_enc_bytes, 0, 0, false),
                }
            } else {
                (0, 0, 0, false)
            };
            let image_profile = (disk_bytes > 0).then_some(ImageComponentProfile {
                text_encoder_bytes,
                text_encoder_embed_bytes,
                text_encoder_layer_bytes,
                text_encoder_streamable,
                transformer_bytes,
                transformer_convrot_savings_bytes: scan.convrot_savings_bytes.min(transformer_bytes),
                transformer_convrot_max_block_bytes: scan.convrot_max_block_bytes,
                transformer_streamable: scan.streamable,
                transformer_stream_floor_bytes: scan.stream_floor_bytes.min(transformer_bytes),
                transformer_stream_activation_floor_bytes: 0,
                transformer_lora_merge_scratch_bytes: 0,
                vae_bytes,
                aux_stage_bytes: 0,
                vae_coresident_with_transformer: true,
                explicit_lane_override,
                explicit_wired_override,
                explicit_peak_override,
                explicit_lane_base,
                anima_dit: None,
            });
            HeaderEstimate {
                max_position_embeddings: 0,
                wired_bytes: wired,
                peak_bytes: peak,
                lane_base_bytes: lane_base,
                lane_bytes_per_token: 0,
                l1_reclaimable_bytes: 0,
                image_profile,
            }
        }
        ModelKind::Upscale => {
            let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(64 << 20);
            let wired = entry.lane_wired_bytes.unwrap_or_else(|| bytes.max(64 << 20));
            let peak = entry
                .lane_peak_bytes
                .unwrap_or_else(|| wired.saturating_mul(2));
            let lane_base = (256 << 20).min(wired);
            HeaderEstimate {
                max_position_embeddings: 0,
                wired_bytes: wired,
                peak_bytes: peak,
                lane_base_bytes: lane_base,
                lane_bytes_per_token: 0,
                l1_reclaimable_bytes: 0,
                image_profile: None,
            }
        }
        ModelKind::Text => {
            let mut max_pos = 131_072_u64;
            let mut lane_base = 64_u64 << 20;
            let mut lane_per_token = 256_u64 << 10;
            let raw = if vesperforge::gguf::is_gguf(path) {
                vesperforge::gguf::Checkpoint::open(path).ok()
                    .and_then(|checkpoint| checkpoint.config().ok())
                    .filter(|raw| {
                        matches!(
                            raw["model_type"].as_str(),
                            Some("qwen3_5" | "qwen4_moe" | "qwen4_exp" | "glm5_next")
                        )
                    })
            } else {
                fs::read(path.join("config.json")).ok()
                    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            };
            if let Some(val) = raw {
                let tc = val.get("text_config").unwrap_or(&val);
                if let Some(pos) = tc["max_position_embeddings"]
                    .as_u64()
                    .or_else(|| val["max_position_embeddings"].as_u64())
                    .filter(|&n| n > 0)
                {
                    max_pos = pos;
                }
                let layers = tc["num_hidden_layers"].as_u64().unwrap_or(32);
                let kv_heads = tc["num_key_value_heads"]
                    .as_u64()
                    .or_else(|| tc["num_attention_heads"].as_u64())
                    .unwrap_or(8);
                let head_dim = tc["head_dim"].as_u64().unwrap_or_else(|| {
                    let hidden = tc["hidden_size"].as_u64().unwrap_or(4096);
                    let heads = tc["num_attention_heads"].as_u64().unwrap_or(32).max(1);
                    hidden / heads
                });
                // Two KV tensors * 2 bytes (bf16) * layers * kv_heads * head_dim.
                let derived = layers
                    .saturating_mul(kv_heads)
                    .saturating_mul(head_dim)
                    .saturating_mul(4);
                if derived > 0 {
                    lane_per_token = derived;
                }
                lane_base = (layers.saturating_mul(1 << 20)).max(16 << 20);
                if let Some((base, per_token)) =
                    vesperforge::load_policy::text_lane_memory(&val, entry.draft_model.is_none())
                {
                    lane_base = base;
                    lane_per_token = per_token;
                }
            }
            let weight_bytes = if let Some(fp) = fingerprint.filter(|fp| fp.deepseek41_index.is_some()) {
                fp.entries
                    .iter()
                    .filter(|(path, _)| path.extension().is_some_and(|ext| ext == "safetensors"))
                    .fold(0u64, |total, (_, key)| total.saturating_add(key.size))
            } else {
                directory_weight_bytes(path)?
            };
            let total_bytes = weight_bytes.max(64 << 20);
            HeaderEstimate {
                max_position_embeddings: max_pos,
                wired_bytes: total_bytes,
                peak_bytes: total_bytes,
                lane_base_bytes: lane_base,
                lane_bytes_per_token: lane_per_token,
                l1_reclaimable_bytes: 0,
                image_profile: None,
            }
        }
    })
}

fn path_error(path: &Path, err: io::Error) -> io::Error {
    io::Error::new(err.kind(), format!("{}: {err}", path.display()))
}

fn optional_metadata(path: &Path) -> io::Result<Option<fs::Metadata>> {
    match fs::metadata(path) {
        Ok(meta) => Ok(Some(meta)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => match fs::symlink_metadata(path) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(path_error(path, err)),
            Ok(_) => Err(path_error(path, err)),
        },
        Err(err) => Err(path_error(path, err)),
    }
}

fn file_metadata(path: &Path) -> io::Result<fs::Metadata> {
    let meta = fs::metadata(path).map_err(|err| path_error(path, err))?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Expected a file at {}", path.display()),
        ));
    }
    Ok(meta)
}

fn directory_weight_bytes(path: &Path) -> io::Result<u64> {
    let Some(meta) = optional_metadata(path)? else {
        return Ok(0);
    };
    if meta.is_file() {
        return Ok(meta.len());
    }
    let mut sum = 0u64;
    for entry in fs::read_dir(path).map_err(|err| path_error(path, err))? {
        let path = entry?.path();
        if matches!(
            path.extension().and_then(|ext| ext.to_str()),
            Some("safetensors" | "gguf")
        ) {
            sum = sum.saturating_add(file_metadata(&path)?.len());
        }
    }
    Ok(sum)
}

#[derive(Clone, Copy)]
enum TextEncoderFilter {
    Moss,
    Anima,
    Qwen3 {
        keep_layers: u32,
        keep_final_norm: bool,
    },
}

fn should_keep_text_encoder_tensor(name: &str, filter: TextEncoderFilter) -> bool {
    match filter {
        TextEncoderFilter::Moss => name.starts_with("model.language_model."),
        TextEncoderFilter::Anima => true,
        TextEncoderFilter::Qwen3 {
            keep_layers,
            keep_final_norm,
        } => {
            let Some((_, tail)) = qwen3_language_tensor(name) else {
                return false;
            };
            if is_qwen3_embed_tensor(tail) {
                return true;
            }
            if tail == "norm.weight" || tail.starts_with("norm.") {
                return keep_final_norm && tail == "norm.weight";
            }
            tail.strip_prefix("layers.")
                .and_then(|rest| rest.split_once('.'))
                .filter(|(idx, _)| idx.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|(idx, _)| idx.parse::<u32>().ok())
                .is_some_and(|idx| idx < keep_layers)
        }
    }
}

// Keep this priority in sync with the native image text encoder.
const QWEN3_LANGUAGE_PREFIXES: [&str; 5] = [
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
    "",
];

fn qwen3_language_tensor(name: &str) -> Option<(usize, &str)> {
    if name == "__metadata__"
        || name.starts_with("visual.")
        || name.starts_with("model.visual.")
        || name.starts_with("lm_head.")
    {
        return None;
    }
    QWEN3_LANGUAGE_PREFIXES
        .iter()
        .enumerate()
        .find_map(|(idx, prefix)| name.strip_prefix(prefix).map(|tail| (idx, tail)))
}

fn is_qwen3_embed_tensor(tail: &str) -> bool {
    matches!(
        tail,
        "embed_tokens.weight"
            | "embed_tokens.scales"
            | "embed_tokens.biases"
            | "embed_tokens.weight_scale"
            | "embed_tokens.comfy_quant"
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmbedDtype {
    Bf16,
    F16,
    F32,
    I8,
    U32,
}

impl EmbedDtype {
    fn is_dense(self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::F32)
    }
}

struct EmbedTensor2d {
    dtype: EmbedDtype,
    rows: u64,
    cols: u64,
    bytes: u64,
}

fn parse_valid_embed_tensor_2d(value: &serde_json::Value, byte_len: u64) -> Option<EmbedTensor2d> {
    let (dtype, elem_bytes) = match value.get("dtype")?.as_str()? {
        "BF16" => (EmbedDtype::Bf16, 2),
        "F16" => (EmbedDtype::F16, 2),
        "F32" => (EmbedDtype::F32, 4),
        "I8" => (EmbedDtype::I8, 1),
        "U32" => (EmbedDtype::U32, 4),
        _ => return None,
    };
    let [rows, cols] = value.get("shape")?.as_array()?.as_slice() else {
        return None;
    };
    let rows = rows.as_u64()?;
    let cols = cols.as_u64()?;
    let dim = 1..=i32::MAX as u64;
    if !dim.contains(&rows)
        || !dim.contains(&cols)
        || rows.checked_mul(cols)?.checked_mul(elem_bytes)? != byte_len
    {
        return None;
    }
    Some(EmbedTensor2d {
        dtype,
        rows,
        cols,
        bytes: byte_len,
    })
}

fn int8_embed_scale_rows(value: &serde_json::Value, bytes: u64) -> Option<u64> {
    let elem_bytes = match value.get("dtype")?.as_str()? {
        "BF16" | "F16" => 2,
        "F32" => 4,
        _ => return None,
    };
    let (rows, broadcast) = match value.get("shape")?.as_array()?.as_slice() {
        [] => (1, true),
        [rows] => {
            let rows = rows.as_u64()?;
            (rows, rows == 1)
        }
        [rows, cols] if cols.as_u64() == Some(1) => (rows.as_u64()?, false),
        _ => return None,
    };
    (rows > 0 && rows.checked_mul(elem_bytes)? == bytes).then_some(if broadcast { 0 } else { rows })
}

fn is_int8_embed_quant_metadata(value: &serde_json::Value, bytes: u64) -> bool {
    bytes > 0
        && bytes <= i32::MAX as u64
        && value.get("dtype").and_then(|v| v.as_str()) == Some("U8")
        && value
            .get("shape")
            .and_then(|v| v.as_array())
            .is_some_and(|shape| matches!(shape.as_slice(), [n] if n.as_u64() == Some(bytes)))
}

#[derive(Default)]
struct EmbedCandidate {
    has_weight: bool,
    moss_norm_width: Option<u64>,
    weight: Option<EmbedTensor2d>,
    scales: Option<EmbedTensor2d>,
    biases: Option<EmbedTensor2d>,
    weight_scale_rows: Option<u64>,
    has_comfy_quant: bool,
    has_mlx_affine_companion: bool,
    blocked: bool,
}

impl EmbedCandidate {
    fn record(&mut self, tail: &str, value: &serde_json::Value, bytes: u64, moss: bool) {
        match tail {
            "weight" => {
                self.blocked |= self.has_weight;
                self.has_weight = true;
                self.weight = parse_valid_embed_tensor_2d(value, bytes);
            }
            "scales" | "biases" => {
                self.has_mlx_affine_companion = true;
                if moss {
                    let tensor = parse_valid_embed_tensor_2d(value, bytes);
                    let field = if tail == "scales" {
                        &mut self.scales
                    } else {
                        &mut self.biases
                    };
                    self.blocked |= field.is_some() || tensor.is_none();
                    *field = tensor;
                }
            }
            "weight_scale" if !moss => {
                let rows = int8_embed_scale_rows(value, bytes);
                self.blocked |= self.weight_scale_rows.is_some() || rows.is_none();
                self.weight_scale_rows = rows;
            }
            "comfy_quant" if !moss => {
                self.blocked |= self.has_comfy_quant || !is_int8_embed_quant_metadata(value, bytes);
                self.has_comfy_quant = true;
            }
            _ => self.blocked = true,
        }
    }

    fn streamable_bytes(&self, moss: bool) -> Option<u64> {
        let w = self.weight.as_ref()?;
        if self.blocked {
            return None;
        }
        if w.dtype.is_dense()
            && (!moss || self.moss_norm_width == Some(w.cols))
            && !self.has_mlx_affine_companion
            && self.weight_scale_rows.is_none()
            && !self.has_comfy_quant
        {
            return Some(w.bytes);
        }
        if moss && w.dtype == EmbedDtype::U32 {
            let s = self.scales.as_ref()?;
            let b = self.biases.as_ref()?;
            if s.dtype.is_dense()
                && s.dtype == b.dtype
                && w.rows == s.rows
                && w.rows == b.rows
                && s.cols == b.cols
                && s.cols <= i32::MAX as u64 / 64
                && s.cols * 8 == w.cols
                && self.moss_norm_width == Some(s.cols * 64)
            {
                return Some(w.bytes.saturating_add(s.bytes).saturating_add(b.bytes));
            }
        }
        if !moss
            && w.dtype == EmbedDtype::I8
            && self
                .weight_scale_rows
                .is_some_and(|rows| rows == 0 || rows == w.rows)
            && self.has_comfy_quant
            && !self.has_mlx_affine_companion
        {
            // Keep the scale and quantization metadata in the resident estimate.
            return Some(w.bytes);
        }
        None
    }
}

type EmbedCandidates = [EmbedCandidate; QWEN3_LANGUAGE_PREFIXES.len()];

fn embed_tensor(name: &str, moss: bool) -> Option<(usize, &str)> {
    let (slot, tail) = qwen3_language_tensor(name)?;
    if moss && slot != 0 {
        return None;
    }
    Some((slot, tail.strip_prefix("embed_tokens.")?))
}

// Preserve the native loader's ambiguity checks before converting objects to maps.
struct UniqueJson(serde_json::Value);

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, SeqAccess, Visitor};
        use serde_json::Value;

        struct UniqueVisitor;
        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = UniqueJson;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<UniqueJson, M::Error> {
                let mut values = serde_json::Map::new();
                while let Some((key, UniqueJson(value))) = map.next_entry::<String, UniqueJson>()? {
                    if values.insert(key, value).is_some() {
                        return Err(M::Error::custom("duplicate JSON key"));
                    }
                }
                Ok(UniqueJson(Value::Object(values)))
            }
            fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> std::result::Result<UniqueJson, S::Error> {
                let mut values = Vec::new();
                while let Some(UniqueJson(value)) = seq.next_element()? {
                    values.push(value);
                }
                Ok(UniqueJson(Value::Array(values)))
            }
            fn visit_bool<E: Error>(self, value: bool) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::from(value)))
            }
            fn visit_u64<E: Error>(self, value: u64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::from(value)))
            }
            fn visit_i64<E: Error>(self, value: i64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::from(value)))
            }
            fn visit_f64<E: Error>(self, value: f64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::from(value)))
            }
            fn visit_str<E: Error>(self, value: &str) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::from(value)))
            }
            fn visit_unit<E: Error>(self) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson(Value::Null))
            }
        }
        de.deserialize_any(UniqueVisitor)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct MossTransformerScan {
    convrot_savings_bytes: u64,
    convrot_max_block_bytes: u64,
    streamable: bool,
    stream_floor_bytes: u64,
    resident_scale_overhead_bytes: u64,
}

fn parse_moss_layer_index(key: &str, num_layers: usize) -> Option<usize> {
    let rest = key.strip_prefix("layers.")?;
    let (idx_str, _) = rest.split_once('.')?;
    if idx_str.is_empty() || idx_str.len() > 9 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer = idx_str.parse::<usize>().ok()?;
    (layer < num_layers).then_some(layer)
}

fn inspect_moss_transformer(path: &Path) -> io::Result<Option<MossTransformerScan>> {
    let Some(meta) = optional_metadata(path)? else {
        return Ok(None);
    };
    if !meta.is_file() {
        return Ok(None);
    }
    let mut file = File::open(path).map_err(|err| path_error(path, err))?;
    let file_len = file.metadata()?.len();
    let mut len_buf = [0; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return Ok(None);
    }
    let header_len = u64::from_le_bytes(len_buf);
    if !(2..=64 << 20).contains(&header_len) || 8 + header_len > file_len {
        return Ok(None);
    }
    let data_len = file_len - 8 - header_len;
    let mut header = vec![0; header_len as usize];
    if file.read_exact(&mut header).is_err() {
        return Ok(None);
    }
    let Ok(UniqueJson(serde_json::Value::Object(entries))) = serde_json::from_slice(&header) else {
        return Ok(None);
    };

    #[derive(Deserialize)]
    struct Tensor {
        dtype: String,
        shape: Vec<u64>,
        data_offsets: [u64; 2],
    }

    let blocks = [".proj.qkv", ".proj.o", ".proj.ffn_up_gate", ".proj.ffn_down"];
    let block_suffixes = blocks.map(|block| format!("{block}.weight"));
    let mut tensors = BTreeMap::new();
    let mut spans = Vec::new();
    let mut block_count = 0;
    let mut metadata_valid = true;
    for (name, entry) in entries {
        if name == "__metadata__" {
            if !entry.is_object() {
                metadata_valid = false;
            }
            continue;
        }
        let Ok(tensor) = serde_json::from_value::<Tensor>(entry) else {
            return Ok(None);
        };
        let [start, end] = tensor.data_offsets;
        if start > end || end > data_len
            || (tensor.dtype == "U8"
                && !name.ends_with(".comfy_quant")
                && !name.ends_with(".comfy_attention.config"))
        {
            return Ok(None);
        }
        let (_, elem_bytes) = SafetensorsDType::from_raw(&tensor.dtype);
        let expected_bytes = tensor.shape.iter()
            .try_fold(elem_bytes as u64, |bytes, &dim| bytes.checked_mul(dim));
        if elem_bytes == 0 || expected_bytes != Some(end - start) {
            return Ok(None);
        }
        if start < end {
            spans.push((start, end));
        }
        if name.starts_with("layers.") && block_suffixes.iter().any(|s| name.ends_with(s)) {
            block_count += 1;
        }
        tensors.insert(name, tensor);
    }
    // Aliased offsets can count the same disk bytes as savings more than once.
    spans.sort_unstable();
    if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Ok(None);
    }

    // Require paired .comfy_quant + .weight_scale with valid shapes for I8 weights
    // (matching native/image_projection.cpp:1719-1721,2128-2140) and reject orphan quant metadata
    // from streaming eligibility, while still preserving native FP32 scale expansion overhead
    // for all valid I8 pairs when falling back to full residency.
    let valid_i8_scale_shape = |shape: &[u64], out_features: u64| -> bool {
        shape.is_empty()
            || shape == [1]
            || shape == [out_features]
            || shape == [out_features, 1]
    };
    let mut normalized_scale_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut resident_scale_overhead_bytes = 0u64;
    let mut quant_metadata_valid = true;
    for (name, tensor) in &tensors {
        if tensor.dtype == "I8" && name.ends_with(".weight") {
            let weight_ok = tensor.shape.len() == 2
                && tensor.shape[0] > 0
                && tensor.shape[1] > 0
                && tensor.shape[0] <= i32::MAX as u64
                && tensor.shape[1] <= i32::MAX as u64;
            if !weight_ok {
                quant_metadata_valid = false;
                continue;
            }
            let out_features = tensor.shape[0];
            let prefix = &name[..name.len() - ".weight".len()];
            let cq_ok = tensors.get(&format!("{prefix}.comfy_quant")).is_some_and(|t| {
                t.dtype == "U8" && t.shape.len() == 1 && t.shape[0] > 0
            });
            let ws_key = format!("{prefix}.weight_scale");
            let ws = tensors.get(&ws_key).filter(|t| {
                matches!(t.dtype.as_str(), "F32" | "BF16" | "F16")
                    && valid_i8_scale_shape(&t.shape, out_features)
            });
            if let Some(ws) = ws {
                if cq_ok {
                    let disk_bytes = ws.data_offsets[1] - ws.data_offsets[0];
                    let native_bytes = disk_bytes.max(out_features.saturating_mul(4));
                    resident_scale_overhead_bytes = resident_scale_overhead_bytes
                        .saturating_add(native_bytes.saturating_sub(disk_bytes));
                    normalized_scale_bytes.insert(ws_key, native_bytes);
                } else {
                    quant_metadata_valid = false;
                }
            } else {
                quant_metadata_valid = false;
            }
        }
        if let Some(prefix) = name
            .strip_suffix(".comfy_quant")
            .or_else(|| name.strip_suffix(".weight_scale"))
        {
            let Some(w) = tensors.get(&format!("{prefix}.weight")).filter(|w| {
                w.dtype == "I8"
                    && w.shape.len() == 2
                    && w.shape[0] > 0
                    && w.shape[1] > 0
                    && w.shape[0] <= i32::MAX as u64
                    && w.shape[1] <= i32::MAX as u64
            }) else {
                quant_metadata_valid = false;
                continue;
            };
            let out_features = w.shape[0];
            let has_cq = tensors.get(&format!("{prefix}.comfy_quant")).is_some_and(|t| {
                t.dtype == "U8" && t.shape.len() == 1 && t.shape[0] > 0
            });
            let has_ws = tensors.get(&format!("{prefix}.weight_scale")).is_some_and(|t| {
                matches!(t.dtype.as_str(), "F32" | "BF16" | "F16")
                    && valid_i8_scale_shape(&t.shape, out_features)
            });
            if !has_cq || !has_ws {
                quant_metadata_valid = false;
            }
        }
    }
    let ineligible = |overhead: u64| {
        if overhead > 0 {
            Ok(Some(MossTransformerScan {
                resident_scale_overhead_bytes: overhead,
                ..MossTransformerScan::default()
            }))
        } else {
            Ok(None)
        }
    };
    if !metadata_valid || !quant_metadata_valid {
        return ineligible(resident_scale_overhead_bytes);
    }

    for (name, rank) in [
        ("layers.0.q_norm.weight", 1),
        ("video_embedder.weight", 2),
        ("time_embedding.0.weight", 2),
    ] {
        if !tensors.get(name).is_some_and(|tensor| {
            SafetensorsDType::from_raw(&tensor.dtype).0.is_dit_loadable()
                && tensor.shape.len() == rank
                && tensor.shape.iter().all(|&dim| (1..=i32::MAX as u64).contains(&dim))
        }) {
            return ineligible(resident_scale_overhead_bytes);
        }
    }

    // Match the loader's contiguous layer count, block shapes and quant metadata checks.
    let num_layers = (0..)
        .take_while(|i| tensors.contains_key(&format!("layers.{i}.proj.qkv.weight")))
        .count();
    if num_layers == 0 || block_count != num_layers * 4 {
        return ineligible(resident_scale_overhead_bytes);
    }
    let (Some(o), Some(down)) = (
        tensors.get("layers.0.proj.o.weight"),
        tensors.get("layers.0.proj.ffn_down.weight"),
    ) else {
        return ineligible(resident_scale_overhead_bytes);
    };
    let ([hidden, _], [_, ffn]) = (o.shape.as_slice(), down.shape.as_slice()) else {
        return ineligible(resident_scale_overhead_bytes);
    };
    let (hidden, ffn) = (*hidden, *ffn);
    let head_dim = tensors["layers.0.q_norm.weight"].shape[0];
    if head_dim % 8 != 0 || hidden == 0 || hidden % head_dim != 0 || ffn == 0 {
        return ineligible(resident_scale_overhead_bytes);
    }
    if hidden > i32::MAX as u64 / 3 || ffn > i32::MAX as u64 / 2 {
        return ineligible(resident_scale_overhead_bytes);
    }
    let shapes = [[3 * hidden, hidden], [hidden, hidden], [2 * ffn, hidden], [hidden, ffn]];
    let mut convrot_eligible = hidden % 256 == 0 && ffn % 256 == 0;
    let mut half_bf16 = 0u64;
    let mut overhead = 0u64;
    let mut max_block_bytes = 0u64;
    for layer in 0..num_layers {
        for (suffix, shape) in blocks.into_iter().zip(shapes) {
            let prefix = format!("layers.{layer}{suffix}");
            let Some(tensor) = tensors.get(&format!("{prefix}.weight")) else {
                return ineligible(resident_scale_overhead_bytes);
            };
            let (dt, _) = SafetensorsDType::from_raw(&tensor.dtype);
            if !dt.is_dit_loadable() || tensor.shape != shape {
                return ineligible(resident_scale_overhead_bytes);
            }
            let [start, end] = tensor.data_offsets;
            let bytes = end - start;
            let has_quant_meta = [".scales", ".comfy_quant", ".weight_scale"]
                .iter()
                .any(|s| tensors.contains_key(&format!("{prefix}{s}")));
            if convrot_eligible && tensor.dtype == "BF16" && !has_quant_meta {
                let [out, _] = shape;
                half_bf16 = half_bf16.saturating_add(bytes / 2);
                overhead = overhead.saturating_add(out.saturating_mul(4).saturating_add(256));
                max_block_bytes = max_block_bytes.max(bytes);
            } else {
                convrot_eligible = false;
            }
        }
    }

    let mut layer_streamable = vec![0u64; num_layers];
    let mut non_streamable = 0u64;
    for (name, tensor) in &tensors {
        let (dt, _) = SafetensorsDType::from_raw(&tensor.dtype);
        if !dt.is_dit_loadable() {
            continue;
        }
        let bytes = normalized_scale_bytes
            .get(name)
            .copied()
            .unwrap_or(tensor.data_offsets[1] - tensor.data_offsets[0]);
        let is_block = name.starts_with("layers.")
            && block_suffixes.iter().any(|s| name.ends_with(s));
        if is_block && tensor.shape.len() == 2 {
            if let Some(layer) = parse_moss_layer_index(name, num_layers) {
                layer_streamable[layer] = layer_streamable[layer].saturating_add(bytes);
                continue;
            }
        }
        non_streamable = non_streamable.saturating_add(bytes);
    }
    let (mut max1, mut max2) = (0u64, 0u64);
    for &layer_bytes in &layer_streamable {
        if layer_bytes >= max1 {
            max2 = max1;
            max1 = layer_bytes;
        } else if layer_bytes > max2 {
            max2 = layer_bytes;
        }
    }
    let adjusted_total_bytes = file_len.saturating_add(resident_scale_overhead_bytes);
    let stream_floor_bytes = non_streamable
        .saturating_add(max1)
        .saturating_add(max2)
        .min(adjusted_total_bytes);

    Ok(Some(MossTransformerScan {
        convrot_savings_bytes: if convrot_eligible {
            half_bf16.saturating_sub(overhead)
        } else {
            0
        },
        convrot_max_block_bytes: if convrot_eligible {
            max_block_bytes
        } else {
            0
        },
        streamable: true,
        stream_floor_bytes,
        resident_scale_overhead_bytes,
    }))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct AnimaTransformerScan {
    streamable: bool, stream_floor_bytes: u64, full_resident_bytes: u64, activation_floor_bytes: u64,
    resident_scale_overhead_bytes: u64, embedded_adapter_bytes: u64, embedded_adapter_disk_bytes: u64,
    max_lora_merge_scratch_bytes: u64, anima_dit: Option<AnimaDitMeta>,
}

struct AnimaTensorMeta { dtype: String, shape: Vec<u64>, bytes: u64, comfy_quant_valid: bool }

fn is_valid_convrot_comfy_quant_json(bytes: &[u8]) -> bool {
    let Ok(UniqueJson(serde_json::Value::Object(map))) = serde_json::from_slice(bytes) else { return false; };
    map.keys().all(|k| matches!(k.as_str(), "format" | "convrot" | "convrot_groupsize" | "per_row"))
        && map.get("format").and_then(|v| v.as_str()) == Some("int8_tensorwise")
        && map.get("convrot").and_then(|v| v.as_bool()) == Some(true)
        && map.get("convrot_groupsize").and_then(|v| v.as_u64()) == Some(256)
        && map.get("per_row").map_or(true, |v| v.as_bool() == Some(true))
}

fn anima_transformer_disk_bytes(path: &Path) -> io::Result<u64> {
    let Some(meta) = optional_metadata(path)? else { return Ok(0); };
    if meta.is_file() { return Ok(meta.len()); }
    let mut total = 0u64;
    for entry in fs::read_dir(path).map_err(|err| path_error(path, err))? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors")
            && let Some(m) = optional_metadata(&p)?.filter(|m| m.is_file()) {
            total = total.saturating_add(m.len());
        }
    }
    Ok(total)
}

fn anima_streamable_layer(name: &str) -> Option<usize> {
    let (i, sub) = name.strip_prefix("blocks.")?.split_once('.')?;
    matches!(sub, "self_attn.q_proj.weight" | "self_attn.k_proj.weight" | "self_attn.v_proj.weight"
        | "self_attn.output_proj.weight" | "cross_attn.q_proj.weight" | "cross_attn.output_proj.weight"
        | "mlp.layer1.weight" | "mlp.layer2.weight").then(|| parse_anima_nonneg_index(i).map(|idx| idx as usize)).flatten()
}

fn read_anima_safetensors_shards(path: &Path) -> io::Result<Option<(BTreeMap<String, AnimaTensorMeta>, bool, bool)>> {
    let Some(meta) = optional_metadata(path)? else { return Ok(None); };
    let shards = if meta.is_file() {
        if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf")) { return Ok(None); }
        vec![path.to_path_buf()]
    } else if meta.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(path).map_err(|err| path_error(path, err))? {
            let p = entry?.path();
            if optional_metadata(&p)?.is_some_and(|m| m.is_file()) && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                files.push(p);
            }
        }
        files.sort();
        if files.is_empty() { return Ok(None); }
        files
    } else { return Ok(None); };

    #[derive(Deserialize)]
    struct RawTensor { dtype: String, shape: Vec<u64>, data_offsets: [u64; 2] }
    let (mut raw_tensors, mut metadata_valid, mut structure_valid) = (BTreeMap::new(), true, true);
    for shard in shards {
        let mut file = File::open(&shard).map_err(|err| path_error(&shard, err))?;
        let file_len = file.metadata()?.len();
        let mut len_buf = [0; 8];
        if file.read_exact(&mut len_buf).is_err() { structure_valid = false; continue; }
        let header_len = u64::from_le_bytes(len_buf);
        if !(2..=64 << 20).contains(&header_len) || 8 + header_len > file_len { structure_valid = false; continue; }
        let mut header = vec![0; header_len as usize];
        if file.read_exact(&mut header).is_err() { structure_valid = false; continue; }
        let Ok(UniqueJson(serde_json::Value::Object(entries))) = serde_json::from_slice(&header) else { structure_valid = false; continue; };
        let (data_len, mut spans, mut shard_ok, mut shard_tensors) = (file_len - 8 - header_len, Vec::new(), true, Vec::new());
        for (name, entry) in entries {
            if name == "__metadata__" { metadata_valid &= entry.is_object(); continue; }
            let Ok(t) = serde_json::from_value::<RawTensor>(entry) else { shard_ok = false; break; };
            let [start, end] = t.data_offsets;
            let (_, width) = SafetensorsDType::from_raw(&t.dtype);
            if start > end || end > data_len || width == 0
                || t.shape.iter().try_fold(width as u64, |b, &d| b.checked_mul(d)) != Some(end - start) { shard_ok = false; break; }
            if start < end { spans.push((start, end)); }
            let cq_ok = name.ends_with(".comfy_quant") && t.dtype == "U8" && t.shape.len() == 1 && (1..=64 << 20).contains(&t.shape[0]) && {
                let mut buf = vec![0u8; (end - start) as usize];
                file.seek(io::SeekFrom::Start(8 + header_len + start)).is_ok()
                    && file.read_exact(&mut buf).is_ok() && is_valid_convrot_comfy_quant_json(&buf)
            };
            shard_tensors.push((name, AnimaTensorMeta { dtype: t.dtype, shape: t.shape, bytes: end - start, comfy_quant_valid: cq_ok }));
        }
        spans.sort_unstable();
        if !shard_ok || spans.windows(2).any(|p| p[0].1 > p[1].0) { structure_valid = false; continue; }
        for (name, info) in shard_tensors { structure_valid &= raw_tensors.insert(name, info).is_none(); }
    }
    Ok(Some((raw_tensors, metadata_valid, structure_valid)))
}

fn inspect_anima_conditioner_scale_overhead(path: &Path) -> io::Result<u64> {
    let Some((raw_tensors, _, _)) = read_anima_safetensors_shards(path)? else { return Ok(0); };
    let mut adapter_tensors = BTreeMap::new();
    for (raw_key, info) in raw_tensors {
        let k = strip_anima_prefix(&raw_key);
        if let Some(m) = canonicalize_anima_adapter_key(k.strip_prefix("llm_adapter.").unwrap_or(k)) {
            adapter_tensors.entry(m).or_insert(info);
        }
    }
    Ok(validate_anima_i8_tensors(&adapter_tensors).1)
}

fn strip_anima_prefix(mut key: &str) -> &str {
    for p in ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "net."] {
        if let Some(rest) = key.strip_prefix(p) { key = rest; }
    }
    key
}

fn parse_anima_nonneg_index(s: &str) -> Option<u32> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse::<u32>().ok().filter(|&v| v <= i32::MAX as u32)).flatten()
}

fn canonicalize_anima_quant_suffix(k: &str, base: fn(&str) -> Option<String>) -> Option<String> {
    let suffix = [".weight_scale", ".comfy_quant"].into_iter().find(|&s| k.ends_with(s))?;
    let mapped = base(&format!("{}.weight", &k[..k.len() - suffix.len()]))?;
    let is_norm = matches!(mapped.as_str(), "t_embedding_norm.weight" | "llm_adapter.norm.weight")
        || [".q_norm.weight", ".k_norm.weight", ".norm_self_attn.weight",
            ".norm_cross_attn.weight", ".norm_mlp.weight"].iter().any(|s| mapped.ends_with(s));
    (!is_norm).then(|| format!("{}{suffix}", &mapped[..mapped.len() - 7]))
}

fn canonicalize_anima_adapter_key(k: &str) -> Option<String> {
    if k.ends_with(".weight_scale") || k.ends_with(".comfy_quant") {
        return canonicalize_anima_quant_suffix(k, canonicalize_anima_adapter_key);
    }
    if matches!(k, "embed.weight" | "out_proj.weight" | "out_proj.bias" | "norm.weight") { return Some(format!("llm_adapter.{k}")); }
    if k == "out_norm.weight" { return Some("llm_adapter.norm.weight".into()); }
    let (idx_str, sub) = k.strip_prefix("blocks.")?.split_once('.')?;
    let p = format!("llm_adapter.blocks.{}.", parse_anima_nonneg_index(idx_str)?);
    let mapped = match sub {
        "norm_self_attn.weight" | "norm_cross_attn.weight" | "norm_mlp.weight"
        | "mlp.0.weight" | "mlp.0.bias" | "mlp.2.weight" | "mlp.2.bias" => return Some(format!("{p}{sub}")),
        "norm1.weight" => "norm_self_attn.weight", "norm2.weight" => "norm_cross_attn.weight", "norm3.weight" => "norm_mlp.weight",
        _ => {
            let (out_p, tail) = [("self_attn.", "self_attn."), ("attn1.", "self_attn."),
                ("cross_attn.", "cross_attn."), ("attn2.", "cross_attn.")]
                .into_iter().find_map(|(i, o)| sub.strip_prefix(i).map(|t| (o, t)))?;
            let t = match tail {
                "q_proj.weight" | "to_q.weight" => "q_proj.weight", "k_proj.weight" | "to_k.weight" => "k_proj.weight",
                "v_proj.weight" | "to_v.weight" => "v_proj.weight", "o_proj.weight" | "out_proj.weight" | "to_out.0.weight" => "o_proj.weight",
                "q_norm.weight" | "norm_q.weight" => "q_norm.weight", "k_norm.weight" | "norm_k.weight" => "k_norm.weight",
                _ => return None,
            };
            return Some(format!("{p}{out_p}{t}"));
        }
    };
    Some(format!("{p}{mapped}"))
}

fn canonicalize_anima_dit_key(k: &str) -> Option<String> {
    if k.ends_with(".weight_scale") || k.ends_with(".comfy_quant") {
        return canonicalize_anima_quant_suffix(k, canonicalize_anima_dit_key);
    }
    const ROOTS: &[(&str, &str)] = &[
        ("x_embedder.proj.1.weight", "x_embedder.proj.1.weight"), ("patch_embed.proj.weight", "x_embedder.proj.1.weight"),
        ("t_embedder.1.linear_1.weight", "t_embedder.1.linear_1.weight"), ("time_embed.t_embedder.linear_1.weight", "t_embedder.1.linear_1.weight"),
        ("t_embedder.1.linear_2.weight", "t_embedder.1.linear_2.weight"), ("time_embed.t_embedder.linear_2.weight", "t_embedder.1.linear_2.weight"),
        ("t_embedding_norm.weight", "t_embedding_norm.weight"), ("time_embed.norm.weight", "t_embedding_norm.weight"),
        ("final_layer.adaln_modulation.1.weight", "final_layer.adaln_modulation.1.weight"), ("norm_out.linear_1.weight", "final_layer.adaln_modulation.1.weight"),
        ("final_layer.adaln_modulation.2.weight", "final_layer.adaln_modulation.2.weight"), ("norm_out.linear_2.weight", "final_layer.adaln_modulation.2.weight"),
        ("final_layer.linear.weight", "final_layer.linear.weight"), ("proj_out.weight", "final_layer.linear.weight"),
    ];
    if let Some(&(_, dst)) = ROOTS.iter().find(|&&(src, _)| src == k) { return Some(dst.into()); }
    const BLOCK_SUBS: &[(&str, &str)] = &[
        ("attn1.to_q.weight", "self_attn.q_proj.weight"), ("attn1.to_k.weight", "self_attn.k_proj.weight"),
        ("attn1.to_v.weight", "self_attn.v_proj.weight"), ("attn1.to_out.0.weight", "self_attn.output_proj.weight"),
        ("attn1.norm_q.weight", "self_attn.q_norm.weight"), ("attn1.norm_k.weight", "self_attn.k_norm.weight"),
        ("attn2.to_q.weight", "cross_attn.q_proj.weight"), ("attn2.to_k.weight", "cross_attn.k_proj.weight"),
        ("attn2.to_v.weight", "cross_attn.v_proj.weight"), ("attn2.to_out.0.weight", "cross_attn.output_proj.weight"),
        ("attn2.norm_q.weight", "cross_attn.q_norm.weight"), ("attn2.norm_k.weight", "cross_attn.k_norm.weight"),
        ("ff.net.0.proj.weight", "mlp.layer1.weight"), ("ff.net.2.weight", "mlp.layer2.weight"),
        ("norm1.linear_1.weight", "adaln_modulation_self_attn.1.weight"), ("norm1.linear_2.weight", "adaln_modulation_self_attn.2.weight"),
        ("norm2.linear_1.weight", "adaln_modulation_cross_attn.1.weight"), ("norm2.linear_2.weight", "adaln_modulation_cross_attn.2.weight"),
        ("norm3.linear_1.weight", "adaln_modulation_mlp.1.weight"), ("norm3.linear_2.weight", "adaln_modulation_mlp.2.weight"),
    ];
    let (rest, is_diff) = k.strip_prefix("blocks.").map(|r| (r, false))
        .or_else(|| k.strip_prefix("transformer_blocks.").map(|r| (r, true)))?;
    let (idx_str, sub) = rest.split_once('.')?;
    let idx = parse_anima_nonneg_index(idx_str)?;
    let mapped = BLOCK_SUBS.iter().find(|&&(s, d)| if is_diff { s == sub } else { d == sub })?.1;
    Some(format!("blocks.{idx}.{mapped}"))
}

fn validate_anima_i8_tensors(tensors: &BTreeMap<String, AnimaTensorMeta>) -> (bool, u64, BTreeMap<String, u64>) {
    let valid_dim = |d: u64| (1..=i32::MAX as u64).contains(&d);
    let valid_w = |t: &AnimaTensorMeta| t.dtype == "I8" && t.shape.len() == 2 && valid_dim(t.shape[0]) && valid_dim(t.shape[1]) && t.shape[1] % 256 == 0;
    let valid_cq_shape = |t: &AnimaTensorMeta| t.dtype == "U8" && t.shape.len() == 1 && valid_dim(t.shape[0]);
    let valid_cq = |t: &AnimaTensorMeta| valid_cq_shape(t) && t.comfy_quant_valid;
    let valid_ws = |t: &AnimaTensorMeta, out: u64| matches!(t.dtype.as_str(), "F32" | "BF16" | "F16")
        && (t.shape.is_empty() || t.shape == [1] || t.shape == [out] || t.shape == [out, 1]);
    let (mut valid, mut overhead, mut norm_scales) = (true, 0u64, BTreeMap::new());
    for (name, tensor) in tensors {
        if let Some(p) = name.strip_suffix(".comfy_quant").or_else(|| name.strip_suffix(".weight_scale")) {
            valid &= tensors.get(&format!("{p}.weight")).filter(|w| valid_w(w)).is_some_and(|w| {
                tensors.get(&format!("{p}.comfy_quant")).is_some_and(valid_cq)
                    && tensors.get(&format!("{p}.weight_scale")).is_some_and(|ws| valid_ws(ws, w.shape[0]))
            });
        } else if !matches!(tensor.dtype.as_str(), "F32" | "BF16" | "F16" | "I8") {
            valid = false;
        } else if tensor.dtype == "I8" {
            let Some(p) = name.strip_suffix(".weight").filter(|_| valid_w(tensor)) else { valid = false; continue; };
            let (out, ws_key) = (tensor.shape[0], format!("{p}.weight_scale"));
            match (tensors.get(&format!("{p}.comfy_quant")).filter(|t| valid_cq_shape(t)), tensors.get(&ws_key).filter(|t| valid_ws(t, out))) {
                (Some(cq), Some(ws)) => {
                    valid &= cq.comfy_quant_valid;
                    let native = ws.bytes.max(out.saturating_mul(4));
                    overhead = overhead.saturating_add(native.saturating_sub(ws.bytes));
                    norm_scales.insert(ws_key, native);
                }
                _ => valid = false,
            }
        }
    }
    (valid, overhead, norm_scales)
}

fn inspect_anima_transformer(path: &Path) -> io::Result<Option<AnimaTransformerScan>> {
    let Some((raw_tensors, metadata_valid, mut structure_valid)) = read_anima_safetensors_shards(path)? else {
        return Ok(None);
    };

    let (mut dit_tensors, mut adapter_tensors) = (BTreeMap::new(), BTreeMap::new());
    let (mut has_prefixed, mut has_dit, mut has_bare) = (false, false, false);
    for (raw_key, info) in raw_tensors {
        let k = strip_anima_prefix(&raw_key);
        if k.starts_with("llm_adapter.") { has_prefixed = true; }
        else if matches!(k, "x_embedder.proj.1.weight" | "patch_embed.proj.weight" | "final_layer.linear.weight"
            | "proj_out.weight" | "t_embedder.1.linear_1.weight" | "time_embed.t_embedder.linear_1.weight") { has_dit = true; }
        else if matches!(k, "embed.weight" | "out_proj.weight" | "norm.weight" | "out_norm.weight") { has_bare = true; }
        if matches!(k, "pos_embedder.seq" | "pos_embedder.dim_spatial_range" | "pos_embedder.dim_temporal_range") { continue; }
        structure_valid &= if let Some(rest) = k.strip_prefix("llm_adapter.") {
            canonicalize_anima_adapter_key(rest).is_some_and(|m| adapter_tensors.insert(m, info).is_none())
        } else {
            canonicalize_anima_dit_key(k).is_some_and(|m| dit_tensors.insert(m, info).is_none())
        };
    }
    structure_valid &= !(has_bare && !has_dit && !has_prefixed);

    let (dit_q_ok, overhead, norm_scales) = validate_anima_i8_tensors(&dit_tensors);
    let (adapter_q_ok, _, adapter_scales) = validate_anima_i8_tensors(&adapter_tensors);
    let embedded_adapter_disk = adapter_tensors.values().fold(0u64, |s, t| s.saturating_add(t.bytes));
    let embedded_adapter = adapter_tensors.iter().fold(0u64, |s, (k, t)| s.saturating_add(adapter_scales.get(k).copied().unwrap_or(t.bytes)));
    let geom = (|| -> Option<(usize, u64, u64, u64, u64)> {
        let block_ids: std::collections::BTreeSet<u32> = dit_tensors.keys()
            .filter_map(|k| k.strip_prefix("blocks.")?.split_once('.').and_then(|(i, _)| parse_anima_nonneg_index(i))).collect();
        let n = block_ids.len();
        if n == 0 || !(0..n as u32).all(|i| block_ids.contains(&i)) { return None; }
        let anchor = |name: &str, rank: usize| -> Option<&[u64]> {
            dit_tensors.get(name).filter(|t| t.shape.len() == rank && t.shape.iter().all(|&d| (1..=i32::MAX as u64).contains(&d))).map(|t| t.shape.as_slice())
        };
        let (Some([q_out, hidden]), Some([head_dim]), Some([_, _]), Some([ffn_size, _]), Some([_, _]), Some([out_dim, _])) = (
            anchor("blocks.0.self_attn.q_proj.weight", 2), anchor("blocks.0.self_attn.q_norm.weight", 1),
            anchor("blocks.0.cross_attn.k_proj.weight", 2), anchor("blocks.0.mlp.layer1.weight", 2),
            anchor("blocks.0.adaln_modulation_self_attn.1.weight", 2), anchor("final_layer.linear.weight", 2),
        ) else { return None; };
        (*q_out % *head_dim == 0 && *out_dim % 4 == 0).then_some((n, *q_out, *hidden, *head_dim, *ffn_size))
    })();
    let fallback_meta = geom.map(|(n, q_out, hidden, head_dim, ffn_size)| {
        let cross_kv = (n as u64).saturating_mul(q_out).saturating_mul(512 * 2 * 2 * 4);
        let rope_1024 = anima_dit_rope_bytes(4096, head_dim);
        AnimaDitMeta {
            streamable: false, num_layers: n as u32, hidden_size: hidden, ffn_size, head_dim,
            non_streamable_bytes: 0, cross_kv_bytes: cross_kv, rope_1024_bytes: rope_1024,
            max_released_cross_kv_layer: 0, stream_floor_no_rope_bytes: 0,
            layer_streamable: Vec::new(),
        }
    });
    let fallback_full_resident = fallback_meta.as_ref().map_or(0, |m| {
        dit_tensors.iter().fold(0u64, |s, (k, t)| s.saturating_add(norm_scales.get(k).copied().unwrap_or(t.bytes)))
            .saturating_add(m.cross_kv_bytes).saturating_add(m.rope_1024_bytes)
    });
    let ineligible = || (overhead > 0 || embedded_adapter > 0 || fallback_meta.is_some()).then(|| AnimaTransformerScan {
        full_resident_bytes: fallback_full_resident,
        resident_scale_overhead_bytes: overhead, embedded_adapter_bytes: embedded_adapter,
        embedded_adapter_disk_bytes: embedded_adapter_disk, anima_dit: fallback_meta.clone(), ..Default::default()
    });
    if !metadata_valid || !structure_valid || !dit_q_ok || !adapter_q_ok { return Ok(ineligible()); }
    let Some((num_layers, q_out, hidden, head_dim, ffn_size)) = geom else { return Ok(ineligible()); };

    let (mut layer_stream, mut layer_cross_kv, mut layer_scratch) = (vec![0u64; num_layers], vec![0u64; num_layers], vec![0u64; num_layers]);
    let (mut non_stream_scratch, mut non_stream) = (0u64, 0u64);
    for (name, t) in &dit_tensors {
        let bytes = norm_scales.get(name).copied().unwrap_or(t.bytes);
        let scratch = (name.ends_with(".weight") && t.shape.len() == 2 && matches!(t.dtype.as_str(), "F32" | "BF16" | "F16"))
            .then(|| t.shape[0].saturating_mul(t.shape[1]).saturating_mul(12).saturating_add(bytes));
        if t.shape.len() == 2 && let Some(layer) = anima_streamable_layer(name) {
            layer_stream[layer] = layer_stream[layer].saturating_add(bytes);
            if let Some(s) = scratch { layer_scratch[layer] = layer_scratch[layer].saturating_add(s); }
            continue;
        }
        if let Some((layer, sub)) = name.strip_prefix("blocks.").and_then(|r| r.split_once('.'))
            .and_then(|(i, s)| parse_anima_nonneg_index(i).map(|idx| (idx as usize, s)))
            && matches!(sub, "cross_attn.k_proj.weight" | "cross_attn.k_proj.bias"
                | "cross_attn.v_proj.weight" | "cross_attn.v_proj.bias" | "cross_attn.k_norm.weight") {
            layer_cross_kv[layer] = layer_cross_kv[layer].saturating_add(bytes);
            if let Some(s) = scratch { non_stream_scratch = non_stream_scratch.max(s); }
            continue;
        }
        non_stream = non_stream.saturating_add(bytes);
        if let Some(s) = scratch { non_stream_scratch = non_stream_scratch.max(s); }
    }
    if layer_stream.iter().all(|&b| b == 0) { return Ok(ineligible()); }
    let adj_window = if layer_stream.len() == 1 { layer_stream[0] }
        else { layer_stream.windows(2).map(|w| w[0].saturating_add(w[1])).max().unwrap_or(0) };
    let cross_kv = (num_layers as u64).saturating_mul(q_out).saturating_mul(512 * 2 * 2 * 4);
    let rope_1024 = anima_dit_rope_bytes(4096, head_dim);
    let max_cross_kv = layer_cross_kv.iter().copied().max().unwrap_or(0);
    let total_stream = layer_stream.iter().fold(0u64, |a, &b| a.saturating_add(b));
    let stream_floor_no_rope = non_stream.saturating_add(cross_kv).saturating_add(adj_window.max(max_cross_kv));
    Ok(Some(AnimaTransformerScan {
        streamable: true,
        stream_floor_bytes: stream_floor_no_rope.saturating_add(rope_1024),
        full_resident_bytes: non_stream.saturating_add(cross_kv).saturating_add(rope_1024).saturating_add(total_stream.max(max_cross_kv)),
        activation_floor_bytes: anima_dit_activation_bytes(4096, hidden, ffn_size),
        resident_scale_overhead_bytes: overhead, embedded_adapter_bytes: embedded_adapter,
        embedded_adapter_disk_bytes: embedded_adapter_disk,
        max_lora_merge_scratch_bytes: layer_scratch.into_iter().fold(non_stream_scratch, u64::max),
        anima_dit: Some(AnimaDitMeta {
            streamable: true, num_layers: num_layers as u32, hidden_size: hidden, ffn_size, head_dim,
            non_streamable_bytes: non_stream, cross_kv_bytes: cross_kv, rope_1024_bytes: rope_1024,
            max_released_cross_kv_layer: max_cross_kv, stream_floor_no_rope_bytes: stream_floor_no_rope,
            layer_streamable: layer_stream,
        }),
    }))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoraFileFingerprint {
    pub path: PathBuf, pub len: u64, pub modified: Option<std::time::SystemTime>,
    pub dev: u64, pub ino: u64, pub content_digest: [u8; 32],
}

impl LoraFileFingerprint {
    pub(crate) fn sha256_hex(&self) -> String {
        self.content_digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    pub(crate) fn capture(path: &Path) -> std::result::Result<(Self, Vec<u8>), String> {
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)
                .map_err(|_| format!("LoRA file `{}` is unreadable", path.display()))?
        };
        #[cfg(not(unix))]
        let mut file = File::open(path).map_err(|_| format!("LoRA file `{}` is unreadable", path.display()))?;
        let meta = file.metadata().map_err(|_| format!("LoRA file `{}` metadata unreadable", path.display()))?;
        if !meta.is_file() { return Err(format!("LoRA path `{}` is not a file", path.display())); }
        #[cfg(unix)]
        let (dev, ino) = { use std::os::unix::fs::MetadataExt; (meta.dev(), meta.ino()) };
        #[cfg(not(unix))]
        let (dev, ino) = (0, 0);
        let (len, mut len_buf) = (meta.len(), [0u8; 8]);
        file.read_exact(&mut len_buf).map_err(|_| format!("LoRA file `{}` has truncated header", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf);
        if !(2..=64 << 20).contains(&header_len) || 8 + header_len > len { return Err(format!("LoRA file `{}` has invalid SafeTensors header", path.display())); }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(|_| format!("LoRA file `{}` header read failed", path.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(len_buf);
        hasher.update(&header);
        let mut buf = [0u8; 65536];
        loop {
            let n = file.read(&mut buf).map_err(|_| format!("LoRA file `{}` read failed", path.display()))?;
            if n == 0 { break; }
            hasher.update(&buf[..n]);
        }
        Ok((Self { path: path.to_path_buf(), len, modified: meta.modified().ok(), dev, ino, content_digest: hasher.finalize().into() }, header))
    }

    pub(crate) fn verify(&self) -> std::result::Result<(), String> {
        let (now, _) = Self::capture(&self.path)?;
        if now != *self { return Err(format!("LoRA file `{}` changed while queued", self.path.display())); }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AnimaLoraMemory {
    pub dit: Memory, pub aux: Memory, pub fingerprints: Vec<LoraFileFingerprint>,
}

pub(crate) fn inspect_anima_lora_memory(
    paths: &AnimaPaths, lora_paths: &[&Path], image_rows: u64,
) -> std::result::Result<AnimaLoraMemory, String> {
    let (mut dit_tensors, mut adapter_tensors) = (BTreeMap::new(), BTreeMap::new());
    if let Some((raw_dit, _, _)) = read_anima_safetensors_shards(&paths.transformer)
        .map_err(|e| format!("failed to read Anima transformer headers: {e}"))?
    {
        for (raw_key, info) in raw_dit {
            let k = strip_anima_prefix(&raw_key);
            if let Some(rest) = k.strip_prefix("llm_adapter.") {
                if let Some(m) = canonicalize_anima_adapter_key(rest) { adapter_tensors.entry(m).or_insert(info); }
            } else if let Some(m) = canonicalize_anima_dit_key(k) { dit_tensors.entry(m).or_insert(info); }
        }
    }
    if let Some(cond_path) = &paths.text_conditioner {
        adapter_tensors.clear();
        if let Some((raw_cond, _, _)) = read_anima_safetensors_shards(cond_path).map_err(|e| format!("failed to read Anima conditioner headers: {e}"))? {
            for (raw_key, info) in raw_cond {
                let k = strip_anima_prefix(&raw_key);
                if let Some(m) = canonicalize_anima_adapter_key(k.strip_prefix("llm_adapter.").unwrap_or(k)) { adapter_tensors.entry(m).or_insert(info); }
            }
        }
    }
    #[derive(Deserialize)]
    struct RawTensor { dtype: String, shape: Vec<u64>, data_offsets: [u64; 2] }
    type Factor = (String, Vec<u64>);
    let (mut dit_lora_disk, mut aux_lora_disk) = (0u64, 0u64);
    let (mut dit_i8_bypass_peak, mut aux_i8_bypass_peak, mut non_stream_scratch, mut cond_scratch) = (0u64, 0u64, 0u64, 0u64);
    let (mut cond_fp32_delta, mut stream_block_scratch) = (BTreeMap::new(), BTreeMap::<usize, BTreeMap<String, u64>>::new());
    let mut fingerprints = Vec::with_capacity(lora_paths.len());

    for &lora_path in lora_paths {
        let (fp, header) = LoraFileFingerprint::capture(lora_path)?;
        let data_len = fp.len - 8 - header.len() as u64;
        let UniqueJson(serde_json::Value::Object(entries)) = serde_json::from_slice(&header)
            .map_err(|_| format!("LoRA file `{}` has malformed header JSON", lora_path.display()))?
        else { return Err(format!("LoRA file `{}` header is not a JSON object", lora_path.display())); };
        let (mut spans, mut pairs) = (Vec::new(), BTreeMap::<String, (Option<Factor>, Option<Factor>)>::new());
        for (raw_key, entry) in entries {
            if raw_key == "__metadata__" { continue; }
            if raw_key.contains(".lokr_") || raw_key.starts_with("lycoris_") { return Err(format!("Unsupported LoRA tensor `{raw_key}`")); }
            let t = serde_json::from_value::<RawTensor>(entry).map_err(|_| format!("Malformed LoRA tensor `{raw_key}`"))?;
            let ([start, end], (_, width)) = (t.data_offsets, SafetensorsDType::from_raw(&t.dtype));
            if start > end || end > data_len || width == 0
                || t.shape.iter().try_fold(width as u64, |b, &d| b.checked_mul(d)) != Some(end - start) { return Err(format!("Invalid LoRA bounds `{raw_key}`")); }
            if start < end { spans.push((start, end)); }
            let (target, role) = if let Some(s) = raw_key.strip_suffix(".lora_A.weight").or_else(|| raw_key.strip_suffix(".lora_down.weight")).or_else(|| raw_key.strip_suffix(".lora.down.weight")) { (s, 1u8) }
            else if let Some(s) = raw_key.strip_suffix(".lora_B.weight").or_else(|| raw_key.strip_suffix(".lora_up.weight")).or_else(|| raw_key.strip_suffix(".lora.up.weight")) { (s, 2u8) }
            else if let Some(s) = raw_key.strip_suffix(".alpha") {
                if t.shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)) != Some(1) { return Err(format!("LoRA alpha `{raw_key}` must be scalar")); }
                (s, 3u8)
            } else { return Err(format!("Unknown Anima LoRA tensor key `{raw_key}`")); };
            let k = strip_anima_prefix(target);
            let canonical = if let Some(sub) = k.strip_prefix("llm_adapter.") { canonicalize_anima_adapter_key(&format!("{sub}.weight")) }
                else { canonicalize_anima_dit_key(&format!("{k}.weight")).or_else(|| canonicalize_anima_adapter_key(&format!("{k}.weight"))) }
                .ok_or_else(|| format!("Unknown Anima LoRA target `{raw_key}`"))?;
            let slot = pairs.entry(canonical).or_default();
            if role == 1 { slot.0 = Some((t.dtype, t.shape)); } else if role == 2 { slot.1 = Some((t.dtype, t.shape)); }
        }
        spans.sort_unstable();
        if spans.windows(2).any(|p| p[0].1 > p[1].0) { return Err(format!("LoRA file `{}` has overlapping offsets", lora_path.display())); }
        let (mut touches_dit, mut touches_aux) = (false, false);
        for (canonical, (down, up)) in pairs {
            let (Some((d_dt, d_shape)), Some((u_dt, u_shape))) = (down, up) else { return Err(format!("Incomplete Anima LoRA pair `{canonical}`")); };
            if d_shape.len() != 2 || u_shape.len() != 2 || d_shape[0] == 0 || d_shape[0] != u_shape[1] { return Err(format!("Invalid Anima LoRA shape `{canonical}`")); }
            let rank = d_shape[0];
            let factor_f32 = (if d_dt != "F32" { d_shape[0].saturating_mul(d_shape[1]).saturating_mul(4) } else { 0 })
                .saturating_add(if u_dt != "F32" { u_shape[0].saturating_mul(u_shape[1]).saturating_mul(4) } else { 0 });
            if canonical.starts_with("llm_adapter.") {
                touches_aux = true;
                let base = adapter_tensors.get(&canonical).ok_or_else(|| format!("LoRA target `{canonical}` missing from conditioner"))?;
                if base.shape.len() != 2 || u_shape[0] != base.shape[0] || d_shape[1] != base.shape[1] { return Err(format!("LoRA shape mismatch `{canonical}`")); }
                if base.dtype == "I8" {
                    aux_i8_bypass_peak = aux_i8_bypass_peak.max(512u64.saturating_mul(rank).saturating_mul(4).saturating_add(factor_f32));
                } else {
                    let fp32 = base.shape[0].saturating_mul(base.shape[1]).saturating_mul(4);
                    cond_fp32_delta.insert(canonical, fp32.saturating_sub(base.bytes));
                    cond_scratch = cond_scratch.max(fp32.saturating_mul(3).saturating_add(base.bytes).saturating_add(factor_f32));
                }
            } else {
                touches_dit = true;
                let base = dit_tensors.get(&canonical).ok_or_else(|| format!("LoRA target `{canonical}` missing from DiT"))?;
                if base.shape.len() != 2 { return Err(format!("LoRA target `{canonical}` is not 2D")); }
                let in_ok = d_shape[1] == base.shape[1] || (canonical == "x_embedder.proj.1.weight"
                    && ((d_shape[1] == 68 && base.shape[1] == 64) || (d_shape[1] == 64 && base.shape[1] == 68)));
                if u_shape[0] != base.shape[0] || !in_ok { return Err(format!("LoRA shape mismatch `{canonical}`")); }
                if base.dtype == "I8" {
                    let rows = if canonical.starts_with("t_embedder.") || canonical.contains("adaln_modulation") { 1 }
                        else if canonical.ends_with(".cross_attn.k_proj.weight") || canonical.ends_with(".cross_attn.v_proj.weight") { 512 }
                        else { image_rows };
                    dit_i8_bypass_peak = dit_i8_bypass_peak.max(rows.saturating_mul(rank).saturating_mul(4).saturating_add(factor_f32));
                } else if matches!(base.dtype.as_str(), "F32" | "BF16" | "F16") {
                    let scratch = base.shape[0].saturating_mul(base.shape[1]).saturating_mul(12).saturating_add(base.bytes).saturating_add(factor_f32);
                    if let Some(layer) = anima_streamable_layer(&canonical) {
                        stream_block_scratch.entry(layer).or_default().entry(canonical)
                            .and_modify(|v| *v = (*v).max(scratch)).or_insert(scratch);
                    } else { non_stream_scratch = non_stream_scratch.max(scratch); }
                }
            }
        }
        if touches_dit || !touches_aux { dit_lora_disk = dit_lora_disk.saturating_add(fp.len); }
        if touches_aux { aux_lora_disk = aux_lora_disk.saturating_add(fp.len); }
        fingerprints.push(fp);
    }
    let cond_wired_delta = cond_fp32_delta.values().copied().fold(0u64, u64::saturating_add);
    let dense_dit_scratch = stream_block_scratch.values().map(|m| m.values().copied().fold(0u64, u64::saturating_add)).fold(non_stream_scratch, u64::max);
    let dit = Memory {
        wired: dit_lora_disk,
        peak: dit_lora_disk.saturating_mul(3).saturating_add(dense_dit_scratch.max(dit_i8_bypass_peak)),
    };
    let aux_wired = aux_lora_disk.saturating_add(cond_wired_delta);
    let aux = Memory {
        wired: aux_wired,
        peak: aux_wired.saturating_add(aux_lora_disk.saturating_mul(2)).saturating_add(cond_scratch.max(aux_i8_bypass_peak)),
    };
    Ok(AnimaLoraMemory { dit, aux, fingerprints })
}

struct TextEncoderScan {
    kept: u64,
    layer_bytes: u64,
    streamable_embed_bytes: u64,
}

fn inspect_text_encoder_shard(
    path: &Path,
    file_len: u64,
    filter: TextEncoderFilter,
    embed: Option<(&mut EmbedCandidates, bool)>,
) -> io::Result<Option<(u64, u64)>> {
    const MAX_HEADER_BYTES: u64 = 64 << 20;
    let mut file = File::open(path).map_err(|err| path_error(path, err))?;
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return Ok(None);
    }
    let header_len = u64::from_le_bytes(len_buf);
    if !(2..=MAX_HEADER_BYTES).contains(&header_len) || header_len.saturating_add(8) > file_len {
        return Ok(None);
    }
    let mut header_buf = vec![0u8; header_len as usize];
    if file.read_exact(&mut header_buf).is_err() {
        return Ok(None);
    }
    let Ok(UniqueJson(serde_json::Value::Object(map))) =
        serde_json::from_slice::<UniqueJson>(&header_buf)
    else {
        return Ok(None);
    };
    let moss = matches!(filter, TextEncoderFilter::Moss);
    // The native MOSS scanner compares header keys and dtypes without unescaping.
    let mut embed = embed.filter(|_| !moss || !header_buf.contains(&b'\\'));
    let mut saw_tensor = false;
    let mut kept = 0u64;
    let mut layer_bytes = 0u64;
    for (key, value) in &map {
        if key == "__metadata__" {
            continue;
        }
        saw_tensor = true;
        let Some(offsets) = value.get("data_offsets").and_then(|v| v.as_array()) else {
            return Ok(None);
        };
        if offsets.len() != 2 {
            return Ok(None);
        }
        let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
            return Ok(None);
        };
        if start > end
            || header_len
                .checked_add(8)
                .and_then(|base| base.checked_add(end))
                .is_none_or(|needed| needed > file_len)
        {
            return Ok(None);
        }
        let bytes = end - start;
        let embed_tensor = embed_tensor(key, moss);
        if let Some((candidates, native_selects_shard)) = &mut embed {
            if let Some((slot, tail)) = embed_tensor {
                let candidate = &mut candidates[slot];
                candidate.blocked |= !*native_selects_shard;
                candidate.record(tail, value, bytes, moss);
            } else if moss && key == "model.language_model.norm.weight" {
                candidates[0].moss_norm_width = value
                    .get("shape")
                    .and_then(|shape| shape.as_array())
                    .and_then(|shape| match shape.as_slice() {
                        [width] => width.as_u64(),
                        _ => None,
                    });
            }
        }
        if should_keep_text_encoder_tensor(key, filter) {
            kept = kept.saturating_add(bytes);
            // Native can remove the entire embedding group before deciding
            // whether to stream layers, even when admission keeps it charged.
            if embed_tensor.is_none() {
                layer_bytes = layer_bytes.saturating_add(bytes);
            }
        }
    }
    Ok(saw_tensor.then_some((kept, layer_bytes)))
}

fn indexed_text_encoder_shards(
    dir: &Path,
    index_path: &Path,
    filter: TextEncoderFilter,
    candidates: &mut EmbedCandidates,
) -> Option<Vec<(PathBuf, bool)>> {
    let raw = fs::read_to_string(index_path).ok()?;
    let UniqueJson(val) = serde_json::from_str(&raw).ok()?;
    let weight_map = val.get("weight_map")?.as_object()?;
    let anima = matches!(filter, TextEncoderFilter::Anima);
    let moss = matches!(filter, TextEncoderFilter::Moss);
    if !moss {
        // Native takes the first literal match and stops at the first closing brace.
        let mut matches = raw.match_indices(r#""weight_map""#);
        let (start, key) = matches.next()?;
        if raw.contains('\\') || matches.next().is_some() {
            return None;
        }
        let object = raw[start + key.len()..]
            .trim_start()
            .strip_prefix(':')?
            .trim_start();
        let end = object.find('}')?;
        let UniqueJson(literal_map) = serde_json::from_str(&object[..=end]).ok()?;
        if literal_map.as_object()? != weight_map {
            return None;
        }
    }
    let mut shards = std::collections::BTreeMap::new();
    for (key, shard_val) in weight_map {
        let name = shard_val.as_str()?;
        let sp = Path::new(name);
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || sp.is_absolute()
            || sp.file_name().and_then(|f| f.to_str()) != Some(name)
            || name == "."
            || name == ".."
            || sp.extension().and_then(|e| e.to_str()) != Some("safetensors")
        {
            return None;
        }
        let language_tensor = qwen3_language_tensor(key);
        if !moss
            && let Some((slot, tail)) = language_tensor
            && tail.starts_with("embed_tokens.")
            && !is_qwen3_embed_tensor(tail)
        {
            candidates[slot].blocked = true;
        }
        if should_keep_text_encoder_tensor(key, filter) {
            // Anima's layer count can vary. Include all indexed shards in the check,
            // but only trust embedding tensors on shards native always selects.
            let native_selects_shard = !anima
                || language_tensor
                    .is_some_and(|(_, tail)| is_qwen3_embed_tensor(tail) || tail == "norm.weight");
            *shards.entry(name).or_default() |= native_selects_shard;
        }
    }
    if shards.is_empty() {
        return None;
    }
    shards
        .into_iter()
        .map(|(name, native_selects_shard)| {
            let shard_path = dir.join(name);
            let meta = optional_metadata(&shard_path).ok()??;
            meta.is_file().then_some((shard_path, native_selects_shard))
        })
        .collect()
}

fn inspect_text_encoder_weights(
    path: &Path,
    filter: TextEncoderFilter,
) -> io::Result<Option<TextEncoderScan>> {
    let Some(meta) = optional_metadata(path)? else {
        return Ok(None);
    };
    let moss = matches!(filter, TextEncoderFilter::Moss);
    let inspect_embed = meta.is_file() || !moss;
    let mut candidates = EmbedCandidates::default();
    let mut kept = 0u64;
    let mut layer_bytes = 0u64;
    if meta.is_file() {
        if path.extension().is_some_and(|ext| ext == "gguf") {
            return Ok(None);
        }
        let Some((bytes, layers)) =
            inspect_text_encoder_shard(path, meta.len(), filter, Some((&mut candidates, true)))?
        else {
            return Ok(None);
        };
        kept = bytes;
        layer_bytes = layers;
    } else {
        let mut shards = Vec::new();
        for entry in fs::read_dir(path).map_err(|err| path_error(path, err))? {
            let file_path = entry?.path();
            match file_path.extension().and_then(|ext| ext.to_str()) {
                Some("safetensors") => shards.push((file_path, true)),
                Some("gguf") => return Ok(None),
                _ => {}
            }
        }
        let index_path = path.join("model.safetensors.index.json");
        if let Some(index_meta) = optional_metadata(&index_path)? {
            if !index_meta.is_file() {
                return Ok(None);
            }
            let Some(indexed) =
                indexed_text_encoder_shards(path, &index_path, filter, &mut candidates)
            else {
                return Ok(None);
            };
            shards = indexed;
        } else {
            shards.sort();
        }
        for (shard_path, native_selects_shard) in shards {
            let file_len = file_metadata(&shard_path)?.len();
            let embed = inspect_embed.then_some((&mut candidates, native_selects_shard));
            let Some((bytes, layers)) =
                inspect_text_encoder_shard(&shard_path, file_len, filter, embed)?
            else {
                return Ok(None);
            };
            kept = kept.saturating_add(bytes);
            layer_bytes = layer_bytes.saturating_add(layers);
        }
    }
    let streamable_embed_bytes = candidates
        .iter()
        .find(|candidate| candidate.has_weight)
        .and_then(|candidate| candidate.streamable_bytes(moss))
        .unwrap_or(0)
        .min(kept);
    Ok((kept > 0).then_some(TextEncoderScan {
        kept,
        layer_bytes,
        streamable_embed_bytes,
    }))
}

fn inspect_anima_streamable_embed_bytes(path: &Path) -> io::Result<u64> {
    match inspect_text_encoder_weights(path, TextEncoderFilter::Anima) {
        Ok(scan) => Ok(scan.map_or(0, |scan| scan.streamable_embed_bytes)),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::NotFound
            ) =>
        {
            Ok(0)
        }
        Err(err) => Err(err),
    }
}

/// Consistent read-only snapshot of a single model returned by `GET /v1/models` and `/metrics`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub id: String,
    pub kind: ModelKind,
    pub family: String,
    pub state: String,
    pub residency_tier: String,
    pub pinned: bool,
    pub draining_for_evict: bool,
    pub resident_wired_bytes: u64,
    pub resident_peak_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_wired_bytes: Option<u64>,
    pub measurement: MeasurementKind,
    pub active_lanes: usize,
    pub queued_requests: usize,
    pub generation: u64,
    pub last_used_unix_ms: u64,
    pub load_count: u64,
    pub evict_count: u64,
    pub weights_digest: String,
    pub max_position_embeddings: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_progress_pct: Option<u8>,
}

/// Server-wide immutable model catalog and in-process calibration table.
#[derive(Clone, Debug, Default)]
pub struct ModelRegistry {
    specs: BTreeMap<String, Arc<ModelSpec>>,
    calibrations: BTreeMap<CalibrationKey, CalibrationEntry>,
    config: Option<Config>,
}

impl ModelRegistry {
    pub fn new(specs: Vec<ModelSpec>) -> Result<Self> {
        let mut map = BTreeMap::new();
        for spec in specs {
            if map.insert(spec.id.clone(), Arc::new(spec)).is_some() {
                return Err(Fault::new("invalid_config", "Duplicate model id in registry"));
            }
        }
        Ok(Self {
            specs: map,
            calibrations: BTreeMap::new(),
            config: None,
        })
    }

    pub fn from_config(config: &Config) -> Result<Self> {
        let mut specs = Vec::with_capacity(config.models.len());
        for (id, entry) in &config.models {
            specs.push(ModelSpec::from_config_entry(id, entry, config)?);
        }
        let mut registry = Self::new(specs)?;
        registry.config = Some(config.clone());
        Ok(registry)
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn get(&self, id: &str) -> Option<Arc<ModelSpec>> {
        self.specs.get(id).cloned()
    }

    pub fn specs(&self) -> impl Iterator<Item = &Arc<ModelSpec>> {
        self.specs.values()
    }

    pub fn insert_or_replace(&mut self, spec: ModelSpec) -> Arc<ModelSpec> {
        let arc = Arc::new(spec);
        self.specs.insert(arc.id.clone(), arc.clone());
        arc
    }

    /// Resolve a requested or default model ID for `role` (`"text"`, `"image"`, `"upscale"`).
    pub fn resolve_for_role(&self, role: &str, requested: Option<&str>) -> Result<Arc<ModelSpec>> {
        let expected_kind = match role {
            "text" => ModelKind::Text,
            "image" => ModelKind::Image,
            "upscale" => ModelKind::Upscale,
            _ => {
                return Err(Fault::new(
                    "invalid_request",
                    format!("Unsupported model role `{role}`"),
                ));
            }
        };
        if let Some(id) = requested {
            let found = self.specs.get(id).cloned().or_else(|| {
                if expected_kind != ModelKind::Upscale {
                    return None;
                }
                let want: String = id
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect::<String>()
                    .to_ascii_lowercase();
                self.specs
                    .values()
                    .find(|spec| {
                        spec.kind == ModelKind::Upscale
                            && spec
                                .id
                                .chars()
                                .filter(|c| c.is_ascii_alphanumeric())
                                .collect::<String>()
                                .to_ascii_lowercase()
                                == want
                    })
                    .cloned()
            });
            let Some(spec) = found else {
                return Err(Fault::new(
                    "model_not_found",
                    format!("Model `{id}` is not configured"),
                ));
            };
            if spec.kind != expected_kind {
                return Err(Fault::new(
                    "model_kind_mismatch",
                    format!(
                        "Model `{id}` has kind `{}` and cannot serve `{role}` requests",
                        spec.kind.as_str()
                    ),
                ));
            }
            return Ok(spec);
        }
        if let Some(spec) = self
            .specs
            .values()
            .find(|spec| spec.kind == expected_kind && spec.default_for.iter().any(|r| r == role))
        {
            return Ok(spec.clone());
        }
        let matching: Vec<_> = self
            .specs
            .values()
            .filter(|spec| spec.kind == expected_kind)
            .collect();
        match matching.as_slice() {
            [only] => Ok((*only).clone()),
            [] => Err(Fault::new(
                "model_not_found",
                format!("No `{role}` model is configured"),
            )),
            _ => Err(Fault::new(
                "invalid_request",
                format!(
                    "Multiple `{role}` models are configured. Specify `model` explicitly or set `default_for`"
                ),
            )),
        }
    }

    /// Static startup check: `sum(pinned) <= budget` and `sum(preload) <= budget`.
    pub fn validate_static_budgets(&self, budget: &DualGateBudget) -> Result<()> {
        let mut pinned_wired = 0u64;
        let mut pinned_peak = 0u64;
        let mut pinned_ids = Vec::new();
        let mut preload_wired = 0u64;
        let mut preload_peak = 0u64;
        let mut preload_ids = Vec::new();

        for spec in self.specs.values() {
            let staged = spec.effective_residency_mode(budget) == ResidencyMode::StagedStreaming;
            if spec.pinned && !staged {
                pinned_wired = pinned_wired.saturating_add(spec.min_wired_bytes);
                pinned_peak = pinned_peak.saturating_add(spec.min_peak_bytes);
                pinned_ids.push(spec.id.clone());
            }
            if spec.preload && !staged {
                let (wired, peak) = spec.static_preload_memory();
                preload_wired = preload_wired.saturating_add(wired);
                preload_peak = preload_peak.saturating_add(peak);
                preload_ids.push(spec.id.clone());
            }
        }
        if pinned_wired > budget.metal_cap_bytes || pinned_peak > budget.policy_cap_bytes {
            return Err(Fault::new(
                "invalid_config",
                format!(
                    "Pinned models exceed configured memory budget: {}",
                    pinned_ids.join(", ")
                ),
            ));
        }
        if preload_wired > budget.metal_cap_bytes || preload_peak > budget.policy_cap_bytes {
            return Err(Fault::new(
                "invalid_config",
                format!(
                    "Preload models exceed configured memory budget: {}",
                    preload_ids.join(", ")
                ),
            ));
        }
        Ok(())
    }

    pub fn calibration_for(&self, spec: &ModelSpec) -> Option<CalibrationEntry> {
        let key = CalibrationKey::from_spec(spec);
        self.calibrations.get(&key).copied()
    }

    /// Record measured resident footprint and load duration using `max(estimated, measured)`.
    pub fn record_calibration(&mut self, spec: &ModelSpec, measured: CalibrationEntry) {
        let key = CalibrationKey::from_spec(spec);
        let merged = CalibrationEntry {
            resident_wired_bytes: measured.resident_wired_bytes.max(spec.min_wired_bytes),
            resident_peak_bytes: measured.resident_peak_bytes.max(spec.min_peak_bytes),
            load_peak_wired_bytes: measured
                .load_peak_wired_bytes
                .max(spec.load_peak_wired_bytes),
            load_peak_bytes: measured.load_peak_bytes.max(spec.load_peak_bytes),
            measured_load_ms: measured.measured_load_ms,
        };
        self.calibrations
            .entry(key)
            .and_modify(|existing| {
                existing.resident_wired_bytes = existing
                    .resident_wired_bytes
                    .max(merged.resident_wired_bytes);
                existing.resident_peak_bytes = existing
                    .resident_peak_bytes
                    .max(merged.resident_peak_bytes);
                existing.load_peak_wired_bytes = existing
                    .load_peak_wired_bytes
                    .max(merged.load_peak_wired_bytes);
                existing.load_peak_bytes = existing.load_peak_bytes.max(merged.load_peak_bytes);
                existing.measured_load_ms = merged.measured_load_ms;
            })
            .or_insert(merged);
    }

    /// Re-inspect on-disk `FileRegionKey` entries before `Cold -> Loading`.
    /// Return a replacement spec for the caller to publish after backend preflight.
    pub fn inspect_disk_change(&self, id: &str) -> Result<Option<ModelSpec>> {
        let Some(current) = self.specs.get(id).cloned() else {
            return Err(Fault::new(
                "model_not_found",
                format!("Model `{id}` is not configured"),
            ));
        };
        self.inspect_checkpoint_change(&current)
    }

    /// Return a replacement for `current` when its tracked files changed on disk.
    pub(crate) fn inspect_checkpoint_change(&self, current: &ModelSpec) -> Result<Option<ModelSpec>> {
        let id = current.id.as_str();
        let Some(fp) = &current.disk_fingerprint else {
            return Ok(None);
        };
        if !fp.has_changed() {
            return Ok(None);
        }
        let updated = match self
            .config
            .as_ref()
            .and_then(|cfg| cfg.models.get(id).map(|entry| (cfg, entry)))
        {
            Some((config, entry)) => ModelSpec::inspect_config_entry(
                id,
                entry,
                config,
                current.path.clone(),
            )?,
            None => {
                let refreshed = DiskFingerprint::capture_components_with_draft(
                    &fp.root,
                    fp.components.clone(),
                    fp.draft_components.clone(),
                )
                    .map_err(|err| Fault::new(
                        "device_unavailable",
                        format!("Failed to inspect checkpoint `{id}` on disk: {err}"),
                    ))?;
                let mut updated = current.clone();
                updated.weights_digest = refreshed.weights_digest.clone();
                updated.disk_fingerprint = Some(refreshed);
                updated
            }
        };
        if updated.disk_fingerprint.is_none() {
            return Err(Fault::new(
                "device_unavailable",
                format!("Checkpoint `{id}` disappeared from disk"),
            ));
        }
        if updated.kind != current.kind || updated.family != current.family {
            return Err(Fault::new(
                "invalid_config",
                format!("Checkpoint `{id}` changed model family"),
            ));
        }
        Ok(Some(updated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse_weight(path: &Path, size: u64, header: &str) {
        use std::io::Write;
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(size).unwrap();
    }

    fn moss_convrot_header(
        layers: usize,
        hidden: u64,
        ffn: u64,
    ) -> (serde_json::Value, u64) {
        let mut entries = serde_json::Map::new();
        let mut offset = 0;
        for layer in 0..layers {
            for (projection, shape) in [
                ("qkv", [3 * hidden, hidden]),
                ("o", [hidden, hidden]),
                ("ffn_up_gate", [2 * ffn, hidden]),
                ("ffn_down", [hidden, ffn]),
            ] {
                let end = offset + shape[0] * shape[1] * 2;
                entries.insert(
                    format!("layers.{layer}.proj.{projection}.weight"),
                    serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
                );
                offset = end;
            }
        }
        for (name, shape) in [
            ("final.weight", vec![256]),
            ("layers.0.q_norm.weight", vec![128]),
            ("video_embedder.weight", vec![hidden, 128]),
            ("time_embedding.0.weight", vec![hidden, 256]),
        ] {
            let end = offset + shape.iter().product::<u64>() * 2;
            entries.insert(
                name.into(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        (entries.into(), offset)
    }

    #[test]
    fn moss_convrot_reduces_only_the_staged_block_weights() {
        const MIB: u64 = 1 << 20;
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let transformer = root.join("transformer.safetensors");
        let vae = root.join("vae.safetensors");
        let entry = ModelEntryConfig {
            path: Some(root.to_path_buf()),
            transformer: Some(transformer.clone()),
            vae: Some(vae.clone()),
            kind: ModelKindConfig::MossImage,
            ..Default::default()
        };
        sparse_weight(&vae, 128 * MIB, "{}");
        for (layers, hidden, ffn, savings, max_block) in [
            (2, 256, 256, 901_120, 393_216),
            (1, 3072, 8192, 113_118_208, 100_663_296),
            (42, 3072, 8192, 4_750_964_736, 100_663_296),
        ] {
            let (header, data_len) = moss_convrot_header(layers, hidden, ffn);
            let header = header.to_string();
            let transformer_bytes = data_len + 8 + header.len() as u64;
            sparse_weight(&transformer, transformer_bytes, &header);
            let scan = inspect_moss_transformer(&transformer).unwrap().unwrap();
            assert_eq!(scan.convrot_savings_bytes, savings);
            assert_eq!(scan.convrot_max_block_bytes, max_block);
            assert!(scan.streamable);
            assert!(scan.stream_floor_bytes > 0 && scan.stream_floor_bytes <= transformer_bytes);
            let mut spec = ModelSpec::from_config_entry("moss", &entry, &Config::default()).unwrap();
            let profile = spec.image_profile.as_ref().unwrap();
            assert_eq!(profile.transformer_convrot_savings_bytes, savings);
            assert_eq!(profile.transformer_convrot_max_block_bytes, max_block);
            assert!(profile.transformer_streamable);
            assert_eq!(profile.transformer_stream_floor_bytes, scan.stream_floor_bytes);
            let budget = DualGateBudget::for_host_memory(16 << 30);
            let bf16_wired = transformer_bytes + 128 * MIB;
            assert_eq!(spec.full_wired_bytes, bf16_wired);
            assert_eq!(spec.full_peak_bytes, bf16_wired + (bf16_wired / 3).max(64 * MIB));
            // 1) convrot_active: halves BF16 blocks + 4*max_block scratch, always includes +vae_bytes.
            let active = staged_image_streaming_memory_with_overrides(
                &profile, &budget, None, StreamingEnvOverrides::default(),
            );
            assert_eq!(active.wired, bf16_wired - savings);
            let resident_margin = (active.wired / 4).clamp(64 * MIB, 2048 * MIB);
            assert_eq!(active.peak, active.wired + resident_margin.max(max_block * 4));
            if layers == 1 {
                assert!(max_block * 4 > resident_margin);
            }
            // 2) bf16 / Exact streaming: caps DiT by moss_budget.max(floor) and still adds +vae_bytes.
            let moss_budget = moss_dit_resident_budget_bytes(budget.metal_cap_bytes);
            let expected_stream_dit = transformer_bytes.min(moss_budget.max(profile.transformer_stream_floor_bytes));
            let expected_stream_wired = expected_stream_dit + 128 * MIB;
            let expected_stream_peak = expected_stream_wired + (expected_stream_wired / 4).clamp(64 * MIB, 2048 * MIB);
            let bf16_streamed = staged_image_streaming_memory_with_overrides(
                &profile, &budget, None,
                StreamingEnvOverrides { dit_convrot_force_bf16: true, ..Default::default() },
            );
            assert_eq!(bf16_streamed.wired, expected_stream_wired);
            assert_eq!(bf16_streamed.peak, expected_stream_peak);
            if layers == 42 {
                assert!(bf16_streamed.wired < bf16_wired);
            }
            assert_eq!(
                spec.image_lane_memory_for_budget_with_working_set_and_precision(
                    ResidencyMode::StagedStreaming, Some(&budget), None, PrecisionMode::Exact,
                ),
                bf16_streamed
            );
            spec.precision = PrecisionMode::Exact;
            assert_eq!(
                spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget)),
                bf16_streamed
            );
            // 3) dit_force_resident: full BF16 + vae_bytes.
            let bf16_full = staged_image_streaming_memory_with_overrides(
                &profile, &budget, None,
                StreamingEnvOverrides {
                    dit_convrot_force_bf16: true,
                    dit_force_resident: true,
                    ..Default::default()
                },
            );
            assert_eq!(bf16_full.wired, bf16_wired);
            // 4) Some(0) working set: disables both convrot and streaming -> full BF16 + vae_bytes.
            assert_eq!(
                staged_image_streaming_memory_with_overrides(
                    &profile, &budget, Some(0), StreamingEnvOverrides::default(),
                ),
                bf16_full
            );
        }
    }

    #[test]
    fn moss_convrot_scan_rejects_ineligible_headers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("transformer.safetensors");
        assert_eq!(inspect_moss_transformer(dir.path()).unwrap(), None);
        fs::write(&path, []).unwrap();
        assert_eq!(inspect_moss_transformer(&path).unwrap(), None);

        let (header, data_len) = moss_convrot_header(2, 256, 256);
        let key = "layers.0.proj.o.weight";
        let duplicate = |key| format!(r#"{{"{key}":{},{}"#, header["layers.0.proj.o.weight"], &header.to_string()[1..]);
        let mut cases = vec![
            ("empty", "{}".into(), 0),
            ("truncated", header.to_string(), data_len - 1),
            ("duplicate", duplicate(key), data_len),
            ("escaped duplicate", duplicate(r"layers.0.proj.\u006f.weight"), data_len),
        ];
        for (name, field, invalid) in [
            ("bad shape", "shape", serde_json::json!([256, 257])),
            ("negative shape", "shape", serde_json::json!([-1, 256])),
            ("unaligned hidden", "shape", serde_json::json!([255, 255])),
            ("overflow hidden", "shape", serde_json::json!([1 << 30, 1 << 30])),
            ("descending offsets", "data_offsets", serde_json::json!([9, 8])),
            ("wrong block length", "data_offsets", serde_json::json!([393_216, 393_216])),
            ("aliased offsets", "data_offsets", serde_json::json!([0, 131_072])),
            ("overflow offset", "data_offsets", serde_json::json!([0, u64::MAX])),
        ] {
            let mut bad = header.clone();
            bad[key][field] = invalid;
            cases.push((name, bad.to_string(), data_len));
        }
        let mut bad_non_block = header.clone();
        bad_non_block["final.weight"]["shape"] = serde_json::json!([257]);
        cases.push(("mismatched non-block length", bad_non_block.to_string(), data_len));
        for name in ["layers.0.q_norm.weight", "video_embedder.weight", "time_embedding.0.weight"] {
            let mut missing = header.clone();
            missing.as_object_mut().unwrap().remove(name);
            cases.push((name, missing.to_string(), data_len));
        }
        for name in [
            "layers.0.proj.o.comfy_quant",
            "layers.0.proj.o.weight_scale",
            "layers.3.proj.ffn_down.weight",
            "unrecognized_u8",
        ] {
            let mut bad = header.clone();
            let (dtype, width) = if name.ends_with(".comfy_quant") || name == "unrecognized_u8" {
                ("U8", 1)
            } else {
                ("BF16", 2)
            };
            bad[name] = serde_json::json!({"dtype": dtype, "shape": [1], "data_offsets": [data_len, data_len + width]});
            cases.push((name, bad.to_string(), data_len + width));
        }
        for (name, label, shape) in [
            ("layers.0.q_norm.weight", "q_norm rank two", vec![1, 128]),
            ("layers.0.q_norm.weight", "q_norm not aligned", vec![127]),
            ("layers.0.q_norm.weight", "q_norm does not divide hidden", vec![120]),
            ("layers.0.q_norm.weight", "q_norm zero", vec![0]),
            ("video_embedder.weight", "flat video embedder", vec![256 * 128]),
            ("time_embedding.0.weight", "flat time embedding", vec![256 * 256]),
            ("time_embedding.0.weight", "overflow time dimension", vec![1, i32::MAX as u64 + 1]),
        ] {
            let mut bad = header.clone();
            let end = data_len + shape.iter().product::<u64>() * 2;
            bad[name] = serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [data_len, end]});
            cases.push((label, bad.to_string(), end));
        }
        for (name, header, data_len) in cases {
            sparse_weight(&path, 8 + header.len() as u64 + data_len, &header);
            assert_eq!(inspect_moss_transformer(&path).unwrap(), None, "{name}");
        }

        // Valid non-convrot headers (F16 or .scales) disable convrot savings but stay streamable.
        {
            let mut f16 = header.clone();
            f16[key]["dtype"] = serde_json::json!("F16");
            let s = f16.to_string();
            sparse_weight(&path, 8 + s.len() as u64 + data_len, &s);
            let scan = inspect_moss_transformer(&path).unwrap().expect("f16 is valid streamable");
            assert_eq!(scan.convrot_savings_bytes, 0);
            assert_eq!(scan.convrot_max_block_bytes, 0);
            assert!(scan.streamable);
        }
        {
            let mut with_scales = header.clone();
            with_scales["layers.0.proj.o.scales"] =
                serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [data_len, data_len + 2]});
            let s = with_scales.to_string();
            sparse_weight(&path, 8 + s.len() as u64 + data_len + 2, &s);
            let scan = inspect_moss_transformer(&path).unwrap().expect("scales header is valid streamable");
            assert_eq!(scan.convrot_savings_bytes, 0);
            assert!(scan.streamable);
        }

        // Valid pre-quantized I8 MOSS header: convrot_savings=0, streamable=true.
        // Missing .comfy_quant or .weight_scale on I8 weight fails closed (None).
        let build_i8_header = |include_cq: bool, include_ws: bool| -> (String, u64) {
            let mut entries = serde_json::Map::new();
            let mut offset = 0u64;
            for layer in 0..2usize {
                for (proj, shape) in [
                    ("qkv", [768u64, 256]),
                    ("o", [256, 256]),
                    ("ffn_up_gate", [512, 256]),
                    ("ffn_down", [256, 256]),
                ] {
                    let prefix = format!("layers.{layer}.proj.{proj}");
                    let w_end = offset + shape[0] * shape[1];
                    entries.insert(
                        format!("{prefix}.weight"),
                        serde_json::json!({"dtype": "I8", "shape": shape, "data_offsets": [offset, w_end]}),
                    );
                    offset = w_end;
                    if include_ws {
                        let ws_end = offset + shape[0] * 4;
                        entries.insert(
                            format!("{prefix}.weight_scale"),
                            serde_json::json!({"dtype": "F32", "shape": [shape[0]], "data_offsets": [offset, ws_end]}),
                        );
                        offset = ws_end;
                    }
                    if include_cq {
                        let cq_end = offset + 32;
                        entries.insert(
                            format!("{prefix}.comfy_quant"),
                            serde_json::json!({"dtype": "U8", "shape": [32], "data_offsets": [offset, cq_end]}),
                        );
                        offset = cq_end;
                    }
                }
            }
            for (name, shape) in [
                ("layers.0.q_norm.weight", vec![128u64]),
                ("video_embedder.weight", vec![256, 128]),
                ("time_embedding.0.weight", vec![256, 256]),
            ] {
                let end = offset + shape.iter().product::<u64>() * 2;
                entries.insert(
                    name.into(),
                    serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
                );
                offset = end;
            }
            (serde_json::Value::Object(entries).to_string(), offset)
        };
        let (i8_ok, i8_len) = build_i8_header(true, true);
        sparse_weight(&path, 8 + i8_ok.len() as u64 + i8_len, &i8_ok);
        let i8_scan = inspect_moss_transformer(&path).unwrap().expect("valid pre-quantized I8");
        assert_eq!(i8_scan.convrot_savings_bytes, 0);
        assert_eq!(i8_scan.convrot_max_block_bytes, 0);
        assert!(i8_scan.streamable);
        assert!(i8_scan.stream_floor_bytes > 0);

        for (label, cq, ws) in [("i8 missing comfy_quant", false, true), ("i8 missing weight_scale", true, false)] {
            let (bad_i8, bad_len) = build_i8_header(cq, ws);
            sparse_weight(&path, 8 + bad_i8.len() as u64 + bad_len, &bad_i8);
            assert_eq!(inspect_moss_transformer(&path).unwrap(), None, "{label}");
        }

        // Malformed I8 scale shape (256-row weight with len-2 F32 scale), empty/2D U8 comfy_quant,
        // and non-object __metadata__ must all fail closed (streamable == false / None).
        {
            let mut bad_scale: serde_json::Value = serde_json::from_str(&i8_ok).unwrap();
            let ws_start = bad_scale["layers.0.proj.o.weight_scale"]["data_offsets"][0]
                .as_u64()
                .unwrap();
            bad_scale["layers.0.proj.o.weight_scale"] = serde_json::json!({
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [ws_start, ws_start + 8]
            });
            let s = bad_scale.to_string();
            sparse_weight(&path, 8 + s.len() as u64 + i8_len, &s);
            assert_eq!(
                inspect_moss_transformer(&path).unwrap(),
                None,
                "256-row I8 weight paired with len-2 F32 scale must fail closed"
            );
        }
        for (label, cq_shape, cq_bytes) in [
            ("empty U8 comfy_quant", serde_json::json!([0]), 0u64),
            ("2D U8 comfy_quant", serde_json::json!([4, 8]), 32u64),
        ] {
            let mut bad_cq: serde_json::Value = serde_json::from_str(&i8_ok).unwrap();
            let cq_start = bad_cq["layers.0.proj.o.comfy_quant"]["data_offsets"][0]
                .as_u64()
                .unwrap();
            bad_cq["layers.0.proj.o.comfy_quant"] = serde_json::json!({
                "dtype": "U8",
                "shape": cq_shape,
                "data_offsets": [cq_start, cq_start + cq_bytes]
            });
            let s = bad_cq.to_string();
            sparse_weight(&path, 8 + s.len() as u64 + i8_len, &s);
            assert_eq!(inspect_moss_transformer(&path).unwrap(), None, "{label}");
        }
        {
            let mut bad_meta: serde_json::Value = serde_json::from_str(&i8_ok).unwrap();
            bad_meta["__metadata__"] = serde_json::json!(["not-an-object"]);
            let s = bad_meta.to_string();
            sparse_weight(&path, 8 + s.len() as u64 + i8_len, &s);
            assert_eq!(
                inspect_moss_transformer(&path).unwrap(),
                None,
                "non-object __metadata__ must fail closed"
            );
        }
    }

    #[test]
    fn moss_i8_fp16_and_scalar_scale_admission_covers_native_fp32_resident_bytes() {
        const MIB: u64 = 1 << 20;
        let hidden = 3072u64;
        let ffn = 8192u64;
        let num_layers = 4usize;
        let projs: [(&str, [u64; 2]); 4] = [
            ("qkv", [3 * hidden, hidden]),
            ("o", [hidden, hidden]),
            ("ffn_up_gate", [2 * ffn, hidden]),
            ("ffn_down", [hidden, ffn]),
        ];

        // Independent derivation of native resident bytes (native/image_projection.cpp:2127-2138,2369-2388):
        // Every I8 projection's weight_scale normalizes to contiguous 1D FP32 [out_features] = out_features * 4 B.
        let per_layer_weight_bytes: u64 = projs.iter().map(|(_, [r, c])| r * c).sum();
        let per_layer_native_scale_bytes: u64 = projs.iter().map(|(_, [r, _])| r * 4).sum();
        let per_layer_cq_bytes: u64 = 4 * 32;
        let non_proj_bytes: u64 = (128 + hidden * 128 + hidden * 256) * 2;
        let total_native_scale_bytes = per_layer_native_scale_bytes * num_layers as u64;
        let total_non_streamable_native =
            total_native_scale_bytes + per_layer_cq_bytes * num_layers as u64 + non_proj_bytes;
        // Independent native resident + active streaming window bytes for r=0, r=1, and r=N (4 layers):
        let expected_r0_native = total_non_streamable_native + 2 * per_layer_weight_bytes;
        let expected_r1_native = total_non_streamable_native + 3 * per_layer_weight_bytes;
        let expected_full_native =
            total_non_streamable_native + (num_layers as u64) * per_layer_weight_bytes;

        for (case_name, scale_dtype, scale_shape_fn) in [
            (
                "fp16_row_scale",
                "F16",
                Box::new(|out: u64| (vec![out], out * 2)) as Box<dyn Fn(u64) -> (Vec<u64>, u64)>,
            ),
            (
                "bf16_scalar_scale",
                "BF16",
                Box::new(|_out: u64| (vec![], 2u64)) as Box<dyn Fn(u64) -> (Vec<u64>, u64)>,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join(case_name);
            let mut entries = serde_json::Map::new();
            let mut offset = 0u64;
            let mut disk_scale_bytes = 0u64;
            for layer in 0..num_layers {
                for (proj, shape) in projs {
                    let prefix = format!("layers.{layer}.proj.{proj}");
                    let w_end = offset + shape[0] * shape[1];
                    entries.insert(
                        format!("{prefix}.weight"),
                        serde_json::json!({"dtype": "I8", "shape": shape, "data_offsets": [offset, w_end]}),
                    );
                    offset = w_end;

                    let (ws_shape, ws_bytes) = scale_shape_fn(shape[0]);
                    disk_scale_bytes += ws_bytes;
                    let ws_end = offset + ws_bytes;
                    entries.insert(
                        format!("{prefix}.weight_scale"),
                        serde_json::json!({"dtype": scale_dtype, "shape": ws_shape, "data_offsets": [offset, ws_end]}),
                    );
                    offset = ws_end;

                    let cq_end = offset + 32;
                    entries.insert(
                        format!("{prefix}.comfy_quant"),
                        serde_json::json!({"dtype": "U8", "shape": [32], "data_offsets": [offset, cq_end]}),
                    );
                    offset = cq_end;
                }
            }
            for (name, shape) in [
                ("layers.0.q_norm.weight", vec![128u64]),
                ("video_embedder.weight", vec![hidden, 128]),
                ("time_embedding.0.weight", vec![hidden, 256]),
            ] {
                let end = offset + shape.iter().product::<u64>() * 2;
                entries.insert(
                    name.into(),
                    serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
                );
                offset = end;
            }
            let header = serde_json::Value::Object(entries).to_string();
            let file_len = 8 + header.len() as u64 + offset;
            let vae_bytes = 128 * MIB;
            sparse_weight(&root.join("transformer/model.safetensors"), file_len, &header);
            sparse_weight(&root.join("vae/model.safetensors"), vae_bytes, "{}");
            sparse_weight(&root.join("text_encoder/model.safetensors"), 16 * MIB, "{}");
            fs::create_dir_all(root.join("tokenizer")).unwrap();
            fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();

            let entry = ModelEntryConfig {
                path: Some(root),
                kind: ModelKindConfig::MossImage,
                ..Default::default()
            };
            let spec = ModelSpec::from_config_entry("moss-i8", &entry, &Config::default()).unwrap();
            let profile = spec.image_profile.as_ref().expect("moss profile");
            assert!(profile.transformer_streamable, "{case_name}");

            let expected_overhead = total_native_scale_bytes - disk_scale_bytes;
            assert!(expected_overhead > 200 * 1024, "{case_name} overhead must exceed 200 KiB");
            assert_eq!(
                profile.transformer_bytes,
                file_len + expected_overhead,
                "{case_name} full transformer_bytes must include native FP32 scale expansion"
            );

            // Path 1 (r=0 floor): low working set where moss_budget < dit_floor.
            let budget = DualGateBudget::for_host_memory(512 * MIB);
            let env_r0 = staged_image_streaming_memory_with_overrides(
                &profile,
                &budget,
                Some(256 * MIB),
                StreamingEnvOverrides::default(),
            );
            assert!(
                env_r0.wired >= expected_r0_native + vae_bytes,
                "{case_name} r=0 wired ({}) must cover independent native r=0+vae ({})",
                env_r0.wired,
                expected_r0_native + vae_bytes
            );

            // Path 2 (r=1): working set whose moss_budget equals expected_r1_native (strictly between r=0 and full).
            let ws_r1 = expected_r1_native * 2;
            assert_eq!(moss_dit_resident_budget_bytes(ws_r1), expected_r1_native);
            let env_r1 = staged_image_streaming_memory_with_overrides(
                &profile,
                &budget,
                Some(ws_r1),
                StreamingEnvOverrides::default(),
            );
            assert!(
                env_r1.wired >= expected_r1_native + vae_bytes,
                "{case_name} r=1 wired ({}) must cover independent native r=1+vae ({})",
                env_r1.wired,
                expected_r1_native + vae_bytes
            );

            // Path 3 (r=N full resident): Some(0) (streaming disabled), dit_force_resident, and high working set.
            for (mode, ws, ov) in [
                ("Some(0)", Some(0), StreamingEnvOverrides::default()),
                (
                    "dit_force_resident",
                    Some(256 * MIB),
                    StreamingEnvOverrides {
                        dit_force_resident: true,
                        ..Default::default()
                    },
                ),
                ("high_ws", Some(8 * (1 << 30)), StreamingEnvOverrides::default()),
            ] {
                let env_full =
                    staged_image_streaming_memory_with_overrides(&profile, &budget, ws, ov);
                assert_eq!(
                    env_full.wired,
                    file_len + expected_overhead + vae_bytes,
                    "{case_name} {mode} wired must include full native FP32 scale overhead + vae"
                );
                assert!(env_full.wired >= expected_full_native + vae_bytes);
                assert!(
                    env_r0.wired < env_r1.wired && env_r1.wired < env_full.wired,
                    "{case_name} {mode} must strictly separate r=0 < r=1 < r=N"
                );
            }
        }
    }

    #[test]
    fn moss_i8_fp16_scale_with_orphan_weight_scale_stays_non_streamable_but_preserves_fp32_scale_overhead() {
        const MIB: u64 = 1 << 20;
        let hidden = 3072u64;
        let ffn = 8192u64;
        let num_layers = 2usize;
        let projs: [(&str, [u64; 2]); 4] = [
            ("qkv", [3 * hidden, hidden]),
            ("o", [hidden, hidden]),
            ("ffn_up_gate", [2 * ffn, hidden]),
            ("ffn_down", [hidden, ffn]),
        ];

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("moss-i8-orphan-scale");
        let mut entries = serde_json::Map::new();
        let mut offset = 0u64;
        let mut expected_overhead = 0u64;
        for layer in 0..num_layers {
            for (proj, shape) in projs {
                let prefix = format!("layers.{layer}.proj.{proj}");
                let w_end = offset + shape[0] * shape[1];
                entries.insert(
                    format!("{prefix}.weight"),
                    serde_json::json!({"dtype": "I8", "shape": shape, "data_offsets": [offset, w_end]}),
                );
                offset = w_end;

                let ws_disk = shape[0] * 2;
                let ws_end = offset + ws_disk;
                expected_overhead += shape[0] * 4 - ws_disk;
                entries.insert(
                    format!("{prefix}.weight_scale"),
                    serde_json::json!({"dtype": "F16", "shape": [shape[0]], "data_offsets": [offset, ws_end]}),
                );
                offset = ws_end;

                let cq_end = offset + 32;
                entries.insert(
                    format!("{prefix}.comfy_quant"),
                    serde_json::json!({"dtype": "U8", "shape": [32], "data_offsets": [offset, cq_end]}),
                );
                offset = cq_end;
            }
        }
        for (name, shape) in [
            ("layers.0.q_norm.weight", vec![128u64]),
            ("video_embedder.weight", vec![hidden, 128]),
            ("time_embedding.0.weight", vec![hidden, 256]),
        ] {
            let end = offset + shape.iter().product::<u64>() * 2;
            entries.insert(
                name.into(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        // Append an unpaired orphan `unused.weight_scale`: must disqualify streaming,
        // yet MUST NOT zero out `resident_scale_overhead_bytes` for the legitimate I8 pairs.
        entries.insert(
            "unused.weight_scale".into(),
            serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + 4]}),
        );
        offset += 4;

        let header = serde_json::Value::Object(entries).to_string();
        let file_len = 8 + header.len() as u64 + offset;
        let vae_bytes = 128 * MIB;
        sparse_weight(&root.join("transformer/model.safetensors"), file_len, &header);
        sparse_weight(&root.join("vae/model.safetensors"), vae_bytes, "{}");
        sparse_weight(&root.join("text_encoder/model.safetensors"), 16 * MIB, "{}");
        fs::create_dir_all(root.join("tokenizer")).unwrap();
        fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();

        let entry = ModelEntryConfig {
            path: Some(root),
            kind: ModelKindConfig::MossImage,
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("moss-i8-orphan", &entry, &Config::default()).unwrap();
        let profile = spec.image_profile.as_ref().expect("moss profile");
        assert!(!profile.transformer_streamable, "orphan unused.weight_scale must disable streaming");
        assert_eq!(profile.transformer_stream_floor_bytes, 0);
        assert!(expected_overhead > 108 * 1024);
        assert_eq!(
            profile.transformer_bytes,
            file_len + expected_overhead,
            "non-streamable fallback must still preserve native FP32 scale overhead"
        );
        let budget = DualGateBudget::for_host_memory(512 * MIB);
        let env = staged_image_streaming_memory_with_overrides(
            &profile,
            &budget,
            Some(256 * MIB),
            StreamingEnvOverrides::default(),
        );
        assert_eq!(env.wired, file_len + expected_overhead + vae_bytes);
    }

    #[test]
    fn moss_convrot_env_controls_force_bf16() {
        const CHILD: &str = "VF_TEST_MOSS_CONVROT_ENV";
        let profile = ImageComponentProfile {
            text_encoder_bytes: 0,
            text_encoder_embed_bytes: 0,
            text_encoder_layer_bytes: 0,
            text_encoder_streamable: false,
            transformer_bytes: 2,
            transformer_convrot_savings_bytes: 1,
            transformer_convrot_max_block_bytes: 2,
            transformer_streamable: true,
            transformer_stream_floor_bytes: 0,
            transformer_stream_activation_floor_bytes: 0,
            transformer_lora_merge_scratch_bytes: 0,
            vae_bytes: 0,
            aux_stage_bytes: 0,
            vae_coresident_with_transformer: true,
            explicit_lane_override: false,
            explicit_wired_override: false,
            explicit_peak_override: false,
            explicit_lane_base: false,
            anima_dit: None,
        };
        let controls = [
            "VESPERFORGE_MOSS_W8A8",
            "VESPERFORGE_MOSS_BF16_FUSED",
            "VESPERFORGE_MOSS_RESIDENT_LAYERS",
        ];
        if let Ok(mode) = std::env::var(CHILD) {
            let overrides = |precision, nax| {
                StreamingEnvOverrides::from_env_with_nax("moss-image", &profile, precision, || nax)
            };
            assert!(overrides(PrecisionMode::Exact, true).dit_convrot_force_bf16);
            assert!(overrides(PrecisionMode::Auto, false).dit_convrot_force_bf16);
            match mode.as_str() {
                "enabled" => {
                    assert!(!overrides(PrecisionMode::Auto, true).dit_convrot_force_bf16);
                    assert!(!overrides(PrecisionMode::Exact, true).dit_force_resident);
                }
                "w8a8-disabled" | "bf16-fused-disabled" => {
                    assert!(overrides(PrecisionMode::Auto, true).dit_convrot_force_bf16);
                    assert!(!overrides(PrecisionMode::Exact, true).dit_force_resident);
                }
                "resident-zero" => {
                    assert!(!overrides(PrecisionMode::Auto, true).dit_convrot_force_bf16);
                    assert!(!overrides(PrecisionMode::Exact, true).dit_force_resident);
                }
                "resident-nonzero" | "resident-invalid" => {
                    assert!(overrides(PrecisionMode::Exact, true).dit_force_resident);
                }
                other => panic!("unexpected mode {other}"),
            }
            return;
        }
        for (mode, set_var) in [
            ("enabled", None),
            ("w8a8-disabled", Some((controls[0], "0"))),
            ("bf16-fused-disabled", Some((controls[1], "0"))),
            ("resident-zero", Some((controls[2], "0"))),
            ("resident-nonzero", Some((controls[2], "4"))),
            ("resident-invalid", Some((controls[2], "bad"))),
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "registry::tests::moss_convrot_env_controls_force_bf16"])
                .env_remove(controls[0])
                .env_remove(controls[1])
                .env_remove(controls[2])
                .env(CHILD, mode);
            if let Some((var, val)) = set_var {
                child.env(var, val);
            }
            let output = child.output().unwrap();
            assert!(output.status.success(), "{mode}: {}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"), "{mode}");
        }
    }

    #[test]
    fn streaming_preload_uses_its_startup_envelope_on_a_128_gib_host() {
        let gib = 1u64 << 30;
        let temp = tempfile::tempdir().unwrap();
        let entry = ModelEntryConfig {
            path: Some(temp.path().join("checkpoint")),
            kind: ModelKindConfig::Text,
            preload: Some(true),
            ..Default::default()
        };
        let mut spec = ModelSpec::from_config_entry("text", &entry, &Config::default()).unwrap();
        spec.full_wired_bytes = 165 * gib;
        spec.full_peak_bytes = 169 * gib;
        spec.l1_reclaimable_bytes = 95 * gib;
        spec.min_wired_bytes = 70 * gib;
        spec.min_peak_bytes = 74 * gib;
        spec.load_peak_wired_bytes = 70 * gib;
        spec.load_peak_bytes = 75 * gib;
        let budget = DualGateBudget::for_host_memory(128 * gib);

        let validate = |spec| ModelRegistry::new(vec![spec]).unwrap().validate_static_budgets(&budget);
        assert!(validate(spec.clone()).is_ok());
        let unstreamable = ModelSpec { l1_reclaimable_bytes: 0, ..spec.clone() };
        assert!(validate(unstreamable).is_err());
        let larger_load = ModelSpec { load_peak_bytes: budget.policy_cap_bytes + 1, ..spec };
        assert!(validate(larger_load).is_err());
    }

    #[test]
    fn staged_families_use_largest_resolved_component() {
        let mib = 1 << 20;
        for (family, header) in [
            ("anima", r#"{"net.llm_adapter.weight": {}}"#),
            ("krea2", r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#),
            ("h3-image", "{}"),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let dit = root.join("transformer.safetensors");
            let te = root.join("text_encoder");
            let vae = root.join("vae.safetensors");
            let tokenizer = root.join("tokenizer.json");
            let t5 = root.join("t5_tokenizer.json");
            sparse_weight(&dit, 512 * mib, header);
            fs::create_dir(&te).unwrap();
            for (name, size) in [
                ("model-00001.safetensors", 640 * mib),
                ("model-00002.safetensors", 384 * mib),
            ] {
                let blob = root.join("blobs").join(name);
                sparse_weight(&blob, size, "{}");
                std::os::unix::fs::symlink(&blob, te.join(name)).unwrap();
            }
            sparse_weight(&vae, 128 * mib, "{}");
            fs::write(&tokenizer, "{}").unwrap();
            fs::write(&t5, "{}").unwrap();
            let entry = if family == "h3-image" {
                let transformer = root.join("transformer_diffusers");
                let vae = root.join("vae_diffusers");
                sparse_weight(&transformer.join("model.safetensors"), 512 * mib, "{}");
                sparse_weight(&vae.join("model.safetensors"), 128 * mib, "{}");
                ModelEntryConfig { path: Some(root.to_path_buf()), tokenizer: Some(tokenizer), ..Default::default() }
            } else {
                ModelEntryConfig {
                    path: Some(dit),
                    text_encoder: Some(te),
                    vae: Some(vae),
                    tokenizer: Some(tokenizer),
                    t5_tokenizer: Some(t5),
                    ..Default::default()
                }
            };
            let spec = ModelSpec::from_config_entry("image", &entry, &Config::default()).unwrap();
            assert_eq!(spec.kind, ModelKind::Image);
            assert_eq!(spec.family, family);
            assert_eq!(spec.residency_mode, ResidencyMode::StagedStreaming);
            let wired = 1024 * mib;
            assert_eq!(spec.full_wired_bytes, wired);
            assert_eq!(spec.full_peak_bytes, wired + wired / 3);
            let fp = spec.disk_fingerprint.unwrap();
            assert!(fp.entries.iter().any(|(path, _)| path.ends_with("model-00002.safetensors")));
            assert!(!fp.has_changed());

            fs::remove_file(root.join("blobs/model-00002.safetensors")).unwrap();
            let fault = ModelSpec::from_config_entry("image", &entry, &Config::default()).unwrap_err();
            assert_eq!(fault.code, "invalid_config");
            assert!(fault.message.contains("model-00002.safetensors"));
        }
    }

    #[test]
    fn weight_estimates_report_dangling_shards() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("broken.safetensors");
        std::os::unix::fs::symlink("absent", &path).unwrap();

        for component in [temp.path(), &path] {
            let err = directory_weight_bytes(component).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::NotFound);
            assert!(err.to_string().contains("broken.safetensors"));
        }
    }

    #[test]
    fn deepseek_fingerprint_tracks_indexed_shards_and_skips_dangling_engram() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let shard = root.join("weights/layers/model-00001.safetensors");
        let shard_size = 96 << 20;
        sparse_weight(&shard, shard_size, "{}");
        std::os::unix::fs::symlink("absent", root.join("unused.safetensors")).unwrap();
        fs::write(root.join("config.json"), r#"{"text_config":{"model_type":"deepseek_v41"}}"#).unwrap();
        fs::write(
            root.join("model.safetensors.index.json"),
            r#"{"weight_map":{"layers.0.weight":"weights/layers/model-00001.safetensors"}}"#,
        ).unwrap();
        let engram = root.join("engram/table.safetensors");
        fs::create_dir(engram.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink("absent", &engram).unwrap();
        let entry = ModelEntryConfig {
            path: Some(root.to_path_buf()),
            kind: ModelKindConfig::Text,
            ..Default::default()
        };
        let config = Config::default();

        let spec = ModelSpec::from_config_entry("deepseek", &entry, &config).unwrap();
        assert_eq!(spec.full_wired_bytes, shard_size);
        let original = spec.disk_fingerprint.unwrap();
        assert!(original.entries.iter().any(|(path, _)| path == &shard));
        assert!(original.entries.iter().all(|(path, _)| path != &engram));
        assert!(!original.has_changed());

        let replacement = root.join("replacement");
        sparse_weight(&replacement, shard_size, "{}");
        fs::rename(&replacement, &shard).unwrap();
        assert!(original.has_changed());
        let new = DiskFingerprint::capture(root).unwrap();
        assert_ne!(original.weights_digest, new.weights_digest);

        fs::write(engram.parent().unwrap().join("absent"), "engram weights").unwrap();
        assert!(new.has_changed());
        assert!(
            DiskFingerprint::capture(root).unwrap().entries.iter().any(|(path, _)| path == &engram)
        );

        std::os::unix::fs::symlink("absent", &replacement).unwrap();
        fs::rename(&replacement, &shard).unwrap();
        let fault = ModelSpec::from_config_entry("deepseek", &entry, &config).unwrap_err();
        assert_eq!(fault.code, "invalid_config");
        assert!(fault.message.contains("weights/layers/model-00001.safetensors"));
    }

    #[test]
    fn fingerprints_track_engram_and_hash_file_aliases_once() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let engram = root.join("engram/table.safetensors");
        sparse_weight(&engram, 64, "{}");
        let transformer = root.join("diffusion_models");
        fs::create_dir(&transformer).unwrap();
        let first = transformer.join("dit.safetensors");
        let alias = transformer.join("alias.safetensors");
        fs::write(&first, "weights").unwrap();
        fs::hard_link(first, alias).unwrap();

        let fingerprint = DiskFingerprint::capture(root).unwrap();
        assert_eq!(fingerprint.entries.len(), 2);
        assert!(!fingerprint.has_changed());
        fs::write(engram, "changed").unwrap();
        assert!(fingerprint.has_changed());
        assert_ne!(fingerprint.weights_digest, DiskFingerprint::capture(root).unwrap().weights_digest);
    }

    fn write_synthetic_dflash2_dir(
        dir: &Path,
        hidden_size: usize,
        license: &str,
    ) {
        use std::io::Write;

        fs::create_dir_all(dir).unwrap();
        let cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "license": license,
            "num_hidden_layers": 1,
            "block_size": 8,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "sliding_window": 128,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 4,
            "vocab_size": 256,
            "mask_token_id": 1,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "is_causal": false,
            "target_layer_ids": [0, 1]
        });
        fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let d = hidden_size;
        let i = hidden_size * 2;
        let q_dim = 2 * 64;
        let kv_dim = 64;
        let tap_in_dim = 2 * d;
        let conv_proj_dim = 2 * 2 * (d / 16);
        let tensors: Vec<(String, Vec<usize>)> = vec![
            ("fc.weight".into(), vec![d, tap_in_dim]),
            ("hidden_norm.weight".into(), vec![d]),
            ("norm.weight".into(), vec![d]),
            ("candidate_selector.hidden_projection.weight".into(), vec![16, d]),
            ("candidate_selector.predecessor_codebook".into(), vec![256, 16]),
            ("candidate_selector.successor_codebook".into(), vec![256, 16]),
            ("layers.0.input_layernorm.weight".into(), vec![d]),
            ("layers.0.attention_conv.base_kernel".into(), vec![2, 2, d]),
            ("layers.0.attention_conv.kernel_projection.weight".into(), vec![conv_proj_dim, d]),
            ("layers.0.self_attn.q_proj.weight".into(), vec![q_dim, d]),
            ("layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, d]),
            ("layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, d]),
            ("layers.0.self_attn.o_proj.weight".into(), vec![d, q_dim]),
            ("layers.0.self_attn.q_norm.weight".into(), vec![64]),
            ("layers.0.self_attn.k_norm.weight".into(), vec![64]),
            ("layers.0.post_attention_layernorm.weight".into(), vec![d]),
            ("layers.0.mlp_conv.base_kernel".into(), vec![2, 2, d]),
            ("layers.0.mlp_conv.kernel_projection.weight".into(), vec![conv_proj_dim, d]),
            ("layers.0.mlp.gate_proj.weight".into(), vec![i, d]),
            ("layers.0.mlp.up_proj.weight".into(), vec![i, d]),
            ("layers.0.mlp.down_proj.weight".into(), vec![d, i]),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape) in &tensors {
            let elems: usize = shape.iter().product();
            let end = offset + elems * 2;
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, end]
                }),
            );
            offset = end;
        }
        let mut hbytes = serde_json::Value::Object(header).to_string().into_bytes();
        while hbytes.len() % 8 != 0 {
            hbytes.push(b' ');
        }
        let mut file = File::create(dir.join("model.safetensors")).unwrap();
        file.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&hbytes).unwrap();
        file.set_len(8 + hbytes.len() as u64 + offset as u64).unwrap();
    }

    #[test]
    fn draft_model_adds_weights_and_lane_overhead_to_spec_and_rejects_incompatible() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir_all(&target).unwrap();
        let target_cfg = serde_json::json!({
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 256,
                "max_position_embeddings": 4096,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": false,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_interleaved": false,
                    "mrope_section": [2, 3, 3]
                }
            }
        });
        fs::write(target.join("config.json"), serde_json::to_vec(&target_cfg).unwrap()).unwrap();
        sparse_weight(&target.join("model.safetensors"), 128 << 20, "{}");

        let draft = temp.path().join("draft_ok");
        write_synthetic_dflash2_dir(&draft, 128, "Apache-2.0");

        let base_entry = ModelEntryConfig {
            path: Some(target.clone()),
            kind: ModelKindConfig::Text,
            ..Default::default()
        };
        let cfg = Config::default();
        let base_spec = ModelSpec::from_config_entry("qwen", &base_entry, &cfg).unwrap();

        let q4_entry = ModelEntryConfig {
            draft_model: Some(draft.clone()),
            draft_quant: Some(vesperforge::dflash2::DraftQuant::Q4),
            ..base_entry.clone()
        };
        let bf16_entry = ModelEntryConfig {
            draft_model: Some(draft.clone()),
            draft_quant: Some(vesperforge::dflash2::DraftQuant::Bf16),
            ..base_entry.clone()
        };
        let q4_spec = ModelSpec::from_config_entry("qwen", &q4_entry, &cfg).unwrap();
        let bf16_spec = ModelSpec::from_config_entry("qwen", &bf16_entry, &cfg).unwrap();

        let manifest = vesperforge::dflash2::load_and_validate_manifest(&draft, false).unwrap();
        let q4_budget = vesperforge::dflash2::estimate_memory_budget(
            &manifest.config,
            vesperforge::dflash2::DraftQuant::Q4,
        )
        .unwrap();
        let bf16_budget = vesperforge::dflash2::estimate_memory_budget(
            &manifest.config,
            vesperforge::dflash2::DraftQuant::Bf16,
        )
        .unwrap();
        assert_eq!(q4_spec.full_wired_bytes, base_spec.full_wired_bytes + q4_budget.weights_bytes);
        assert_eq!(bf16_spec.full_wired_bytes, base_spec.full_wired_bytes + bf16_budget.weights_bytes);
        assert!(bf16_spec.full_wired_bytes > q4_spec.full_wired_bytes);
        let (base_with_mtp, _) =
            vesperforge::load_policy::qwen_dense_lane_memory(&target_cfg, true).unwrap();
        let (base_without_mtp, _) =
            vesperforge::load_policy::qwen_dense_lane_memory(&target_cfg, false).unwrap();
        assert_eq!(base_spec.lane_base_bytes, base_with_mtp);
        assert_eq!(
            q4_spec.lane_base_bytes,
            base_without_mtp + q4_budget.ring_kv_bytes_per_stream + q4_budget.tap_buf_bytes
        );
        // Explicit lane_base_bytes override still adds external draft per-lane buffers on top.
        let override_entry = ModelEntryConfig {
            lane_base_bytes: Some(128 << 20),
            ..q4_entry.clone()
        };
        let override_spec = ModelSpec::from_config_entry("qwen", &override_entry, &cfg).unwrap();
        assert_eq!(
            override_spec.lane_base_bytes,
            (128 << 20) + q4_budget.ring_kv_bytes_per_stream + q4_budget.tap_buf_bytes
        );

        // Disk fingerprint tracks the draft directory including LICENSE and detects license edits.
        fs::write(draft.join("LICENSE"), "Apache License\nVersion 2.0, January 2004\n").unwrap();
        let licensed_spec = ModelSpec::from_config_entry("qwen", &q4_entry, &cfg).unwrap();
        let fp = licensed_spec.disk_fingerprint.as_ref().unwrap();
        assert!(fp.entries.iter().any(|(path, _)| path == &draft.join("LICENSE")));
        assert!(!fp.has_changed());
        fs::write(draft.join("LICENSE"), "Creative Commons Attribution-NonCommercial 4.0 (CC-BY-NC-4.0)\n").unwrap();
        assert!(fp.has_changed());
        let lic_err = ModelSpec::from_config_entry("qwen", &q4_entry, &cfg).unwrap_err();
        assert_eq!(lic_err.code, "invalid_config");

        // Mismatched hidden_size is rejected with invalid_config.
        let bad_hidden = temp.path().join("draft_bad_hidden");
        write_synthetic_dflash2_dir(&bad_hidden, 256, "Apache-2.0");
        let bad_entry = ModelEntryConfig {
            draft_model: Some(bad_hidden),
            ..base_entry.clone()
        };
        let err = ModelSpec::from_config_entry("qwen", &bad_entry, &cfg).unwrap_err();
        assert_eq!(err.code, "invalid_config");

        // Disallowed CC-BY-NC license is rejected with invalid_config.
        let bad_license = temp.path().join("draft_bad_license");
        write_synthetic_dflash2_dir(&bad_license, 128, "CC-BY-NC-4.0");
        let bad_lic_entry = ModelEntryConfig {
            draft_model: Some(bad_license),
            ..base_entry.clone()
        };
        let err = ModelSpec::from_config_entry("qwen", &bad_lic_entry, &cfg).unwrap_err();
        assert_eq!(err.code, "invalid_config");

        // Missing draft path is rejected with invalid_config.
        let missing_entry = ModelEntryConfig {
            draft_model: Some(temp.path().join("does-not-exist")),
            ..base_entry
        };
        let err = ModelSpec::from_config_entry("qwen", &missing_entry, &cfg).unwrap_err();
        assert_eq!(err.code, "invalid_config");
    }

    #[test]
    fn streaming_budget_curve_matches_cpp_knots() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        assert_eq!(image_streaming_resident_budget_bytes(0), 0);
        assert_eq!(image_streaming_resident_budget_bytes(8 * GIB), (8 * GIB / 100) * 75);
        assert_eq!(image_streaming_resident_budget_bytes(10 * GIB), (10 * GIB / 100) * 75);
        assert_eq!(image_streaming_resident_budget_bytes(12 * GIB), (12 * GIB / 10) * 7);
        assert_eq!(image_streaming_resident_budget_bytes(16 * GIB), 12 * GIB);
        assert_eq!(image_streaming_resident_budget_bytes(21 * GIB), (21 * GIB / 100) * 88);
        assert_eq!(image_streaming_resident_budget_bytes(24 * GIB), (24 * GIB / 100) * 88);
        assert_eq!(image_streaming_resident_budget_bytes(48 * GIB), (48 * GIB / 100) * 88);

        // Midpoint of 10..12 GiB: 7.5 GiB -> 8.4 GiB gives 7.95 GiB.
        let b10 = (10 * GIB / 100) * 75;
        let b12 = (12 * GIB / 10) * 7;
        assert_eq!(image_streaming_resident_budget_bytes(11 * GIB), b10 + (b12 - b10) / 2);

        // Midpoint of 12..16 GiB: 8.4 GiB -> 12.0 GiB gives 10.2 GiB.
        let b16 = 12 * GIB;
        assert_eq!(image_streaming_resident_budget_bytes(14 * GIB), b12 + (b16 - b12) / 2);

        // Monotonicity across 0..=64 GiB in 512 MiB increments.
        let mut prev = 0u64;
        for step in 0..=128u64 {
            let cap = step * 512 * MIB;
            let budget = image_streaming_resident_budget_bytes(cap);
            assert!(budget >= prev, "budget decreased at cap={cap}: {budget} < {prev}");
            assert!(budget <= cap, "budget exceeded cap={cap}: {budget}");
            prev = budget;
        }
    }

    fn write_embed_test_shard(path: &Path, tensors: &[(&str, &str, &[u64], u64)]) {
        let mut offset = 0;
        let mut header = serde_json::Map::new();
        for &(name, dtype, shape, bytes) in tensors {
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let header = serde_json::Value::Object(header).to_string();
        sparse_weight(path, 8 + header.len() as u64 + offset, &header);
    }

    #[test]
    fn embed_admission_qwen3_uses_indexed_shards_and_prefix_priority() {
        const WEIGHT: &str = "model.language_model.embed_tokens.weight";
        const SCALE: &str = "model.language_model.embed_tokens.weight_scale";
        const QUANT: &str = "model.language_model.embed_tokens.comfy_quant";
        const LAYER: &str = "model.language_model.layers.0.weight";
        const LOWER_WEIGHT: &str = "embed_tokens.weight";
        type Tensor = (&'static str, &'static str, &'static [u64], u64);
        let dense: Tensor = (WEIGHT, "BF16", &[8, 16], 256);
        let int8: Tensor = (WEIGHT, "I8", &[8, 16], 128);
        let scale: Tensor = (SCALE, "F32", &[8], 32);
        let quant: Tensor = (QUANT, "U8", &[16], 16);
        let layer_bytes = 128 << 20;
        let other: Tensor = (LAYER, "F16", &[16384, 4096], 128 << 20);
        let lower: Tensor = (LOWER_WEIGHT, "F16", &[8, 16], 256);
        let cases: &[(&str, Tensor, &[Tensor], u64)] = &[
            ("dense", dense, &[], 256),
            ("int8", int8, &[scale, quant], 128),
            ("bare int8", int8, &[], 0),
            ("int8 with only scales", int8, &[scale], 0),
            ("int8 with only quant metadata", int8, &[quant], 0),
            (
                "invalid int8 scale",
                int8,
                &[(SCALE, "F32", &[2], 8), quant],
                0,
            ),
            (
                "invalid int8 metadata",
                int8,
                &[scale, (QUANT, "I8", &[16], 16)],
                0,
            ),
            (
                "affine",
                dense,
                &[(
                    "model.language_model.embed_tokens.scales",
                    "BF16",
                    &[8, 1],
                    16,
                )],
                0,
            ),
            ("duplicate", dense, &[dense], 0),
            (
                "unknown",
                dense,
                &[(
                    "model.language_model.embed_tokens.global_scale",
                    "F32",
                    &[1],
                    4,
                )],
                0,
            ),
            ("lower priority", dense, &[lower], 256),
            ("invalid rank", (WEIGHT, "BF16", &[128], 256), &[lower], 0),
            ("invalid byte count", (WEIGHT, "F16", &[8, 16], 255), &[], 0),
            (
                "invalid dimension",
                (WEIGHT, "F16", &[1, i32::MAX as u64 + 1], 256),
                &[],
                0,
            ),
            ("unsupported dtype", (WEIGHT, "U32", &[8, 8], 256), &[], 0),
        ];
        for (name, weight, extras, expected) in cases {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let te = root.join("text_encoder");
            let dit = root.join("transformer.safetensors");
            let vae = root.join("vae.safetensors");
            let tokenizer = root.join("tokenizer.json");
            write_embed_test_shard(&te.join("a.safetensors"), &[*weight]);
            let second = [other]
                .into_iter()
                .chain(extras.iter().copied())
                .collect::<Vec<_>>();
            write_embed_test_shard(&te.join("b.safetensors"), &second);
            let mut weight_map = serde_json::Map::new();
            weight_map.insert(WEIGHT.into(), "a.safetensors".into());
            for &(key, ..) in &second {
                if key != WEIGHT {
                    weight_map.insert(key.into(), "b.safetensors".into());
                }
            }
            fs::write(
                te.join("model.safetensors.index.json"),
                serde_json::json!({
                    "weight_map": weight_map,
                })
                .to_string(),
            )
            .unwrap();
            // An unreferenced shard must not change the selected prefix or become a duplicate.
            write_embed_test_shard(&te.join("stale.safetensors"), &[dense]);
            sparse_weight(
                &dit,
                128,
                r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#,
            );
            sparse_weight(&vae, 128, "{}");
            fs::write(&tokenizer, "{}").unwrap();
            // H3's manifest checks INT8 companions per file and rejects duplicate
            // keys even in unreferenced shards. Exercise the admission estimate
            // with resolved paths so these cases reach its cross-shard scanner.
            let h3 = StagedImagePaths::H3(H3CheckpointPaths {
                transformer: dit.clone(),
                text_encoder: te.clone(),
                vae: vae.clone(),
                tokenizer: tokenizer.clone(),
            });
            let h3_profile = inspect_header_estimates(
                root,
                ModelKind::Image,
                &ModelEntryConfig::default(),
                Some(&h3),
                None,
            )
            .unwrap()
            .image_profile
            .unwrap();
            let krea = ModelEntryConfig {
                path: Some(dit),
                kind: crate::config::ModelKindConfig::Krea2,
                text_encoder: Some(te),
                vae: Some(vae),
                tokenizer: Some(tokenizer),
                ..Default::default()
            };
            let krea_profile = ModelSpec::from_config_entry("krea2", &krea, &Config::default())
                .unwrap()
                .image_profile
                .unwrap();
            for (family, profile) in [("h3-image", h3_profile), ("krea2", krea_profile)] {
                assert!(profile.text_encoder_streamable);
                assert_eq!(
                    profile.text_encoder_embed_bytes, *expected,
                    "{family} {name}"
                );
                let budget = DualGateBudget::for_host_memory(16 << 30);
                let memory = staged_image_streaming_memory_with_overrides(
                    &profile,
                    &budget,
                    None,
                    StreamingEnvOverrides::default(),
                );
                assert_eq!(
                    memory.wired,
                    profile.text_encoder_bytes - expected,
                    "{family} {name}"
                );
                if *name == "int8" {
                    assert_eq!(memory.wired, layer_bytes + 32 + 16);
                }
            }
        }
    }

    #[test]
    fn embed_admission_moss_requires_single_file_and_valid_dense_or_q4() {
        const W: &str = "model.language_model.embed_tokens.weight";
        const S: &str = "model.language_model.embed_tokens.scales";
        const B: &str = "model.language_model.embed_tokens.biases";
        const CQ: &str = "model.language_model.embed_tokens.comfy_quant";
        let dense = (W, "BF16", &[8, 64][..], 1024);
        let q4 = (W, "U32", &[8, 8][..], 256);
        let q8 = (W, "U32", &[8, 16][..], 512);
        let scale = (S, "BF16", &[8, 1][..], 16);
        let bias = (B, "BF16", &[8, 1][..], 16);
        let norm = ("model.language_model.norm.weight", "BF16", &[64][..], 128);
        let other = (
            "model.language_model.layers.0.weight",
            "BF16",
            &[16384, 4096][..],
            128 << 20,
        );
        for (name, tensors, expected) in [
            ("dense", vec![dense], 1024),
            ("q4", vec![q4, scale, bias], 288),
            ("q8", vec![q8, scale, bias], 0),
            (
                "group 32 q8",
                vec![q8, (S, "BF16", &[8, 2], 32), (B, "BF16", &[8, 2], 32)],
                0,
            ),
            ("dense width mismatch", vec![(W, "BF16", &[8, 32], 512)], 0),
            ("missing bias", vec![q4, scale], 0),
            (
                "different dtype",
                vec![q4, scale, (B, "F16", &[8, 1], 16)],
                0,
            ),
            (
                "different row count",
                vec![q4, scale, (B, "BF16", &[4, 1], 8)],
                0,
            ),
            ("unknown", vec![dense, (CQ, "U8", &[1], 1)], 0),
        ] {
            let temp = tempfile::tempdir().unwrap();
            let shard = temp.path().join("text.safetensors");
            let tensors = [other, norm].into_iter().chain(tensors).collect::<Vec<_>>();
            write_embed_test_shard(&shard, &tensors);
            let scan = inspect_text_encoder_weights(&shard, TextEncoderFilter::Moss)
                .unwrap()
                .unwrap();
            assert_eq!(scan.streamable_embed_bytes, expected, "{name}");
            let dir_scan = inspect_text_encoder_weights(temp.path(), TextEncoderFilter::Moss)
                .unwrap()
                .unwrap();
            assert_eq!(dir_scan.kept, scan.kept);
            assert_eq!(dir_scan.streamable_embed_bytes, 0, "{name}");

            let profile = ImageComponentProfile {
                text_encoder_bytes: scan.kept,
                text_encoder_embed_bytes: scan.streamable_embed_bytes,
                text_encoder_layer_bytes: scan.layer_bytes,
                text_encoder_streamable: true,
                transformer_bytes: 0,
                transformer_convrot_savings_bytes: 0,
                transformer_convrot_max_block_bytes: 0,
                transformer_streamable: false,
                transformer_stream_floor_bytes: 0,
                transformer_stream_activation_floor_bytes: 0,
                transformer_lora_merge_scratch_bytes: 0,
                vae_bytes: 0,
                aux_stage_bytes: 0,
                vae_coresident_with_transformer: true,
                explicit_lane_override: false,
                explicit_wired_override: false,
                explicit_peak_override: false,
                explicit_lane_base: false,
                anima_dit: None,
            };
            let budget = DualGateBudget::for_host_memory(16 << 30);
            for (working_set, force_resident, deducted) in [
                (None, false, expected),
                (None, true, 0),
                (Some(0), false, 0),
            ] {
                let memory = staged_image_streaming_memory_with_overrides(
                    &profile,
                    &budget,
                    working_set,
                    StreamingEnvOverrides {
                        te_embed_force_resident: force_resident,
                        ..Default::default()
                    },
                );
                assert_eq!(memory.wired, scan.kept - deducted, "{name}");
                assert_eq!(memory.peak, memory.wired + (64 << 20), "{name}");
            }
        }
    }

    #[test]
    fn embed_admission_layer_streaming_uses_native_byte_lower_bound() {
        const GIB: u64 = 1 << 30;
        let temp = tempfile::tempdir().unwrap();
        let shard = temp.path().join("text.safetensors");
        let layer_end = 9 * GIB - 8192;
        let embedding_end = 11 * GIB;
        let header = format!(
            r#"{{"\u006dodel.language_model.layers.0.weight":{{"dtype":"BF16","shape":[1179647,4096],"data_offsets":[0,{layer_end}]}},"model.language_model.norm.weight":{{"dtype":"BF16","shape":[4096],"data_offsets":[{layer_end},{}]}},"model.language_model.embed_tokens.weight":{{"dtype":"BF16","shape":[262144,4096],"data_offsets":[{},{embedding_end}]}}}}"#,
            9 * GIB,
            9 * GIB,
        );
        sparse_weight(&shard, 8 + header.len() as u64 + embedding_end, &header);
        let moss = inspect_text_encoder_weights(&shard, TextEncoderFilter::Moss)
            .unwrap()
            .unwrap();
        assert_eq!(moss.streamable_embed_bytes, 0);
        assert_eq!(moss.layer_bytes, 9 * GIB);

        write_embed_test_shard(
            &shard,
            &[
                (
                    "model.layers.0.weight",
                    "BF16",
                    &[969900, 4096],
                    969900 * 8192,
                ),
                ("model.embed_tokens.weight", "I8", &[262144, 4096], GIB),
                ("model.embed_tokens.weight_scale", "F32", &[262144], 1 << 20),
                ("model.embed_tokens.comfy_quant", "U8", &[64], 64),
            ],
        );
        let qwen = inspect_text_encoder_weights(
            &shard,
            TextEncoderFilter::Qwen3 {
                keep_layers: 35,
                keep_final_norm: false,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(qwen.streamable_embed_bytes, GIB);
        assert_eq!(qwen.layer_bytes, 969900 * 8192);

        let budget = DualGateBudget::for_host_memory(16 * GIB);
        for (moss, scan) in [(true, moss), (false, qwen)] {
            let profile = ImageComponentProfile {
                text_encoder_bytes: scan.kept,
                text_encoder_embed_bytes: scan.streamable_embed_bytes,
                text_encoder_layer_bytes: scan.layer_bytes,
                text_encoder_streamable: true,
                transformer_bytes: 0,
                transformer_convrot_savings_bytes: 0,
                transformer_convrot_max_block_bytes: 0,
                transformer_streamable: false,
                transformer_stream_floor_bytes: 0,
                transformer_stream_activation_floor_bytes: 0,
                transformer_lora_merge_scratch_bytes: 0,
                vae_bytes: 0,
                aux_stage_bytes: 0,
                vae_coresident_with_transformer: moss,
                explicit_lane_override: false,
                explicit_wired_override: false,
                explicit_peak_override: false,
                explicit_lane_base: false,
                anima_dit: None,
            };
            let resident = staged_image_streaming_memory_with_overrides(
                &profile,
                &budget,
                Some(12 * GIB),
                StreamingEnvOverrides::default(),
            );
            assert_eq!(resident.wired, scan.kept - scan.streamable_embed_bytes);
        }
    }

    #[test]
    fn embed_admission_rejects_duplicate_keys_in_moss_headers() {
        let temp = tempfile::tempdir().unwrap();
        let shard = temp.path().join("text.safetensors");
        let norm = r#""model.language_model.norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]}"#;
        let weight = r#""model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[4,2],"data_offsets":[0,16]}"#;
        let duplicate_dtype =
            weight.replace(r#""dtype":"BF16""#, r#""dtype":"BF16","dtype":"BF16""#);
        for weights in [
            weight.to_owned(),
            duplicate_dtype,
            format!("{weight},{weight}"),
        ] {
            let header = format!("{{{weights},{norm}}}");
            sparse_weight(&shard, 8 + header.len() as u64 + 20, &header);
            let scan = inspect_text_encoder_weights(&shard, TextEncoderFilter::Moss).unwrap();
            if weights == weight {
                assert_eq!(scan.unwrap().streamable_embed_bytes, 16);
            } else {
                assert!(scan.is_none());
            }
        }
    }

    #[test]
    fn embed_admission_rejects_ambiguous_qwen3_indexes() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        write_embed_test_shard(
            &dir.join("a.safetensors"),
            &[("model.embed_tokens.weight", "F16", &[4, 2], 16)],
        );
        write_embed_test_shard(
            &dir.join("b.safetensors"),
            &[("model.embed_tokens.weight", "U32", &[4, 2], 32)],
        );
        let index = dir.join("model.safetensors.index.json");
        let filter = TextEncoderFilter::Qwen3 {
            keep_layers: 35,
            keep_final_norm: false,
        };
        for raw in [
            r#"{"metadata":{"weight_map":{"model.embed_tokens.weight":"b.safetensors"}},"weight_map":{"model.embed_tokens.weight":"a.safetensors"}}"#,
            r#"{"weight_map":{"model.embed_tokens.weight":"b.safetensors","model.embed_tokens.weight":"a.safetensors"}}"#,
            r#"{"weight_map":{"model.embed_tokens.weight":"\u0061.safetensors"}}"#,
            r#"{"weight_map":{"model.embed_tokens.weight":"}.safetensors"}}"#,
        ] {
            fs::write(&index, raw).unwrap();
            assert!(
                inspect_text_encoder_weights(dir, filter).unwrap().is_none(),
                "{raw}"
            );
        }
    }

    #[test]
    fn embed_admission_anima_preserves_encoder_disk_total() {
        const EMBED: &str = "model.embed_tokens.weight";
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let shard = te.join("model.safetensors");
        let index = te.join("model.safetensors.index.json");
        let vae = root.join("vae.safetensors");
        let tokenizer = root.join("tokenizer.json");
        let t5_tokenizer = root.join("t5_tokenizer.json");
        sparse_weight(&dit, 128, r#"{"net.llm_adapter.weight": {}}"#);
        sparse_weight(&vae, 128, "{}");
        fs::write(&tokenizer, "{}").unwrap();
        fs::write(&t5_tokenizer, "{}").unwrap();
        write_embed_test_shard(
            &shard,
            &[
                (EMBED, "F16", &[16, 64], 2048),
                ("model.layers.35.weight", "BF16", &[16384, 4096], 128 << 20),
            ],
        );
        let bytes = fs::metadata(&shard).unwrap().len();
        for path in [&shard, &te] {
            let entry = ModelEntryConfig {
                path: Some(dit.clone()),
                text_encoder: Some(path.clone()),
                vae: Some(vae.clone()),
                tokenizer: Some(tokenizer.clone()),
                t5_tokenizer: Some(t5_tokenizer.clone()),
                ..Default::default()
            };
            let spec = ModelSpec::from_config_entry("anima", &entry, &Config::default()).unwrap();
            let profile = spec.image_profile.as_ref().unwrap();
            assert_eq!(profile.text_encoder_bytes, bytes);
            assert_eq!(profile.text_encoder_embed_bytes, 2048);
            assert!(!profile.text_encoder_streamable);
            let budget = DualGateBudget::for_host_memory(16 << 30);
            let memory = staged_image_streaming_memory_with_overrides(
                &profile,
                &budget,
                None,
                StreamingEnvOverrides::default(),
            );
            assert_eq!(memory.wired, bytes - 2048);
        }

        for (index_contents, expected) in [
            (
                r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#,
                2048,
            ),
            (
                r#"{"weight_map":{"model.embed_tokens.weight":"../model.safetensors"}}"#,
                0,
            ),
            (
                r#"{"weight_map":{"model.embed_tokens.weight":"missing.safetensors"}}"#,
                0,
            ),
            (
                r#"{"weight_map":{"model.layers.35.weight":"model.safetensors"}}"#,
                0,
            ),
            ("{", 0),
        ] {
            fs::write(&index, index_contents).unwrap();
            assert_eq!(inspect_anima_streamable_embed_bytes(&te).unwrap(), expected);
        }
        fs::remove_file(index).unwrap();
        fs::write(te.join("model.gguf"), "GGUF").unwrap();
        assert_eq!(inspect_anima_streamable_embed_bytes(&te).unwrap(), 0);
        fs::remove_file(te.join("model.gguf")).unwrap();
        fs::write(te.join("broken.safetensors"), "bad").unwrap();
        assert_eq!(inspect_anima_streamable_embed_bytes(&te).unwrap(), 0);
    }

    #[test]
    fn h3_and_krea2_streaming_envelopes_unlock_16g_and_32g() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let te_header = |size: u64| {
            format!(
                r#"{{"model.language_model.layers.0.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[0,{size}]}}}}"#
            )
        };
        let h3_te_hdr = te_header(8 * GIB);
        let h3_root = temp.path().join("h3");
        sparse_weight(&h3_root.join("transformer_diffusers/model.safetensors"), 22 * GIB, "{}");
        sparse_weight(
            &h3_root.join("text_encoder/model.safetensors"),
            8 * GIB + 8 + h3_te_hdr.len() as u64,
            &h3_te_hdr,
        );
        sparse_weight(&h3_root.join("vae_diffusers/model.safetensors"), 512 * MIB, "{}");
        fs::write(h3_root.join("tokenizer.json"), "{}").unwrap();
        let h3_entry = ModelEntryConfig {
            path: Some(h3_root.clone()),
            tokenizer: Some(h3_root.join("tokenizer.json")),
            ..Default::default()
        };
        let h3_spec = ModelSpec::from_config_entry("h3", &h3_entry, &Config::default()).unwrap();
        assert_eq!(h3_spec.family, "h3-image");
        let h3_profile = h3_spec.image_profile.as_ref().expect("h3 profile");
        assert!(h3_profile.transformer_streamable);
        assert!(h3_profile.text_encoder_streamable);
        assert_eq!(h3_profile.transformer_bytes, 22 * GIB);
        assert_eq!(h3_profile.text_encoder_bytes, 8 * GIB);
        assert_eq!(h3_profile.vae_bytes, 512 * MIB);
        assert_eq!(h3_profile.aux_stage_bytes, 0);
        assert!(!h3_profile.explicit_lane_override);
        // full_wired/full_peak preserve the legacy unstreamed formula.
        assert_eq!(h3_spec.full_wired_bytes, 22 * GIB);
        assert_eq!(h3_spec.full_peak_bytes, 22 * GIB + (22 * GIB) / 3);

        let budget_32g = DualGateBudget::for_host_memory(32 * GIB);
        let h3_unstreamed = h3_spec.image_lane_memory(ResidencyMode::StagedStreaming);
        assert!(h3_unstreamed.peak > budget_32g.policy_cap_bytes);
        let h3_32g = h3_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_32g));
        assert!(h3_32g.wired <= budget_32g.metal_cap_bytes);
        assert!(h3_32g.peak <= budget_32g.policy_cap_bytes);

        // Tiny 6G host still fails closed on H3 dit_floor.
        let budget_6g = DualGateBudget::for_host_memory(6 * GIB);
        let h3_6g = h3_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_6g));
        assert!(h3_6g.wired > budget_6g.metal_cap_bytes);

        // Krea 2 int8_convrot (12 GiB DiT + 8 GiB TE + 512 MiB VAE) unlocks 16G.
        let krea_root = temp.path().join("krea2");
        let krea_dit = krea_root.join("transformer.safetensors");
        let krea_te = krea_root.join("text_encoder");
        let krea_vae = krea_root.join("vae.safetensors");
        let krea_tok = krea_root.join("tokenizer.json");
        sparse_weight(
            &krea_dit,
            12 * GIB,
            r#"{"model.diffusion_model.txtfusion.layerwise_blocks.0.weight": {}}"#,
        );
        let krea_te_hdr = te_header(8 * GIB);
        sparse_weight(
            &krea_te.join("model.safetensors"),
            8 * GIB + 8 + krea_te_hdr.len() as u64,
            &krea_te_hdr,
        );
        sparse_weight(&krea_vae, 512 * MIB, "{}");
        fs::write(&krea_tok, "{}").unwrap();
        let krea_entry = ModelEntryConfig {
            path: Some(krea_dit),
            text_encoder: Some(krea_te),
            vae: Some(krea_vae),
            tokenizer: Some(krea_tok),
            ..Default::default()
        };
        let krea_spec = ModelSpec::from_config_entry("krea2", &krea_entry, &Config::default()).unwrap();
        assert_eq!(krea_spec.family, "krea2");
        assert!(krea_spec.image_profile.as_ref().unwrap().transformer_streamable);
        assert!(krea_spec.image_profile.as_ref().unwrap().text_encoder_streamable);

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let krea_unstreamed = krea_spec.image_lane_memory(ResidencyMode::StagedStreaming);
        assert!(krea_unstreamed.wired > budget_16g.metal_cap_bytes);
        let krea_16g = krea_spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(krea_16g.wired <= budget_16g.metal_cap_bytes);
        assert!(krea_16g.peak <= budget_16g.policy_cap_bytes);
    }

    #[test]
    fn moss_staged_streaming_excludes_unloaded_text_encoder_and_preserves_resident_dit() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let moss_root = temp.path().join("moss");
        let te_header = format!(
            r#"{{"model.language_model.layers.0.weight":{{"dtype":"BF16","shape":[1],"data_offsets":[0,{}]}}}}"#,
            8 * GIB
        );
        sparse_weight(&moss_root.join("transformer/model.safetensors"), 9 * GIB, "{}");
        sparse_weight(&moss_root.join("vae/model.safetensors"), 512 * MIB, "{}");
        sparse_weight(
            &moss_root.join("text_encoder/model.safetensors"),
            8 * GIB + 8 + te_header.len() as u64,
            &te_header,
        );
        fs::create_dir_all(moss_root.join("tokenizer")).unwrap();
        fs::write(moss_root.join("tokenizer/tokenizer.json"), "{}").unwrap();
        let entry = ModelEntryConfig {
            path: Some(moss_root),
            kind: ModelKindConfig::MossImage,
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("moss", &entry, &Config::default()).unwrap();
        assert_eq!(spec.family, "moss-image");
        let profile = spec.image_profile.as_ref().expect("moss profile");
        assert!(!profile.transformer_streamable);
        assert_eq!(profile.transformer_bytes, 9 * GIB);
        assert_eq!(profile.vae_bytes, 512 * MIB);
        assert_eq!(profile.text_encoder_bytes, 8 * GIB);
        assert_eq!(profile.aux_stage_bytes, 0);

        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        assert_eq!(spec.effective_residency_mode(&budget_16g), ResidencyMode::StagedStreaming);
        // StagedStreaming excludes unloaded TE from DiT+VAE stage: 9.5 GiB wired, 11.5 GiB peak.
        let staged = spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert_eq!(staged.wired, 9 * GIB + 512 * MIB);
        assert_eq!(staged.peak, 9 * GIB + 512 * MIB + 2 * GIB);
        assert!(staged.wired <= budget_16g.metal_cap_bytes);
        assert!(staged.peak <= budget_16g.policy_cap_bytes);

        // ResidentDit keeps full_peak_bytes (including TE + margin) and delegates to image_lane_memory.
        assert!(spec.full_peak_bytes > budget_16g.policy_cap_bytes);
        assert_eq!(
            spec.image_lane_memory_for_budget(ResidencyMode::ResidentDit, Some(&budget_16g)),
            spec.image_lane_memory(ResidencyMode::ResidentDit)
        );

        // Synthetic weightless MOSS-Image (disk_bytes == 0) leaves image_profile as None.
        let synth_entry = ModelEntryConfig {
            path: Some(temp.path().join("nonexistent-moss")),
            kind: ModelKindConfig::MossImage,
            ..Default::default()
        };
        let synth_spec = ModelSpec::from_config_entry("moss-synth", &synth_entry, &Config::default()).unwrap();
        assert_eq!(synth_spec.image_profile, None);
    }

    #[test]
    fn anima_non_streamable_dit_and_oversized_vae_fail_closed() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("anima");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder");
        let vae = root.join("vae.safetensors");
        let cond = root.join("text_conditioner/model.safetensors");
        let tok = root.join("tokenizer.json");
        let t5 = root.join("t5_tokenizer.json");
        sparse_weight(&dit, 12 * GIB, r#"{"net.llm_adapter.weight": {}}"#);
        sparse_weight(&te.join("model.safetensors"), 8 * GIB, "{}");
        sparse_weight(&vae, 512 * MIB, "{}");
        sparse_weight(&cond, GIB, "{}");
        fs::write(&tok, "{}").unwrap();
        fs::write(&t5, "{}").unwrap();
        let entry = ModelEntryConfig {
            path: Some(dit),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            t5_tokenizer: Some(t5),
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("anima", &entry, &Config::default()).unwrap();
        assert_eq!(spec.family, "anima");
        let profile = spec.image_profile.as_ref().expect("anima profile");
        assert!(!profile.transformer_streamable);
        assert_eq!(profile.transformer_bytes, 12 * GIB);

        // Anima DiT is non-streamable so 12 GiB DiT fails closed on 16G.
        let budget_16g = DualGateBudget::for_host_memory(16 * GIB);
        let env = spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert_eq!(env.wired, 12 * GIB);
        assert_eq!(env.peak, 12 * GIB + 4 * GIB);
        assert!(env.wired > budget_16g.metal_cap_bytes);
        assert!(env.peak > budget_16g.policy_cap_bytes);

        // Oversized non-streamable VAE forces even a streamable H3 profile to fail closed on 16G.
        let mut oversized_vae_spec = spec.clone();
        oversized_vae_spec.family = "h3-image".into();
        oversized_vae_spec.image_profile = Some(ImageComponentProfile {
            text_encoder_bytes: 8 * GIB,
            text_encoder_embed_bytes: 0,
            text_encoder_layer_bytes: 8 * GIB,
            text_encoder_streamable: true,
            transformer_bytes: 12 * GIB,
            transformer_convrot_savings_bytes: 0,
            transformer_convrot_max_block_bytes: 0,
            transformer_streamable: true,
            transformer_stream_floor_bytes: 0,
            transformer_stream_activation_floor_bytes: 0,
            transformer_lora_merge_scratch_bytes: 0,
            vae_bytes: 14 * GIB,
            aux_stage_bytes: 0,
            vae_coresident_with_transformer: false,
            explicit_lane_override: false,
            explicit_wired_override: false,
            explicit_peak_override: false,
            explicit_lane_base: false,
            anima_dit: None,
        });
        let vae_env = oversized_vae_spec
            .image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_16g));
        assert!(vae_env.wired >= 14 * GIB);
        assert!(vae_env.wired > budget_16g.metal_cap_bytes);
        assert!(vae_env.peak > budget_16g.policy_cap_bytes);
    }

    #[test]
    fn explicit_lane_override_bypasses_streaming_reduction() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("h3-override");
        sparse_weight(&root.join("transformer_diffusers/model.safetensors"), 22 * GIB, "{}");
        sparse_weight(&root.join("text_encoder/model.safetensors"), 8 * GIB, "{}");
        sparse_weight(&root.join("vae_diffusers/model.safetensors"), 512 * MIB, "{}");
        fs::write(root.join("tokenizer.json"), "{}").unwrap();

        let budget_32g = DualGateBudget::for_host_memory(32 * GIB);
        for (lane_wired_bytes, lane_peak_bytes) in [
            (Some(20 * GIB), None),
            (None, Some(28 * GIB)),
        ] {
            let entry = ModelEntryConfig {
                path: Some(root.clone()),
                tokenizer: Some(root.join("tokenizer.json")),
                lane_wired_bytes,
                lane_peak_bytes,
                ..Default::default()
            };
            let spec = ModelSpec::from_config_entry("h3", &entry, &Config::default()).unwrap();
            assert!(spec.image_profile.as_ref().expect("profile").explicit_lane_override);
            assert_eq!(
                spec.image_lane_memory_for_budget(ResidencyMode::StagedStreaming, Some(&budget_32g)),
                spec.image_lane_memory(ResidencyMode::StagedStreaming)
            );
        }
    }

    const VALID_CONVROT_CQ_JSON: &[u8] =
        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;

    fn write_anima_safetensors_with_cq(
        path: &Path,
        entries: &[(&str, &str, &[u64])],
        extra_prefix_json: Option<&str>,
        cq_payload: Option<&[u8]>,
    ) -> u64 {
        use std::io::Write as _;
        let mut cursor = 0u64;
        let mut parts = Vec::new();
        let mut writes: Vec<(u64, Vec<u8>)> = Vec::new();
        if let Some(extra) = extra_prefix_json {
            parts.push(extra.to_string());
        }
        for &(name, dtype, shape) in entries {
            let (_, width) = SafetensorsDType::from_raw(dtype);
            let bytes = shape.iter().fold(width as u64, |acc, &d| acc * d);
            let shape_json = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":[{shape_json}],"data_offsets":[{cursor},{}]}}"#,
                cursor + bytes
            ));
            if name.ends_with(".comfy_quant") && dtype == "U8" {
                if let Some(payload) = cq_payload {
                    if payload.len() as u64 == bytes {
                        writes.push((cursor, payload.to_vec()));
                    }
                }
            }
            cursor += bytes;
        }
        let header = format!("{{{}}}", parts.join(","));
        let file_len = 8 + header.len() as u64 + cursor;
        sparse_weight(path, file_len, &header);
        if !writes.is_empty() {
            let mut file = fs::OpenOptions::new().write(true).open(path).unwrap();
            for (off, data) in writes {
                file.seek(io::SeekFrom::Start(8 + header.len() as u64 + off)).unwrap();
                file.write_all(&data).unwrap();
            }
        }
        file_len
    }

    fn write_anima_safetensors(
        path: &Path,
        entries: &[(&str, &str, &[u64])],
        extra_prefix_json: Option<&str>,
    ) -> u64 {
        write_anima_safetensors_with_cq(path, entries, extra_prefix_json, Some(VALID_CONVROT_CQ_JSON))
    }

    #[test]
    fn anima_single_file_and_diffusers_sharded_streaming_scan() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let temp = tempfile::tempdir().unwrap();

        // 4-layer BF16 Anima DiT with non-uniform layer sizes (layers 0 & 3 large, 1 & 2 small)
        // so adjacent 2-block window (l0+l1) is strictly smaller than top-2 (l0+l3).
        // hidden=256, q_out=256, head_dim=64, text_dim=128, ffn=512, adaln_rank=32, out_dim=64.
        let mut single_entries: Vec<(String, &'static str, Vec<u64>)> = vec![
            ("net.x_embedder.proj.1.weight".into(), "BF16", vec![256, 64]),
            ("net.t_embedder.1.linear_1.weight".into(), "BF16", vec![256, 256]),
            ("net.t_embedder.1.linear_2.weight".into(), "BF16", vec![256, 256]),
            ("net.t_embedding_norm.weight".into(), "BF16", vec![256]),
            ("net.final_layer.adaln_modulation.1.weight".into(), "BF16", vec![32, 256]),
            ("net.final_layer.adaln_modulation.2.weight".into(), "BF16", vec![512, 32]),
            ("net.final_layer.linear.weight".into(), "BF16", vec![64, 256]),
            ("net.pos_embedder.seq".into(), "I64", vec![128]),
            ("net.pos_embedder.dim_spatial_range".into(), "I64", vec![64]),
            ("net.pos_embedder.dim_temporal_range".into(), "I64", vec![32]),
            ("net.llm_adapter.embed.weight".into(), "BF16", vec![1024, 256]),
            ("net.llm_adapter.out_proj.weight".into(), "BF16", vec![256, 256]),
        ];
        for i in 0..4usize {
            let mlp2_in = if i == 0 || i == 3 { 4096 } else { 512 };
            for (sub, shape) in [
                ("self_attn.q_proj.weight", vec![256, 256]),
                ("self_attn.k_proj.weight", vec![256, 256]),
                ("self_attn.v_proj.weight", vec![256, 256]),
                ("self_attn.output_proj.weight", vec![256, 256]),
                ("self_attn.q_norm.weight", vec![64]),
                ("self_attn.k_norm.weight", vec![64]),
                ("cross_attn.q_proj.weight", vec![256, 256]),
                ("cross_attn.k_proj.weight", vec![256, 128]),
                ("cross_attn.v_proj.weight", vec![256, 128]),
                ("cross_attn.output_proj.weight", vec![256, 256]),
                ("cross_attn.q_norm.weight", vec![64]),
                ("cross_attn.k_norm.weight", vec![64]),
                ("mlp.layer1.weight", vec![512, 256]),
                ("mlp.layer2.weight", vec![256, mlp2_in]),
                ("adaln_modulation_self_attn.1.weight", vec![32, 256]),
                ("adaln_modulation_self_attn.2.weight", vec![768, 32]),
            ] {
                single_entries.push((format!("net.blocks.{i}.{sub}"), "BF16", shape));
            }
        }
        let single_refs: Vec<(&str, &str, &[u64])> = single_entries
            .iter()
            .map(|(k, dt, s)| (k.as_str(), *dt, s.as_slice()))
            .collect();

        let root = temp.path().join("anima-single");
        let dit = root.join("transformer.safetensors");
        let te = root.join("text_encoder/model.safetensors");
        let vae = root.join("vae.safetensors");
        let tok = root.join("tokenizer.json");
        let t5 = root.join("t5_tokenizer.json");
        let dit_disk = write_anima_safetensors(&dit, &single_refs, None);
        sparse_weight(&te, 256 * MIB, "{}");
        sparse_weight(&vae, 64 * MIB, "{}");
        fs::write(&tok, "{}").unwrap();
        fs::write(&t5, "{}").unwrap();

        // Independent hand-derived byte counts (BF16 = 2 bytes/elem):
        // Root non-streamable: 2*(256*64 + 256*256 + 256*256 + 256 + 32*256 + 512*32 + 64*256)
        //   = 2*(16384 + 65536 + 65536 + 256 + 8192 + 16384 + 16384) = 2*188672 = 377_344.
        // Per-layer non-streamable: 3 norms (self q/k, cross q) * 64*2 + adaln1 (32*256*2) + adaln2 (768*32*2)
        //   = 384 + 16384 + 49152 = 65_920 -> 4 layers = 263_680.
        // Total non_streamable = 377_344 + 263_680 = 641_024.
        // Per-layer streamable:
        //   6*256*256*2 (786_432) + mlp1 512*256*2 (262_144) + mlp2:
        //     layers 0,3: 256*4096*2 = 2_097_152 -> layer_stream = 3_145_728
        //     layers 1,2: 256*512*2  = 262_144   -> layer_stream = 1_310_720
        // Adjacent 2-block window = 3_145_728 + 1_310_720 = 4_456_448 (< top-2 = 6_291_456).
        // Released cross_kv per layer = 2*(256*128*2) + 64*2 = 131_200.
        // FP32 CFG CrossKvCache = 4 * 256 * 512 * 2 * 2 * 4 = 8_388_608.
        // FP32 RoPE at 1024x1024 (4096 rows, head_dim=64 -> (64/6)*2 = 20 cols): 4096 * 20 * 8 = 655_360.
        // stream_floor_bytes = 641_024 + 8_388_608 + 655_360 + 4_456_448 = 14_141_440.
        // total_streamable = 2*3_145_728 + 2*1_310_720 = 8_912_896.
        // full_resident_bytes = 641_024 + 8_388_608 + 655_360 + 8_912_896 = 18_597_888.
        // activation_floor_bytes = 4096 * (256*20 + 512*6) + 512 MiB = 33_554_432 + 536_870_912 = 570_425_344.
        // embedded_adapter_bytes = 2*(1024*256 + 256*256) = 655_360.
        // BF16 LoRA merge scratch for layer 0 (largest): elems = 3_145_728 / 2 = 1_572_864;
        //   scratch = 1_572_864 * 12 + 3_145_728 = 22_020_096.
        let expected_stream_floor = 14_141_440u64;
        let expected_full_resident = 18_597_888u64;
        let expected_activation_floor = 570_425_344u64;
        let expected_adapter_bytes = 655_360u64;
        let expected_lora_scratch = 22_020_096u64;

        let scan = inspect_anima_transformer(&dit).unwrap().expect("single-file anima scan");
        assert!(scan.streamable);
        assert_eq!(scan.stream_floor_bytes, expected_stream_floor);
        assert_eq!(scan.full_resident_bytes, expected_full_resident);
        assert_eq!(scan.activation_floor_bytes, expected_activation_floor);
        assert_eq!(scan.embedded_adapter_bytes, expected_adapter_bytes);
        assert_eq!(scan.max_lora_merge_scratch_bytes, expected_lora_scratch);

        let entry = ModelEntryConfig {
            path: Some(dit.clone()),
            text_encoder: Some(te),
            vae: Some(vae),
            tokenizer: Some(tok),
            t5_tokenizer: Some(t5),
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("anima", &entry, &Config::default()).unwrap();
        let profile = spec.image_profile.as_ref().expect("anima profile");
        assert!(profile.transformer_streamable);
        assert!(!profile.text_encoder_streamable);
        assert_eq!(profile.aux_stage_bytes, expected_adapter_bytes);
        // Single-file embedded adapter disk bytes are deduplicated from DiT disk bytes.
        assert_eq!(profile.transformer_bytes, (dit_disk - expected_adapter_bytes).max(expected_full_resident));
        assert_eq!(profile.transformer_stream_floor_bytes, expected_stream_floor);
        assert_eq!(profile.transformer_stream_activation_floor_bytes, expected_activation_floor);
        assert_eq!(profile.transformer_lora_merge_scratch_bytes, expected_lora_scratch);

        // Verify working_set=Some(0) and dit_force_resident=true disable streaming.
        let mut big_profile = profile.clone();
        big_profile.transformer_bytes = 12 * GIB;
        big_profile.text_encoder_bytes = 1 * GIB;
        let budget_12g = DualGateBudget::for_host_memory(12 * GIB);
        let streamed = staged_image_streaming_memory_with_overrides(
            &big_profile, &budget_12g, None, StreamingEnvOverrides::default(),
        );
        assert!(streamed.wired < 12 * GIB);
        assert_eq!(
            staged_image_streaming_memory_with_overrides(
                &big_profile, &budget_12g, Some(0), StreamingEnvOverrides::default(),
            ).wired,
            12 * GIB
        );
        assert_eq!(
            staged_image_streaming_memory_with_overrides(
                &big_profile,
                &budget_12g,
                None,
                StreamingEnvOverrides { dit_force_resident: true, ..Default::default() },
            ).wired,
            12 * GIB
        );

        // Diffusers 2-shard directory with identical geometry produces identical scan metrics.
        let diff_dir = temp.path().join("anima-diffusers");
        let mut shard1: Vec<(String, &'static str, Vec<u64>)> = vec![
            ("patch_embed.proj.weight".into(), "BF16", vec![256, 64]),
            ("time_embed.t_embedder.linear_1.weight".into(), "BF16", vec![256, 256]),
            ("time_embed.t_embedder.linear_2.weight".into(), "BF16", vec![256, 256]),
            ("time_embed.norm.weight".into(), "BF16", vec![256]),
        ];
        let mut shard2: Vec<(String, &'static str, Vec<u64>)> = vec![
            ("norm_out.linear_1.weight".into(), "BF16", vec![32, 256]),
            ("norm_out.linear_2.weight".into(), "BF16", vec![512, 32]),
            ("proj_out.weight".into(), "BF16", vec![64, 256]),
        ];
        for i in 0..4usize {
            let mlp2_in = if i == 0 || i == 3 { 4096 } else { 512 };
            let target = if i < 2 { &mut shard1 } else { &mut shard2 };
            for (sub, shape) in [
                ("attn1.to_q.weight", vec![256, 256]),
                ("attn1.to_k.weight", vec![256, 256]),
                ("attn1.to_v.weight", vec![256, 256]),
                ("attn1.to_out.0.weight", vec![256, 256]),
                ("attn1.norm_q.weight", vec![64]),
                ("attn1.norm_k.weight", vec![64]),
                ("attn2.to_q.weight", vec![256, 256]),
                ("attn2.to_k.weight", vec![256, 128]),
                ("attn2.to_v.weight", vec![256, 128]),
                ("attn2.to_out.0.weight", vec![256, 256]),
                ("attn2.norm_q.weight", vec![64]),
                ("attn2.norm_k.weight", vec![64]),
                ("ff.net.0.proj.weight", vec![512, 256]),
                ("ff.net.2.weight", vec![256, mlp2_in]),
                ("norm1.linear_1.weight", vec![32, 256]),
                ("norm1.linear_2.weight", vec![768, 32]),
            ] {
                target.push((format!("transformer_blocks.{i}.{sub}"), "BF16", shape));
            }
        }
        let s1_refs: Vec<(&str, &str, &[u64])> = shard1.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        let s2_refs: Vec<(&str, &str, &[u64])> = shard2.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&diff_dir.join("model-00001-of-00002.safetensors"), &s1_refs, None);
        write_anima_safetensors(&diff_dir.join("model-00002-of-00002.safetensors"), &s2_refs, None);
        let diff_scan = inspect_anima_transformer(&diff_dir).unwrap().expect("diffusers scan");
        assert!(diff_scan.streamable);
        assert_eq!(diff_scan.stream_floor_bytes, expected_stream_floor);
        assert_eq!(diff_scan.full_resident_bytes, expected_full_resident);
        assert_eq!(diff_scan.activation_floor_bytes, expected_activation_floor);
        assert_eq!(diff_scan.embedded_adapter_bytes, 0);
        assert_eq!(diff_scan.max_lora_merge_scratch_bytes, expected_lora_scratch);
    }

    #[test]
    fn anima_resident_layers_env_control() {
        const CHILD: &str = "VF_TEST_ANIMA_RESIDENT_ENV";
        let dit_meta = AnimaDitMeta {
            streamable: true,
            num_layers: 4,
            hidden_size: 256,
            ffn_size: 512,
            head_dim: 64,
            non_streamable_bytes: 64 << 20,
            cross_kv_bytes: 128 << 20,
            rope_1024_bytes: 655_360,
            max_released_cross_kv_layer: 128 << 10,
            stream_floor_no_rope_bytes: (64 + 128 + 400) << 20,
            layer_streamable: vec![300 << 20, 100 << 20, 100 << 20, 300 << 20],
        };
        let profile = ImageComponentProfile {
            text_encoder_bytes: 0,
            text_encoder_embed_bytes: 0,
            text_encoder_layer_bytes: 0,
            text_encoder_streamable: false,
            transformer_bytes: 10 << 30,
            transformer_convrot_savings_bytes: 0,
            transformer_convrot_max_block_bytes: 0,
            transformer_streamable: true,
            transformer_stream_floor_bytes: ((64 + 128 + 400) << 20) + 655_360,
            transformer_stream_activation_floor_bytes: 1 << 30,
            transformer_lora_merge_scratch_bytes: 0,
            vae_bytes: 0,
            aux_stage_bytes: 0,
            vae_coresident_with_transformer: false,
            explicit_lane_override: false,
            explicit_wired_override: false,
            explicit_peak_override: false,
            explicit_lane_base: false,
            anima_dit: Some(dit_meta),
        };
        if let Ok(mode) = std::env::var(CHILD) {
            let overrides = StreamingEnvOverrides::from_env_with_nax(
                "anima", &profile, PrecisionMode::Auto, || true,
            );
            let budget_12g = DualGateBudget::for_host_memory(12 << 30);
            match mode.as_str() {
                "unset" | "empty" => {
                    assert_eq!(overrides.anima_resident_layers, None);
                    assert!(!overrides.dit_force_resident);
                }
                "zero" => {
                    assert_eq!(overrides.anima_resident_layers, Some(AnimaResidentLayers::Exact(0)));
                    assert!(!overrides.dit_force_resident);
                    // Explicit "0"/"00" overrides working_set == Some(0) and streams with 0 resident layers.
                    let mem = staged_image_streaming_memory_with_overrides(
                        &profile, &budget_12g, Some(0), overrides,
                    );
                    assert_eq!(mem.wired, ((64 + 128 + 400) << 20) + 655_360);
                }
                "partial" => {
                    assert_eq!(overrides.anima_resident_layers, Some(AnimaResidentLayers::Exact(2)));
                    assert!(!overrides.dit_force_resident);
                    // r=2: prefix (300+100=400 MiB) + suffix window [100,300] (400 MiB) + non_stream(64) + cross_kv(128) + rope.
                    let mem = staged_image_streaming_memory_with_overrides(
                        &profile, &budget_12g, Some(0), overrides,
                    );
                    assert_eq!(mem.wired, ((64 + 128 + 400 + 400) << 20) + 655_360);
                }
                "full" => {
                    assert_eq!(overrides.anima_resident_layers, Some(AnimaResidentLayers::ForceResident));
                    assert!(overrides.dit_force_resident);
                    let mem = staged_image_streaming_memory_with_overrides(
                        &profile, &budget_12g, None, overrides,
                    );
                    assert_eq!(mem.wired, 10 << 30);
                }
                "out_of_range" => {
                    assert_eq!(
                        overrides.anima_resident_layers,
                        Some(AnimaResidentLayers::OutOfRange { requested: 40, num_layers: 4 })
                    );
                    assert!(overrides.dit_force_resident);
                }
                "invalid" => {
                    assert_eq!(overrides.anima_resident_layers, Some(AnimaResidentLayers::Invalid));
                    assert!(overrides.dit_force_resident);
                }
                other => panic!("unexpected mode {other}"),
            }
            return;
        }
        let exe = std::env::current_exe().unwrap();
        for (mode, val) in [
            ("unset", None),
            ("empty", Some("")),
            ("zero", Some("0")),
            ("zero", Some("00")),
            ("partial", Some("2")),
            ("full", Some("4")),
            ("out_of_range", Some("40")),
            ("invalid", Some("bogus")),
            ("invalid", Some("-1")),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg("--exact")
                .arg("registry::tests::anima_resident_layers_env_control")
                .arg("--nocapture")
                .env(CHILD, mode)
                .env_remove("VESPERFORGE_ANIMA_RESIDENT_LAYERS");
            if let Some(v) = val {
                cmd.env("VESPERFORGE_ANIMA_RESIDENT_LAYERS", v);
            }
            let status = cmd.status().unwrap();
            assert!(status.success(), "child mode={mode} val={val:?}");
        }
    }

    #[test]
    fn anima_i8_convrot_scale_expansion_and_negative_matrix() {
        let cq_len = VALID_CONVROT_CQ_JSON.len() as u64;
        let temp = tempfile::tempdir().unwrap();
        let make_i8_entries = |in_dim: u64| -> Vec<(String, &'static str, Vec<u64>)> {
            let mut v = Vec::new();
            let add_i8 = |v: &mut Vec<(String, &'static str, Vec<u64>)>, name: &str, out: u64, inp: u64, scale_kind: u8| {
                v.push((format!("{name}.weight"), "I8", vec![out, inp]));
                v.push((format!("{name}.comfy_quant"), "U8", vec![cq_len]));
                match scale_kind {
                    0 => v.push((format!("{name}.weight_scale"), "F16", vec![out])),
                    1 => v.push((format!("{name}.weight_scale"), "BF16", vec![])),
                    2 => v.push((format!("{name}.weight_scale"), "F16", vec![1])),
                    _ => v.push((format!("{name}.weight_scale"), "F16", vec![out, 1])),
                }
            };
            add_i8(&mut v, "net.final_layer.linear", 64, 256, 1);
            add_i8(&mut v, "net.llm_adapter.out_proj", 256, 256, 2);
            for i in 0..2usize {
                let kind = if i == 0 { 0 } else { 1 };
                add_i8(&mut v, &format!("net.blocks.{i}.self_attn.q_proj"), 256, in_dim, if i == 0 { 3 } else { 2 });
                v.push((format!("net.blocks.{i}.self_attn.q_norm.weight"), "BF16", vec![64]));
                add_i8(&mut v, &format!("net.blocks.{i}.cross_attn.k_proj"), 256, 256, kind);
                add_i8(&mut v, &format!("net.blocks.{i}.mlp.layer1"), 512, 256, kind);
                add_i8(&mut v, &format!("net.blocks.{i}.adaln_modulation_self_attn.1"), 256, 256, kind);
            }
            v
        };

        let valid_entries = make_i8_entries(256);
        let valid_refs: Vec<(&str, &str, &[u64])> = valid_entries.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        let valid_path = temp.path().join("i8-valid.safetensors");
        write_anima_safetensors(&valid_path, &valid_refs, None);
        let scan = inspect_anima_transformer(&valid_path).unwrap().expect("valid i8 scan");
        assert!(scan.streamable);
        assert_eq!(scan.max_lora_merge_scratch_bytes, 0);

        // Independent FP32 scale expansion overhead (DiT only):
        //   final_layer.linear (out=64, BF16 []): 64*4 - 2 = 254
        //   layer 0 (F16 [out,1] and [out]): q_proj (256*2=512) + k_proj (512) + mlp1 (512*2=1024) + adaln1 (512) = 2_560
        //   layer 1 (F16 [1] and BF16 []): q_proj (1022) + k_proj (1022) + mlp1 (2046) + adaln1 (1022) = 5_112
        //   Total overhead = 254 + 2_560 + 5_112 = 7_926.
        assert_eq!(scan.resident_scale_overhead_bytes, 7_926);
        // Embedded adapter: out_proj I8 [256,256] (65_536) + comfy_quant (cq_len) + expanded scale (256*4=1024).
        assert_eq!(scan.embedded_adapter_bytes, 65_536 + cq_len + 1024);
        // FP32 CrossKvCache for 2 layers, q_out=256: 2 * 256 * 512 * 16 = 4_194_304.
        assert!(scan.stream_floor_bytes > 4_194_304);
        assert!(scan.full_resident_bytes >= scan.stream_floor_bytes);
        // Cross-attn K/V .comfy_quant and expanded .weight_scale across ALL layers stay in non_streamable_bytes.
        // final_layer.linear (16_384 + cq_len + 256) + 2 layers * (q_proj meta cq_len+1024 + q_norm 128
        //   + k_proj meta cq_len+1024 + mlp1 meta cq_len+2048 + adaln1 65_536+cq_len+1024) = 158_208 + 9 * cq_len.
        let i8_meta = scan.anima_dit.as_ref().expect("i8 dit meta");
        assert_eq!(i8_meta.non_streamable_bytes, 158_208 + 9 * cq_len);
        assert_eq!(i8_meta.max_released_cross_kv_layer, 256 * 256);

        // Negative matrix: every invalid case must fail closed (streamable == false).
        let check_not_streamable = |label: &str, path: &Path| {
            let res = inspect_anima_transformer(path).unwrap();
            assert!(!res.as_ref().is_some_and(|s| s.streamable), "expected non-streamable for {label}: {res:?}");
        };

        // 0a. all-zero .comfy_quant payload rejected
        let p = temp.path().join("zero-cq.safetensors");
        write_anima_safetensors_with_cq(&p, &valid_refs, None, None);
        check_not_streamable("all_zero_comfy_quant_payload", &p);

        // 0b. invalid convrot_groupsize in .comfy_quant JSON payload rejected
        let bad_cq_json = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}"#;
        assert_eq!(bad_cq_json.len(), VALID_CONVROT_CQ_JSON.len());
        let p = temp.path().join("bad-cq-json.safetensors");
        write_anima_safetensors_with_cq(&p, &valid_refs, None, Some(bad_cq_json));
        check_not_streamable("bad_comfy_quant_json_payload", &p);

        // 0c. > 64 MiB .comfy_quant skips JSON scan (streamable == false) but still
        // conservatively preserves FP32 row-scale expansion for DiT, embedded adapter,
        // and standalone conditioner.
        let oversized_cq = (64 << 20) + 16;
        let mut big_cq_entries = valid_entries.clone();
        for (k, _, s) in &mut big_cq_entries {
            if k == "net.blocks.0.self_attn.q_proj.comfy_quant" || k == "net.llm_adapter.out_proj.comfy_quant" {
                *s = vec![oversized_cq];
            }
        }
        let big_cq_refs: Vec<(&str, &str, &[u64])> = big_cq_entries.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        let big_cq_path = temp.path().join("oversized-cq.safetensors");
        write_anima_safetensors_with_cq(&big_cq_path, &big_cq_refs, None, None);
        let big_cq_scan = inspect_anima_transformer(&big_cq_path).unwrap().expect("oversized cq fallback scan");
        assert!(!big_cq_scan.streamable);
        assert_eq!(big_cq_scan.resident_scale_overhead_bytes, 7_926);
        assert_eq!(big_cq_scan.embedded_adapter_bytes, 65_536 + oversized_cq + 1024);
        let big_cond_path = temp.path().join("oversized-cond.safetensors");
        write_anima_safetensors_with_cq(
            &big_cond_path,
            &[
                ("out_proj.weight", "I8", &[256, 256]),
                ("out_proj.comfy_quant", "U8", &[oversized_cq]),
                ("out_proj.weight_scale", "F16", &[1]),
            ],
            None,
            None,
        );
        assert_eq!(inspect_anima_conditioner_scale_overhead(&big_cond_path).unwrap(), 1022);

        // 1. in % 256 != 0
        let bad_in = make_i8_entries(300);
        let p = temp.path().join("bad-in.safetensors");
        let r: Vec<_> = bad_in.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("in_mod_256", &p);

        // 2. missing .comfy_quant
        let no_cq: Vec<_> = valid_entries.iter().filter(|(k, _, _)| k != "net.blocks.0.self_attn.q_proj.comfy_quant").cloned().collect();
        let p = temp.path().join("no-cq.safetensors");
        let r: Vec<_> = no_cq.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("missing_comfy_quant", &p);

        // 3. missing .weight_scale
        let no_ws: Vec<_> = valid_entries.iter().filter(|(k, _, _)| k != "net.blocks.0.self_attn.q_proj.weight_scale").cloned().collect();
        let p = temp.path().join("no-ws.safetensors");
        let r: Vec<_> = no_ws.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("missing_weight_scale", &p);

        // 4. invalid .comfy_quant shape [2, 2]
        let mut bad_cq = valid_entries.clone();
        bad_cq.iter_mut().find(|(k, _, _)| k == "net.blocks.0.self_attn.q_proj.comfy_quant").unwrap().2 = vec![2, 2];
        let p = temp.path().join("bad-cq.safetensors");
        let r: Vec<_> = bad_cq.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("bad_comfy_quant_shape", &p);

        // 5. non-Object __metadata__
        let p = temp.path().join("bad-meta.safetensors");
        write_anima_safetensors(&p, &valid_refs, Some(r#""__metadata__":[]"#));
        check_not_streamable("non_object_metadata", &p);

        // 6. duplicate JSON key
        let p = temp.path().join("dup-json.safetensors");
        let dup_hdr = r#"{"net.blocks.0.self_attn.q_norm.weight":{"dtype":"BF16","shape":[64],"data_offsets":[0,128]},"net.blocks.0.self_attn.q_norm.weight":{"dtype":"BF16","shape":[64],"data_offsets":[128,256]}}"#;
        sparse_weight(&p, 8 + dup_hdr.len() as u64 + 256, dup_hdr);
        assert_eq!(inspect_anima_transformer(&p).unwrap(), None);

        // 7. cross-shard duplicate raw key
        let dup_dir = temp.path().join("dup-shard");
        write_anima_safetensors(&dup_dir.join("a.safetensors"), &valid_refs, None);
        write_anima_safetensors(&dup_dir.join("b.safetensors"), &[("net.blocks.0.self_attn.q_norm.weight", "BF16", &[64])], None);
        check_not_streamable("cross_shard_dup_raw_key", &dup_dir);

        // 8. duplicate canonical key
        let mut dup_canon = valid_entries.clone();
        dup_canon.push(("transformer_blocks.0.attn1.norm_q.weight".into(), "BF16", vec![64]));
        let p = temp.path().join("dup-canon.safetensors");
        let r: Vec<_> = dup_canon.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("dup_canonical_key", &p);

        // 9. non-contiguous layers (0 and 2, missing 1)
        let non_contig: Vec<_> = valid_entries.iter().map(|(k, d, s)| (k.replace("blocks.1.", "blocks.2."), *d, s.clone())).collect();
        let p = temp.path().join("non-contig.safetensors");
        let r: Vec<_> = non_contig.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("non_contiguous_layers", &p);

        // 10. unknown key
        let mut unk = valid_entries.clone();
        unk.push(("net.unknown_extra.weight".into(), "BF16", vec![16]));
        let p = temp.path().join("unknown-key.safetensors");
        let r: Vec<_> = unk.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("unknown_key", &p);

        // 11. standalone conditioner
        let p = temp.path().join("standalone-cond.safetensors");
        write_anima_safetensors(&p, &[("embed.weight", "BF16", &[64, 64]), ("out_proj.weight", "BF16", &[64, 64])], None);
        check_not_streamable("standalone_conditioner", &p);

        // 12. non-.comfy_quant U8 weight
        let mut u8_bad = valid_entries.clone();
        u8_bad.iter_mut().find(|(k, _, _)| k == "net.blocks.0.self_attn.q_norm.weight").unwrap().1 = "U8";
        let p = temp.path().join("u8-non-cq.safetensors");
        let r: Vec<_> = u8_bad.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        write_anima_safetensors(&p, &r, None);
        check_not_streamable("non_comfy_quant_u8", &p);

        // Orphan weight_scale must fail streaming eligibility while preserving valid I8
        // resident_scale_overhead_bytes into transformer_bytes.
        let mut orphan: Vec<_> = valid_entries
            .iter()
            .filter(|(k, _, _)| !k.starts_with("net.final_layer.linear."))
            .cloned()
            .collect();
        orphan.push(("net.final_layer.linear.weight".into(), "BF16", vec![64, 256]));
        orphan.push(("net.final_layer.linear.weight_scale".into(), "F16", vec![64]));
        let orphan_root = temp.path().join("anima-orphan");
        let orphan_dit = orphan_root.join("transformer.safetensors");
        let orphan_te = orphan_root.join("text_encoder/model.safetensors");
        let orphan_vae = orphan_root.join("vae.safetensors");
        let orphan_tok = orphan_root.join("tokenizer.json");
        let orphan_t5 = orphan_root.join("t5_tokenizer.json");
        let r: Vec<_> = orphan.iter().map(|(k, d, s)| (k.as_str(), *d, s.as_slice())).collect();
        let orphan_disk = write_anima_safetensors(&orphan_dit, &r, None);
        sparse_weight(&orphan_te, 1024, "{}");
        sparse_weight(&orphan_vae, 1024, "{}");
        fs::write(&orphan_tok, "{}").unwrap();
        fs::write(&orphan_t5, "{}").unwrap();

        let orphan_scan = inspect_anima_transformer(&orphan_dit).unwrap().expect("preserves overhead");
        assert!(!orphan_scan.streamable);
        // Geometry + CrossKvCache + 1024^2 RoPE are preserved on fallback full-resident.
        let orphan_meta = orphan_scan.anima_dit.expect("fallback geometry preserved");
        assert!(!orphan_meta.streamable);
        assert_eq!((orphan_meta.num_layers, orphan_meta.hidden_size, orphan_meta.ffn_size, orphan_meta.head_dim), (2, 256, 512, 64));
        assert_eq!(orphan_meta.cross_kv_bytes, 2 * 256 * 512 * 16);
        assert_eq!(orphan_meta.rope_1024_bytes, anima_dit_rope_bytes(4096, 64));
        assert!(orphan_scan.full_resident_bytes > orphan_meta.cross_kv_bytes + orphan_meta.rope_1024_bytes);
        // Overhead without final_layer.linear (254): 2_560 + 5_112 = 7_672.
        assert_eq!(orphan_scan.resident_scale_overhead_bytes, 7_672);
        let entry = ModelEntryConfig {
            path: Some(orphan_dit),
            text_encoder: Some(orphan_te),
            vae: Some(orphan_vae),
            tokenizer: Some(orphan_tok),
            t5_tokenizer: Some(orphan_t5),
            ..Default::default()
        };
        let spec = ModelSpec::from_config_entry("anima-orphan", &entry, &Config::default()).unwrap();
        let profile = spec.image_profile.expect("orphan profile");
        assert!(!profile.transformer_streamable);
        // Fallback full_resident_bytes includes CrossKvCache + 1024^2 RoPE, never underestimated.
        let orphan_adapter_disk = 65_536 + cq_len + 2;
        assert_eq!(
            profile.transformer_bytes,
            (orphan_disk - orphan_adapter_disk + 7_672).max(orphan_scan.full_resident_bytes)
        );

        // Sibling .gguf in transformer directory is ignored for both scan and disk total.
        let gguf_dir = temp.path().join("dit-with-gguf");
        let sf_len = write_anima_safetensors(&gguf_dir.join("model.safetensors"), &valid_refs, None);
        fs::write(gguf_dir.join("extra.gguf"), vec![0u8; 4096]).unwrap();
        let gguf_scan = inspect_anima_transformer(&gguf_dir).unwrap().expect("sibling gguf ignored");
        assert!(gguf_scan.streamable);
        assert_eq!(gguf_scan.resident_scale_overhead_bytes, 7_926);
        assert_eq!(anima_transformer_disk_bytes(&gguf_dir).unwrap(), sf_len);

        // Large whitespace-padded 65 KiB .comfy_quant JSON payload is accepted.
        let mut padded_cq = VALID_CONVROT_CQ_JSON.to_vec();
        padded_cq.resize(65 * 1024, b' ');
        let padded_len = padded_cq.len() as u64;
        let padded_entries: Vec<(String, &'static str, Vec<u64>)> = valid_entries
            .iter()
            .map(|(k, dt, s)| (k.clone(), *dt, if k.ends_with(".comfy_quant") { vec![padded_len] } else { s.clone() }))
            .collect();
        let padded_refs: Vec<(&str, &str, &[u64])> = padded_entries.iter().map(|(k, dt, s)| (k.as_str(), *dt, s.as_slice())).collect();
        let padded_path = temp.path().join("padded-65k-cq.safetensors");
        write_anima_safetensors_with_cq(&padded_path, &padded_refs, None, Some(&padded_cq));
        assert!(inspect_anima_transformer(&padded_path).unwrap().unwrap().streamable);

        // Corrupt sibling shard disables streaming but preserves good shard's I8 scale overhead.
        let corrupt_dir = temp.path().join("dit-corrupt-shard");
        write_anima_safetensors(&corrupt_dir.join("01-good.safetensors"), &valid_refs, None);
        fs::write(corrupt_dir.join("02-bad.safetensors"), b"not a safetensors file").unwrap();
        let corrupt_scan = inspect_anima_transformer(&corrupt_dir).unwrap().expect("preserves good shard overhead");
        assert!(!corrupt_scan.streamable);
        assert_eq!(corrupt_scan.resident_scale_overhead_bytes, 7_926);

        // Standalone text_conditioner I8 scale FP32 expansion is charged into aux_stage_bytes.
        let cond_root = temp.path().join("anima-standalone-cond");
        let cond_dit = cond_root.join("transformer/model.safetensors");
        let cond_file = cond_root.join("text_conditioner/model.safetensors");
        let cond_te = cond_root.join("text_encoder/model.safetensors");
        let cond_vae = cond_root.join("vae/model.safetensors");
        let cond_tok = cond_root.join("tokenizer/tokenizer.json");
        let cond_t5 = cond_root.join("t5_tokenizer/tokenizer.json");
        write_anima_safetensors(&cond_dit, &valid_refs, None);
        let cond_disk = write_anima_safetensors(
            &cond_file,
            &[
                ("out_proj.weight", "I8", &[512, 256]),
                ("out_proj.comfy_quant", "U8", &[cq_len]),
                ("out_proj.weight_scale", "BF16", &[]),
            ],
            None,
        );
        sparse_weight(&cond_te, 1024, "{}");
        sparse_weight(&cond_vae, 1024, "{}");
        fs::create_dir_all(cond_tok.parent().unwrap()).unwrap();
        fs::create_dir_all(cond_t5.parent().unwrap()).unwrap();
        fs::write(&cond_tok, "{}").unwrap();
        fs::write(&cond_t5, "{}").unwrap();
        let cond_entry = ModelEntryConfig {
            path: Some(cond_root),
            ..Default::default()
        };
        let cond_spec = ModelSpec::from_config_entry("anima-cond", &cond_entry, &Config::default()).unwrap();
        // out=512 BF16 scalar scale (2 bytes) -> FP32 [512] (2048 bytes): +2046 overhead.
        assert_eq!(cond_spec.image_profile.unwrap().aux_stage_bytes, cond_disk + 2046);
    }

    #[test]
    fn anima_single_layer_budget_exactness_and_lora_inspection() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let cq_len = VALID_CONVROT_CQ_JSON.len() as u64;
        let temp = tempfile::tempdir().unwrap();

        // H3/Krea2 preserves original integer division order (10 GiB -> 8_053_063_650);
        // Anima DiT uses exact u128 multiply-then-divide (10 GiB -> 8_053_063_680).
        assert_eq!(image_streaming_resident_budget_bytes(10 * GIB), 8_053_063_650);
        assert_eq!(anima_dit_resident_budget_bytes(10 * GIB), 8_053_063_680);
        // 4096x4096 activation (40L/3072/12288) = 8,960 MiB; RoPE (head_dim=128) = 21 MiB.
        assert_eq!(anima_dit_activation_bytes(65_536, 3072, 12288), 8960 * MIB);
        assert_eq!(anima_dit_rope_bytes(65_536, 128), 21 * MIB);

        // 65-layer AnimaDitMeta supports resident prefix > 64 without truncation.
        let meta_65 = AnimaDitMeta {
            streamable: true, num_layers: 65, hidden_size: 256, ffn_size: 512, head_dim: 64,
            non_streamable_bytes: 1 << 20, cross_kv_bytes: 2 << 20, rope_1024_bytes: 655_360,
            max_released_cross_kv_layer: 0, stream_floor_no_rope_bytes: (1 + 2 + 20) << 20,
            layer_streamable: vec![10 << 20; 65],
        };
        assert_eq!(meta_65.wired_for_resident_layers(1), ((1 + 2 + 10 + 20) << 20) + 655_360);

        // Single-layer (N=1) mixed-precision DiT: I8 q_proj + I8 cross_attn.k_proj + BF16 mlp.layer1 + [256,68] x_embedder,
        // plus embedded BF16 llm_adapter.embed.weight [32128, 1024].
        let dit_path = temp.path().join("n1-mixed.safetensors");
        let cq_shape = [cq_len];
        let n1_entries: Vec<(&str, &str, &[u64])> = vec![
            ("net.x_embedder.proj.1.weight", "BF16", &[256, 68]),
            ("net.t_embedder.1.linear_1.weight", "I8", &[256, 256]),
            ("net.t_embedder.1.linear_1.comfy_quant", "U8", &cq_shape),
            ("net.t_embedder.1.linear_1.weight_scale", "F16", &[256]),
            ("net.blocks.0.self_attn.q_proj.weight", "I8", &[256, 256]),
            ("net.blocks.0.self_attn.q_proj.comfy_quant", "U8", &cq_shape),
            ("net.blocks.0.self_attn.q_proj.weight_scale", "F16", &[256]),
            ("net.blocks.0.self_attn.q_norm.weight", "BF16", &[128]),
            ("net.blocks.0.cross_attn.k_proj.weight", "I8", &[256, 256]),
            ("net.blocks.0.cross_attn.k_proj.comfy_quant", "U8", &cq_shape),
            ("net.blocks.0.cross_attn.k_proj.weight_scale", "F16", &[256]),
            ("net.blocks.0.mlp.layer1.weight", "BF16", &[512, 256]),
            ("net.blocks.0.adaln_modulation_self_attn.1.weight", "I8", &[256, 256]),
            ("net.blocks.0.adaln_modulation_self_attn.1.comfy_quant", "U8", &cq_shape),
            ("net.blocks.0.adaln_modulation_self_attn.1.weight_scale", "F16", &[256]),
            ("net.final_layer.linear.weight", "BF16", &[64, 256]),
            ("net.llm_adapter.embed.weight", "BF16", &[32128, 1024]),
        ];
        write_anima_safetensors(&dit_path, &n1_entries, None);
        let n1_scan = inspect_anima_transformer(&dit_path).unwrap().expect("n1 scan");
        assert!(n1_scan.streamable);
        assert_eq!(n1_scan.anima_dit.unwrap().num_layers, 1);

        let anima_paths = vesperforge::image_manifest::AnimaPaths {
            transformer: dit_path,
            text_encoder: temp.path().join("te"),
            vae: temp.path().join("vae"),
            qwen_tokenizer: temp.path().join("tok"),
            t5_tokenizer: temp.path().join("t5"),
            text_conditioner: None,
            is_diffusers_layout: false,
        };

        // High-rank I8 bypass LoRA (rank=32768 @ 4096x4096 = 65536 rows -> 8 GiB bypass peak)
        // hits ONLY I8 q_proj: zero dense BF16 scratch and zero aux stage cost.
        let i8_lora = temp.path().join("i8-high-rank.safetensors");
        let i8_lora_disk = write_anima_safetensors(
            &i8_lora,
            &[
                ("blocks.0.self_attn.q_proj.lora_down.weight", "BF16", &[32768, 256]),
                ("blocks.0.self_attn.q_proj.lora_up.weight", "BF16", &[256, 32768]),
            ],
            None,
        );
        let i8_res = inspect_anima_lora_memory(&anima_paths, &[&i8_lora], 65_536).unwrap();
        assert_eq!(i8_res.dit.wired, i8_lora_disk);
        let i8_factor_f32 = 2 * 32768 * 256 * 4;
        assert_eq!(i8_res.dit.peak, i8_lora_disk * 3 + 8 * GIB + i8_factor_f32);
        assert_eq!(i8_res.aux, Memory::default());
        assert!(i8_res.fingerprints[0].verify().is_ok());

        // I8 cross_attn.k_proj uses 512 text-conditioning rows (not 65536 image rows @ 4096x4096),
        // and includes non-FP32 factor conversion (4x expansion for U8 factors).
        let kv_lora = temp.path().join("i8-cross-kv.safetensors");
        let kv_disk = write_anima_safetensors(
            &kv_lora,
            &[
                ("blocks.0.cross_attn.k_proj.lora_down.weight", "U8", &[1024, 256]),
                ("blocks.0.cross_attn.k_proj.lora_up.weight", "U8", &[256, 1024]),
            ],
            None,
        );
        let kv_res = inspect_anima_lora_memory(&anima_paths, &[&kv_lora], 65_536).unwrap();
        let kv_factor_f32 = 2 * 1024 * 256 * 4;
        assert_eq!(kv_res.dit.peak, kv_disk * 3 + 512 * 1024 * 4 + kv_factor_f32);

        // I8 t_embedder and adaln_modulation_* use single-row (1 * rank * 4 = 256 KiB for rank=65536) + factor_f32.
        let te_lora = temp.path().join("i8-t-embedder.safetensors");
        let te_disk = write_anima_safetensors(
            &te_lora,
            &[
                ("t_embedder.1.linear_1.lora_down.weight", "BF16", &[65536, 256]),
                ("t_embedder.1.linear_1.lora_up.weight", "BF16", &[256, 65536]),
            ],
            None,
        );
        let te_factor_f32 = 2 * 65536 * 256 * 4;
        let te_res = inspect_anima_lora_memory(&anima_paths, &[&te_lora], 65_536).unwrap();
        assert_eq!(te_res.dit.peak, te_disk * 3 + 65536 * 4 + te_factor_f32);

        let adaln_lora = temp.path().join("i8-adaln.safetensors");
        let adaln_disk = write_anima_safetensors(
            &adaln_lora,
            &[
                ("blocks.0.adaln_modulation_self_attn.1.lora_down.weight", "BF16", &[65536, 256]),
                ("blocks.0.adaln_modulation_self_attn.1.lora_up.weight", "BF16", &[256, 65536]),
            ],
            None,
        );
        let adaln_res = inspect_anima_lora_memory(&anima_paths, &[&adaln_lora], 4096).unwrap();
        assert_eq!(adaln_res.dit.peak, adaln_disk * 3 + 256 * 1024 + te_factor_f32);

        // Duplicate dense LoRA targets take order-independent max scratch:
        //   base mlp.layer1 [512,256] BF16: 512*256*12 + 512*256*2 = 1_835_008
        //   rank=32 BF16 factors to FP32: (32*256 + 512*32)*4 = 98_304 -> max scratch = 1_933_312.
        let dup_hi = temp.path().join("dup-hi.safetensors");
        let dup_lo = temp.path().join("dup-lo.safetensors");
        let dup_hi_disk = write_anima_safetensors(
            &dup_hi,
            &[
                ("blocks.0.mlp.layer1.lora_down.weight", "BF16", &[32, 256]),
                ("blocks.0.mlp.layer1.lora_up.weight", "BF16", &[512, 32]),
            ],
            None,
        );
        let dup_lo_disk = write_anima_safetensors(
            &dup_lo,
            &[
                ("blocks.0.mlp.layer1.lora_down.weight", "BF16", &[4, 256]),
                ("blocks.0.mlp.layer1.lora_up.weight", "BF16", &[512, 4]),
            ],
            None,
        );
        let dup_disk = dup_hi_disk + dup_lo_disk;
        let ab = inspect_anima_lora_memory(&anima_paths, &[&dup_hi, &dup_lo], 4096).unwrap();
        let ba = inspect_anima_lora_memory(&anima_paths, &[&dup_lo, &dup_hi], 4096).unwrap();
        assert_eq!(ab.dit.peak, dup_disk * 3 + 1_933_312);
        assert_eq!(ba.dit.peak, dup_disk * 3 + 1_933_312);
        assert_eq!(ab.dit, ba.dit);

        // Same-length, same-mtime content overwrite of data bytes is caught by full-content SHA-256.
        {
            use std::io::Write as _;
            let orig_mtime = fs::metadata(&i8_lora).unwrap().modified().unwrap();
            let mut f = fs::OpenOptions::new().write(true).open(&i8_lora).unwrap();
            f.seek(io::SeekFrom::End(-4)).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
            let _ = f.set_modified(orig_mtime);
        }
        assert!(i8_res.fingerprints[0].verify().is_err());

        // [D,68] x_embedder accepts [r,64] LoRA and includes non-FP32 factor conversion (R*r + r*C)*4.
        let patch_lora = temp.path().join("patch-64-on-68.safetensors");
        let patch_disk = write_anima_safetensors(
            &patch_lora,
            &[
                ("x_embedder.proj.1.lora_down.weight", "BF16", &[16, 64]),
                ("x_embedder.proj.1.lora_up.weight", "BF16", &[256, 16]),
                ("x_embedder.proj.1.alpha", "F32", &[]),
            ],
            None,
        );
        let patch_res = inspect_anima_lora_memory(&anima_paths, &[&patch_lora], 4096).unwrap();
        let expected_factor_f32 = (16 * 64 + 256 * 16) * 4;
        let expected_base_scratch = 256 * 68 * 12 + 256 * 68 * 2 + expected_factor_f32;
        assert_eq!(patch_res.dit.peak, patch_disk * 3 + expected_base_scratch);

        // 1D target (q_norm.weight) fails closed without panicking.
        let norm_lora = temp.path().join("1d-norm.safetensors");
        write_anima_safetensors(
            &norm_lora,
            &[
                ("blocks.0.self_attn.q_norm.lora_down.weight", "BF16", &[4, 128]),
                ("blocks.0.self_attn.q_norm.lora_up.weight", "BF16", &[128, 4]),
            ],
            None,
        );
        assert!(inspect_anima_lora_memory(&anima_paths, &[&norm_lora], 4096).is_err());

        // Non-scalar 2-element .alpha is rejected.
        let bad_alpha = temp.path().join("bad-alpha.safetensors");
        write_anima_safetensors(
            &bad_alpha,
            &[
                ("x_embedder.proj.1.lora_down.weight", "BF16", &[4, 64]),
                ("x_embedder.proj.1.lora_up.weight", "BF16", &[256, 4]),
                ("x_embedder.proj.1.alpha", "F32", &[2]),
            ],
            None,
        );
        assert!(inspect_anima_lora_memory(&anima_paths, &[&bad_alpha], 4096).is_err());

        // Dense conditioner LoRA: llm_adapter.embed.weight [32128, 1024] BF16 + rank=1
        // adds +62.75 MiB to aux stage ONLY (zero DiT wired/peak/r0_extra).
        let cond_lora = temp.path().join("cond-dense.safetensors");
        let cond_lora_disk = write_anima_safetensors(
            &cond_lora,
            &[
                ("llm_adapter.embed.lora_down.weight", "BF16", &[1, 1024]),
                ("llm_adapter.embed.lora_up.weight", "BF16", &[32128, 1]),
            ],
            None,
        );
        let cond_res = inspect_anima_lora_memory(&anima_paths, &[&cond_lora], 4096).unwrap();
        assert_eq!(cond_res.dit, Memory::default());
        let expected_wired_delta = 32128u64 * 1024 * 2; // 65_798_144 = 62.75 MiB
        assert_eq!(cond_res.aux.wired, cond_lora_disk + expected_wired_delta);
        assert!(cond_res.aux.peak > cond_res.aux.wired);

        // Unknown / missing target LoRA fails closed.
        let bad_lora = temp.path().join("bad-lora.safetensors");
        write_anima_safetensors(&bad_lora, &[("unknown.layer.lora_down.weight", "BF16", &[4, 256])], None);
        assert!(inspect_anima_lora_memory(&anima_paths, &[&bad_lora], 4096).is_err());
    }
}
