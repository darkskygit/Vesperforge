//! Immutable multi-model specifications, POSIX disk fingerprints, and in-process
//! memory calibration buckets.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read};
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
        let (max_pos, mut est_wired, mut est_peak, est_lane_base, est_lane_per_tok, l1_reclaimable) =
            inspect_header_estimates(&path, kind, entry, staged.as_ref(), disk_fingerprint.as_ref())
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

fn inspect_header_estimates(
    path: &Path,
    kind: ModelKind,
    entry: &ModelEntryConfig,
    staged: Option<&StagedImagePaths>,
    fingerprint: Option<&DiskFingerprint>,
) -> io::Result<(u64, u64, u64, u64, u64, u64)> {
    if let Some(paths) = staged {
        let mut weights = 0;
        for component in paths.weight_components() {
            weights = weights.max(directory_weight_bytes(component)?);
        }
        let wired = entry.lane_wired_bytes.unwrap_or(weights.max(64 << 20));
        let margin = (wired / 3).max(64 << 20);
        let peak = entry.lane_peak_bytes.unwrap_or_else(|| wired.saturating_add(margin));
        return Ok((0, wired, peak, 0, 0, 0));
    }
    Ok(match kind {
        ModelKind::Image => {
            let paths = vesperforge::image_manifest::resolve_moss_weight_paths(
                path,
                entry.transformer.clone(),
                entry.text_encoder.clone(),
                entry.vae.clone(),
            );
            let disk_bytes = directory_weight_bytes(&paths.transformer)?
                .saturating_add(directory_weight_bytes(&paths.vae)?);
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
            (0, wired, peak, lane_base, 0, 0)
        }
        ModelKind::Upscale => {
            let bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(64 << 20);
            let wired = entry.lane_wired_bytes.unwrap_or_else(|| bytes.max(64 << 20));
            let peak = entry
                .lane_peak_bytes
                .unwrap_or_else(|| wired.saturating_mul(2));
            let lane_base = (256 << 20).min(wired);
            (0, wired, peak, lane_base, 0, 0)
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
            (max_pos, total_bytes, total_bytes, lane_base, lane_per_token, 0)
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
}
