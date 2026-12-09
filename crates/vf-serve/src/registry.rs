//! Immutable multi-model specifications, POSIX disk fingerprints, and in-process
//! memory calibration buckets.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vesperforge::governor::DualGateBudget;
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
}

impl DiskFingerprint {
    pub fn capture(root: &Path) -> std::io::Result<Self> {
        let files = Self::collect_tracked_paths(root)?;
        let mut entries = Vec::with_capacity(files.len());
        let mut hasher = Sha256::new();
        for path in files {
            let key = FileRegionKey::from_path(&path)?;
            entries.push((path.clone(), key));
            hasher.update(path.to_string_lossy().as_bytes());
            hasher.update(key.size.to_le_bytes());
            // Hash a bounded prefix plus metadata so large checkpoints stay fast
            // while still catching in-place content or header replacements.
            let mut file = File::open(&path)?;
            let mut buf = vec![0u8; (key.size as usize).min(64 * 1024)];
            if !buf.is_empty() {
                file.read_exact(&mut buf)?;
                hasher.update(&buf);
            }
            hasher.update(key.ino.to_le_bytes());
            hasher.update(key.ctime_sec.to_le_bytes());
            hasher.update(key.ctime_nsec.to_le_bytes());
        }
        let digest = hex_encode(&hasher.finalize());
        Ok(Self {
            root: root.to_path_buf(),
            entries,
            weights_digest: digest,
        })
    }

    /// Check whether any tracked checkpoint file changed on disk using `stat` metadata
    /// alone, avoiding file reads and SHA-256 unless metadata actually diverged.
    pub fn has_changed(&self) -> bool {
        let Ok(current) = Self::collect_keys(&self.root) else {
            return true;
        };
        current != self.entries
    }

    fn collect_tracked_paths(root: &Path) -> std::io::Result<Vec<PathBuf>> {
        let mut files = Vec::new();
        let meta = fs::metadata(root)?;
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
        if meta.is_dir() {
            Self::collect_dir_paths(root, &mut files)?;
            for sub in [
                "transformer",
                "text_encoder",
                "vae",
                "tokenizer",
                "tokenizer-compat",
                "diffusion_models",
                "text_encoders",
                "DiffusionModels",
                "TextEncoders",
                "VAE",
                "DiffusionModels/MOSS-Image-SFT/tokenizer",
                "diffusion_models/MOSS-Image-SFT/tokenizer",
            ] {
                let subdir = root.join(sub);
                if subdir.is_dir() {
                    Self::collect_dir_paths(&subdir, &mut files)?;
                }
            }
            files.sort();
        }
        Ok(files)
    }

    fn collect_dir_paths(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name == "config.json"
                || name == "tokenizer.json"
                || name == "tokenizer_config.json"
                || name == "generation_config.json"
                || name == "chat_template.jinja"
                || name == "tiktoken.model"
                || name == "model.safetensors.index.json"
                || name.ends_with(".safetensors")
                || name.ends_with(".gguf")
                || name.ends_with(".pth")
            {
                out.push(path);
            }
        }
        Ok(())
    }

    fn collect_keys(root: &Path) -> std::io::Result<Vec<(PathBuf, FileRegionKey)>> {
        let files = Self::collect_tracked_paths(root)?;
        let mut entries = Vec::with_capacity(files.len());
        for path in files {
            let key = FileRegionKey::from_path(&path)?;
            entries.push((path, key));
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
        let disk_fingerprint = DiskFingerprint::capture(&path).ok();
        Self::inspect_config_entry(id, entry, config, path, disk_fingerprint)
    }

    fn inspect_config_entry(
        id: &str,
        entry: &ModelEntryConfig,
        config: &Config,
        path: PathBuf,
        disk_fingerprint: Option<DiskFingerprint>,
    ) -> Result<Self> {
        let (kind, family) = infer_kind_and_family(id, &path, entry)?;
        let weights_digest = disk_fingerprint
            .as_ref()
            .map(|fp| fp.weights_digest.clone())
            .unwrap_or_else(|| format!("synthetic-{id}"));
        let (max_pos, est_wired, est_peak, est_lane_base, est_lane_per_tok, l1_reclaimable) =
            inspect_header_estimates(&path, kind, entry);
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
            residency_mode: entry.residency_mode.into(),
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
            lane_base_bytes: entry.lane_base_bytes.unwrap_or(est_lane_base),
            lane_bytes_per_token: entry.lane_bytes_per_token.unwrap_or(est_lane_per_tok),
            lane_reserve_tokens: entry.lane_reserve_tokens.unwrap_or(4096),
            default_for: entry.default_for.clone(),
        })
    }
}

fn infer_kind_and_family(
    id: &str,
    path: &Path,
    entry: &ModelEntryConfig,
) -> Result<(ModelKind, String)> {
    use vesperforge::image_manifest::{ImageModelKind, detect_image_checkpoint_with_components};

    entry.kind.validate_supported(id)?;
    if matches!(
        entry.kind,
        ModelKindConfig::Auto | ModelKindConfig::Image | ModelKindConfig::MossImage
    ) && let Ok(image) = detect_image_checkpoint_with_components(
        path,
        entry.transformer.as_deref(),
        entry.text_encoder.as_deref(),
        entry.vae.as_deref(),
    ) {
        return match image {
            ImageModelKind::MossImage => Ok((ModelKind::Image, "moss-image".into())),
            _ => Err(crate::config::unsupported_image_family(id, image.as_str())),
        };
    }
    Ok(match entry.kind {
        ModelKindConfig::Text => (ModelKind::Text, "text".into()),
        ModelKindConfig::Image => (ModelKind::Image, "image".into()),
        ModelKindConfig::Upscale => (ModelKind::Upscale, "upscale".into()),
        ModelKindConfig::MossImage => (ModelKind::Image, "moss-image".into()),
        ModelKindConfig::Anima | ModelKindConfig::Krea2 | ModelKindConfig::H3Image => {
            unreachable!()
        }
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
    })
}

fn inspect_header_estimates(
    path: &Path,
    kind: ModelKind,
    entry: &ModelEntryConfig,
) -> (u64, u64, u64, u64, u64, u64) {
    match kind {
        ModelKind::Image => {
            let paths = vesperforge::image_manifest::resolve_moss_weight_paths(
                path,
                entry.transformer.clone(),
                entry.text_encoder.clone(),
                entry.vae.clone(),
            );
            let disk_bytes = directory_weight_bytes(&paths.transformer)
                .saturating_add(directory_weight_bytes(&paths.vae));
            let text_enc_bytes = directory_weight_bytes(&paths.text_encoder);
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
            if let Ok(raw) = fs::read(path.join("config.json"))
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw)
            {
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
            }
            let total_bytes = directory_weight_bytes(path).max(64 << 20);
            (max_pos, total_bytes, total_bytes, lane_base, lane_per_token, 0)
        }
    }
}

fn directory_weight_bytes(path: &Path) -> u64 {
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() {
            return meta.len();
        }
    }
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut sum = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Some(name) = p.file_name().and_then(|n| n.to_str())
            && (name.ends_with(".safetensors") || name.ends_with(".gguf"))
            && let Ok(meta) = entry.metadata()
        {
            sum = sum.saturating_add(meta.len());
        }
    }
    sum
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
    pub measurement: MeasurementKind,
    pub active_lanes: usize,
    pub queued_requests: usize,
    pub generation: u64,
    pub last_used_unix_ms: u64,
    pub load_count: u64,
    pub evict_count: u64,
    pub weights_digest: String,
    pub max_position_embeddings: u64,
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
                preload_wired = preload_wired.saturating_add(spec.load_peak_wired_bytes.max(spec.full_wired_bytes));
                preload_peak = preload_peak.saturating_add(spec.load_peak_bytes.max(spec.full_peak_bytes));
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
        let Some(fp) = &current.disk_fingerprint else {
            return Ok(None);
        };
        if !fp.has_changed() {
            return Ok(None);
        }
        let refreshed = DiskFingerprint::capture(&fp.root).map_err(|err| {
            Fault::new(
                "device_unavailable",
                format!("Failed to inspect checkpoint `{id}` on disk: {err}"),
            )
        })?;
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
                Some(refreshed),
            )?,
            None => {
                let mut updated = (*current).clone();
                updated.weights_digest = refreshed.weights_digest.clone();
                updated.disk_fingerprint = Some(refreshed);
                updated
            }
        };
        if updated.kind != current.kind {
            return Err(Fault::new(
                "invalid_config",
                format!("Checkpoint `{id}` changed model kind"),
            ));
        }
        Ok(Some(updated))
    }
}
