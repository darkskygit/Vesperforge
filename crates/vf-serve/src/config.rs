use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::backend::{Fault, Result};
use crate::coordinator::TextOptions;
use crate::protocol::EventCreditBudget;
use vesperforge::precision::PrecisionMode;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub listen: SocketAddr,
    pub database: PathBuf,
    pub bearer_token_env: Option<String>,
    pub websocket: bool,
    pub max_connections: usize,
    pub max_request_bytes: usize,
    pub max_history_bytes: usize,
    pub max_asset_bytes: usize,
    pub max_event_count: usize,
    pub max_event_bytes: usize,
    pub max_preparations: usize,
    pub max_queued: usize,
    pub max_queue_bytes: usize,
    pub handoff_max_bytes: usize,
    pub response_ttl_seconds: u64,
    pub image_ttl_seconds: u64,
    pub drain_seconds: u64,
    /// A text lane whose client reads no event for this long is cancelled.
    pub max_stall_seconds: u64,
    pub device_max_wait_ms: u64,
    pub max_active_lanes: usize,
    pub metal_cap_bytes: Option<u64>,
    pub mlx_cache_limit_bytes: Option<u64>,
    pub policy_cap_bytes: Option<u64>,
    pub os_reserve_bytes: Option<u64>,
    pub context_store_dir: Option<PathBuf>,
    pub ephemeral_cold_encrypted: bool,
    pub defaults: ModelDefaults,
    pub models: BTreeMap<String, ModelEntryConfig>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelDefaults {
    pub preload: bool,
    pub pin: bool,
    /// Zero means models are only evicted under memory or OS pressure.
    pub idle_ttl_seconds: u64,
    pub switch_aging_ms: u64,
    pub queue_wait_timeout_ms: u64,
    pub load_timeout_ms: u64,
    /// Overrides the adaptive residency floor when set.
    pub min_residency_ms: Option<u64>,
}

impl Default for ModelDefaults {
    fn default() -> Self {
        Self {
            preload: false,
            pin: false,
            idle_ttl_seconds: 0,
            switch_aging_ms: 15_000,
            queue_wait_timeout_ms: 60_000,
            load_timeout_ms: 180_000,
            min_residency_ms: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKindConfig {
    #[default]
    Auto,
    Text,
    Image,
    Upscale,
    MossImage,
    Anima,
    Krea2,
    H3Image,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyModeConfig {
    #[default]
    Auto,
    ResidentDit,
    Staged,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntryConfig {
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub kind: ModelKindConfig,
    #[serde(default)]
    pub preload: Option<bool>,
    #[serde(default)]
    pub pin: Option<bool>,
    #[serde(default)]
    pub idle_ttl_seconds: Option<u64>,
    #[serde(default)]
    pub switch_aging_ms: Option<u64>,
    #[serde(default)]
    pub queue_wait_timeout_ms: Option<u64>,
    #[serde(default)]
    pub load_timeout_ms: Option<u64>,
    #[serde(default)]
    pub min_residency_ms: Option<u64>,
    #[serde(default)]
    pub precision: PrecisionMode,
    #[serde(default)]
    pub convert_target: Option<String>,
    #[serde(default)]
    pub quant_cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub lane_base_bytes: Option<u64>,
    #[serde(default)]
    pub lane_bytes_per_token: Option<u64>,
    #[serde(default)]
    pub lane_reserve_tokens: Option<u64>,
    #[serde(default)]
    pub residency_mode: ResidencyModeConfig,
    #[serde(default)]
    pub default_for: Vec<String>,
    /// Explicit image component overrides when weights live in separate directories.
    #[serde(default)]
    pub transformer: Option<PathBuf>,
    #[serde(default)]
    pub text_encoder: Option<PathBuf>,
    #[serde(default)]
    pub vae: Option<PathBuf>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub lora_dir: Option<PathBuf>,
    #[serde(default)]
    pub lane_wired_bytes: Option<u64>,
    #[serde(default)]
    pub lane_peak_bytes: Option<u64>,
}

impl ModelEntryConfig {
    pub fn to_text_model_config(&self, id: &str) -> Result<TextModelConfig> {
        let Some(checkpoint) = self.path.clone() else {
            return Err(Fault::new(
                "invalid_config",
                format!("Text model `{id}` requires a path"),
            ));
        };
        Ok(TextModelConfig {
            id: id.to_owned(),
            checkpoint,
            lane_base_bytes: self.lane_base_bytes.unwrap_or(default_lane_base_bytes()),
            lane_bytes_per_token: self
                .lane_bytes_per_token
                .unwrap_or(default_lane_bytes_per_token()),
            lane_reserve_tokens: self
                .lane_reserve_tokens
                .unwrap_or_else(default_lane_reserve_tokens),
            precision: self.precision,
            convert_target: self.convert_target.clone(),
            quant_cache_dir: self.quant_cache_dir.clone(),
        })
    }

    pub fn to_image_model_config(&self, id: &str) -> Result<ImageModelConfig> {
        let root = self.path.as_deref();
        let resolve = |explicit: &Option<PathBuf>, sub: &str| -> Option<PathBuf> {
            explicit
                .clone()
                .or_else(|| root.map(|dir| dir.join(sub)))
        };
        let Some(transformer) = resolve(&self.transformer, "transformer") else {
            return Err(Fault::new(
                "invalid_config",
                format!("Image model `{id}` requires a path or component paths"),
            ));
        };
        let Some(text_encoder) = resolve(&self.text_encoder, "text_encoder") else {
            return Err(Fault::new(
                "invalid_config",
                format!("Image model `{id}` requires a text_encoder path"),
            ));
        };
        let Some(vae) = resolve(&self.vae, "vae") else {
            return Err(Fault::new(
                "invalid_config",
                format!("Image model `{id}` requires a vae path"),
            ));
        };
        let Some(tokenizer) = resolve(&self.tokenizer, "tokenizer") else {
            return Err(Fault::new(
                "invalid_config",
                format!("Image model `{id}` requires a tokenizer path"),
            ));
        };
        Ok(ImageModelConfig {
            id: id.to_owned(),
            transformer,
            text_encoder,
            vae,
            tokenizer,
            lora_dir: self.lora_dir.clone(),
            lane_wired_bytes: self
                .lane_wired_bytes
                .unwrap_or_else(default_image_wired_bytes),
            lane_peak_bytes: self
                .lane_peak_bytes
                .unwrap_or_else(default_image_peak_bytes),
        })
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextModelConfig {
    pub id: String,
    pub checkpoint: PathBuf,
    pub lane_base_bytes: u64,
    pub lane_bytes_per_token: u64,
    /// Generated tokens a lane reserves memory for beyond its prompt, and the step it
    /// reserves next whenever it grows past that.
    #[serde(default = "default_lane_reserve_tokens")]
    pub lane_reserve_tokens: u64,
    /// Precision of every lane: auto, exact or fast.
    #[serde(default)]
    pub precision: PrecisionMode,
    /// Layout for Hugging Face FP8 and activation-order GPTQ weights: auto, bf16, q8 or oq4.
    #[serde(default)]
    pub convert_target: Option<String>,
    /// Directory that keeps converted Hugging Face checkpoints as MLX shards.
    #[serde(default)]
    pub quant_cache_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageModelConfig {
    pub id: String,
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    pub tokenizer: PathBuf,
    #[serde(default)]
    pub lora_dir: Option<PathBuf>,
    #[serde(default = "default_image_wired_bytes")]
    pub lane_wired_bytes: u64,
    #[serde(default = "default_image_peak_bytes")]
    pub lane_peak_bytes: u64,
}

fn default_lane_base_bytes() -> u64 {
    64 << 20
}

fn default_lane_bytes_per_token() -> u64 {
    256 << 10
}

fn default_lane_reserve_tokens() -> u64 {
    4096
}

fn default_image_wired_bytes() -> u64 {
    24 << 30
}

fn default_image_peak_bytes() -> u64 {
    33 << 30
}

impl Default for Config {
    fn default() -> Self {
        let event = EventCreditBudget::default();
        Self {
            listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
            database: "vesperforge.sqlite".into(),
            bearer_token_env: None,
            websocket: true,
            max_connections: 128,
            max_request_bytes: 32 << 20,
            max_history_bytes: 64 << 20,
            max_asset_bytes: 32 << 20,
            max_event_count: event.max_events,
            max_event_bytes: event.max_bytes,
            max_preparations: 8,
            max_queued: 128,
            max_queue_bytes: 64 << 20,
            handoff_max_bytes: 256 << 20,
            response_ttl_seconds: 86400,
            image_ttl_seconds: 3600,
            drain_seconds: 30,
            max_stall_seconds: 60,
            device_max_wait_ms: 1000,
            max_active_lanes: crate::governor::DEFAULT_MAX_ACTIVE_LANES,
            metal_cap_bytes: None,
            mlx_cache_limit_bytes: None,
            policy_cap_bytes: None,
            os_reserve_bytes: None,
            context_store_dir: None,
            ephemeral_cold_encrypted: true,
            defaults: ModelDefaults::default(),
            models: BTreeMap::new(),
        }
    }
}

const LEGACY_KEYS: &[&str] = &["text_model", "image_model", "upscale_models"];

impl Config {
    pub fn parse_toml(raw: &str) -> Result<Self> {
        let value: toml::Value = toml::from_str(raw)
            .map_err(|err| Fault::new("invalid_config", format!("Invalid TOML configuration: {err}")))?;
        if let Some(table) = value.as_table() {
            let legacy: Vec<&str> = LEGACY_KEYS
                .iter()
                .copied()
                .filter(|key| table.contains_key(*key))
                .collect();
            if !legacy.is_empty() {
                return Err(Fault::new(
                    "invalid_config",
                    format!(
                        "Removed legacy config key(s): {}. Migrate entries to [models.<id>] and [defaults].",
                        legacy.join(", ")
                    ),
                ));
            }
        }
        toml::from_str(raw)
            .map_err(|err| Fault::new("invalid_config", format!("Invalid configuration: {err}")))
    }

    pub fn load(path: &Path) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let raw = std::fs::read_to_string(path)?;
        Self::parse_toml(&raw).map_err(|fault| format!("{}: {}", fault.code, fault.message).into())
    }

    pub fn validate(&self, token: Option<&str>) -> Result<()> {
        let limits = [
            self.max_connections,
            self.max_preparations,
            self.max_queued,
            self.max_queue_bytes,
            self.handoff_max_bytes,
            self.max_active_lanes,
            self.max_event_count,
            self.max_event_bytes,
            self.max_request_bytes,
            self.max_history_bytes,
            self.max_asset_bytes,
        ];
        if limits
            .iter()
            .any(|&n| n == 0 || n > tokio::sync::Semaphore::MAX_PERMITS)
            || self.max_event_bytes > u32::MAX as usize
            || [
                self.response_ttl_seconds,
                self.image_ttl_seconds,
                self.device_max_wait_ms,
                self.drain_seconds,
                self.max_stall_seconds,
                self.defaults.switch_aging_ms,
                self.defaults.queue_wait_timeout_ms,
                self.defaults.load_timeout_ms,
            ]
            .contains(&0)
        {
            return Err(Fault::new("invalid_config", "Invalid resource limits"));
        }
        if token.is_some_and(|token| {
            token.is_empty() || token.bytes().any(|b| !(b'!'..=b'~').contains(&b))
        }) || (!self.listen.ip().is_loopback() && token.is_none())
        {
            return Err(Fault::new(
                "invalid_config",
                "A valid bearer token is required for a non-loopback listener",
            ));
        }
        let mut claimed_defaults = BTreeSet::new();
        for (id, entry) in &self.models {
            if id.is_empty() {
                return Err(Fault::new("invalid_config", "Model id must not be empty"));
            }
            if entry.path.is_none() && entry.transformer.is_none() {
                return Err(Fault::new(
                    "invalid_config",
                    format!("Model `{id}` must specify a path"),
                ));
            }
            if entry.lane_reserve_tokens.is_some_and(|n| n < 2) {
                return Err(Fault::new(
                    "invalid_config",
                    format!("Model `{id}` requires lane_reserve_tokens >= 2"),
                ));
            }
            for role in &entry.default_for {
                if !matches!(role.as_str(), "text" | "image" | "upscale") {
                    return Err(Fault::new(
                        "invalid_config",
                        format!("Model `{id}` has unsupported default_for role `{role}`"),
                    ));
                }
                if !claimed_defaults.insert(role.clone()) {
                    return Err(Fault::new(
                        "invalid_config",
                        format!("Multiple models claim default_for role `{role}`"),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn event_credit(&self) -> EventCreditBudget {
        EventCreditBudget {
            max_events: self.max_event_count,
            max_bytes: self.max_event_bytes,
        }
    }
    pub fn text_options(&self) -> TextOptions {
        TextOptions {
            stall_limit: Duration::from_secs(self.max_stall_seconds),
        }
    }
    pub(crate) fn response_ttl(&self) -> Duration {
        Duration::from_secs(self.response_ttl_seconds)
    }
    pub(crate) fn image_ttl(&self) -> Duration {
        Duration::from_secs(self.image_ttl_seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_keys_produce_migration_error() {
        for legacy in [
            "[text_model]\nid = \"a\"\ncheckpoint = \"/tmp\"\nlane_base_bytes = 1\nlane_bytes_per_token = 1\n",
            "[image_model]\nid = \"b\"\ntransformer = \"/t\"\ntext_encoder = \"/e\"\nvae = \"/v\"\ntokenizer = \"/k\"\n",
            "[upscale_models]\nx4 = \"/tmp/u.safetensors\"\n",
        ] {
            let err = Config::parse_toml(legacy).unwrap_err();
            assert_eq!(err.code, "invalid_config");
            assert!(err.message.contains("[models.<id>]"));
        }
    }

    #[test]
    fn parses_multi_model_table_and_defaults() {
        let raw = r#"
            listen = "127.0.0.1:8080"
            max_queued = 64
            max_queue_bytes = 33554432
            handoff_max_bytes = 134217728

            [defaults]
            preload = false
            pin = false
            idle_ttl_seconds = 0
            switch_aging_ms = 12000
            queue_wait_timeout_ms = 30000
            load_timeout_ms = 90000

            [models."glm-5.3"]
            path = "/tmp/glm"
            kind = "text"
            preload = true
            pin = true
            precision = "auto"

            [models."moss-image"]
            path = "/tmp/moss"
            kind = "moss-image"
            residency_mode = "staged"
            default_for = ["image"]
        "#;
        let cfg = Config::parse_toml(raw).unwrap();
        cfg.validate(None).unwrap();
        assert_eq!(cfg.models.len(), 2);
        assert_eq!(cfg.max_queued, 64);
        assert_eq!(cfg.defaults.switch_aging_ms, 12_000);
        assert_eq!(cfg.models["glm-5.3"].pin, Some(true));
        assert_eq!(cfg.models["moss-image"].residency_mode, ResidencyModeConfig::Staged);
    }
}
