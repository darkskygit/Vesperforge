use serde::Deserialize;
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::backend::{Fault, Result};
use crate::coordinator::TextOptions;
use crate::protocol::EventCreditBudget;
use vesperforge::precision::PrecisionMode;

#[derive(Clone, Deserialize)]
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
    pub text_model: Option<TextModelConfig>,
    pub image_model: Option<ImageModelConfig>,
    #[serde(default)]
    pub upscale_models: BTreeMap<String, PathBuf>,
}

#[derive(Clone, Deserialize)]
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

#[derive(Clone, Deserialize)]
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
            max_preparations: 4,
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
            text_model: None,
            image_model: None,
            upscale_models: BTreeMap::new(),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let config: Self = toml::from_str(&std::fs::read_to_string(path)?)?;
        Ok(config)
    }

    pub fn validate(&self, token: Option<&str>) -> Result<()> {
        let limits = [
            self.max_connections,
            self.max_preparations,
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
        Ok(())
    }

    pub(crate) fn event_credit(&self) -> EventCreditBudget {
        EventCreditBudget {
            max_events: self.max_event_count,
            max_bytes: self.max_event_bytes,
        }
    }
    pub fn text_options(&self) -> TextOptions {
        TextOptions { stall_limit: Duration::from_secs(self.max_stall_seconds) }
    }
    pub(crate) fn response_ttl(&self) -> Duration {
        Duration::from_secs(self.response_ttl_seconds)
    }
    pub(crate) fn image_ttl(&self) -> Duration {
        Duration::from_secs(self.image_ttl_seconds)
    }
}
