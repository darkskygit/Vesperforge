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
    pub public_base_url: Option<String>,
    pub database: PathBuf,
    pub bearer_token_env: Option<String>,
    pub websocket: bool,
    pub max_connections: usize,
    pub max_request_bytes: usize,
    pub max_history_bytes: usize,
    pub max_stored_response_bytes: usize,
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
    pub context_store_max_bytes: Option<u64>,
    /// Without `context_store_dir`, the limit of the in-memory snapshot store. `None` sizes it
    /// from host memory and zero turns it off.
    pub context_memory_max_bytes: Option<u64>,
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
    pub draft_model: Option<PathBuf>,
    #[serde(default)]
    pub draft_quant: Option<vesperforge::dflash2::DraftQuant>,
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
    pub t5_tokenizer: Option<PathBuf>,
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
            lane_base_bytes: self.lane_base_bytes,
            lane_bytes_per_token: self.lane_bytes_per_token,
            lane_reserve_tokens: self
                .lane_reserve_tokens
                .unwrap_or_else(default_lane_reserve_tokens),
            precision: self.precision,
            convert_target: self.convert_target.clone(),
            quant_cache_dir: self.quant_cache_dir.clone(),
            draft_model: self.draft_model.clone(),
            draft_quant: self.draft_quant,
        })
    }

    pub fn to_image_model_config(&self, id: &str) -> Result<ImageModelConfig> {
        use vesperforge::image_manifest::{
            MossWeightPaths, resolve_moss_tokenizer_path, resolve_moss_weight_paths,
        };

        if self.path.is_none()
            && [
                &self.transformer,
                &self.text_encoder,
                &self.vae,
                &self.tokenizer,
            ]
            .iter()
            .any(|path| path.is_none())
        {
            return Err(Fault::new(
                "invalid_config",
                format!("MOSS model `{id}` requires a root or all four component paths"),
            ));
        }
        let root = self.path.as_deref().unwrap_or_else(|| Path::new(""));
        let MossWeightPaths {
            transformer,
            text_encoder,
            vae,
        } = resolve_moss_weight_paths(
            root,
            self.transformer.clone(),
            self.text_encoder.clone(),
            self.vae.clone(),
        );
        let tokenizer = resolve_moss_tokenizer_path(self.tokenizer.clone(), root);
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
    pub lane_base_bytes: Option<u64>,
    pub lane_bytes_per_token: Option<u64>,
    /// Generated tokens a lane reserves memory for beyond its prompt, and the step it
    /// reserves next whenever it grows past that.
    #[serde(default = "default_lane_reserve_tokens")]
    pub lane_reserve_tokens: u64,
    /// Precision of every lane: auto, exact, fast or veryfast.
    #[serde(default)]
    pub precision: PrecisionMode,
    /// Layout for Hugging Face FP8 and activation-order GPTQ weights: auto, bf16, q8 or oq4.
    #[serde(default)]
    pub convert_target: Option<String>,
    /// Directory that keeps converted Hugging Face checkpoints as MLX shards.
    #[serde(default)]
    pub quant_cache_dir: Option<PathBuf>,
    /// External DFlash2 draft model directory.
    #[serde(default)]
    pub draft_model: Option<PathBuf>,
    /// Resident quantization layout for the external DFlash2 draft model.
    #[serde(default)]
    pub draft_quant: Option<vesperforge::dflash2::DraftQuant>,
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

pub(crate) fn default_lane_base_bytes() -> u64 {
    64 << 20
}

pub(crate) fn default_lane_bytes_per_token() -> u64 {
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
            public_base_url: None,
            database: "serve.sqlite".into(),
            bearer_token_env: None,
            websocket: true,
            max_connections: 128,
            max_request_bytes: 32 << 20,
            max_history_bytes: 64 << 20,
            max_stored_response_bytes: 256 << 20,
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
            context_store_max_bytes: None,
            context_memory_max_bytes: None,
            ephemeral_cold_encrypted: true,
            defaults: ModelDefaults::default(),
            models: BTreeMap::new(),
        }
    }
}

/// The configuration that `vesperforge serve` writes on its first start without flags.
pub const INITIAL_CONFIG: &str = r#"# Put checkpoints in the models directory next to this file and add a table
# for each one. Relative paths resolve against this file's directory.
#
# [models.qwen4]
# kind = "text"
# path = "models/Qwen4-35B-A3B"

listen = "127.0.0.1:8080"
"#;

pub(crate) fn valid_authority(raw: &str) -> bool {
    if raw.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control()
        || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#' | b'%' | b','))
    {
        return false;
    }
    let Ok(authority) = raw.parse::<axum::http::uri::Authority>() else { return false };
    let host = authority.host();
    if let Some(port) = raw.strip_prefix(host).filter(|suffix| !suffix.is_empty())
        && port.strip_prefix(':').filter(|port| port.bytes().all(|b| b.is_ascii_digit())).and_then(|port| port.parse::<u16>().ok()).is_none()
    {
        return false;
    }
    if let Some(ip) = host.strip_prefix('[').and_then(|host| host.strip_suffix(']')) {
        return ip.parse::<std::net::Ipv6Addr>().is_ok();
    }
    let host = host.strip_suffix('.').unwrap_or(host);
    if host.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return host.parse::<Ipv4Addr>().is_ok();
    }
    host.len() <= 253 && host.split('.').all(|label| {
        !label.is_empty() && label.len() <= 63
            && !label.starts_with('-') && !label.ends_with('-')
            && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

impl Config {
    pub fn parse_toml(raw: &str) -> Result<Self> {
        toml::from_str(raw)
            .map_err(|err| Fault::new("invalid_config", format!("Invalid configuration: {err}")))
    }

    /// Reads a TOML file. A leading `~` in a path expands to `$HOME`, and other relative paths
    /// resolve against the directory that holds the file. `database` replaces the file's
    /// database. Without either, the database is `serve.sqlite` in the default state directory.
    pub fn load(path: &Path, database: Option<PathBuf>) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let raw = std::fs::read_to_string(path).map_err(|err| {
            std::io::Error::new(err.kind(), format!("Cannot read configuration {}: {err}", path.display()))
        })?;
        let mut config = Self::parse_toml(&raw)
            .map_err(|fault| format!("{}: {}: {}", path.display(), fault.code, fault.message))?;
        let base = std::path::absolute(path)?;
        config.rebase(base.parent().unwrap_or(Path::new("/")))?;
        if let Some(database) = database {
            config.database = database;
        } else if !raw.parse::<toml::Table>().is_ok_and(|table| table.contains_key("database")) {
            config.database = vesperforge::paths::default_state_dir()?.join("serve.sqlite");
        }
        Ok(config)
    }

    /// Prepares the home layout and writes a configuration without models at
    /// `home/vesperforge.toml` unless one exists. Returns whether this call wrote it.
    pub fn init_home(home: &Path) -> std::io::Result<bool> {
        vesperforge::paths::prepare_home(home)?;
        let path = home.join(vesperforge::paths::CONFIG_FILE);
        if path.exists() {
            return Ok(false);
        }
        let temp = home.join(format!(".{}.{}.tmp", vesperforge::paths::CONFIG_FILE, std::process::id()));
        std::fs::write(&temp, INITIAL_CONFIG)?;
        // A hard link never replaces a file that another process created first.
        let linked = std::fs::hard_link(&temp, &path);
        let _ = std::fs::remove_file(&temp);
        match linked {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(err) => Err(std::io::Error::new(err.kind(), format!("Cannot create {}: {err}", path.display()))),
        }
    }

    /// Expands a leading `~` in every path of the configuration and joins the remaining
    /// relative paths onto `base`.
    pub fn rebase(&mut self, base: &Path) -> std::io::Result<()> {
        let resolve = |path: &mut PathBuf| -> std::io::Result<()> {
            let expanded = vesperforge::paths::expand_tilde(path)?;
            *path = if expanded.is_relative() { base.join(expanded) } else { expanded };
            Ok(())
        };
        resolve(&mut self.database)?;
        if let Some(dir) = &mut self.context_store_dir {
            resolve(dir)?;
        }
        for entry in self.models.values_mut() {
            for path in [
                &mut entry.path,
                &mut entry.quant_cache_dir,
                &mut entry.draft_model,
                &mut entry.transformer,
                &mut entry.text_encoder,
                &mut entry.vae,
                &mut entry.tokenizer,
                &mut entry.t5_tokenizer,
                &mut entry.lora_dir,
            ]
            .into_iter()
            .flatten()
            {
                resolve(path)?;
            }
        }
        Ok(())
    }

    pub(crate) fn normalized_public_base(&self) -> Result<Option<String>> {
        self.public_base_url.as_ref().map(|base| {
            let fault = || Fault::new("invalid_config", "public_base_url requires an HTTP(S) URL with a valid host and optional path");
            let (scheme, rest) = base.split_once("://").ok_or_else(fault)?;
            let authority = rest.split('/').next().unwrap();
            if !matches!(scheme, "http" | "https")
                || !valid_authority(authority)
                || base.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || matches!(b, b'?' | b'#' | b'\\'))
            {
                return Err(fault());
            }
            let uri: axum::http::Uri = base.parse().map_err(|_| fault())?;
            if uri.path().split('/').any(|segment| {
                matches!(segment.to_ascii_lowercase().replace("%2e", ".").as_str(), "." | "..")
            }) {
                return Err(fault());
            }
            Ok(base.trim_end_matches('/').to_owned())
        }).transpose()
    }

    pub fn validate(&self, token: Option<&str>) -> Result<()> {
        self.normalized_public_base()?;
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
            self.max_stored_response_bytes,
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
        let min_context_bytes = 2 * vesperforge::context_store::segment::SEGMENT_BYTES;
        if self.context_store_max_bytes.is_some_and(|bytes| bytes < min_context_bytes) {
            return Err(Fault::new(
                "invalid_config",
                format!("context_store_max_bytes must be at least {min_context_bytes} bytes"),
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
            if entry.draft_quant.is_some() && entry.draft_model.is_none() {
                return Err(Fault::new(
                    "invalid_config",
                    format!("Model `{id}` requires draft_model when draft_quant is set"),
                ));
            }
            if entry.draft_model.is_some()
                && !matches!(entry.kind, ModelKindConfig::Auto | ModelKindConfig::Text)
            {
                return Err(Fault::new(
                    "invalid_config",
                    format!("Model `{id}` supports draft_model only for text models"),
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
    fn context_collection_threshold_requires_two_segments() {
        let config = Config::default();
        assert_eq!(config.context_store_max_bytes, None);
        assert!(config.validate(None).is_ok());
        let minimum = 2 * vesperforge::context_store::segment::SEGMENT_BYTES;
        for (bytes, valid) in [(0, false), (minimum - 1, false), (minimum, true), (u64::MAX, true)] {
            let config = Config { context_store_max_bytes: Some(bytes), ..Config::default() };
            assert_eq!(config.validate(None).is_ok(), valid, "{bytes}");
        }
    }

    #[test]
    fn public_image_base_requires_a_safe_absolute_http_url() {
        for (base, expected) in [
            ("https://images.example.com/prefix/", "https://images.example.com/prefix"),
            ("http://[::1]:8080/", "http://[::1]:8080"),
            ("http://127.0.0.1", "http://127.0.0.1"),
        ] {
            let config = Config { public_base_url: Some(base.into()), ..Config::default() };
            assert_eq!(config.normalized_public_base().unwrap().as_deref(), Some(expected));
        }
        for base in [
            "file://example.com", "http://user@example.com", "http://example.com?query=1",
            "https://example.com/#fragment", "http://example.com:65536", "http://example.com/a/../b",
            "http://example.com/a/%2e%2e/b", "http://example.com\\host",
        ] {
            let config = Config { public_base_url: Some(base.into()), ..Config::default() };
            assert_eq!(config.validate(None).unwrap_err().code, "invalid_config", "{base}");
        }
    }

    #[test]
    fn published_server_examples_parse_with_the_real_config() {
        let docs = include_str!("../../../docs/operations.md");
        let docs_toml = docs
            .split_once("```toml\n")
            .unwrap()
            .1
            .split_once("\n```")
            .unwrap()
            .0;
        let site: serde_json::Value =
            serde_json::from_str(include_str!("../../../site/src/data/quickstart.json")).unwrap();
        let snippet = site["cmd-serve"].as_str().unwrap();
        let (write_config, launch) = snippet.split_once("\nvesperforge serve ").unwrap();
        assert_eq!(launch, "--config serve.toml");
        let temp = tempfile::tempdir().unwrap();
        let command = std::process::Command::new("sh")
            .args(["-ec", write_config])
            .current_dir(temp.path())
            .env("HOME", "/example")
            .output()
            .unwrap();
        assert!(command.status.success(), "{:?}", command.stderr);
        let site_toml = std::fs::read_to_string(temp.path().join("serve.toml")).unwrap();
        for raw in [docs_toml, site_toml.as_str()] {
            let config = Config::parse_toml(raw).unwrap();
            config.validate(None).unwrap();
            let model = config.models["qwen4"]
                .to_text_model_config("qwen4")
                .unwrap();
            assert!(model.checkpoint.ends_with("models/Qwen4-35B-A3B"));
            assert_eq!(model.lane_base_bytes, Some(21474836480));
            assert_eq!(model.lane_bytes_per_token, Some(139264));
        }
    }

    #[test]
    fn init_home_writes_a_loadable_config_without_models_once() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        assert!(Config::init_home(&home).unwrap());
        assert!(!Config::init_home(&home).unwrap());
        for name in ["models", "workspace", "cache", "state"] {
            assert!(home.join(name).is_dir(), "{name}");
        }
        for name in ["cache", "state"] {
            assert!(home.join(name).join(".metadata_never_index").is_file(), "{name}");
        }
        let mode = std::fs::metadata(home.join("state")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        let names: Vec<_> = std::fs::read_dir(&home).unwrap().map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(names.len(), 5, "{names:?}");

        let path = home.join("vesperforge.toml");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), INITIAL_CONFIG);
        let config = Config::load(&path, None).unwrap();
        config.validate(None).unwrap();
        assert!(config.models.is_empty());
        assert_eq!(config.context_store_dir, None);
        assert_eq!(config.listen, SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080));
        assert!(config.database.ends_with("serve.sqlite"));
        assert!(config.database.is_absolute());
    }

    #[test]
    fn load_resolves_relative_paths_against_the_config_directory() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("etc");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("serve.toml");
        std::fs::write(&path, r#"
            database = "state/serve.sqlite"
            context_store_dir = "cache/context"

            [models.text]
            path = "models/text"
            quant_cache_dir = "cache/quant"

            [models.moss]
            kind = "moss-image"
            transformer = "t.safetensors"
            text_encoder = "/abs/e.safetensors"
            vae = "v.safetensors"
            tokenizer = "tok"
            t5_tokenizer = "t5"
            lora_dir = "lora"
        "#).unwrap();
        let config = Config::load(&path, None).unwrap();
        assert_eq!(config.database, dir.join("state/serve.sqlite"));
        assert_eq!(config.context_store_dir, Some(dir.join("cache/context")));
        let text = &config.models["text"];
        assert_eq!(text.path, Some(dir.join("models/text")));
        assert_eq!(text.quant_cache_dir, Some(dir.join("cache/quant")));
        let moss = &config.models["moss"];
        assert_eq!(moss.path, None);
        assert_eq!(moss.transformer, Some(dir.join("t.safetensors")));
        assert_eq!(moss.text_encoder, Some(PathBuf::from("/abs/e.safetensors")));
        assert_eq!(moss.vae, Some(dir.join("v.safetensors")));
        assert_eq!(moss.tokenizer, Some(dir.join("tok")));
        assert_eq!(moss.t5_tokenizer, Some(dir.join("t5")));
        assert_eq!(moss.lora_dir, Some(dir.join("lora")));
    }

    #[test]
    fn rebase_expands_a_leading_tilde_before_joining_the_config_directory() {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        assert!(home.is_absolute());
        let mut config = Config::parse_toml(r#"
            context_store_dir = "~/.vesperforge/cache/context"

            [models.text]
            path = "~/Downloads/Qwen4"
            quant_cache_dir = "~other/quant"
        "#).unwrap();
        config.rebase(Path::new("/etc/vf")).unwrap();
        assert_eq!(config.context_store_dir, Some(home.join(".vesperforge/cache/context")));
        assert_eq!(config.models["text"].path, Some(home.join("Downloads/Qwen4")));
        assert_eq!(config.models["text"].quant_cache_dir, Some(PathBuf::from("/etc/vf/~other/quant")));
        assert_eq!(config.database, PathBuf::from("/etc/vf/serve.sqlite"));
    }

    #[test]
    fn staged_image_families_parse() {
        for (family, kind) in [
            ("anima", ModelKindConfig::Anima),
            ("krea2", ModelKindConfig::Krea2),
            ("h3-image", ModelKindConfig::H3Image),
        ] {
            let config = Config::parse_toml(&format!(
                "[models.image]\nkind = \"{family}\"\npath = \"/checkpoint\""
            ))
            .unwrap();
            assert_eq!(config.models["image"].kind, kind);
        }
    }

    #[test]
    fn moss_root_resolves_loadable_components_and_tokenizer_overrides() {
        let root = tempfile::tempdir().unwrap();
        let transformer = root
            .path()
            .join("DiffusionModels/moss_image_sft_bf16.safetensors");
        let encoder = root.path().join("TextEncoders/qwen3.5_9b_bf16.safetensors");
        let vae = root.path().join("VAE/flux2-vae_small.safetensors");
        let tokenizer = root
            .path()
            .join("DiffusionModels/MOSS-Image-SFT/tokenizer/tokenizer.json");
        for file in [&transformer, &encoder, &vae, &tokenizer] {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, b"").unwrap();
        }
        let model = tokenizers::models::wordlevel::WordLevel::default();
        tokenizers::Tokenizer::new(model)
            .save(&tokenizer, false)
            .unwrap();

        let config = Config::parse_toml(&format!(
            r#"[models.moss]
path = {:?}
kind = "moss-image""#,
            root.path()
        ))
        .unwrap();
        let entry = &config.models["moss"];
        let paths = entry.to_image_model_config("moss").unwrap();
        assert_eq!(paths.transformer, transformer);
        assert_eq!(paths.text_encoder, encoder);
        assert_eq!(paths.vae, vae);
        assert_eq!(paths.tokenizer, tokenizer);
        let registry = crate::registry::ModelRegistry::from_config(&config).unwrap();
        assert_eq!(registry.get("moss").unwrap().family, "moss-image");
        crate::native::NativeImages::load(Some(paths), Default::default()).unwrap();

        let mut explicit = entry.clone();
        explicit.path = None;
        explicit.transformer = Some(transformer);
        explicit.text_encoder = Some(encoder);
        explicit.vae = Some(vae);
        explicit.tokenizer = Some(tokenizer.parent().unwrap().to_path_buf());
        let paths = explicit.to_image_model_config("moss").unwrap();
        assert_eq!(paths.tokenizer, tokenizer);
        crate::native::NativeImages::load(Some(paths), Default::default()).unwrap();
    }

    #[test]
    fn unknown_config_keys_are_rejected() {
        for (key, removed) in [
            ("text_model", "[text_model]\nid = \"a\"\ncheckpoint = \"/tmp\"\nlane_base_bytes = 1\nlane_bytes_per_token = 1\n"),
            ("image_model", "[image_model]\nid = \"b\"\ntransformer = \"/t\"\ntext_encoder = \"/e\"\nvae = \"/v\"\ntokenizer = \"/k\"\n"),
            ("upscale_models", "[upscale_models]\nx4 = \"/tmp/u.safetensors\"\n"),
        ] {
            let err = Config::parse_toml(removed).unwrap_err();
            assert_eq!(err.code, "invalid_config");
            assert!(err.message.contains(key), "{}", err.message);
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

    #[test]
    fn draft_model_and_draft_quant_parse_rebase_and_validate() {
        use vesperforge::dflash2::DraftQuant;
        let raw = r#"
            [models.qwen]
            kind = "text"
            path = "models/qwen"
            draft_model = "models/dflash2"
            draft_quant = "q4"
        "#;
        let mut cfg = Config::parse_toml(raw).unwrap();
        cfg.validate(None).unwrap();
        cfg.rebase(Path::new("/srv/vf")).unwrap();
        let entry = &cfg.models["qwen"];
        assert_eq!(entry.draft_model, Some(PathBuf::from("/srv/vf/models/dflash2")));
        assert_eq!(entry.draft_quant, Some(DraftQuant::Q4));
        let text = entry.to_text_model_config("qwen").unwrap();
        assert_eq!(text.draft_model, Some(PathBuf::from("/srv/vf/models/dflash2")));
        assert_eq!(text.draft_quant, Some(DraftQuant::Q4));

        for (raw_quant, expected) in [
            ("q4", DraftQuant::Q4),
            ("q8", DraftQuant::Q8),
            ("bf16", DraftQuant::Bf16),
        ] {
            let parsed = Config::parse_toml(&format!(
                "[models.m]\npath = \"/tmp/m\"\ndraft_model = \"/tmp/d\"\ndraft_quant = \"{raw_quant}\"\n"
            ))
            .unwrap();
            assert_eq!(parsed.models["m"].draft_quant, Some(expected));
        }

        // draft_quant without draft_model is rejected.
        let missing_draft = Config::parse_toml(
            "[models.m]\npath = \"/tmp/m\"\ndraft_quant = \"q8\"\n",
        )
        .unwrap();
        assert_eq!(missing_draft.validate(None).unwrap_err().code, "invalid_config");

        // draft_model on non-text kind is rejected.
        let non_text = Config::parse_toml(
            "[models.img]\nkind = \"moss-image\"\npath = \"/tmp/img\"\ndraft_model = \"/tmp/d\"\n",
        )
        .unwrap();
        assert_eq!(non_text.validate(None).unwrap_err().code, "invalid_config");
    }
}
