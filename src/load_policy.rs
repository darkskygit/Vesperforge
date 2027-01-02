//! Checkpoint load policy shared by the prompt, batch and server entry points.
//!
//! One resolver turns the checkpoint, the caller's explicit choices and the environment into
//! the loader (MTP head), the default Metal wired budget and the
//! default MLX buffer-cache limit. Every entry point keeps its explicit flags; the policy only
//! fills what the caller left open.

use crate::inkling2_loader::{Inkling2Config, Inkling2Manifest, Inkling2MemoryBudget, Inkling2Scratch};

use std::{
    ffi::{OsStr, OsString},
    fs::File,
    io::BufReader,
    path::Path,
};

use serde_json::Value;

use crate::{
    deepseek41_loader::{DeepSeek41Config, DeepSeek41Manifest, EngramFormat},
    nemochonk_loader::NemoChonkParams,
    precision::{Plan, PrecisionMode},
    text::{TextError, TextModel},
};

const GIB: u64 = 1 << 30;
/// Host memory kept free on top of a wired budget.
const HOST_RESERVE_BYTES: u64 = 16 * GIB;
/// MLX buffer-cache limit for GLM-5.3.
pub const GLM_CACHE_LIMIT_BYTES: u64 = 2 * GIB;
/// Host-scaled MLX buffer-cache limit for GLM-5.3.
/// Preserves 2 GiB on hosts above 64 GiB and scales down on 16 GiB, 32 GiB and 64 GiB hosts.
pub fn glm_cache_limit_for_host(host_total_bytes: u64) -> u64 {
    if host_total_bytes == 0 || host_total_bytes > 64 * GIB {
        GLM_CACHE_LIMIT_BYTES
    } else if host_total_bytes <= 16 * GIB {
        256 << 20
    } else if host_total_bytes <= 32 * GIB {
        512 << 20
    } else {
        GIB
    }
}
/// Upper bound GLM staging caches stay within under arbiter management (matches CLI 4 GiB clamp).
pub const GLM_MAX_CACHE_LIMIT_BYTES: u64 = 4 * GIB;

/// Resolve the served MLX buffer-cache limit so GLM keeps its 4 GiB ceiling inside
/// `WiredLimitArbiter` instead of clamping MLX directly in C++.
pub fn resolve_serve_cache_limit(
    checkpoint: &Checkpoint,
    configured: Option<u64>,
    policy: &ResolvedLoadPolicy,
) -> Option<u64> {
    let limit = configured.or(policy.cache_limit_bytes);
    if checkpoint.glm {
        Some(limit.map_or(GLM_MAX_CACHE_LIMIT_BYTES, |bytes| bytes.min(GLM_MAX_CACHE_LIMIT_BYTES)))
    } else {
        limit
    }
}
/// MLX buffer-cache limit for the other text families outside the Flash batch pool.
pub const TEXT_CACHE_LIMIT_BYTES: u64 = 4 * GIB;
/// Host-scaled MLX buffer-cache limit for text families.
/// Preserves 4 GiB on 64 GiB+ hosts and narrows to 512 MiB (<= 16 GiB) or 1 GiB (<= 32 GiB).
pub fn text_cache_limit_for_host(host_total_bytes: u64) -> u64 {
    if host_total_bytes == 0 || host_total_bytes > 32 * GIB {
        TEXT_CACHE_LIMIT_BYTES
    } else if host_total_bytes <= 16 * GIB {
        512 << 20
    } else {
        GIB
    }
}
/// MLX buffer-cache limits for DeepSeek prefill and decode, respectively.
pub const DEEPSEEK41_PREFILL_CACHE_BYTES: u64 = 3 * GIB / 2;
/// Host-scaled MLX prefill buffer-cache limit for DeepSeek.
/// Preserves 1.5 GiB on hosts above 64 GiB and scales down on 16 GiB, 32 GiB and 64 GiB hosts.
pub fn deepseek41_prefill_cache_limit_for_host(host_total_bytes: u64) -> u64 {
    if host_total_bytes == 0 || host_total_bytes > 64 * GIB {
        DEEPSEEK41_PREFILL_CACHE_BYTES
    } else if host_total_bytes <= 16 * GIB {
        192 << 20
    } else if host_total_bytes <= 32 * GIB {
        384 << 20
    } else {
        768 << 20
    }
}
pub const DEEPSEEK41_DECODE_CACHE_BYTES: u64 = GIB;
/// Extra headroom margin required above trunk + mtp before admitting DSpark weights.
pub const DEEPSEEK41_DSPARK_OVERHEAD_BYTES: u64 = 2 * GIB;
/// Wired budgets (GiB, best first) for GLM with its NextN head loaded.
pub const GLM_NEXTN_WIRED_GIB: &[u64] = &[192, 188, 184];
/// Wired budgets (GiB, best first) for GLM without NextN.
pub const GLM_WIRED_GIB: &[u64] = &[188, 184];
/// Wired budgets (GiB, best first) for Flash-Next.
pub const FLASH_NEXT_WIRED_GIB: &[u64] = &[188, 184, 176];
const FLASH_DRAFT_HEAD_BUILD_SCRATCH_BYTES: u64 = 128 << 20;
const FLASH_DRAFT_HEAD_HOST_RESERVE_BYTES: u64 = 4 * GIB;
const FLASH_DRAFT_HEAD_PER_STREAM_BYTES: u64 = GIB;

/// Byte size of an affine 64-group quantized MTP draft head copy (`vocab x hidden`).
pub fn flash_mtp_draft_head_bytes(vocab_size: usize, hidden_size: usize, bits: usize) -> u64 {
    const GROUP_SIZE: usize = 64;
    if vocab_size == 0
        || hidden_size == 0
        || bits == 0
        || !hidden_size.is_multiple_of(GROUP_SIZE)
        || !(hidden_size * bits).is_multiple_of(32)
    {
        return 0;
    }
    let packed_bytes = (hidden_size * bits / 32) * 4;
    let group_bytes = (hidden_size / GROUP_SIZE) * 2;
    (vocab_size as u64).saturating_mul((packed_bytes + 2 * group_bytes) as u64)
}

/// Admit the independent 3-bit MTP draft head only for single-stream runs (`streams == 1`)
/// on non-Ultra GPUs when host reclaimable memory and Metal wired headroom leave zero-swap margin.
pub fn flash_mtp_draft_head_admitted(
    resident_bytes: u64,
    draft_head_bytes: u64,
    streams: usize,
    limits: Option<[u64; 4]>,
    metal_headroom: Option<(u64, u64)>,
    cap_bytes: Option<u64>,
    is_ultra_gpu: bool,
) -> bool {
    if draft_head_bytes == 0 || streams != 1 || is_ultra_gpu {
        return false;
    }
    let needed = draft_head_bytes
        .saturating_add(FLASH_DRAFT_HEAD_BUILD_SCRATCH_BYTES)
        .saturating_add(FLASH_DRAFT_HEAD_PER_STREAM_BYTES);
    let used = metal_headroom.map_or(resident_bytes, |(active_plus_cache, _)| {
        active_plus_cache.max(resident_bytes)
    });
    if let Some(cap) = cap_bytes
        && used.saturating_add(needed) > cap
    {
        return false;
    }
    if let Some([recommended, reclaimable, pressure, override_limit]) = limits {
        if pressure != 1 {
            return false;
        }
        let reserve = FLASH_DRAFT_HEAD_HOST_RESERVE_BYTES.min(recommended / 4);
        if reclaimable < needed.saturating_add(reserve) {
            return false;
        }
        let wired_cap = if override_limit > 0 {
            recommended.min(override_limit)
        } else {
            recommended
        };
        if used.saturating_add(needed) > wired_cap {
            return false;
        }
    } else if let Some((_, recommended)) = metal_headroom
        && used.saturating_add(needed) > recommended
    {
        return false;
    }
    true
}

/// What the checkpoint directory declares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Checkpoint {
    /// `model_type == "glm5_next"`.
    pub glm: bool,
    /// `model_type == "qwen4_exp"`.
    pub flash_next: bool,
    /// Qwen4 MoE with hidden width 2048.
    pub qwen4_moe: bool,
    /// GLM with the NextN (`layers.45.eh_proj`) head in its weight index.
    pub glm_nextn: bool,
    pub deepseek41: bool,
    pub deepseek41_trellis: bool,
    pub bailing: bool,
    pub inkling2: bool,
    pub ernie55: bool,
    pub nemochonk: bool,
    pub nemochonk_flash_422b: bool,
    pub max_position_embeddings: Option<usize>,
}

impl Checkpoint {
    pub fn probe(path: &Path) -> Self {
        if crate::gguf::is_gguf(path) {
            return crate::gguf::Checkpoint::open(path).map_or_else(|_| Self::default(), |checkpoint| {
                Self::from_gguf(&checkpoint)
            });
        }
        let read = |name: &str| -> Option<Value> {
            serde_json::from_reader(BufReader::new(File::open(path.join(name)).ok()?)).ok()
        };
        if let Some(params) = read("params.json")
            && NemoChonkParams::recognizes(&params)
        {
            let flash_422b =
                params["dim"].as_u64() == Some(5632) && params["n_layers"].as_u64() == Some(92);
            let max_pos = params["max_position_embeddings"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(1_048_576);
            return Self {
                nemochonk: true,
                nemochonk_flash_422b: flash_422b,
                max_position_embeddings: Some(max_pos),
                ..Self::default()
            };
        }
        let config = read("config.json").unwrap_or_default();
        if config["model_type"].as_str() == Some("nemochonk") {
            let dim = config["dim"].as_u64().or_else(|| config["hidden_size"].as_u64());
            let layers = config["n_layers"]
                .as_u64()
                .or_else(|| config["num_hidden_layers"].as_u64());
            let max_pos = config["max_position_embeddings"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(1_048_576);
            return Self {
                nemochonk: true,
                nemochonk_flash_422b: dim == Some(5632) && layers == Some(92),
                max_position_embeddings: Some(max_pos),
                ..Self::default()
            };
        }
        if crate::ernie55_loader::Ernie55Config::recognizes(&config) {
            return Self { ernie55: true, ..Self::default() };
        }
        if Inkling2Config::recognizes(&config) {
            return Self { inkling2: true, ..Self::default() };
        }
        let deepseek41 = crate::deepseek41_loader::DeepSeek41Config::recognizes(&config);
        let bailing = crate::bailing_loader::BailingConfig::recognizes(&config);
        let model_type = config["model_type"].as_str();
        let glm = model_type == Some("glm5_next");
        // NextN under any of its stored names (see `glm53::model_name`).
        let glm_nextn = glm
            && read("model.safetensors.index.json").is_some_and(|index| {
                index["weight_map"].as_object().is_some_and(|map| {
                    map.iter().any(|(name, shard)| {
                        shard.is_string()
                            && crate::glm53::model_name(name).as_deref()
                                == Some("model.language_model.layers.45.eh_proj.weight")
                    })
                })
            });
        Self {
            glm, flash_next: model_type == Some("qwen4_exp"), qwen4_moe: model_type == Some("qwen4_moe"),
            glm_nextn, deepseek41, deepseek41_trellis: deepseek41 && deepseek41_declares_trellis(&config), bailing,
            inkling2: false, ernie55: false,
            nemochonk: false, nemochonk_flash_422b: false, max_position_embeddings: None,
        }
    }

    /// Families that apply their own wired budget from context and lane geometry.
    pub fn manages_wired_budget(&self) -> bool {
        self.bailing || self.inkling2 || self.ernie55 || self.nemochonk
    }

    /// Load a family with its own wired budget for a single-session probe.
    pub fn load_with_family_wired_budget(&self, path: &Path, limit: u64) -> Result<TextModel, TextError> {
        if self.bailing {
            TextModel::load_bailing_for_context(path, 1, false, 0, Some(limit))
        } else if self.inkling2 {
            TextModel::load_inkling2_for_context(path, 1, false, 0, Some(limit))
        } else if self.ernie55 {
            TextModel::load_ernie55_for_context(path, 1, false, 0, Some(limit))
        } else if self.nemochonk {
            TextModel::load_nemochonk_for_context(path, 1, 0, Some(limit))
        } else {
            Err(TextError::other("The checkpoint does not manage its own wired budget".into()))
        }
    }

    pub fn from_gguf(checkpoint: &crate::gguf::Checkpoint) -> Self {
        let glm = checkpoint.is_glm();
        Self {
            glm,
            flash_next: checkpoint.is_flash_next(),
            qwen4_moe: checkpoint.is_qwen4_moe(),
            glm_nextn: glm && checkpoint.has_mtp(),
            deepseek41: false, deepseek41_trellis: false,
            bailing: false,
            inkling2: false,
            ernie55: false,
            nemochonk: false,
            nemochonk_flash_422b: false,
            max_position_embeddings: None,
        }
    }
}

/// Environment settings the policy reads, captured once.
#[derive(Clone, Debug, Default)]
pub struct EnvKnobs {
    /// `VESPERFORGE_MTP`.
    pub mtp: Option<OsString>,
    /// `VESPERFORGE_FLASH_MTP`.
    pub flash_mtp: Option<OsString>,
    /// `VESPERFORGE_GLM_MTP`.
    pub glm_mtp: Option<OsString>,
    /// `VESPERFORGE_CANDIDATE_PLAN` is set.
    pub candidate_plan: bool,
    /// `VESPERFORGE_DSV41_DSPARK`.
    pub dsv41_dspark: Option<OsString>,
}

impl EnvKnobs {
    pub fn from_env() -> Self {
        Self {
            mtp: std::env::var_os("VESPERFORGE_MTP"),
            flash_mtp: std::env::var_os("VESPERFORGE_FLASH_MTP"),
            glm_mtp: std::env::var_os("VESPERFORGE_GLM_MTP"),
            candidate_plan: std::env::var_os("VESPERFORGE_CANDIDATE_PLAN").is_some(),
            dsv41_dspark: std::env::var_os("VESPERFORGE_DSV41_DSPARK"),
        }
    }

    fn mtp_disabled(&self) -> bool {
        self.mtp.as_deref() == Some(OsStr::new("0"))
    }

    fn mtp_enabled(&self) -> bool {
        matches!(
            self.mtp.as_deref().and_then(OsStr::to_str),
            Some("1" | "probe")
        )
    }

    fn dsv41_dspark_enabled(&self) -> bool {
        self.dsv41_dspark.as_deref() != Some(OsStr::new("0"))
    }
}

/// `"1"` forces on, `"0"` forces off, anything else defers to the default.
fn switch(value: Option<&OsStr>) -> Option<bool> {
    match value?.to_str()? {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

/// The entry point that loads the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// One `--prompt` run.
    Prompt,
    /// A `--requests` batch run with this many slots.
    Batch { streams: usize },
    /// The long-lived HTTP server.
    Serve,
}

/// The caller's explicit choices.
#[derive(Clone, Copy, Debug)]
pub struct LoadPolicyInput {
    pub entry: Entry,
    pub precision: PrecisionMode,
    /// `--mtp` or `--mtp-file` (also `--mtp-probe` for a prompt run).
    pub mtp: bool,
    /// `--no-mtp`.
    pub no_mtp: bool,
    /// A token-comparison harness is attached (batch only): no opportunistic defaults.
    pub comparison: bool,
}

impl LoadPolicyInput {
    /// Tri-state CLI override: `Some(false)` for `--no-mtp`, `Some(true)` for `--mtp`, `None` when unset.
    pub fn mtp_override(&self) -> Option<bool> {
        if self.no_mtp {
            Some(false)
        } else if self.mtp {
            Some(true)
        } else {
            None
        }
    }

    /// Server load policy for `precision`.
    pub fn serve_with_precision(precision: PrecisionMode) -> Self {
        Self::serve_with_options(precision, false)
    }

    /// Server load policy for `precision` with optional native MTP suppression.
    pub fn serve_with_options(precision: PrecisionMode, no_mtp: bool) -> Self {
        Self {
            entry: Entry::Serve,
            precision,
            mtp: false,
            no_mtp,
            comparison: false,
        }
    }

    /// Default `auto` server load policy.
    pub fn serve() -> Self {
        Self::serve_with_precision(PrecisionMode::Auto)
    }
}

/// Loader variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoad {
    /// The checkpoint's MTP head is required.
    Mtp,
    /// Load the MTP head whenever the checkpoint ships one (batch only).
    AutoMtp { dense: bool, flash: bool },
    Plain,
}

impl ModelLoad {
    /// Load for a batch run with explicit conversion options and `streams` slots.
    pub fn load_batch_with_options(
        self,
        path: &Path,
        streams: usize,
        convert: &crate::quant_convert::Options,
        before_weights: impl FnOnce(bool) -> std::io::Result<()>,
    ) -> Result<TextModel, TextError> {
        match self {
            Self::Mtp => TextModel::load_batch_streams_mtp_with_options(path, streams, convert, before_weights),
            Self::AutoMtp { dense, flash } => {
                TextModel::load_batch_streams_auto_mtp_with_options(path, streams, dense, flash, convert, before_weights)
            }
            Self::Plain => TextModel::load_batch_streams_plain_with_options(path, streams, convert, before_weights),
        }
    }

    /// Load for one session at a time using explicit conversion
    /// [`Options`](crate::quant_convert::Options). Uses the single-stream batch profile so
    /// Flash/Qwen4 checkpoints enable their lossless fused kernels before the load-time prewarm.
    pub fn load_single_with_options(
        self,
        path: &Path,
        convert: &crate::quant_convert::Options,
    ) -> Result<TextModel, TextError> {
        self.load_batch_with_options(path, 1, convert, |_| Ok(()))
    }

    /// The next weaker loader to try when this one fails: drop the speculative head.
    pub fn degrade(self) -> Option<Self> {
        match self {
            Self::Mtp | Self::AutoMtp { .. } => Some(Self::Plain),
            Self::Plain => None,
        }
    }
}

/// Resolved load decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedLoadPolicy {
    /// Opportunistic MTP: load the head whenever the checkpoint ships one (batch).
    pub auto_mtp: bool,
    /// Lossless Flash MTP for batch lanes.
    pub flash_mtp: bool,
    /// GLM NextN MTP.
    pub glm_mtp: bool,
    pub load: ModelLoad,
    /// Default Metal wired budgets in GiB, best first. An empty ladder uses dynamic sizing.
    pub wired_candidates_gib: Option<&'static [u64]>,
    /// Default MLX buffer-cache limit (`None`: leave the limit alone). Batch Flash runs may
    /// still switch to their phase-aware prefill/decode pool.
    pub cache_limit_bytes: Option<u64>,
}

pub fn resolve(input: &LoadPolicyInput, checkpoint: &Checkpoint, env: &EnvKnobs) -> ResolvedLoadPolicy {
    resolve_for_host(input, checkpoint, env, 0)
}

pub fn resolve_for_host(
    input: &LoadPolicyInput,
    checkpoint: &Checkpoint,
    env: &EnvKnobs,
    host_total_bytes: u64,
) -> ResolvedLoadPolicy {
    let text_cache_limit = text_cache_limit_for_host(host_total_bytes);
    if checkpoint.nemochonk {
        return ResolvedLoadPolicy {
            auto_mtp: false,
            flash_mtp: false,
            glm_mtp: false,
            load: ModelLoad::Plain,
            wired_candidates_gib: None,
            cache_limit_bytes: Some(text_cache_limit),
        };
    }
    if checkpoint.ernie55 {
        let mtp = !input.no_mtp && (input.mtp || (!env.mtp_disabled() && !input.comparison));
        return ResolvedLoadPolicy {
            auto_mtp: mtp && !input.mtp,
            flash_mtp: false,
            glm_mtp: false,
            load: if mtp { ModelLoad::Mtp } else { ModelLoad::Plain },
            wired_candidates_gib: None,
            cache_limit_bytes: Some(text_cache_limit),
        };
    }
    if checkpoint.inkling2 {
        let mtp = !input.no_mtp && (input.mtp || (!env.mtp_disabled() && !input.comparison));
        return ResolvedLoadPolicy {
            auto_mtp: mtp && !input.mtp,
            flash_mtp: false,
            glm_mtp: false,
            load: if mtp { ModelLoad::Mtp } else { ModelLoad::Plain },
            wired_candidates_gib: None,
            cache_limit_bytes: Some(text_cache_limit),
        };
    }
    if checkpoint.bailing {
        let mtp = !input.no_mtp && match input.entry {
            Entry::Prompt => input.mtp || env.mtp_enabled(),
            Entry::Batch { .. } => input.mtp || (!env.mtp_disabled() && !input.comparison),
            Entry::Serve => !env.mtp_disabled(),
        };
        return ResolvedLoadPolicy {
            auto_mtp: mtp && !input.mtp,
            flash_mtp: false,
            glm_mtp: false,
            load: if mtp { ModelLoad::Mtp } else { ModelLoad::Plain },
            wired_candidates_gib: None,
            cache_limit_bytes: Some(text_cache_limit),
        };
    }
    if checkpoint.deepseek41 {
        let mtp = match input.mtp_override() {
            Some(explicit) => explicit,
            None => match input.entry {
                Entry::Prompt => !env.mtp_disabled() && env.dsv41_dspark_enabled(),
                Entry::Batch { streams } => {
                    !input.comparison
                        && !env.mtp_disabled()
                        && env.dsv41_dspark_enabled()
                        && deepseek41_dspark_supports_streams(streams, checkpoint.deepseek41_trellis)
                }
                Entry::Serve => !env.mtp_disabled() && env.dsv41_dspark_enabled(),
            },
        };
        return ResolvedLoadPolicy {
            auto_mtp: mtp && !input.mtp,
            flash_mtp: false,
            glm_mtp: false,
            load: if mtp { ModelLoad::Mtp } else { ModelLoad::Plain },
            wired_candidates_gib: None,
            cache_limit_bytes: Some(deepseek41_prefill_cache_limit_for_host(host_total_bytes)),
        };
    }
    let auto = input.precision.allows_certified_defaults() && !env.candidate_plan;
    let (defaults, auto_mtp, flash_mtp, glm_mtp, load_mtp) = match input.entry {
        Entry::Batch { streams } => {
            let defaults = auto && !input.comparison && !env.mtp_disabled();
            let auto_mtp = !input.no_mtp && defaults;
            let lanes = (1..=4).contains(&streams);
            let flash_mtp = !input.no_mtp
                && ((input.mtp && checkpoint.flash_next)
                    || switch(env.flash_mtp.as_deref()).unwrap_or(auto_mtp && lanes));
            let glm_mtp = !input.no_mtp
                && ((input.mtp && checkpoint.glm)
                    || switch(env.glm_mtp.as_deref())
                        .unwrap_or_else(|| auto_mtp && lanes && checkpoint.glm_nextn));
            (defaults, auto_mtp, flash_mtp, glm_mtp, !input.no_mtp && (input.mtp || glm_mtp))
        }
        // A prompt run loads the head only when asked (`--mtp`, `--mtp-probe`, `VESPERFORGE_MTP`).
        Entry::Prompt => {
            let mtp = !input.no_mtp && (input.mtp || env.mtp_enabled());
            (auto, false, false, mtp && checkpoint.glm, mtp)
        }
        // The server always tries the head; GLM only when NextN ships and is not switched off.
        Entry::Serve => {
            let glm_mtp = !input.no_mtp
                && checkpoint.glm
                && switch(env.glm_mtp.as_deref())
                    .unwrap_or_else(|| checkpoint.glm_nextn && !env.mtp_disabled());
            (auto, false, false, glm_mtp, !input.no_mtp && (!checkpoint.glm || glm_mtp))
        }
    };
    let load = if load_mtp {
        ModelLoad::Mtp
    } else if auto_mtp || flash_mtp {
        ModelLoad::AutoMtp { dense: auto_mtp, flash: flash_mtp }
    } else {
        ModelLoad::Plain
    };
    let wired_candidates_gib: Option<&'static [u64]> = if checkpoint.glm && matches!(input.entry, Entry::Prompt) && !defaults {
        None
    } else if checkpoint.glm && load_mtp && checkpoint.glm_nextn {
        Some(GLM_NEXTN_WIRED_GIB)
    } else if checkpoint.glm {
        Some(GLM_WIRED_GIB)
    } else if checkpoint.flash_next {
        Some(FLASH_NEXT_WIRED_GIB)
    } else if checkpoint.qwen4_moe {
        Some(&[])
    } else {
        None
    };
    let glm_cache_limit = glm_cache_limit_for_host(host_total_bytes);
    let family_cache = if checkpoint.glm { glm_cache_limit } else { text_cache_limit };
    let cache_limit_bytes = match input.entry {
        Entry::Batch { .. } | Entry::Serve => Some(family_cache),
        Entry::Prompt if checkpoint.flash_next => Some(text_cache_limit),
        Entry::Prompt => (defaults && checkpoint.glm).then_some(glm_cache_limit),
    };
    ResolvedLoadPolicy {
        auto_mtp,
        flash_mtp,
        glm_mtp,
        load,
        wired_candidates_gib,
        cache_limit_bytes,
    }
}

/// Whether Metal admits a wired budget of `requested` bytes, given
/// `[recommended, reclaimable, pressure, iogpu override]` from
/// [`crate::bench_memory::wired_limits`]: below Metal's recommended working set and the
/// system override, normal pressure, and enough reclaimable memory for the budget and host reserve.
pub fn wired_admits(requested: u64, limits: [u64; 4]) -> bool {
    let [recommended, reclaimable, pressure, wired_override] = limits;
    requested < recommended
        && (wired_override == 0 || requested < wired_override)
        && pressure == 1
        && requested.saturating_add(scaled_host_reserve(recommended)) <= reclaimable
}

/// The first candidate (GiB) that covers the checkpoint and that Metal admits, in bytes.
pub fn select_wired_bytes(candidates_gib: &[u64], limits: [u64; 4], checkpoint_bytes: u64) -> Option<u64> {
    select_wired_bytes_up_to(candidates_gib, limits, checkpoint_bytes, u64::MAX)
}

fn select_wired_bytes_up_to(candidates: &[u64], limits: [u64; 4], floor: u64, max_requested: u64) -> Option<u64> {
    candidates.iter().filter_map(|gib| gib.checked_mul(GIB))
        .find(|&requested| floor <= requested && requested <= max_requested && wired_admits(requested, limits))
}

/// Fixed host-side ring, slot chain and hash table retained per DeepSeek, Inkling 2 or ERNIE 5.5
/// lane when CopyHistory is active. Matches `vf::flash_mtp::CopyHistory`
/// (`(2 * 2^18 + 2^19) * sizeof(uint32_t) = 4,194,304 B`).
pub const COPY_HISTORY_HOST_BYTES: u64 = (2 * (1u64 << 18) + (1u64 << 19)) * 4;

/// Per-lane DeepSeek buffers for the checkpoint's supported native geometry.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeek41LaneMemory {
    pub base: u64,
    pub per_token: u64,
    cone_bytes: u64,
    slab_row_bytes: u64,
    /// Rows this lane adds to a step that runs every configured lane.
    prefill_rows: u64,
    /// Rows of a step that runs one lane, the widest chunk the model accepts.
    chunk_rows: u64,
    forward_row_bytes: u64,
    cold_read_row_bytes: u64,
    copy_history_host_bytes: u64,
}

impl DeepSeek41LaneMemory {
    /// Fixed device memory of an active session once its prefill is materialized.
    pub fn decode_base_bytes(self) -> u64 {
        self.base - self.cone_bytes
    }

    /// The engine keeps deferred midpoint buffers for up to four sessions.
    pub fn prefill_cone_bytes(self, streams: usize) -> u64 {
        self.cone_bytes.saturating_mul(streams.min(crate::scheduler::MAX_PREFILL_LANES) as u64)
    }

    /// Fixed device memory for the decode sessions and the shared prefill capacity.
    fn batch_base_bytes(self, streams: usize) -> u64 {
        self.decode_base_bytes().saturating_mul(streams as u64)
            .saturating_add(self.prefill_cone_bytes(streams))
    }

    /// Host memory reserved for the lane's n-gram copy history ring and table.
    pub fn copy_history_host_bytes(self) -> u64 {
        self.copy_history_host_bytes
    }

    /// The new slab fits within the lease. An old ratio-1 slab can retain up to
    /// one row less than the new limit when earlier leases clamped its capacity.
    pub fn slab_growth_peak_bytes(self, lease_tokens: u64) -> u64 {
        lease_tokens.saturating_sub(1).saturating_mul(self.slab_row_bytes)
    }

    /// Budget the unique-row and ordered buffers for a cold read and its lookahead.
    pub fn cold_read_peak_bytes(self, lease_tokens: u64) -> u64 {
        self.prefill_rows.min(lease_tokens) * self.cold_read_row_bytes
    }

    /// Peak shared cohort forward workspace contributed by this lane's prefill chunk.
    /// Covers the larger of the attention cohort stage and the MoE cohort stage
    /// (with fused hc_pre, hc_post, moe_sum and FP32 SwiGLU intermediates).
    /// Cone replay materializes one original chunk at a time. The midpoint
    /// ring persists across these chunks and is included separately in base.
    pub fn forward_workspace_peak_bytes(self, lease_tokens: u64) -> u64 {
        self.prefill_rows.min(lease_tokens).saturating_mul(self.forward_row_bytes)
    }

    /// Forward workspace and cold read memory that one model needs above its lane peaks.
    /// A step that runs fewer lanes than configured gives each lane more rows, so its total
    /// can exceed the sum of the lane peaks by up to this amount. Steps share one workspace.
    /// Charge it once per model.
    pub fn wide_step_surplus_bytes(self) -> u64 {
        (self.chunk_rows - self.prefill_rows)
            .saturating_mul(self.forward_row_bytes + self.cold_read_row_bytes)
    }

    /// Forward workspace of the widest step that a model with `streams` lanes runs.
    fn step_workspace_bytes(self, streams: usize) -> u64 {
        let lanes = streams.clamp(1, crate::scheduler::MAX_PREFILL_LANES) as u64;
        self.prefill_rows.saturating_mul(lanes).max(self.chunk_rows).saturating_mul(self.forward_row_bytes)
    }
}

/// The decoder cone control is shared by the loader and admission policy (`VESPERFORGE_DSV41_CONE=0` disables it).
pub fn deepseek41_cone_enabled() -> bool {
    std::env::var_os("VESPERFORGE_DSV41_CONE").is_none_or(|v| v != "0")
}

/// Matches `vf::deepseek_copy_draft_k() > 0` (`VESPERFORGE_DSV41_COPY_DRAFT_K=0` disables it).
pub fn deepseek41_copy_enabled() -> bool {
    let Some(val) = std::env::var("VESPERFORGE_DSV41_COPY_DRAFT_K").ok() else {
        return true;
    };
    if val.is_empty() {
        return true;
    }
    match val.parse::<i64>() {
        Ok(n) if n >= 0 => n > 0,
        _ => true,
    }
}

/// Estimate lane memory for a config with FP8 Engram rows.
pub fn deepseek41_lane_memory(
    config: &DeepSeek41Config, cone: bool, streams: usize,
) -> DeepSeek41LaneMemory {
    deepseek41_lane_memory_with_copy(config, cone, deepseek41_copy_enabled(), streams)
}

/// Use the checkpoint's Engram row size to budget cold reads at admission.
pub fn deepseek41_lane_memory_for_manifest(
    manifest: &DeepSeek41Manifest,
    cone: bool,
    streams: usize,
) -> DeepSeek41LaneMemory {
    deepseek41_lane_memory_with_chunk(
        &manifest.config,
        cone,
        deepseek41_copy_enabled(),
        streams,
        None,
        manifest.engram_format(),
    )
}

pub fn deepseek41_lane_memory_with_copy(
    config: &DeepSeek41Config,
    cone: bool,
    copy_history: bool,
    streams: usize,
) -> DeepSeek41LaneMemory {
    deepseek41_lane_memory_with_chunk(config, cone, copy_history, streams, None, EngramFormat::Fp8)
}

fn deepseek41_lane_memory_with_chunk(
    config: &DeepSeek41Config,
    cone: bool,
    copy_history: bool,
    streams: usize,
    prefill_chunk: Option<u64>,
    engram_format: EngramFormat,
) -> DeepSeek41LaneMemory {
    let geometry = config.geometry().expect("supported DeepSeek checkpoint geometry");
    let hidden = u64::from(geometry.hidden_size);
    let q_heads = u64::from(geometry.q_heads);
    let kv_heads = u64::from(geometry.kv_heads);
    let head = u64::from(geometry.head_dim);
    let hc = u64::from(geometry.hc_mult);
    let moe_topk = u64::from(geometry.topk);
    let moe_inter = u64::from(geometry.moe_intermediate);
    let index_heads = u64::from(geometry.index_heads);
    let index = u64::from(geometry.index_head_dim);
    let q_lora = u64::from(geometry.q_lora_rank);
    let o_groups = u64::from(geometry.o_groups);
    let o_lora = u64::from(geometry.o_lora_rank);
    let ratio1_owners = u64::from(geometry.ratio1_owners);
    let ratio2_owners = u64::from(geometry.ratio2_owners);
    let ring_bytes = u64::from(geometry.swa_ring_rows)
        * u64::from(geometry.swa_row_bytes) * u64::from(geometry.num_layers);
    let pending_bytes = ratio2_owners * kv_heads * head * 2 * 4;
    let slab_row_bytes = u64::from(geometry.slab_row_bytes);
    let prefill_rows = prefill_chunk.unwrap_or_else(|| geometry.prefill_rows_for_streams(streams) as u64);
    // Each session sizes its midpoint ring for the widest chunk, whatever the stream count.
    let chunk_rows = prefill_chunk.unwrap_or_else(|| geometry.prefill_rows_for_streams(1) as u64).max(prefill_rows);
    let cone_bytes = if cone {
        (u64::from(geometry.cone_tail_rows) + chunk_rows) * hc * (hidden * 2 + 4)
    } else {
        0
    };
    let attn_row_bytes = (4 * q_heads * head
        + (2 * hc + 2) * hidden
        + q_lora
        + kv_heads * head
        + o_groups * o_lora
        + index_heads * (index + 1)) * 2;
    let moe_row_bytes = ((2 * hc + 3) * hidden
        + (3 * moe_topk + 2) * moe_inter
        + moe_topk * hidden) * 2
        + (5 * moe_topk + 4) * moe_inter * 4;
    let forward_row_bytes = attn_row_bytes.max(moe_row_bytes);
    let cold_read_row_bytes = u64::from(geometry.engram_cols) * engram_format.row_bytes() as u64 * 4;
    DeepSeek41LaneMemory {
        base: ring_bytes + pending_bytes + ratio2_owners * slab_row_bytes / 2 + cone_bytes,
        cone_bytes,
        per_token: ratio1_owners * slab_row_bytes + ratio2_owners * slab_row_bytes / 2,
        slab_row_bytes,
        prefill_rows,
        chunk_rows,
        forward_row_bytes,
        cold_read_row_bytes,
        copy_history_host_bytes: if copy_history { COPY_HISTORY_HOST_BYTES } else { 0 },
    }
}

fn deepseek41_default_engram_cache_bytes(weights: u64, working_set: u64) -> u64 {
    // Keep the full 1 GiB shared Clock cache whenever at least HOST_RESERVE_BYTES (16 GiB)
    // of the recommended Metal working set remains above the conservative unpacked trunk.
    if working_set > 0 && working_set.saturating_sub(weights) < HOST_RESERVE_BYTES {
        256 << 20
    } else {
        crate::engram_stream::RowTableReader::DEFAULT_CACHE_BYTES
    }
}

/// VESPERFORGE_DSV41_ENGRAM_CACHE_MIB overrides the adaptive shared Clock budget.
pub fn deepseek41_engram_cache_bytes(manifest: &crate::deepseek41_loader::DeepSeek41Manifest) -> u64 {
    #[cfg(test)]
    if let Some((_, cache)) = crate::engram_stream::EMBEDDING_TEST_POLICY.get() {
        return (cache as u64).min(manifest.streamable_table_bytes().disk.saturating_mul(2));
    }
    std::env::var("VESPERFORGE_DSV41_ENGRAM_CACHE_MIB").ok()
        .and_then(|v| v.parse::<u64>().ok()).and_then(|v| v.checked_mul(1 << 20))
        .unwrap_or_else(|| {
            let working_set = crate::bench_memory::wired_limits().map_or(0, |limits| limits[0]);
            deepseek41_default_engram_cache_bytes(manifest.resident_bytes(false), working_set)
        })
        .min(manifest.streamable_table_bytes().disk.saturating_mul(2))
}

/// VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES=0 disables the host scale cache.
/// VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES=1 allows smaller hosts and skips the Metal wired cap under normal pressure.
pub(crate) fn deepseek41_resident_engram_scales(manifest: &DeepSeek41Manifest, streams: usize) -> bool {
    let format = manifest.engram_format();
    if !matches!(format, EngramFormat::Fp8)
        || manifest.config.engram_num_embeddings != crate::deepseek41_engram::TABLE_ROWS
    {
        return false;
    }
    let mode = std::env::var_os("VESPERFORGE_DSV41_ENGRAM_RESIDENT_SCALES");
    let host = crate::text::host_memory_bytes().unwrap_or(0);
    let Some(limits) = crate::bench_memory::wired_limits() else {
        return false;
    };
    let lane = deepseek41_lane_memory_for_manifest(manifest, deepseek41_cone_enabled(), streams);
    let wired_floor = manifest.device_projection_bytes(false, false, lane.batch_base_bytes(streams));
    let scales = manifest.config.engram_num_embeddings.into_iter().sum::<u64>() * 8;
    let needed = deepseek41_resident_engram_scales_needed(
        wired_floor,
        lane,
        streams,
        deepseek41_engram_cache_bytes(manifest),
        deepseek41_prefill_cache_limit_for_host(host),
        scales,
        limits[0],
        crate::engram_stream::low_watermark_bytes(limits[0]),
    );
    deepseek41_engram_scales_fit(format, mode.as_deref(), host, limits, needed)
}

fn deepseek41_resident_engram_scales_needed(
    wired_floor: u64,
    lane: DeepSeek41LaneMemory,
    streams: usize,
    engram_cache_bytes: u64,
    prefill_cache_bytes: u64,
    scales_bytes: u64,
    recommended: u64,
    low_watermark_bytes: u64,
) -> u64 {
    let forward_workspace = lane.step_workspace_bytes(streams);
    let reserve = scaled_host_reserve(recommended).max(low_watermark_bytes);
    wired_floor
        .saturating_add(prefill_cache_bytes)
        .saturating_add(forward_workspace)
        .saturating_add(engram_cache_bytes)
        .saturating_add(scales_bytes)
        .saturating_add(reserve)
}

fn deepseek41_engram_scales_fit(
    format: EngramFormat,
    mode: Option<&OsStr>,
    host: u64,
    limits: [u64; 4],
    needed: u64,
) -> bool {
    if !matches!(format, EngramFormat::Fp8) {
        return false;
    }
    let [_, reclaimable, pressure, _] = limits;
    match mode.and_then(OsStr::to_str) {
        Some("0") => false,
        Some("1") => pressure == 1 && needed <= reclaimable.min(host),
        _ => {
            let wired_cap = static_wired_cap(limits);
            host >= 128 * GIB && pressure == 1 && needed <= wired_cap.min(reclaimable).min(host)
        }
    }
}

fn deepseek41_wired_floor(manifest: &crate::deepseek41_loader::DeepSeek41Manifest, streams: usize) -> u64 {
    deepseek41_wired_floor_with_vision(manifest, 0, streams)
}

fn deepseek41_wired_floor_with_vision(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    vision_bytes: u64,
    streams: usize,
) -> u64 {
    let lane = deepseek41_lane_memory_for_manifest(manifest, deepseek41_cone_enabled(), streams);
    manifest
        .device_projection_bytes(false, false, lane.batch_base_bytes(streams))
        .saturating_add(vision_bytes)
}

fn static_wired_cap(limits: [u64; 4]) -> u64 {
    let [recommended, _, _, override_limit] = limits;
    if override_limit == 0 { recommended } else { recommended.min(override_limit) }
}

/// Keep space for host memory while scaling the reserve on smaller devices.
pub fn scaled_host_reserve(recommended_bytes: u64) -> u64 {
    if recommended_bytes == 0 {
        return HOST_RESERVE_BYTES;
    }
    (recommended_bytes / 12).clamp(8 * GIB, HOST_RESERVE_BYTES).min(recommended_bytes / 4)
}

/// Set `VESPERFORGE_DSV41_DSPARK=0` or `VESPERFORGE_MTP=0` to skip mapping `mtp.*` tensors.
pub fn deepseek41_dspark_enabled_env() -> bool {
    let dspark = std::env::var_os("VESPERFORGE_DSV41_DSPARK");
    let mtp = std::env::var_os("VESPERFORGE_MTP");
    dspark.as_deref() != Some(OsStr::new("0")) && mtp.as_deref() != Some(OsStr::new("0"))
}

pub(crate) fn deepseek41_declares_trellis(config: &Value) -> bool {
    let layout = &config["omlx_oqh"];
    layout["version"].as_u64() == Some(2)
        && layout["tensors"].as_object().is_some_and(|tensors| !tensors.is_empty())
}

unsafe extern "C" {
    fn vf_dsv41_dspark_batch_k(width: usize, trellis: bool) -> i32;
    fn vf_qsa_fused_scorer_qualified() -> bool;
}

/// DSpark draft cap for this width and checkpoint layout, including the explicit environment override.
pub fn deepseek41_dspark_batch_k(streams: usize, trellis: bool) -> usize {
    // SAFETY: The native policy only reads environment and host properties.
    unsafe { vf_dsv41_dspark_batch_k(streams, trellis) as usize }
}

/// Admit DeepSeek DSpark weights only when `working_set - (trunk + mtp + 2 GiB) >= reserve`,
/// preventing swap on tight hosts by degrading to `include_mtp = false` before mapping `mtp.*`.
pub fn deepseek41_dspark_admitted(trunk_bytes: u64, mtp_bytes: u64, working_set: u64) -> bool {
    if mtp_bytes == 0 {
        return false;
    }
    if working_set == 0 {
        return true;
    }
    let reserve = scaled_host_reserve(working_set);
    let overhead = if trunk_bytes >= GIB { DEEPSEEK41_DSPARK_OVERHEAD_BYTES } else { 0 };
    let total = trunk_bytes.saturating_add(mtp_bytes).saturating_add(overhead);
    working_set.saturating_sub(total) >= reserve
}

/// Whether a fixed-width batch run can use the DSpark draft head.
pub fn deepseek41_dspark_supports_streams(streams: usize, trellis: bool) -> bool {
    streams <= 1 || deepseek41_dspark_batch_k(streams, trellis) > 0
}

/// Admit DeepSeek DSpark weights only when host headroom is available.
pub fn deepseek41_dspark_can_admit(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    limits: [u64; 4],
    streams: usize,
) -> bool {
    deepseek41_dspark_can_admit_with_vision(manifest, 0, limits, streams)
}

pub fn deepseek41_dspark_can_admit_with_vision(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    vision_bytes: u64,
    limits: [u64; 4],
    streams: usize,
) -> bool {
    manifest.has_dspark_weights()
        && manifest.config.dspark_config().is_some()
        && deepseek41_dspark_admitted(
            manifest.trunk_bytes().saturating_add(vision_bytes),
            manifest.mtp_bytes(),
            static_wired_cap(limits),
        )
        && wired_limit_for_floor(
            deepseek41_wired_floor_with_vision(manifest, vision_bytes, streams),
            limits,
        )
        .is_some()
}

/// Select the weights that fit the host and the service's optional allocator and peak caps.
pub fn select_deepseek41_dspark(
    manifest: &mut crate::deepseek41_loader::DeepSeek41Manifest,
    limits: Option<[u64; 4]>,
    streams: usize,
    policy_cap_bytes: Option<u64>,
    metal_cap_bytes: Option<u64>,
) {
    select_deepseek41_dspark_with_vision(manifest, 0, limits, streams, policy_cap_bytes, metal_cap_bytes);
}

pub fn select_deepseek41_dspark_with_vision(
    manifest: &mut crate::deepseek41_loader::DeepSeek41Manifest,
    vision_bytes: u64,
    limits: Option<[u64; 4]>,
    streams: usize,
    policy_cap_bytes: Option<u64>,
    metal_cap_bytes: Option<u64>,
) {
    let fits = manifest.has_dspark_weights()
        && manifest.config.dspark_config().is_some()
        && policy_cap_bytes.is_none_or(|cap| {
            let resident = manifest
                .device_projection_bytes(false, false, 0)
                .saturating_add(vision_bytes);
            let lane = deepseek41_lane_memory_for_manifest(manifest, deepseek41_cone_enabled(), streams);
            resident
                .saturating_add(deepseek41_engram_cache_bytes(manifest))
                .saturating_add(lane.wide_step_surplus_bytes())
                <= cap
        })
        && metal_cap_bytes.is_none_or(|cap| {
            deepseek41_wired_floor_with_vision(manifest, vision_bytes, streams) < cap
        })
        && limits.is_none_or(|limits| {
            deepseek41_dspark_can_admit_with_vision(manifest, vision_bytes, limits, streams)
        });
    if !fits {
        manifest.drop_mtp();
    }
}

/// Select a resident or streamed embedding placement within the available pool.
fn embedding_wired_plan(
    floor: u64, table: u64, limits: [u64; 4], cap: Option<u64>, force: bool,
) -> Option<(u64, bool)> {
    use crate::engram_stream::StreamMode;
    let wired = wired_limit_for_floor(0, limits)?.min(cap.unwrap_or(u64::MAX));
    let mode = StreamMode::from_env();
    let streamed = table > 0 && mode != StreamMode::Never
        && (force || mode == StreamMode::Always || floor > wired);
    let needed = if streamed {
        floor.saturating_sub(table).saturating_add(embed_cache_limit_bytes() as u64)
    } else { floor };
    ((!force || streamed) && needed <= wired).then_some((wired, streamed))
}

/// Budget for an active non-GLM embedding row cache.
pub fn embed_cache_limit_bytes() -> usize {
    crate::engram_stream::embed_cache_limit_for_host(crate::text::host_memory_bytes().unwrap_or(0))
}

/// Embedding bytes eligible for startup streaming or runtime eviction under the current policy.
pub fn eligible_embed_bytes(bytes: u64) -> u64 {
    if crate::engram_stream::StreamMode::from_env() == crate::engram_stream::StreamMode::Never { 0 } else { bytes }
}

/// Check the DeepSeek trunk, vision tower, and starting lane allocations together.
pub fn plan_deepseek41_embedding(
    manifest: &DeepSeek41Manifest, vision: u64, limits: [u64; 4], streams: usize,
    cap: Option<u64>, force: bool,
) -> Result<(u64, bool), TextError> {
    embedding_wired_plan(deepseek41_wired_floor_with_vision(manifest, vision, streams),
        manifest.embed_table_bytes(), limits, cap, force)
        .ok_or_else(|| TextError::wired_admission("DeepSeek checkpoint exceeds available unified memory".into()))
}

/// Plan a wired pool from the adopted weights and current host headroom.
pub fn deepseek41_wired_limit(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest, limits: [u64; 4], streams: usize,
) -> Option<u64> {
    plan_deepseek41_embedding(manifest, 0, limits, streams, None, false).ok().map(|(wired, _)| wired)
}

fn wired_limit_for_floor(floor: u64, limits: [u64; 4]) -> Option<u64> {
    let [recommended, reclaimable, pressure, _] = limits;
    let reserve = scaled_host_reserve(recommended);
    let available = static_wired_cap(limits).saturating_sub(1)
        .min(reclaimable.saturating_sub(reserve));
    (pressure == 1 && available >= floor).then_some(available)
}

/// Resolve whether DeepSeek DSpark should be inspected/loaded given an optional CLI override.
pub fn deepseek41_want_dspark(want_mtp: Option<bool>, streams: usize, trellis: bool, env: &EnvKnobs) -> bool {
    match want_mtp {
        Some(false) => false,
        Some(true) => true,
        None => !env.mtp_disabled() && env.dsv41_dspark_enabled() && deepseek41_dspark_supports_streams(streams, trellis),
    }
}

type MemoryLease = crate::governor::WiredLease<'static>;

pub(crate) fn wired_lease(bytes: u64, family: &str) -> Result<MemoryLease, TextError> {
    crate::governor::WiredLimitArbiter::global().wired_lease(bytes)
        .map_err(|error| TextError::wired_admission(format!("{family}: {error}")))
}

/// Extra Metal scratch allowance reserved alongside NemoChonk weights and KV caches.
pub const NEMOCHONK_RUNTIME_SCRATCH_BYTES: u64 = 512 << 20;

/// Per-lane NemoChonk recurrent state and dynamic DSA cache growth bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkLaneMemory {
    pub recurrent_state_bytes: u64,
    pub kv_bytes_per_token: u64,
}

impl NemoChonkLaneMemory {
    /// Total per-lane dynamic KV plus fixed recurrent state bytes for `context_tokens`.
    pub fn lane_bytes(self, context_tokens: usize) -> u64 {
        self.recurrent_state_bytes.saturating_add(
            self.kv_bytes_per_token
                .saturating_mul(context_tokens as u64),
        )
    }

    /// Total dynamic KV plus fixed recurrent state bytes across `streams` lanes.
    pub fn batch_bytes(self, context_tokens: usize, streams: usize) -> u64 {
        self.lane_bytes(context_tokens)
            .saturating_mul(streams as u64)
    }
}

/// Wired memory admission result for one NemoChonk checkpoint geometry and host snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkAdmission {
    pub wired_limit_bytes: u64,
    pub floor_bytes: u64,
    pub weight_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

/// Compute exact NemoChonk recurrent state and DSA KV growth bytes from `params`.
pub fn nemochonk_lane_memory(params: &NemoChonkParams) -> NemoChonkLaneMemory {
    NemoChonkLaneMemory {
        recurrent_state_bytes: params.recurrent_state_bytes_per_lane(),
        kv_bytes_per_token: params.kv_bytes_per_token(),
    }
}

/// Plan a wired Metal memory budget for a NemoChonk checkpoint against one host headroom snapshot.
pub fn plan_nemochonk_wired(
    params: &NemoChonkParams,
    weight_bytes: u64,
    context_tokens: usize,
    streams: usize,
    limits: [u64; 4],
) -> Result<NemoChonkAdmission, TextError> {
    if streams == 0 {
        return Err(TextError::other("NemoChonk admission requires at least one stream".into()));
    }
    params
        .validate()
        .map_err(|err| TextError::other(err.to_string()))?;
    if context_tokens > params.max_position_embeddings {
        return Err(TextError::context_limit(format!(
            "requested context {context_tokens} exceeds NemoChonk limit {}",
            params.max_position_embeddings
        )));
    }
    let lane = nemochonk_lane_memory(params);
    let streams_u64 = streams as u64;
    let recurrent_state_bytes = lane.recurrent_state_bytes.saturating_mul(streams_u64);
    let kv_cache_bytes = lane
        .kv_bytes_per_token
        .saturating_mul(context_tokens as u64)
        .saturating_mul(streams_u64);
    let scratch_bytes = NEMOCHONK_RUNTIME_SCRATCH_BYTES;
    let floor_bytes = weight_bytes
        .saturating_add(recurrent_state_bytes)
        .saturating_add(kv_cache_bytes)
        .saturating_add(scratch_bytes);
    let wired_limit_bytes = wired_limit_for_floor(floor_bytes, limits).ok_or_else(|| {
        TextError::wired_admission(format!(
            "NemoChonk checkpoint needs {floor_bytes} bytes ({weight_bytes} weight + {kv_cache_bytes} KV + {recurrent_state_bytes} recurrent + {scratch_bytes} scratch), exceeding available unified memory"
        ))
    })?;
    Ok(NemoChonkAdmission {
        wired_limit_bytes,
        floor_bytes,
        weight_bytes,
        recurrent_state_bytes,
        kv_cache_bytes,
        scratch_bytes,
    })
}

/// Plan resident vs disk-streamed embedding placement for a NemoChonk checkpoint.
pub fn plan_nemochonk_embedding(
    manifest: &crate::nemochonk_loader::NemoChonkManifest,
    requested_context: usize,
    streams: usize,
    limits: [u64; 4],
    explicit_wired_limit: Option<u64>,
    force_stream_tables: bool,
) -> Result<(u64, bool), TextError> {
    if streams == 0 {
        return Err(TextError::other("NemoChonk admission requires at least one stream".into()));
    }
    if requested_context > manifest.params.max_position_embeddings {
        return Err(TextError::context_limit(format!(
            "requested context {requested_context} exceeds NemoChonk limit {}",
            manifest.params.max_position_embeddings
        )));
    }
    let lane = nemochonk_lane_memory(&manifest.params);
    let floor = manifest
        .resident_weight_bytes()
        .saturating_add(lane.batch_bytes(requested_context, streams))
        .saturating_add(NEMOCHONK_RUNTIME_SCRATCH_BYTES);
    embedding_wired_plan(
        floor,
        manifest.embed_table_bytes(),
        limits,
        explicit_wired_limit,
        force_stream_tables,
    )
    .ok_or_else(|| TextError::wired_admission("NemoChonk checkpoint exceeds available unified memory".into()))
}

/// Apply the host-admitted DeepSeek wired pool before loading weights.
pub fn configure_deepseek41_wired(path: &Path, streams: usize) -> Result<MemoryLease, TextError> {
    configure_deepseek41_wired_with_mtp(path, streams, None)
}

/// Apply the host-admitted DeepSeek wired pool with an explicit CLI `--mtp`/`--no-mtp` override.
pub fn configure_deepseek41_wired_with_mtp(
    path: &Path,
    streams: usize,
    want_mtp: Option<bool>,
) -> Result<MemoryLease, TextError> {
    let env = EnvKnobs::from_env();
    let (pinned, _) = crate::deepseek41_loader::DeepSeek41Manifest::inspect_pinned_with_mtp(path, |config| {
        deepseek41_want_dspark(want_mtp, streams, deepseek41_declares_trellis(config), &env)
    }).map_err(TextError::other)?;
    configure_deepseek41_wired_manifest(&pinned.manifest, streams, true)
}

/// Compute the DeepSeek wired pool from one live headroom snapshot with no sleep or FFI write.
pub fn plan_deepseek41_wired(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    limits: [u64; 4],
    streams: usize,
    allow_drop_mtp: bool,
) -> Result<u64, TextError> {
    plan_deepseek41_wired_with_vision(manifest, 0, limits, streams, allow_drop_mtp)
}

pub fn plan_deepseek41_wired_with_vision(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    vision_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    allow_drop_mtp: bool,
) -> Result<u64, TextError> {
    let unavailable = || TextError::other("DeepSeek checkpoint exceeds available unified memory".into());
    let static_cap = static_wired_cap(limits);
    let full_floor = deepseek41_wired_floor_with_vision(manifest, vision_bytes, streams);
    let trunk_floor = full_floor.saturating_sub(manifest.mtp_bytes());
    let try_mtp = manifest.has_dspark_weights()
        && manifest.config.dspark_config().is_some()
        && deepseek41_dspark_admitted(
            manifest.trunk_bytes().saturating_add(vision_bytes),
            manifest.mtp_bytes(),
            static_cap,
        )
        && full_floor < static_cap;
    let floor = if allow_drop_mtp && !try_mtp { trunk_floor } else { full_floor };
    let plan = |floor| embedding_wired_plan(floor, manifest.embed_table_bytes(), limits, None, false)
        .map(|(wired, _)| wired);
    plan(floor).or_else(|| (allow_drop_mtp && try_mtp).then(|| plan(trunk_floor)).flatten())
        .ok_or_else(unavailable)
}

/// Set the wired pool for the same manifest that the loader will use.
pub(crate) fn configure_deepseek41_wired_manifest(
    manifest: &crate::deepseek41_loader::DeepSeek41Manifest,
    streams: usize,
    allow_drop_mtp: bool,
) -> Result<MemoryLease, TextError> {
    let unavailable = || TextError::wired_admission("DeepSeek checkpoint exceeds available unified memory".into());
    let limits = crate::bench_memory::wired_limits().ok_or_else(unavailable)?;
    let static_cap = static_wired_cap(limits);
    let full_floor = deepseek41_wired_floor(manifest, streams);
    let trunk_floor = full_floor.saturating_sub(manifest.mtp_bytes());
    let try_mtp = manifest.has_dspark_weights()
        && manifest.config.dspark_config().is_some()
        && deepseek41_dspark_admitted(manifest.trunk_bytes(), manifest.mtp_bytes(), static_cap)
        && full_floor < static_cap;
    let floor = if allow_drop_mtp && !try_mtp { trunk_floor } else { full_floor };
    let reserve = scaled_host_reserve(limits[0]);
    let available = static_cap.saturating_sub(1).min(crate::text::host_memory_bytes().unwrap_or(u64::MAX).saturating_sub(reserve));
    let floor = if eligible_embed_bytes(manifest.embed_table_bytes()) > 0
        && (floor > available || crate::engram_stream::StreamMode::from_env() == crate::engram_stream::StreamMode::Always)
    {
        floor.saturating_sub(manifest.embed_table_bytes()).saturating_add(embed_cache_limit_bytes() as u64)
    } else { floor };
    let effective_floor = if allow_drop_mtp
        && try_mtp
        && crate::text::host_memory_bytes().is_some_and(|total| total.saturating_sub(reserve) < full_floor)
    {
        trunk_floor
    } else {
        floor
    };
    if effective_floor >= static_cap
        || crate::text::host_memory_bytes().is_some_and(|total| total.saturating_sub(reserve) < effective_floor)
    {
        return Err(unavailable());
    }
    let limits = crate::governor::wait_for_wired_memory(
        limits, 120, effective_floor.saturating_add(reserve),
        |limits| wired_limit_for_floor(effective_floor, limits).is_some(),
        crate::governor::resample_wired_memory,
    )?;
    let bytes = plan_deepseek41_wired(manifest, limits, streams, allow_drop_mtp)
        .map_err(|error| TextError::wired_admission(error.to_string()))?;
    wired_lease(bytes, "DeepSeek")
}

std::thread_local! {
    static CLI_MTP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with an explicit CLI `--mtp` (`Some(true)`) or `--no-mtp` (`Some(false)`) override
/// so internal `*_mtp_enabled()` checks respect CLI flag precedence over `VESPERFORGE_MTP=0`.
pub fn with_cli_mtp_override<T>(override_mtp: Option<bool>, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CLI_MTP_OVERRIDE.set(self.0);
        }
    }
    let _reset = Reset(CLI_MTP_OVERRIDE.replace(override_mtp));
    f()
}

/// Disable loading the ERNIE 5.5 DSpark head with `VESPERFORGE_MTP=0`.
pub fn ernie55_mtp_enabled() -> bool {
    if let Some(explicit) = CLI_MTP_OVERRIDE.get() {
        return explicit;
    }
    std::env::var_os("VESPERFORGE_MTP").is_none_or(|mode| mode != "0")
}

/// Fixed state and per-token lane bytes for Qwen dense, Qwen4 MoE, Flash-Next and GLM-5.3.
pub fn text_lane_memory(raw: &Value, with_mtp: bool) -> Option<(u64, u64)> {
    let own_prefill_tail_disabled = std::env::var_os("VESPERFORGE_OWN_PREFILL_TAIL")
        .is_some_and(|value| value == "0");
    let qsa_mirror = qsa_index_f32_mirror_mode(raw);
    let glm_f32_bank = glm_index_f32_bank_env();
    text_lane_memory_with_policy(
        raw,
        with_mtp,
        own_prefill_tail_disabled,
        qsa_mirror,
        glm_f32_bank,
    )
}

/// Extra transient peak per context token while attention layers replace KV or index slabs.
pub fn text_lane_growth_peak_per_token(raw: &Value) -> u64 {
    text_lane_growth_peak_per_token_with_policy(
        raw,
        qsa_index_f32_mirror_mode(raw),
        glm_index_f32_bank_env(),
        kv_eager_release_enabled_env(),
        glm_kv_eager_release_enabled_env(),
    )
}

const QSA_FUSED_MIN_BLOCKS: u64 = 512;
const QSA_DECODE_MAX_BLOCKS: u64 = 524_288;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QsaF32MirrorMode {
    Disabled,
    CappedShortPrefix,
    Linear,
}

fn qsa_index_f32_mirror_mode_with_env(
    raw: &Value,
    f32_bank_enabled: bool,
    index_bank_enabled: bool,
    fused_keys_enabled: bool,
    singleton_enabled: bool,
    fused_qualified: bool,
) -> QsaF32MirrorMode {
    if !f32_bank_enabled || !index_bank_enabled {
        return QsaF32MirrorMode::Disabled;
    }
    if !fused_keys_enabled || !singleton_enabled || !fused_qualified {
        return QsaF32MirrorMode::Linear;
    }
    let Some(text) = qwen4_qsa_text_config(raw) else {
        return QsaF32MirrorMode::Disabled;
    };
    if text["dtype"] == "bfloat16"
        && text["indexer_kv_heads"].as_u64() == Some(1)
        && text["indexer_head_dim"].as_u64() == Some(128)
        && text["indexer_compress_ratio"].as_u64() == Some(4)
        && text["max_position_embeddings"]
            .as_u64()
            .is_some_and(|length| (1..=QSA_DECODE_MAX_BLOCKS * 4).contains(&length))
    {
        QsaF32MirrorMode::CappedShortPrefix
    } else {
        QsaF32MirrorMode::Linear
    }
}

/// Whether the active device qualifies for fused QSA scoring across the supported decode range.
pub fn qsa_fused_scorer_qualified() -> bool {
    // SAFETY: The native probe takes no pointers and catches native exceptions.
    unsafe { vf_qsa_fused_scorer_qualified() }
}

fn qsa_index_f32_mirror_mode(raw: &Value) -> QsaF32MirrorMode {
    // Match the native index bank and scorer switches.
    let enabled = |name: &str| std::env::var_os(name).is_none_or(|value| value != "0");
    let mode = qsa_index_f32_mirror_mode_with_env(
        raw,
        enabled("VESPERFORGE_FLASH_QSA_F32_BANK"),
        enabled("VESPERFORGE_FLASH_QSA_INDEX_BANK"),
        enabled("VESPERFORGE_QSA_FUSED_KEYS"),
        enabled("VESPERFORGE_FLASH_QSA_SINGLETON"),
        true,
    );
    if mode == QsaF32MirrorMode::CappedShortPrefix && !qsa_fused_scorer_qualified() {
        return QsaF32MirrorMode::Linear;
    }
    mode
}

fn glm_index_f32_bank_env() -> bool {
    std::env::var_os("VESPERFORGE_GLM_DECODE_BF16_BANK")
        .is_some_and(|value| value == "0")
}

fn text_lane_memory_with_policy(
    raw: &Value,
    with_mtp: bool,
    own_prefill_tail_disabled: bool,
    qsa_mirror: QsaF32MirrorMode,
    glm_f32_bank: bool,
) -> Option<(u64, u64)> {
    qwen_dense_lane_memory_with_tail_policy(raw, with_mtp, own_prefill_tail_disabled)
        .or_else(|| {
            qwen4_qsa_lane_memory_with_policy(
                raw,
                with_mtp,
                own_prefill_tail_disabled,
                qsa_mirror,
            )
        })
        .or_else(|| glm53_lane_memory_with_policy(raw, with_mtp, glm_f32_bank))
}

fn kv_eager_release_enabled_env() -> bool {
    // Match the native KV growth switch. Only "0" disables eager release.
    std::env::var_os("VESPERFORGE_KV_FUSED_GROW").is_none_or(|value| value != "0")
}

fn glm_kv_eager_release_enabled_env() -> bool {
    std::env::var_os("VESPERFORGE_GLM_FUSED_KV_GROW").is_none_or(|value| value != "0")
}

fn text_lane_growth_peak_per_token_with_policy(
    raw: &Value,
    qsa_mirror: QsaF32MirrorMode,
    glm_f32_bank: bool,
    qwen_eager_release: bool,
    glm_eager_release: bool,
) -> u64 {
    qwen_dense_growth_peak_per_token(raw, qwen_eager_release)
        .or_else(|| qwen4_qsa_per_layer_per_token(raw, qsa_mirror))
        .or_else(|| glm53_growth_peak_per_token(raw, glm_f32_bank, glm_eager_release))
        .unwrap_or(0)
}

/// Fixed state and per-token lane bytes for dense Qwen.
pub fn qwen_dense_lane_memory(raw: &Value, with_mtp: bool) -> Option<(u64, u64)> {
    let own_prefill_tail_disabled = std::env::var_os("VESPERFORGE_OWN_PREFILL_TAIL")
        .is_some_and(|value| value == "0");
    qwen_dense_lane_memory_with_tail_policy(raw, with_mtp, own_prefill_tail_disabled)
}

fn is_bf16_or_default_dtype(raw: &Value, text: &Value) -> bool {
    let dtype = [text.get("dtype"), text.get("torch_dtype"), raw.get("dtype"), raw.get("torch_dtype")]
        .into_iter().flatten().find_map(Value::as_str);
    !dtype.is_some_and(|dtype| dtype != "bfloat16")
}

struct QwenDenseGeometry<'a> {
    text: &'a Value,
    full_layers: u64,
    linear_layers: u64,
    kv_per_layer_per_token: u64,
}

fn qwen_dense_geometry(raw: &Value) -> Option<QwenDenseGeometry<'_>> {
    let text = raw.get("text_config")?;
    if raw["model_type"] != "qwen3_5" || text["model_type"] != "qwen3_5_text"
        || !is_bf16_or_default_dtype(raw, text)
    {
        return None;
    }
    let positive = |key: &str| text[key].as_u64().filter(|&value| value > 0);
    let layers = text["layer_types"].as_array()?;
    if u64::try_from(layers.len()).ok()? != positive("num_hidden_layers")? {
        return None;
    }
    let (mut full, mut linear) = (0u64, 0u64);
    for layer in layers {
        match layer.as_str()? {
            "full_attention" => full += 1,
            "linear_attention" => linear += 1,
            _ => return None,
        }
    }
    if full == 0 || linear == 0 {
        return None;
    }
    let kv_per_layer_per_token = positive("num_key_value_heads")?
        .checked_mul(positive("head_dim")?)?
        .checked_mul(4)?;
    Some(QwenDenseGeometry {
        text,
        full_layers: full,
        linear_layers: linear,
        kv_per_layer_per_token,
    })
}

fn qwen_dense_growth_peak_per_token(raw: &Value, eager_release: bool) -> Option<u64> {
    let geometry = qwen_dense_geometry(raw)?;
    if eager_release {
        return Some(geometry.kv_per_layer_per_token);
    }
    // Without eager release, retain a full set of old slabs, including a possible MTP layer.
    geometry.full_layers.checked_add(1)?.checked_mul(geometry.kv_per_layer_per_token)
}

fn qwen_dense_lane_memory_with_tail_policy(
    raw: &Value,
    with_mtp: bool,
    own_prefill_tail_disabled: bool,
) -> Option<(u64, u64)> {
    let QwenDenseGeometry { text, full_layers, linear_layers, kv_per_layer_per_token } =
        qwen_dense_geometry(raw)?;
    let positive = |key: &str| text[key].as_u64().filter(|&value| value > 0);
    let per_token = full_layers.checked_add(u64::from(with_mtp))?.checked_mul(kv_per_layer_per_token)?;
    let key_dim = positive("linear_key_head_dim")?;
    let value_width = positive("linear_num_value_heads")?.checked_mul(positive("linear_value_head_dim")?)?;
    let matrix = value_width.checked_mul(key_dim)?.checked_mul(4)?;
    let conv_row = positive("linear_num_key_heads")?.checked_mul(key_dim)?.checked_mul(2)?
        .checked_add(value_width)?.checked_mul(2)?;
    let tail_rows = positive("linear_conv_kernel_dim")? - 1;
    let linear_state = linear_layers.checked_mul(matrix.checked_add(tail_rows.checked_mul(conv_row)?)?)?;
    // Row-by-row MTP verification can keep an intermediate state until the final row finishes.
    let copies = if with_mtp { 3 } else { 2 };
    let mut base = linear_state.checked_mul(copies)?.checked_add(64 << 20)?;
    if own_prefill_tail_disabled {
        // A view of the convolution tail keeps the entire prefill chunk alive.
        let retained = 1024u64.checked_add(tail_rows)?.checked_mul(conv_row)?.checked_mul(linear_layers)?;
        base = base.checked_add(retained)?;
    }
    Some((base, per_token))
}

/// Exact QSA paged lane memory geometry for the Qwen4 BF16 family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaPagedLaneMemory {
    pub base: u64,
    pub full_layers: u64,
    pub kv_per_layer_per_token: u64,
    pub index_per_layer_per_token: u64,
    pub with_mtp: bool,
}

fn qwen4_qsa_text_config(raw: &Value) -> Option<&Value> {
    let text = raw.get("text_config")?;
    let matches_family = matches!(
        (raw["model_type"].as_str(), text["model_type"].as_str()),
        (Some("qwen4_moe"), Some("qwen4_moe_text")) | (Some("qwen4_exp"), Some("qwen4_exp_text"))
    );
    if !matches_family || !is_bf16_or_default_dtype(raw, text) {
        return None;
    }
    Some(text)
}

fn qwen4_qsa_per_layer_parts(raw: &Value, qsa_mirror: QsaF32MirrorMode) -> Option<(u64, u64)> {
    let text = qwen4_qsa_text_config(raw)?;
    let positive = |key: &str| text[key].as_u64().filter(|&value| value > 0);
    // KV cache (K + V in BF16) plus compressed QSA index bank keys (BF16, plus FP32 mirror when active).
    let kv = positive("num_key_value_heads")?.checked_mul(positive("head_dim")?)?.checked_mul(4)?;
    let indexer_kv_heads = positive("indexer_kv_heads")?;
    let indexer_head_dim = positive("indexer_head_dim")?;
    let indexer_compress_ratio = positive("indexer_compress_ratio")?;
    let index_bf16 = indexer_kv_heads
        .checked_mul(indexer_head_dim)?
        .checked_mul(2)?
        .div_ceil(indexer_compress_ratio);
    let index_mirror = if qsa_mirror == QsaF32MirrorMode::Linear {
        indexer_kv_heads
            .checked_mul(indexer_head_dim)?
            .checked_mul(4)?
            .div_ceil(indexer_compress_ratio)
    } else {
        0
    };
    Some((kv, index_bf16.checked_add(index_mirror)?))
}

fn qwen4_qsa_per_layer_per_token(raw: &Value, qsa_mirror: QsaF32MirrorMode) -> Option<u64> {
    let (kv, index) = qwen4_qsa_per_layer_parts(raw, qsa_mirror)?;
    kv.checked_add(index)
}

/// Exact QSA paged lane memory geometry for Qwen4 BF16 checkpoints.
pub fn qwen4_qsa_paged_lane_memory(raw: &Value, with_mtp: bool) -> Option<QsaPagedLaneMemory> {
    let own_prefill_tail_disabled = std::env::var_os("VESPERFORGE_OWN_PREFILL_TAIL")
        .is_some_and(|value| value == "0");
    qwen4_qsa_paged_lane_memory_with_policy(
        raw,
        with_mtp,
        own_prefill_tail_disabled,
        qsa_index_f32_mirror_mode(raw),
    )
}

fn qwen4_qsa_paged_lane_memory_with_policy(
    raw: &Value,
    with_mtp: bool,
    own_prefill_tail_disabled: bool,
    qsa_mirror: QsaF32MirrorMode,
) -> Option<QsaPagedLaneMemory> {
    let (kv_per_layer_per_token, index_per_layer_per_token) =
        qwen4_qsa_per_layer_parts(raw, qsa_mirror)?;
    let text = raw.get("text_config")?;
    let positive = |key: &str| text[key].as_u64().filter(|&value| value > 0);
    let layers = text["layer_types"].as_array()?;
    if u64::try_from(layers.len()).ok()? != positive("num_hidden_layers")? {
        return None;
    }
    let (mut full, mut linear) = (0u64, 0u64);
    for layer in layers {
        match layer.as_str()? {
            "full_attention" => full += 1,
            "linear_attention" => linear += 1,
            _ => return None,
        }
    }
    if full == 0 || linear == 0 {
        return None;
    }

    let key_dim = positive("linear_key_head_dim")?;
    let value_width = positive("linear_num_value_heads")?.checked_mul(positive("linear_value_head_dim")?)?;
    let matrix = value_width.checked_mul(key_dim)?.checked_mul(4)?;
    let conv_row = positive("linear_num_key_heads")?.checked_mul(key_dim)?.checked_mul(2)?
        .checked_add(value_width)?.checked_mul(2)?;
    let tail_rows = positive("linear_conv_kernel_dim")? - 1;
    let linear_state = linear.checked_mul(matrix.checked_add(tail_rows.checked_mul(conv_row)?)?)?;
    let copies = if with_mtp { 3 } else { 2 };
    let mut base = linear_state.checked_mul(copies)?.checked_add(64 << 20)?;
    if own_prefill_tail_disabled {
        let retained = 1024u64.checked_add(tail_rows)?.checked_mul(conv_row)?.checked_mul(linear)?;
        base = base.checked_add(retained)?;
    }
    if qsa_mirror == QsaF32MirrorMode::CappedShortPrefix {
        let mirror_layers = full.checked_add(u64::from(with_mtp))?;
        let mirror_bytes = QSA_FUSED_MIN_BLOCKS
            .checked_mul(positive("indexer_kv_heads")?)?
            .checked_mul(positive("indexer_head_dim")?)?
            .checked_mul(4)?;
        base = base.checked_add(mirror_layers.checked_mul(mirror_bytes)?)?;
    }
    Some(QsaPagedLaneMemory {
        base,
        full_layers: full,
        kv_per_layer_per_token,
        index_per_layer_per_token,
        with_mtp,
    })
}

fn qwen4_qsa_lane_memory_with_policy(
    raw: &Value,
    with_mtp: bool,
    own_prefill_tail_disabled: bool,
    qsa_mirror: QsaF32MirrorMode,
) -> Option<(u64, u64)> {
    let geometry = qwen4_qsa_paged_lane_memory_with_policy(
        raw,
        with_mtp,
        own_prefill_tail_disabled,
        qsa_mirror,
    )?;
    let per_layer = geometry
        .kv_per_layer_per_token
        .checked_add(geometry.index_per_layer_per_token)?;
    let per_token = geometry
        .full_layers
        .checked_add(u64::from(with_mtp))?
        .checked_mul(per_layer)?;
    Some((geometry.base, per_token))
}

struct Glm53Geometry<'a> {
    text: &'a Value,
    sparse_layers: u64,
    linear_layers: u64,
    per_layer_per_token: u64,
}

fn glm53_geometry(raw: &Value, glm_f32_bank: bool) -> Option<Glm53Geometry<'_>> {
    let text = raw.get("text_config")?;
    if raw["model_type"] != "glm5_next" || text["model_type"] != "glm5_next_text"
        || !is_bf16_or_default_dtype(raw, text)
    {
        return None;
    }
    let positive = |obj: &Value, key: &str| obj[key].as_u64().filter(|&value| value > 0);
    // Latent MLA KV cache (BF16) plus compressed index pool keys (BF16, or FP32 when promoted).
    let mla_kv = positive(text, "kv_lora_rank")?.checked_mul(2)?;
    let index_elem_bytes = if glm_f32_bank { 4 } else { 2 };
    let index_pool = positive(text, "index_head_dim")?
        .checked_mul(index_elem_bytes)?
        .div_ceil(positive(text, "index_kpool")?);
    let per_layer_per_token = mla_kv.checked_add(index_pool)?;
    let layers = text["layer_types"].as_array()?;
    if u64::try_from(layers.len()).ok()? != positive(text, "num_hidden_layers")? {
        return None;
    }
    let (mut sparse, mut linear) = (0u64, 0u64);
    for layer in layers {
        match layer.as_str()? {
            "deepseek_sparse_attention" => sparse += 1,
            "linear_attention" => linear += 1,
            _ => return None,
        }
    }
    if sparse == 0 || linear == 0 {
        return None;
    }
    Some(Glm53Geometry {
        text,
        sparse_layers: sparse,
        linear_layers: linear,
        per_layer_per_token,
    })
}

fn glm53_growth_peak_per_token(raw: &Value, glm_f32_bank: bool, eager_release: bool) -> Option<u64> {
    let geometry = glm53_geometry(raw, glm_f32_bank)?;
    if eager_release {
        return Some(geometry.per_layer_per_token);
    }
    // Lazy growth can retain the old slabs of every sparse layer, including MTP.
    geometry.sparse_layers.checked_add(1)?.checked_mul(geometry.per_layer_per_token)
}

fn glm53_lane_memory_with_policy(raw: &Value, with_mtp: bool, glm_f32_bank: bool) -> Option<(u64, u64)> {
    let Glm53Geometry { text, sparse_layers, linear_layers, per_layer_per_token } =
        glm53_geometry(raw, glm_f32_bank)?;
    let per_token = sparse_layers.checked_add(u64::from(with_mtp))?.checked_mul(per_layer_per_token)?;
    let positive = |obj: &Value, key: &str| obj[key].as_u64().filter(|&value| value > 0);
    let linear_cfg = text.get("linear_attn_config")?;
    let num_heads = positive(linear_cfg, "num_heads")?;
    let head_dim = positive(linear_cfg, "head_dim")?;
    let conv_tail = positive(linear_cfg, "short_conv_kernel_size")? - 1;
    let width = num_heads.checked_mul(head_dim)?;
    let matrix = width.checked_mul(head_dim)?.checked_mul(4)?;
    let conv_state = width.checked_mul(conv_tail)?.checked_mul(6)?;
    let linear_state = linear_layers.checked_mul(matrix.checked_add(conv_state)?)?;
    let copies = if with_mtp { 3 } else { 2 };
    let base = linear_state.checked_mul(copies)?.checked_add(64 << 20)?;
    Some((base, per_token))
}

/// Account for the absorbed MLA matrices and optional DSpark weights.
pub fn ernie55_weight_bytes(with_dspark: bool) -> u64 {
    const ABSORBED_MLA: u64 = 6 * 28_672 * 512 * 3;
    crate::ernie55_loader::estimate_memory_bytes(0, 0, with_dspark)
        .expect("fixed ERNIE 5.5 weights")
        + ABSORBED_MLA
}

/// Page-rounded lane memory and incremental context cost for the serving governor, including the
/// host copy history of a lane with DSpark.
pub fn ernie55_lane_memory(with_dspark: bool) -> (u64, u64) {
    let (base, per_token) = ernie55_device_lane_memory(with_dspark);
    let copy_history = if with_dspark && copy_draft_enabled() { COPY_HISTORY_HOST_BYTES } else { 0 };
    (base + copy_history, per_token)
}

fn ernie55_device_lane_memory(with_dspark: bool) -> (u64, u64) {
    const MLA_ROW: u64 = 6 * (512 + 64 + 128) * 2;
    const HCA_PAGE: u64 = 37 * 1024 * 512 * 2;
    const OVERWRITTEN_HCA: u64 = 37 * (144 * 512 * 2 + 2 * 128 * 512 * 2 * 4);
    const DSPARK_RINGS: u64 = 3 * 144 * 512 * 2;
    let draft_base = if with_dspark { 3 * DSPARK_RINGS } else { 0 };
    (
        4095 * MLA_ROW + HCA_PAGE + 3 * OVERWRITTEN_HCA + draft_base,
        MLA_ROW + HCA_PAGE / (1024 * 128),
    )
}

/// Bytes of the independently stored BF16 token embedding.
pub const ERNIE55_EMBED_BYTES: u64 = 201_216 * 4_096 * 2;

/// Compute the ERNIE 5.5 wired pool from one live headroom snapshot with no sleep or FFI write.
pub fn plan_ernie55_wired(
    with_dspark: bool,
    requested: usize,
    streams: usize,
    limits: [u64; 4],
    cap: Option<u64>,
) -> Result<u64, TextError> {
    plan_ernie55_embedding(with_dspark, requested, streams, limits, cap, false).map(|(wired, _)| wired)
}

/// Plan ERNIE 5.5 weights and the starting context with the selected embedding placement.
pub fn plan_ernie55_embedding(
    with_dspark: bool, requested: usize, streams: usize, limits: [u64; 4],
    cap: Option<u64>, force: bool,
) -> Result<(u64, bool), TextError> {
    let (base, per_token) = ernie55_device_lane_memory(with_dspark);
    let floor = ernie55_weight_bytes(with_dspark)
        .saturating_add(
            base.saturating_add((requested as u64).saturating_mul(per_token))
                .saturating_mul(streams as u64),
        )
        .saturating_add(4 * GIB);
    embedding_wired_plan(floor, ERNIE55_EMBED_BYTES, limits, cap, force)
        .ok_or_else(|| TextError::wired_admission("ERNIE 5.5 checkpoint exceeds available unified memory".into()))
}

/// Disable loading the Inkling 2 DSpark head with `VESPERFORGE_MTP=0`.
pub fn inkling2_mtp_enabled() -> bool {
    if let Some(explicit) = CLI_MTP_OVERRIDE.get() {
        return explicit;
    }
    std::env::var_os("VESPERFORGE_MTP").is_none_or(|mode| mode != "0")
}

/// Matches `vf::copy_draft_enabled()` (`VESPERFORGE_COPY_DRAFT=0` disables it).
fn copy_draft_enabled() -> bool {
    std::env::var_os("VESPERFORGE_COPY_DRAFT").is_none_or(|v| v != "0")
}

/// Conservative per-lane estimate for the serving governor, including page rounding,
/// two retained turn-boundary rings, one retained convolution state per savepoint and the copy
/// history of a lane with DSpark.
pub fn inkling2_lane_memory(manifest: &Inkling2Manifest, mtp: bool) -> Result<(u64, u64), TextError> {
    inkling2_lane_memory_with_external_draft(manifest, mtp, false)
}

/// BF16 global KV bytes per Inkling 2 global slot token (`8 * 128 * 4 B`).
pub const INKLING2_BF16_KV_BYTES_PER_SLOT_TOKEN: u64 = 4_096;
/// Rotated 4-bit global KV bytes per Inkling 2 global slot token (`528 B` K plus `528 B` V).
pub const INKLING2_ROT4_KV_BYTES_PER_SLOT_TOKEN: u64 = 1_056;
/// One-chunk staging buffer retained while sealing Inkling 2 global KV pages to rotated 4-bit.
pub const INKLING2_ROT4_SEAL_STAGING_BYTES: u64 = 132 << 20;

/// Conservative per-lane estimate for Inkling 2 including optional host CopyHistory under an
/// external draft model.
pub fn inkling2_lane_memory_with_external_draft(
    manifest: &Inkling2Manifest,
    mtp: bool,
    has_external_draft: bool,
) -> Result<(u64, u64), TextError> {
    let scratch = Inkling2Scratch::default();
    let empty = manifest.memory_budget(0, 1, mtp, scratch).map_err(TextError::other)?;
    let first_page = manifest.memory_budget(1, 1, mtp, scratch).map_err(TextError::other)?;
    let per_token = (first_page.kv_bytes - empty.kv_bytes) / 4096;
    let copy_history = if (mtp || has_external_draft) && copy_draft_enabled() {
        COPY_HISTORY_HOST_BYTES
    } else {
        0
    };
    let base = 3 * (empty.kv_bytes + empty.sconv_bytes) + 4095 * per_token + copy_history;
    Ok((base, per_token))
}

/// Plan-aware per-lane estimate for Inkling 2.
///
/// Under `K_INKLING2_ROT4_KV`, every unrestored Turn-1 prompt token pays the full BF16 KV delta
/// into `base` so Turn-1 prefill peaks at 100% BF16. Restored v2 prefix tokens and post-seal
/// decode tokens pay the rotated 4-bit rate (`8,448 B/tok` for 8 global slots), keeping growth
/// strictly monotonic.
pub fn inkling2_lane_memory_for_plan(
    manifest: &Inkling2Manifest,
    mtp: bool,
    has_external_draft: bool,
    unrestored_prompt_tokens: usize,
    plan: Plan,
) -> Result<(u64, u64), TextError> {
    if !plan.contains(Plan::K_INKLING2_ROT4_KV) {
        return inkling2_lane_memory_with_external_draft(manifest, mtp, has_external_draft);
    }
    let scratch = Inkling2Scratch::default();
    let empty = manifest.memory_budget(0, 1, mtp, scratch).map_err(TextError::other)?;
    let first_page = manifest.memory_budget(1, 1, mtp, scratch).map_err(TextError::other)?;
    let bf16_per_token = (first_page.kv_bytes - empty.kv_bytes) / 4096;
    let global_slots = bf16_per_token / INKLING2_BF16_KV_BYTES_PER_SLOT_TOKEN;
    let rot4_per_token = global_slots.saturating_mul(INKLING2_ROT4_KV_BYTES_PER_SLOT_TOKEN);
    let bf16_delta_per_token = global_slots
        .saturating_mul(INKLING2_BF16_KV_BYTES_PER_SLOT_TOKEN - INKLING2_ROT4_KV_BYTES_PER_SLOT_TOKEN);
    // Page 0 plus up to two tail or rel_extent pages stay in BF16 alongside one seal staging chunk.
    let unsealed_bf16_offset = 3u64.saturating_mul(4096).saturating_mul(bf16_delta_per_token);
    let copy_history = if (mtp || has_external_draft) && copy_draft_enabled() {
        COPY_HISTORY_HOST_BYTES
    } else {
        0
    };
    let rot4_base = 3u64
        .saturating_mul(empty.kv_bytes + empty.sconv_bytes)
        .saturating_add(4095u64.saturating_mul(rot4_per_token))
        .saturating_add(copy_history)
        .saturating_add(unsealed_bf16_offset)
        .saturating_add(INKLING2_ROT4_SEAL_STAGING_BYTES);
    let base = rot4_base.saturating_add(
        (unrestored_prompt_tokens as u64).saturating_mul(bf16_delta_per_token),
    );
    Ok((base, rot4_per_token))
}

/// Bound scratch for up to 4096 total prefill rows (`min(chunk * streams, 4096)` for up to four
/// streams). The routed activations, expanded readout weights and retained sliding windows can
/// overlap during evaluation.
fn inkling2_scratch(
    manifest: &Inkling2Manifest,
    streams: usize,
    mtp: bool,
    external_draft: bool,
    cache_limit_bytes: u64,
) -> Result<Inkling2Scratch, TextError> {
    let cfg = &manifest.config.text_config;
    let chunk = crate::text::inkling2_prefill_chunk() as u64;
    let rows = (chunk * streams.min(4) as u64).min(4096);
    let expanded_experts = rows * cfg.num_experts_per_tok as u64 * cfg.hidden_size as u64 * 4;
    let mut readout_rows = (streams as u64).saturating_mul(if mtp { 8 } else { 1 });
    if external_draft {
        // External verification handles up to 16 rows. Proposals use a separate
        // block size that the external draft byte reserve does not encode.
        readout_rows = readout_rows.max(16);
    }
    let vocab = cfg.unpadded_vocab_size as u64;
    let readout_logits = readout_rows.saturating_mul(vocab).saturating_mul(8);
    // An external proposal can exceed 32 rows, requiring both an unpack and a cast.
    let wide_readout = external_draft || readout_rows > 32;
    let readout_cast = if streams > 8 || wide_readout {
        vocab.saturating_mul(cfg.hidden_size as u64)
            .saturating_mul(if wide_readout { 6 } else { 4 })
    } else {
        0
    };
    let readout_bytes = readout_logits.saturating_add(readout_cast);
    let empty = manifest.memory_budget(0, 1, mtp, Inkling2Scratch::default()).map_err(TextError::other)?;
    let savepoints = (empty.kv_bytes + empty.sconv_bytes).saturating_mul(streams as u64).saturating_mul(2);
    Ok(Inkling2Scratch {
        load_bytes: 0,
        inference_bytes: expanded_experts.saturating_add(readout_bytes).saturating_add(savepoints)
            .saturating_add(cache_limit_bytes),
    })
}

fn inkling2_budget(
    manifest: &Inkling2Manifest,
    vision_bytes: u64,
    external_draft_bytes: u64,
    external_draft_lane_bytes: u64,
    streams: usize,
    mtp: bool,
    requested: usize,
    wired: u64,
    cache_limit_bytes: u64,
    force_stream_tables: bool,
) -> Result<Inkling2MemoryBudget, TextError> {
    let extra_resident = vision_bytes.saturating_add(external_draft_bytes);
    let extra_lane_peak = external_draft_lane_bytes.saturating_mul(streams as u64);
    let external_draft = external_draft_bytes != 0 || external_draft_lane_bytes != 0;
    let wired_for_text = wired.saturating_sub(extra_resident.saturating_add(extra_lane_peak));
    use crate::engram_stream::StreamMode;
    let mode = StreamMode::from_env();
    let embed = eligible_embed_bytes(manifest.embed_table_bytes());
    let host_cache = if embed > 0 { embed_cache_limit_bytes() as u64 } else { 0 };
    let budget_for = |streamed: bool| {
        if streamed && embed == 0 {
            return Err(TextError::wired_admission("Inkling 2 admission requires streaming embeddings".into()));
        }
        let saved = if streamed { embed } else { 0 };
        let cache = if streamed { host_cache } else { 0 };
        let plain = inkling2_scratch(manifest, streams, false, external_draft, cache_limit_bytes)?;
        let mut budget = if mtp && manifest.has_mtp() {
            let draft = inkling2_scratch(manifest, streams, true, external_draft, cache_limit_bytes)?;
            manifest.admit(requested, streams, wired_for_text.saturating_add(saved).saturating_sub(cache), plain, draft)
        } else {
            manifest.memory_budget(requested, streams, false, plain)
        }.map_err(TextError::other)?;
        budget.resident_bytes = budget.resident_bytes.saturating_sub(saved).saturating_add(extra_resident);
        budget.peak_bytes = budget.peak_bytes.saturating_sub(saved)
            .saturating_add(extra_resident).saturating_add(extra_lane_peak).saturating_add(cache);
        budget.streamed_embedding = streamed;
        if budget.peak_bytes > wired {
            return Err(TextError::wired_admission("Inkling 2 checkpoint exceeds available unified memory".into()));
        }
        Ok(budget)
    };
    if force_stream_tables || (embed > 0 && mode == StreamMode::Always) {
        budget_for(true)
    } else {
        budget_for(false).or_else(|err| if embed > host_cache { budget_for(true) } else { Err(err) })
    }
}

/// Estimate the startup footprint against the device cap before using live host headroom.
pub fn inkling2_preflight(
    manifest: &Inkling2Manifest,
    streams: usize,
    mtp: bool,
    limits: [u64; 4],
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<Inkling2MemoryBudget, TextError> {
    inkling2_preflight_with_vision(manifest, 0, streams, mtp, limits, cap, cache_limit_bytes)
}

/// Estimate the startup footprint including optional resident vision tower bytes.
pub fn inkling2_preflight_with_vision(
    manifest: &Inkling2Manifest,
    vision_bytes: u64,
    streams: usize,
    mtp: bool,
    limits: [u64; 4],
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<Inkling2MemoryBudget, TextError> {
    inkling2_preflight_with_extras(manifest, vision_bytes, 0, 0, streams, mtp, limits, cap, cache_limit_bytes)
}

/// Estimate the startup footprint including optional resident vision and external draft bytes.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_preflight_with_extras(
    manifest: &Inkling2Manifest,
    vision_bytes: u64,
    external_draft_bytes: u64,
    external_draft_lane_bytes: u64,
    streams: usize,
    mtp: bool,
    limits: [u64; 4],
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<Inkling2MemoryBudget, TextError> {
    let wired = static_wired_cap(limits).saturating_sub(1);
    inkling2_budget(
        manifest,
        vision_bytes,
        external_draft_bytes,
        external_draft_lane_bytes,
        streams,
        mtp,
        0,
        cap.map_or(wired, |cap| cap.min(wired)),
        cache_limit_bytes,
        false,
    )
}

/// Plan the Inkling 2 wired budget from one live headroom snapshot with no sleep or FFI write.
pub fn plan_inkling2_wired(
    manifest: &Inkling2Manifest,
    limits: [u64; 4],
    streams: usize,
    mtp: bool,
    requested: usize,
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<(u64, Inkling2MemoryBudget), TextError> {
    plan_inkling2_wired_with_draft(manifest, 0, limits, streams, mtp, requested, cap, cache_limit_bytes)
}

/// Plan the Inkling 2 wired budget including optional external DFlash2 draft bytes.
#[allow(clippy::too_many_arguments)]
pub fn plan_inkling2_wired_with_draft(
    manifest: &Inkling2Manifest,
    external_draft_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    mtp: bool,
    requested: usize,
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<(u64, Inkling2MemoryBudget), TextError> {
    plan_inkling2_wired_with_extras(
        manifest,
        0,
        external_draft_bytes,
        0,
        limits,
        streams,
        mtp,
        requested,
        cap,
        cache_limit_bytes,
        false,
    )
}

/// Plan the Inkling 2 wired budget including optional resident vision tower bytes.
pub fn plan_inkling2_wired_with_vision(
    manifest: &Inkling2Manifest,
    vision_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    mtp: bool,
    requested: usize,
    cap: Option<u64>,
    cache_limit_bytes: u64,
) -> Result<(u64, Inkling2MemoryBudget), TextError> {
    plan_inkling2_wired_with_extras(manifest, vision_bytes, 0, 0, limits, streams, mtp, requested, cap, cache_limit_bytes, false)
}

/// Plan the Inkling 2 wired budget including optional resident vision and external draft bytes.
#[allow(clippy::too_many_arguments)]
pub fn plan_inkling2_wired_with_extras(
    manifest: &Inkling2Manifest,
    vision_bytes: u64,
    external_draft_bytes: u64,
    external_draft_lane_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    mtp: bool,
    requested: usize,
    cap: Option<u64>,
    cache_limit_bytes: u64,
    force_stream_tables: bool,
) -> Result<(u64, Inkling2MemoryBudget), TextError> {
    let unavailable = || TextError::other("Inkling 2 checkpoint exceeds available unified memory".into());
    let wired = wired_limit_for_floor(0, limits).ok_or_else(unavailable)?;
    let wired = cap.map_or(wired, |cap| cap.min(wired));
    let budget = inkling2_budget(
        manifest,
        vision_bytes,
        external_draft_bytes,
        external_draft_lane_bytes,
        streams,
        mtp,
        requested,
        wired,
        cache_limit_bytes,
        force_stream_tables,
    )?;
    Ok((wired, budget))
}

/// Adopt a live wired budget and select the draft head before allocating any weights.
pub fn configure_inkling2_wired(
    manifest: &Inkling2Manifest, streams: usize, mtp: bool, requested: usize, cap: Option<u64>,
) -> Result<(Inkling2MemoryBudget, MemoryLease), TextError> {
    configure_inkling2_wired_with_draft(manifest, 0, streams, mtp, requested, cap)
}

/// Adopt a live wired budget reserving optional external DFlash2 draft bytes before allocating weights.
pub fn configure_inkling2_wired_with_draft(
    manifest: &Inkling2Manifest, external_draft_bytes: u64, streams: usize, mtp: bool,
    requested: usize, cap: Option<u64>,
) -> Result<(Inkling2MemoryBudget, MemoryLease), TextError> {
    configure_inkling2_wired_for_load(manifest, external_draft_bytes, streams, mtp, requested, cap, false, None)
}

pub(crate) fn configure_inkling2_wired_for_load(
    manifest: &Inkling2Manifest, external_draft_bytes: u64, streams: usize, mtp: bool,
    requested: usize, cap: Option<u64>, force_stream_tables: bool, cache_limit_bytes: Option<u64>,
) -> Result<(Inkling2MemoryBudget, MemoryLease), TextError> {
    let unavailable = || TextError::wired_admission("Inkling 2 checkpoint exceeds available unified memory".into());
    let limits = crate::bench_memory::wired_limits().ok_or_else(unavailable)?;
    let cache_limit_bytes = cache_limit_bytes.unwrap_or_else(|| text_cache_limit_for_host(crate::text::host_memory_bytes().unwrap_or(0)));
    let (wired, budget) = plan_inkling2_wired_with_extras(
        manifest, 0, external_draft_bytes, 0, limits, streams, mtp, requested, cap, cache_limit_bytes, force_stream_tables,
    )
    .map_err(|error| TextError::wired_admission(error.to_string()))?;
    #[cfg(not(test))]
    if mtp && !budget.with_mtp && !crate::quant_convert::is_quiet() {
        let reason = inkling2_scratch(manifest, streams, true, external_draft_bytes != 0, cache_limit_bytes)
            .ok()
            .and_then(|scratch| manifest.mtp_drop_reason(requested, streams, wired, scratch).ok().flatten())
            .unwrap_or("unavailable for this configuration");
        eprintln!("vesperforge: note: Inkling 2 DSpark draft head disabled ({reason})");
    }
    Ok((budget, wired_lease(wired, "Inkling 2")?))
}

/// Disable mapping the Bailing NextN weights with `VESPERFORGE_MTP=0`.
pub fn bailing_mtp_enabled() -> bool {
    if let Some(explicit) = CLI_MTP_OVERRIDE.get() {
        return explicit;
    }
    std::env::var_os("VESPERFORGE_MTP").is_none_or(|mode| mode != "0")
}

/// Opt into Q8 latent MLA KV with `VESPERFORGE_BAILING_KV_Q8=1`.
pub fn bailing_kv_q8() -> bool {
    std::env::var_os("VESPERFORGE_BAILING_KV_Q8").is_some_and(|mode| mode == "1")
}

/// Fixed per-lane recurrent state and the incremental MLA cache cost.
pub fn bailing_lane_memory(
    config: &crate::bailing_loader::BailingConfig, mtp: bool, q8: bool,
) -> (u64, u64) {
    let per_token = if q8 {
        config.mla_kv_q8_bytes_per_token(mtp)
    } else {
        config.mla_kv_bf16_bytes_per_token(mtp)
    };
    // An active page can have up to 4095 unused rows.
    (config.kda_state_bytes_per_seq().saturating_add(4095 * per_token), per_token)
}

/// Check the static cap during preflight. The loader checks live headroom before allocating.
pub fn bailing_wired_fits_host(floor: u64, limits: [u64; 4]) -> bool {
    floor < static_wired_cap(limits)
}

fn bailing_wired_bytes(floor: u64, limits: [u64; 4], cap: Option<u64>) -> Option<u64> {
    let available = wired_limit_for_floor(floor, limits)?;
    let bytes = cap.map_or(available, |cap| available.min(cap));
    (bytes >= floor).then_some(bytes)
}

/// Compute the Bailing wired pool from one live headroom snapshot with no sleep or FFI write.
pub fn plan_bailing_wired(
    manifest: &crate::bailing_loader::BailingManifest,
    limits: [u64; 4],
    streams: usize,
    q8: bool,
    requested: Option<u64>,
) -> Result<u64, TextError> {
    plan_bailing_wired_with_vision(manifest, 0, limits, streams, q8, requested)
}

/// Compute the Bailing wired pool including optional cold vision tower bytes.
pub fn plan_bailing_wired_with_vision(
    manifest: &crate::bailing_loader::BailingManifest,
    vision_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    q8: bool,
    requested: Option<u64>,
) -> Result<u64, TextError> {
    plan_bailing_embedding(manifest, vision_bytes, limits, streams, q8, requested, None, None, false)
        .map(|(wired, _)| wired)
}

/// Bailing load peak for the selected placement, including both cache budgets.
pub fn bailing_embedding_load_peak(
    manifest: &crate::bailing_loader::BailingManifest, streamed: bool, cache_limit: Option<u64>,
) -> u64 {
    manifest.load_peak_bytes_for(streamed).saturating_add(bailing_row_cache(streamed))
        .saturating_add(cache_limit.unwrap_or(0))
}

fn bailing_row_cache(streamed: bool) -> u64 {
    if streamed { embed_cache_limit_bytes() as u64 } else { 0 }
}

#[derive(Clone, Copy)]
struct BailingPlacement {
    floor: u64,
    host_bytes: u64,
    streamed: bool,
}

impl BailingPlacement {
    fn wired(
        self, limits: [u64; 4], metal_cap: Option<u64>, policy_cap: Option<u64>,
    ) -> Option<(u64, bool)> {
        let needed = self.host_bytes.saturating_add(scaled_host_reserve(limits[0]));
        bailing_wired_bytes(self.floor, limits, metal_cap)
            .filter(|_| needed <= limits[1] && policy_cap.is_none_or(|cap| self.host_bytes <= cap))
            .map(|wired| (wired, self.streamed))
    }
}

fn bailing_placements(
    manifest: &crate::bailing_loader::BailingManifest, vision: u64, streams: usize, q8: bool,
    cache_limit: Option<u64>, force_stream_tables: bool,
) -> impl Iterator<Item = BailingPlacement> + Clone {
    use crate::engram_stream::StreamMode;
    let mode = StreamMode::from_env();
    let table = eligible_embed_bytes(manifest.embed_table_bytes());
    let (base, _) = bailing_lane_memory(&manifest.config, manifest.has_mtp_weights(), q8);
    let floor = manifest.resident_bytes().saturating_add(vision)
        .saturating_add(base.saturating_mul(streams as u64));
    let placement = |streamed| {
        let floor = floor.saturating_sub(if streamed { table } else { 0 });
        let load_peak = bailing_embedding_load_peak(manifest, streamed, cache_limit).saturating_add(vision);
        let host_bytes = load_peak.max(floor.saturating_add(bailing_row_cache(streamed)));
        BailingPlacement { floor, host_bytes, streamed }
    };
    let resident = table == 0 || !(force_stream_tables || mode == StreamMode::Always);
    [resident.then(|| placement(false)), (table > 0).then(|| placement(true))]
        .into_iter().flatten()
}

/// Select the Bailing embedding placement against wired and load-time headroom.
#[allow(clippy::too_many_arguments)]
pub fn plan_bailing_embedding(
    manifest: &crate::bailing_loader::BailingManifest,
    vision_bytes: u64,
    limits: [u64; 4],
    streams: usize,
    q8: bool,
    metal_cap: Option<u64>,
    policy_cap: Option<u64>,
    cache_limit: Option<u64>,
    force_stream_tables: bool,
) -> Result<(u64, bool), TextError> {
    bailing_placements(manifest, vision_bytes, streams, q8, cache_limit, force_stream_tables)
        .find_map(|placement| placement.wired(limits, metal_cap, policy_cap))
        .ok_or_else(|| TextError::wired_admission("Bailing checkpoint exceeds available unified memory".into()))
}

fn admit_bailing_wired_bytes<T>(
    floor: u64,
    host_bytes: u64,
    requested: Option<u64>,
    initial_limits: Option<[u64; 4]>,
    host_total: Option<u64>,
    attempts: usize,
    resample: impl FnMut() -> Option<[u64; 4]>,
    admitted: impl Fn([u64; 4]) -> Option<T>,
) -> Result<T, TextError> {
    let limits = initial_limits.ok_or_else(|| {
        TextError::wired_admission(
            "Bailing checkpoint exceeds available unified memory (live Metal and VM wired limits are unavailable)"
                .into(),
        )
    })?;
    if let Some(cap) = requested.filter(|&cap| cap < floor) {
        return Err(TextError::wired_admission(format!(
            "Bailing checkpoint exceeds available unified memory (wired floor {:.2} GiB exceeds requested cap {:.2} GiB)",
            floor as f64 / GIB as f64,
            cap as f64 / GIB as f64,
        )));
    }
    if !bailing_wired_fits_host(floor, limits) {
        return Err(TextError::wired_admission(format!(
            "Bailing checkpoint exceeds available unified memory (wired floor {:.2} GiB reaches or exceeds static cap {:.2} GiB)",
            floor as f64 / GIB as f64,
            static_wired_cap(limits) as f64 / GIB as f64,
        )));
    }
    let host_reserve = scaled_host_reserve(limits[0]);
    let needed = floor.max(host_bytes).saturating_add(host_reserve);
    if let Some(total) = host_total.filter(|&total| needed > total) {
        return Err(TextError::wired_admission(format!(
            "Bailing checkpoint exceeds available unified memory (required {:.2} GiB including reserve exceeds host memory {:.2} GiB)",
            needed as f64 / GIB as f64,
            total as f64 / GIB as f64,
        )));
    }
    let limits = crate::governor::wait_for_wired_memory(
        limits,
        attempts,
        needed,
        |limits| admitted(limits).is_some(),
        resample,
    )?;
    admitted(limits).ok_or_else(|| {
        let detail = if !bailing_wired_fits_host(floor, limits) {
            format!(
                "wired floor {:.2} GiB reaches or exceeds static cap {:.2} GiB",
                floor as f64 / GIB as f64,
                static_wired_cap(limits) as f64 / GIB as f64,
            )
        } else if limits[1] < needed {
            format!(
                "reclaimable {:.2} GiB below required {:.2} GiB, memory pressure {}",
                limits[1] as f64 / GIB as f64,
                needed as f64 / GIB as f64,
                limits[2],
            )
        } else {
            format!(
                "memory pressure {} blocks wired admission with {:.2} GiB reclaimable and {:.2} GiB required",
                limits[2],
                limits[1] as f64 / GIB as f64,
                needed as f64 / GIB as f64,
            )
        };
        TextError::wired_admission(format!(
            "Bailing checkpoint exceeds available unified memory ({detail})"
        ))
    })
}

pub(crate) fn configure_bailing_wired_bytes(
    manifest: &crate::bailing_loader::BailingManifest, streams: usize, q8: bool, requested: Option<u64>,
    force_stream_tables: bool,
) -> Result<(u64, bool, MemoryLease), TextError> {
    let (bytes, streamed) = wait_for_bailing_placement(
        bailing_placements(manifest, 0, streams, q8, None, force_stream_tables),
        requested, crate::bench_memory::wired_limits(), crate::text::host_memory_bytes(),
        120, crate::governor::resample_wired_memory,
    )?;
    Ok((bytes, streamed, wired_lease(bytes, "Bailing")?))
}

fn wait_for_bailing_placement(
    placements: impl Iterator<Item = BailingPlacement> + Clone,
    cap: Option<u64>,
    limits: Option<[u64; 4]>,
    host: Option<u64>,
    attempts: usize,
    resample: impl FnMut() -> Option<[u64; 4]>,
) -> Result<(u64, bool), TextError> {
    let select = |limits| placements.clone().find_map(|p| p.wired(limits, cap, None));
    let static_limits = limits.map(|[rec, _, _, limit]| [rec, host.unwrap_or(u64::MAX), 1, limit]);
    let reference = placements.clone()
        .find(|p| static_limits.is_some_and(|l| p.wired(l, cap, None).is_some()))
        .or_else(|| placements.clone().min_by_key(|p| p.host_bytes))
        .expect("Bailing has at least one embedding placement");
    admit_bailing_wired_bytes(reference.floor, reference.host_bytes, cap, limits, host, attempts, resample, select)
}

/// Optional weights and their admission cap for a Bailing load.
#[derive(Clone, Copy, Debug, Default)]
pub struct BailingLoadOptions {
    pub allow_draft_head: bool,
    pub policy_cap_bytes: Option<u64>,
}

pub(crate) fn bailing_mtp_draft_head_admitted(
    manifest: &crate::bailing_loader::BailingManifest,
    streams: usize,
    q8: bool,
    options: BailingLoadOptions,
    streamed: bool,
) -> bool {
    // VESPERFORGE_BAILING_Q3_DRAFT_HEAD=0 selects the BF16 control.
    if streams != 1 || !options.allow_draft_head
        || std::env::var_os("VESPERFORGE_BAILING_Q3_DRAFT_HEAD").is_some_and(|mode| mode == "0")
    {
        return false;
    }
    let Some(draft) = manifest.q3_draft_head_bytes() else {
        return false;
    };
    let Some((metal_used, _)) = crate::bench_memory::live_metal_headroom() else {
        return false;
    };
    let Some(limits) = crate::bench_memory::wired_limits() else {
        return false;
    };
    let resident = manifest.resident_bytes().saturating_sub(if streamed { manifest.embed_table_bytes() } else { 0 });
    let (lane, _) = bailing_lane_memory(&manifest.config, true, q8);
    let scratch = 64 * 1024 * 1024;
    let projected = resident.saturating_add(lane).saturating_add(draft).saturating_add(scratch);
    let host_room = limits[1].saturating_sub(scaled_host_reserve(limits[0]));
    projected <= static_wired_cap(limits).saturating_sub(metal_used)
        && bailing_embedding_load_peak(manifest, streamed, None)
            .max(projected.saturating_add(bailing_row_cache(streamed))) <= host_room
        && bailing_wired_bytes(projected, limits, options.policy_cap_bytes).is_some()
}

/// Expected resident weight bytes for the selected load tier and stream count.
pub fn planned_resident_weight_bytes(
    path: &Path, load: ModelLoad, target: crate::quant_convert::Target, streams: usize,
    limits: Option<[u64; 4]>, host: u64, wired: u64,
) -> Result<u64, TextError> {
    planned_resident_weight_bytes_with_gguf(path, load, target, streams, limits, host, wired, None)
}

/// Use the already parsed GGUF, including its external head, when supplied.
pub fn planned_resident_weight_bytes_with_gguf(
    path: &Path,
    load: ModelLoad,
    target: crate::quant_convert::Target,
    streams: usize,
    limits: Option<[u64; 4]>,
    host: u64,
    wired: u64,
    gguf: Option<&crate::gguf::Checkpoint>,
) -> Result<u64, TextError> {
    let (total, table, mode) = crate::text::weight_stream_plan(path, load, target, host, gguf)?;
    Ok(resident_after_streaming(total, table, mode, streams, limits, wired))
}

pub(crate) fn resident_after_streaming(
    total: u64, table: u64, mode: crate::engram_stream::StreamMode,
    streams: usize, limits: Option<[u64; 4]>, wired: u64,
) -> u64 {
    let backbone = total.saturating_sub(table);
    if table > 0
        && (crate::engram_stream::should_stream_at_load(mode, backbone, table, streams, limits)
            || (mode == crate::engram_stream::StreamMode::Auto && wired > 0 && total > wired))
    {
        backbone
    } else {
        total
    }
}

/// Leave space in an adopted pool for the external draft and its buffers.
fn wired_model_limit(pool: u64, reserved_bytes: u64) -> u64 {
    // A zero limit means that no wired budget was adopted.
    if pool == 0 { 0 } else { pool.saturating_sub(reserved_bytes).max(1) }
}

/// Resident DFlash2 weights and fixed lane buffers that follow the target load.
pub fn dflash2_wired_reserve(
    config: &crate::dflash2::DFlash2Config, quant: crate::dflash2::DraftQuant, streams: usize,
) -> Result<u64, String> {
    let budget = crate::dflash2::estimate_memory_budget(config, quant)?;
    Ok(budget.weights_bytes.saturating_add(
        budget.ring_kv_bytes_per_stream.saturating_add(budget.tap_buf_bytes)
            .saturating_mul(streams as u64),
    ))
}

/// Preserve the family ladder and size a smaller pool when no rung fits.
pub fn plan_wired_bytes(
    candidates_gib: &[u64], limits: [u64; 4], host_total: u64, floor: u64,
) -> Option<u64> {
    plan_wired_bytes_up_to(candidates_gib, limits, host_total, floor, u64::MAX)
}

fn plan_wired_bytes_up_to(
    candidates: &[u64], limits: [u64; 4], host: u64, floor: u64, max_requested: u64,
) -> Option<u64> {
    let (rung, ceiling, reclaimable) = wired_pool_choices(candidates, limits, host, floor, max_requested);
    rung.or_else(|| {
        let available = ceiling.min(reclaimable);
        let minimum = floor.max(1);
        if available < minimum {
            return None;
        }
        // Leave room for VM sample drift when reclaimable memory limits a dynamic pool.
        Some(if reclaimable < ceiling { available.saturating_sub(GIB).max(minimum) } else { available })
    })
}

fn wired_pool_choices(
    candidates: &[u64], mut limits: [u64; 4], host: u64, floor: u64, max_requested: u64,
) -> (Option<u64>, u64, u64) {
    if limits[2] != 1 {
        return (None, 0, 0);
    }
    if host > 0 {
        limits[1] = limits[1].min(host);
    }
    let rung = select_wired_bytes_up_to(candidates, limits, floor, max_requested);
    let ceiling = dynamic_wired_ceiling(candidates, limits, host).unwrap_or(0).min(max_requested);
    let reclaimable = limits[1].saturating_sub(scaled_host_reserve(limits[0]));
    (rung, ceiling, reclaimable)
}

fn dynamic_wired_ceiling(candidates_gib: &[u64], limits: [u64; 4], host_total: u64) -> Option<u64> {
    let top = candidates_gib.first().map_or(Some(u64::MAX), |gib| gib.checked_mul(GIB))?;
    let ceiling = top.min(static_wired_cap(limits).saturating_sub(1));
    let ceiling = if host_total > 0 {
        ceiling.min(host_total.saturating_mul(13) / 16)
    } else {
        ceiling
    };
    (ceiling > 0).then_some(ceiling)
}

fn planning_wired_ceiling(candidates: &[u64], limits: [u64; 4], host: u64) -> u64 {
    candidates.iter().filter_map(|gib| gib.checked_mul(GIB))
        .filter(|&bytes| bytes < static_wired_cap(limits)
            && (host == 0 || bytes.saturating_add(scaled_host_reserve(limits[0])) <= host))
        .max()
        .unwrap_or_else(|| dynamic_wired_ceiling(candidates, limits, host).unwrap_or(0))
}

/// Estimate the startup placement for a known streamable table size.
pub fn startup_resident_weight_bytes(
    total: u64, table: u64, streams: usize, limits: Option<[u64; 4]>, wired: u64,
) -> u64 {
    resident_after_streaming(total, table, crate::engram_stream::StreamMode::from_env(), streams, limits, wired)
}

#[derive(Debug)]
struct WiredCheckpoint<'a> {
    candidates: &'a [u64],
    weights: (u64, u64, crate::engram_stream::StreamMode),
    host: u64,
    streams: usize,
    extra_resident: u64,
}

impl WiredCheckpoint<'_> {
    fn floor(&self, limits: [u64; 4], max_requested: u64) -> u64 {
        let ceiling = planning_wired_ceiling(self.candidates, limits, self.host).min(max_requested);
        self.floor_at_pool(limits, ceiling)
    }

    fn floor_at_pool(&self, limits: [u64; 4], pool: u64) -> u64 {
        let (total, table, mode) = self.weights;
        let wired = wired_model_limit(pool, self.extra_resident);
        resident_after_streaming(total, table, mode, self.streams, Some(limits), wired)
            .saturating_add(self.extra_resident)
    }

    fn select(&self, limits: [u64; 4], max_requested: u64) -> Result<(u64, u64), TextError> {
        let floor_ceiling = if self.extra_resident > 0 {
            let (rung, ceiling, reclaimable) = wired_pool_choices(self.candidates, limits, self.host, 1, max_requested);
            rung.unwrap_or(0).max(ceiling.min(reclaimable))
        } else {
            max_requested
        };
        let floor = self.floor(limits, floor_ceiling);
        plan_wired_bytes_up_to(self.candidates, limits, self.host, floor, max_requested)
            .map(|requested| {
                let floor = if self.extra_resident > 0 { self.floor_at_pool(limits, requested) } else { floor };
                (requested, floor)
            })
            .ok_or_else(|| default_wired_admission_error(self.candidates, limits, self.host, floor, max_requested))
    }
}

/// An automatic wired budget and the inspected weights needed to revisit it at admission.
#[derive(Debug)]
pub struct AutomaticWiredPlan<'a> {
    checkpoint: WiredCheckpoint<'a>,
    selected: (u64, u64),
}

impl AutomaticWiredPlan<'_> {
    /// The initial pool size and resident weight floor, in bytes.
    pub fn selected(&self) -> (u64, u64) {
        self.selected
    }

    /// Select a pool and its resident weight floor from a fresh sample without growing the pool.
    pub fn reselect(&self, limits: [u64; 4]) -> Result<(u64, u64), TextError> {
        self.checkpoint.select(limits, self.selected.0)
    }

    /// Limit for loading the target when the pool also covers an external draft.
    pub fn reserved_model_limit(&self, adopted_pool: u64) -> Option<u64> {
        (self.checkpoint.extra_resident > 0)
            .then(|| wired_model_limit(adopted_pool, self.checkpoint.extra_resident))
    }
}

/// Select a wired pool from already inspected model weights and a live host sample.
pub fn plan_text_wired(
    candidates: &[u64], limits: [u64; 4], host: u64, total: u64, table: u64,
    streams: usize,
) -> Option<AutomaticWiredPlan<'_>> {
    let checkpoint = WiredCheckpoint {
        candidates, weights: (total, table, crate::engram_stream::StreamMode::from_env()), host, streams,
        extra_resident: 0,
    };
    let floor = checkpoint.floor(limits, u64::MAX);
    let requested = plan_wired_bytes(candidates, limits, host, floor)?;
    Some(AutomaticWiredPlan { checkpoint, selected: (requested, floor) })
}

/// Wait for the driver to unpin a previous process's pool when a candidate can fit.
/// Skip automatic admission when the policy has no candidates or the host sample is unavailable.
/// A sampled host must admit a pool that covers the resident weights.
pub fn default_wired_for_load<'a>(
    path: &Path, candidates: Option<&'a [u64]>, load: ModelLoad, target: crate::quant_convert::Target, streams: usize,
) -> Result<Option<AutomaticWiredPlan<'a>>, TextError> {
    default_wired_for_load_with_gguf(path, candidates, load, target, streams, None, 0)
}

/// Use the already parsed GGUF for automatic wired admission when supplied.
pub fn default_wired_for_load_with_gguf<'a>(
    path: &Path,
    candidates: Option<&'a [u64]>,
    load: ModelLoad,
    target: crate::quant_convert::Target,
    streams: usize,
    gguf: Option<&crate::gguf::Checkpoint>,
    extra_resident: u64,
) -> Result<Option<AutomaticWiredPlan<'a>>, TextError> {
    let limits = candidates.and_then(|_| crate::bench_memory::wired_limits());
    let host = crate::text::host_memory_bytes().unwrap_or(0);
    wait_for_default_wired(
        candidates, limits, host, streams, extra_resident,
        || crate::text::weight_stream_plan(path, load, target, host, gguf),
        crate::governor::resample_wired_memory,
    )
}

fn wait_for_default_wired(
    candidates: Option<&[u64]>, limits: Option<[u64; 4]>, host: u64, streams: usize, extra_resident: u64,
    weights: impl FnOnce() -> Result<(u64, u64, crate::engram_stream::StreamMode), TextError>,
    resample: impl FnMut() -> Option<[u64; 4]>,
) -> Result<Option<AutomaticWiredPlan<'_>>, TextError> {
    let (Some(candidates), Some(limits)) = (candidates, limits) else {
        return Ok(None);
    };
    let checkpoint = WiredCheckpoint { candidates, weights: weights()?, host, streams, extra_resident };
    let floor = checkpoint.floor(limits, u64::MAX);
    let reserve = scaled_host_reserve(limits[0]);
    let target = candidates.iter().filter_map(|gib| gib.checked_mul(GIB))
        .find(|&bytes| bytes < static_wired_cap(limits)
            && (host == 0 || bytes.saturating_add(reserve) <= host)
            && bytes >= floor);
    let minimum = target.unwrap_or(floor);
    if target.is_none() && minimum > dynamic_wired_ceiling(candidates, limits, host).unwrap_or(0) {
        return Err(default_wired_admission_error(candidates, limits, host, minimum, u64::MAX));
    }
    let needed = minimum.saturating_add(reserve);
    let limits = crate::governor::wait_for_wired_memory(
        limits, 120, needed,
        |limits| (target.is_none()
            && plan_wired_bytes(candidates, limits, host, checkpoint.floor(limits, u64::MAX)).is_some())
            || (limits[1] >= needed && limits[2] == 1),
        resample,
    )?;
    let selected = checkpoint.select(limits, u64::MAX)?;
    Ok(Some(AutomaticWiredPlan { checkpoint, selected }))
}

fn default_wired_admission_error(
    candidates: &[u64], limits: [u64; 4], host: u64, floor: u64, max_requested: u64,
) -> TextError {
    let (rung, ceiling, reclaimable) = wired_pool_choices(candidates, limits, host, 1, max_requested);
    let available = rung.unwrap_or(0).max(ceiling.min(reclaimable));
    let short = floor.saturating_sub(available);
    let pressure = limits[2];
    TextError::wired_admission(format!(
        "Automatic wired admission needs {:.2} GiB of resident weights. Only {:.2} GiB is admissible after the reserve and wired limits (short by {:.2} GiB, memory pressure {pressure})",
        floor as f64 / GIB as f64, available as f64 / GIB as f64, short as f64 / GIB as f64,
    ))
}

/// Size the PLE hot-row cache from the host memory left outside the wired pool.
pub fn ple_cache_limit_bytes(host: u64, planned_wired: u64, backbone: u64) -> usize {
    crate::engram_stream::cache_limit_bytes(default_ple_cache_mib(host, planned_wired, backbone))
}

/// Host-side hot-row cache budget for streamed GLM token embeddings.
pub fn glm_cache_limit_bytes() -> usize {
    crate::engram_stream::cache_limit_bytes(crate::engram_stream::DEFAULT_GLM_CACHE_MIB)
}

fn default_ple_cache_mib(host: u64, wired: u64, backbone: u64) -> usize {
    if host >= 96 * GIB && host.saturating_sub(wired.max(backbone)) >= 24 * GIB {
        1024
    } else {
        crate::engram_stream::DEFAULT_PLE_CACHE_MIB
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen_dense_config() -> Value {
        let layers: Vec<_> = (1..=64).map(|index| {
            if index % 4 == 0 { "full_attention" } else { "linear_attention" }
        }).collect();
        serde_json::json!({
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text", "num_hidden_layers": 64, "layer_types": layers,
                "num_key_value_heads": 4, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4
            }
        })
    }

    fn glm53_config() -> Value {
        let glm_layers: Vec<_> = (0..45).map(|index| {
            if index % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }
        }).collect();
        serde_json::json!({
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text", "dtype": "bfloat16",
                "num_hidden_layers": 45, "layer_types": glm_layers,
                "kv_lora_rank": 512, "index_head_dim": 128, "index_kpool": 4,
                "linear_attn_config": {
                    "num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4
                }
            }
        })
    }

    #[test]
    fn qwen_dense_lane_memory_geometry_and_convolution_lifetimes() {
        let raw = qwen_dense_config();
        for (mtp, tail_disabled, base, slope) in [
            (false, false, 374_996_992, 65_536),
            (true, false, 528_941_056, 69_632),
            (false, true, 1_384_579_072, 65_536),
            (true, true, 1_538_523_136, 69_632),
        ] {
            assert_eq!(
                qwen_dense_lane_memory_with_tail_policy(&raw, mtp, tail_disabled),
                Some((base, slope)),
            );
            assert_eq!(slope, crate::text::qwen27_kv_bytes_per_token(mtp));
        }
        let (base, slope) = qwen_dense_lane_memory_with_tail_policy(&raw, true, false).unwrap();
        let short = base + (64 + 32) * slope;
        assert_eq!(short, 535_625_728);
        assert!(short >= 452_984_832);
        assert_eq!(base + 31_000 * slope, 2_687_533_056);
        assert_eq!(base + (31_000 + 4096) * slope, 2_972_745_728);
        let (base, slope) = qwen_dense_lane_memory_with_tail_policy(&raw, true, true).unwrap();
        assert_eq!(base + (1024 + 4096) * slope, 1_895_038_976);
    }

    #[test]
    fn qwen_dense_growth_peak_and_fused_grow_fallback() {
        let raw = qwen_dense_config();
        for (eager_release, growth) in [(true, 4_096), (false, 69_632)] {
            assert_eq!(
                text_lane_growth_peak_per_token_with_policy(
                    &raw, QsaF32MirrorMode::Disabled, false, eager_release, true,
                ),
                growth,
            );
        }
    }

    #[test]
    fn glm53_growth_peak_and_fused_grow_fallback() {
        const EXPECTED: &str = "VF_TEST_GLM_GROWTH_DISABLED";
        const QWEN: &str = "VESPERFORGE_KV_FUSED_GROW";
        const GLM: &str = "VESPERFORGE_GLM_FUSED_KV_GROW";
        let raw = glm53_config();
        if let Ok(disabled) = std::env::var(EXPECTED) {
            assert_eq!(text_lane_growth_peak_per_token(&raw), if disabled == GLM { 13_056 } else { 1_088 });
            assert_eq!(
                text_lane_growth_peak_per_token(&qwen_dense_config()),
                if disabled == QWEN { 69_632 } else { 4_096 },
            );
            return;
        }

        for (f32_bank, eager_release, expected) in [
            (false, true, 1_088),
            (true, true, 1_152),
            (false, false, 13_056),
            (true, false, 13_824),
        ] {
            assert_eq!(
                text_lane_growth_peak_per_token_with_policy(
                    &raw, QsaF32MirrorMode::Disabled, f32_bank, true, eager_release,
                ),
                expected,
            );
        }

        // Run the public entry point with process-local switches while other tests run in parallel.
        for (disabled, enabled, value) in [(QWEN, GLM, None), (GLM, QWEN, Some("1"))] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "load_policy::tests::glm53_growth_peak_and_fused_grow_fallback"])
                .env(EXPECTED, disabled)
                .env(disabled, "0")
                .env_remove("VESPERFORGE_GLM_DECODE_BF16_BANK");
            if let Some(value) = value {
                command.env(enabled, value);
            } else {
                command.env_remove(enabled);
            }
            let output = command.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("running 1 test"),
                "{disabled}=0: {stdout}{}",
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }

    #[test]
    fn glm53_admission_accounts_for_mode0_full_layer_growth_peak() {
        use crate::governor::{AdmissionDeny, DualGateBudget};

        const GIB: u64 = 1 << 30;
        let (host, resident, tokens, lanes) = (128 * GIB, 104 * GIB, 200_000, 4);
        let budget = DualGateBudget::for_host_memory(host);
        let raw = glm53_config();
        let (base, slope) = glm53_lane_memory_with_policy(&raw, true, false).unwrap();
        let lane_wired = base + tokens * slope;
        let admit = |eager_release| {
            let growth = text_lane_growth_peak_per_token_with_policy(
                &raw, QsaF32MirrorMode::Disabled, false, true, eager_release,
            );
            let pending = lanes * (lane_wired + tokens * growth);
            budget.check_admission(
                resident + lanes * lane_wired, resident + pending, pending, host - resident,
            )
        };
        assert!(admit(true).is_ok());
        assert!(matches!(admit(false), Err(AdmissionDeny::PolicyPeakExceeded { .. })));
    }

    #[test]
    fn qwen_dense_32g_64k_and_64g_256k_admission_fit() {
        use crate::governor::{AdmissionDeny, DualGateBudget};

        let raw = qwen_dense_config();
        let (base, slope) = qwen_dense_lane_memory_with_tail_policy(&raw, true, false).unwrap();
        let growth = qwen_dense_growth_peak_per_token(&raw, true).unwrap();
        // Model Q4 residency and available memory with fixed synthetic host budgets.
        const GIB: u64 = 1 << 30;
        for (host, resident, tokens) in [(32 * GIB, 16 * GIB, 65_536), (64 * GIB, 20 * GIB, 262_144)] {
            let budget = DualGateBudget::for_host_memory(host);
            let lane_wired = base + tokens * slope;
            let lane_peak = lane_wired + tokens * growth;
            assert!(budget.check_admission(
                resident + lane_wired, resident + lane_peak, lane_peak, host - resident,
            ).is_ok());

            let old_lane = base + tokens * slope * 2;
            assert!(matches!(
                budget.check_admission(resident + old_lane, resident + old_lane, old_lane, host - resident),
                Err(AdmissionDeny::DeviceWiredExceeded { .. }),
            ));
        }
    }

    #[test]
    fn qwen_dense_lane_memory_validates_dtype_and_checkpoint_geometry() {
        let mut raw = qwen_dense_config();
        let estimate = |raw: &Value| qwen_dense_lane_memory_with_tail_policy(raw, true, false);
        let dense = Some((528_941_056, 69_632));
        assert_eq!(estimate(&raw), dense);
        raw["torch_dtype"] = "bfloat16".into();
        assert_eq!(estimate(&raw), dense);
        raw["text_config"]["dtype"] = Value::Null;
        assert_eq!(estimate(&raw), dense);
        raw["dtype"] = "float32".into();
        assert_eq!(estimate(&raw), None);
        raw["text_config"]["torch_dtype"] = "bfloat16".into();
        assert_eq!(estimate(&raw), dense);
        raw["text_config"]["dtype"] = "float32".into();
        assert_eq!(estimate(&raw), None);

        let small_layers = ["linear_attention", "linear_attention", "linear_attention", "full_attention"].repeat(8);
        raw["text_config"] = serde_json::json!({
            "model_type": "qwen3_5_text", "dtype": "bfloat16", "num_hidden_layers": 32,
            "layer_types": small_layers,
            "num_key_value_heads": 2, "head_dim": 128,
            "linear_num_key_heads": 8, "linear_num_value_heads": 16,
            "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 3
        });
        assert_eq!(estimate(&raw), Some((86_573_056, 9_216)));
        for (key, invalid) in [
            ("layer_types", serde_json::json!(["full_attention", "linear_attention"])),
            ("layer_types", serde_json::json!(vec!["other"; 32])),
            ("layer_types", serde_json::json!(vec!["full_attention"; 32])),
            ("num_hidden_layers", Value::Null),
            ("head_dim", serde_json::json!(0)),
            ("linear_conv_kernel_dim", serde_json::json!(0)),
            ("linear_value_head_dim", serde_json::json!(u64::MAX)),
        ] {
            let mut invalid_raw = raw.clone();
            invalid_raw["text_config"][key] = invalid;
            assert_eq!(estimate(&invalid_raw), None, "{key}");
        }
    }

    #[test]
    fn text_lane_memory_covers_qwen4_flash_next_and_glm53_geometry() {
        use QsaF32MirrorMode::{CappedShortPrefix, Disabled, Linear};

        let qwen4_layers: Vec<_> = (1..=40).map(|index| {
            if index % 4 == 0 { "full_attention" } else { "linear_attention" }
        }).collect();
        let qwen4 = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text", "dtype": "bfloat16",
                "num_hidden_layers": 40, "layer_types": qwen4_layers,
                "num_key_value_heads": 2, "head_dim": 256,
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4
            }
        });
        let qwen4_plain = text_lane_memory_with_policy(&qwen4, false, false, Linear, false).unwrap();
        let qwen4_mtp = text_lane_memory_with_policy(&qwen4, true, false, Linear, false).unwrap();
        assert_eq!(qwen4_plain.1, 22_400);
        assert_eq!(qwen4_mtp.1, 24_640);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&qwen4, Linear, false, true, true), 2_240);
        // Disabling the FP32 index mirror recovers exact BF16-only index bytes (21,120 / 23,232).
        assert_eq!(text_lane_memory_with_policy(&qwen4, false, false, Disabled, false).unwrap().1, 21_120);
        assert_eq!(text_lane_memory_with_policy(&qwen4, true, false, Disabled, false).unwrap().1, 23_232);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&qwen4, Disabled, false, true, true), 2_112);
        // 1M tokens with conservative FP32 mirror stays around 24.06 GiB instead of 256 GiB.
        assert_eq!(qwen4_mtp.1 * 1_048_576, 25_836_912_640);
        let qwen4_linear = 30u64 * (32 * 128 * 128 * 4 + 3 * ((16 * 128 * 2 + 32 * 128) * 2));
        assert_eq!(qwen4_plain.0, qwen4_linear * 2 + (64 << 20));
        assert_eq!(qwen4_mtp.0, qwen4_linear * 3 + (64 << 20));
        for (with_mtp, base, per_token, mirror_layers) in [
            (false, qwen4_plain.0, 21_120, 10),
            (true, qwen4_mtp.0, 23_232, 11),
        ] {
            assert_eq!(
                text_lane_memory_with_policy(&qwen4, with_mtp, false, CappedShortPrefix, false),
                Some((base + mirror_layers * 512 * 128 * 4, per_token)),
            );
        }
        assert_eq!(
            text_lane_growth_peak_per_token_with_policy(&qwen4, CappedShortPrefix, false, true, true),
            2_112,
        );

        let flash_layers: Vec<_> = (1..=48).map(|index| {
            if index % 4 == 0 { "full_attention" } else { "linear_attention" }
        }).collect();
        let flash = serde_json::json!({
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text", "dtype": "bfloat16",
                "num_hidden_layers": 48, "layer_types": flash_layers,
                "num_key_value_heads": 2, "head_dim": 256,
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4
            }
        });
        assert_eq!(text_lane_memory_with_policy(&flash, false, false, Linear, false).unwrap().1, 26_880);
        assert_eq!(text_lane_memory_with_policy(&flash, true, false, Linear, false).unwrap().1, 29_120);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&flash, Linear, false, true, true), 2_240);
        assert_eq!(text_lane_memory_with_policy(&flash, false, false, Disabled, false).unwrap().1, 25_344);
        assert_eq!(text_lane_memory_with_policy(&flash, true, false, Disabled, false).unwrap().1, 27_456);
        for (with_mtp, per_token, mirror_layers) in [(false, 25_344, 12), (true, 27_456, 13)] {
            let (base, _) = text_lane_memory_with_policy(&flash, with_mtp, false, Disabled, false).unwrap();
            assert_eq!(
                text_lane_memory_with_policy(&flash, with_mtp, false, CappedShortPrefix, false),
                Some((base + mirror_layers * 512 * 128 * 4, per_token)),
            );
        }

        let glm = glm53_config();
        let glm_plain = text_lane_memory_with_policy(&glm, false, false, Disabled, false).unwrap();
        let glm_mtp = text_lane_memory_with_policy(&glm, true, false, Disabled, false).unwrap();
        assert_eq!(glm_plain.1, 11_968);
        assert_eq!(glm_mtp.1, 13_056);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&glm, Disabled, false, true, true), 1_088);
        // FP32 index bank promotion adds 64 B/tok/layer.
        assert_eq!(text_lane_memory_with_policy(&glm, true, false, Disabled, true).unwrap().1, 13_056 + 12 * 64);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&glm, Disabled, true, true, true), 1_088 + 64);
        let glm_linear = 34u64 * (64 * 128 * 128 * 4 + 64 * 128 * 3 * 6);
        assert_eq!(glm_plain.0, glm_linear * 2 + (64 << 20));
        assert_eq!(glm_mtp.0, glm_linear * 3 + (64 << 20));

        // Unknown architecture or non-BF16 dtype returns None so callers fall back safely.
        assert_eq!(text_lane_memory_with_policy(&serde_json::json!({"model_type": "unknown"}), true, false, Disabled, false), None);
        assert_eq!(text_lane_growth_peak_per_token_with_policy(&serde_json::json!({"model_type": "unknown"}), Disabled, false, true, true), 0);
        let mut bad_dtype = qwen4.clone();
        bad_dtype["text_config"]["dtype"] = "float32".into();
        assert_eq!(text_lane_memory_with_policy(&bad_dtype, true, false, Disabled, false), None);
    }

    #[test]
    fn qwen4_ple_streaming_and_lane_budget_fit_64g_1m_and_32g_128k() {
        let total = 30 * GIB;
        let ple = 12 * GIB;
        let backbone = total - ple;
        // 32 GiB host: startup wired admission streams PLE to 18 GiB + 256 MiB hot cache.
        let limits_32g = [24 * GIB, 26 * GIB, 1, 0];
        let plan_32g = plan_text_wired(&[], limits_32g, 32 * GIB, total, ple, 1).unwrap();
        let (wired_32g, floor_32g) = plan_32g.selected();
        assert_eq!(floor_32g, backbone);
        assert_eq!(
            resident_after_streaming(total, ple, crate::engram_stream::StreamMode::Auto, 1, Some(limits_32g), wired_32g),
            backbone,
        );
        let ple_cache_32g = ple_cache_limit_bytes(32 * GIB, wired_32g, backbone) as u64;
        assert_eq!(ple_cache_32g, 256 << 20);
        // 64 GiB host: PLE cache stays 256 MiB (saves 11.75 GiB when streamed for 1M context).
        let limits_64g = [48 * GIB, 46 * GIB, 1, 0];
        let plan_64g = plan_text_wired(&[], limits_64g, 64 * GIB, total, ple, 1).unwrap();
        let (wired_64g, _) = plan_64g.selected();
        let ple_cache_64g = ple_cache_limit_bytes(64 * GIB, wired_64g, backbone) as u64;
        assert_eq!(ple_cache_64g, 256 << 20);
        assert!(backbone + ple_cache_64g + 24_640 * 1_048_576 + (260 << 20) <= 48 * GIB);

        // Preflight pressure [48G, 39G] streams 30G (12G PLE) -> 18G; even if host pressure
        // recovers to [48G, 46G] before load, propagating StreamMode::Always keeps it at 18G.
        let pressured_64g = [48 * GIB, 39 * GIB, 1, 0];
        let plan_pressured = plan_text_wired(&[], pressured_64g, 64 * GIB, total, ple, 1).unwrap();
        let (wired_pressured, _) = plan_pressured.selected();
        let preflight_pressured = startup_resident_weight_bytes(
            total, ple, 1, Some(pressured_64g), wired_pressured,
        );
        assert_eq!(preflight_pressured, backbone);
        let recovered_64g = [48 * GIB, 46 * GIB, 1, 0];
        assert_eq!(
            resident_after_streaming(
                total, ple, crate::engram_stream::StreamMode::Auto, 1, Some(recovered_64g), wired_pressured,
            ),
            total,
        );
        assert_eq!(
            resident_after_streaming(
                total, ple, crate::engram_stream::StreamMode::Always, 1, Some(recovered_64g), wired_pressured,
            ),
            backbone,
        );
    }

    #[test]
    fn load_policy_sizes_repacked_external_gguf_mtp() {
        use crate::{gguf, quant_convert::Target};

        let fixture = gguf::mtp_tests::Fixture::new();
        let merged = gguf::Checkpoint::open_with_mtp(&fixture.main, &fixture.head).unwrap();
        let checkpoint = Checkpoint::from_gguf(&merged);
        let policy = resolve(
            &LoadPolicyInput {
                entry: Entry::Batch { streams: 1 },
                mtp: true,
                ..LoadPolicyInput::serve()
            },
            &checkpoint,
            &EnvKnobs::default(),
        );
        assert_eq!(policy.load, ModelLoad::Mtp);
        let planned = |load, gguf| {
            planned_resident_weight_bytes_with_gguf(
                &fixture.main,
                load,
                Target::Auto,
                1,
                None,
                0,
                0,
                gguf,
            )
            .unwrap()
        };
        let trunk = planned(ModelLoad::Plain, None);
        assert_eq!(planned(ModelLoad::Plain, Some(&merged)), trunk);
        let total = planned(policy.load, Some(&merged));
        assert_eq!(total, merged.resident_bytes_for(true).unwrap());
        assert!(total > trunk);
    }

    #[test]
    fn bailing_wired_cap_clamps_available_headroom() {
        let gib = 1 << 30;
        let limits = [64 * gib, 48 * gib, 1, 0];
        let floor = 16 * gib;
        assert_eq!(bailing_wired_bytes(floor, limits, Some(64 * gib)), Some(40 * gib));
        assert_eq!(bailing_wired_bytes(floor, limits, Some(48 * gib)), Some(40 * gib));
        assert_eq!(bailing_wired_bytes(floor, limits, Some(24 * gib)), Some(24 * gib));
        assert_eq!(bailing_wired_bytes(floor, limits, Some(12 * gib)), None);
    }

    #[test]
    fn bailing_wired_admission_distinguishes_rejection_causes() {
        let gib = 1 << 30;
        let placement = |floor: u64, load_peak: u64| BailingPlacement {
            floor, host_bytes: load_peak.max(floor), streamed: false,
        };
        for (floor, load_peak, requested, limits, host, expected) in [
            (
                8 * gib,
                8 * gib,
                None,
                None,
                Some(64 * gib),
                "live Metal and VM wired limits are unavailable",
            ),
            (
                16 * gib,
                16 * gib,
                Some(12 * gib),
                Some([64 * gib, 48 * gib, 1, 0]),
                Some(64 * gib),
                "exceeds requested cap",
            ),
            (
                64 * gib,
                64 * gib,
                None,
                Some([64 * gib, 64 * gib, 1, 0]),
                Some(96 * gib),
                "reaches or exceeds static cap",
            ),
            (
                40 * gib,
                60 * gib,
                None,
                Some([64 * gib, 48 * gib, 1, 0]),
                Some(64 * gib),
                "including reserve exceeds host memory",
            ),
            (
                16 * gib,
                16 * gib,
                None,
                Some([64 * gib, 20 * gib, 1, 0]),
                Some(64 * gib),
                "reclaimable 20.00 GiB below required 24.00 GiB",
            ),
            (
                16 * gib,
                16 * gib,
                None,
                Some([64 * gib, 48 * gib, 2, 0]),
                Some(64 * gib),
                "memory pressure 2 blocks wired admission",
            ),
        ] {
            let err = wait_for_bailing_placement(
                [placement(floor, load_peak)].into_iter(), requested, limits, host, 1, || limits,
            )
                .expect_err("expected Bailing wired admission rejection");
            assert!(err.is_wired_admission(), "{err}");
            let message = err.to_string();
            assert!(
                message.contains(expected),
                "expected `{expected}` in `{message}`",
            );
            if expected.starts_with("memory pressure") {
                assert!(!message.contains("below required"), "unexpected `{message}`");
            }
        }
        let tightened = wait_for_bailing_placement(
            [placement(16 * gib, 16 * gib)].into_iter(),
            None,
            Some([64 * gib, 20 * gib, 1, 0]),
            Some(64 * gib),
            1,
            || Some([64 * gib, 48 * gib, 1, 16 * gib]),
        )
        .expect_err("expected rejection after static cap tightened during wait");
        assert!(tightened.is_wired_admission(), "{tightened}");
        assert!(
            tightened.to_string().contains("reaches or exceeds static cap 16.00 GiB"),
            "unexpected `{tightened}`",
        );
        let admitted = wait_for_bailing_placement(
            [placement(16 * gib, 16 * gib)].into_iter(),
            Some(48 * gib),
            Some([64 * gib, 48 * gib, 1, 0]),
            Some(64 * gib),
            1,
            || None,
        )
        .unwrap();
        assert_eq!(admitted, (40 * gib, false));
    }

    #[test]
    fn bailing_wait_replans_placement_on_each_host_sample() {
        let gib = 1_u64 << 30;
        let rec = 32 * gib;
        let reserve = scaled_host_reserve(rec);
        let resident = BailingPlacement {
            floor: 5 * gib, host_bytes: 6 * gib, streamed: false,
        };
        let streamed = BailingPlacement {
            floor: 3 * gib, host_bytes: 4 * gib, streamed: true,
        };
        for (available, expected) in [(4 * gib, true), (6 * gib, false)] {
            let plan = wait_for_bailing_placement(
                [resident, streamed].into_iter(), None, Some([rec, reserve, 2, 0]),
                Some(32 * gib), 1, || Some([rec, reserve + available, 1, 0]),
            ).unwrap();
            assert_eq!(plan, (available, expected));
        }
    }

    const GLM: Checkpoint = Checkpoint { glm: true, flash_next: false, qwen4_moe: false, glm_nextn: true, deepseek41: false, deepseek41_trellis: false, bailing: false, inkling2: false, ernie55: false, nemochonk: false, nemochonk_flash_422b: false, max_position_embeddings: None };
    const GLM_NO_NEXTN: Checkpoint = Checkpoint { glm: true, flash_next: false, qwen4_moe: false, glm_nextn: false, deepseek41: false, deepseek41_trellis: false, bailing: false, inkling2: false, ernie55: false, nemochonk: false, nemochonk_flash_422b: false, max_position_embeddings: None };
    const FLASH: Checkpoint = Checkpoint { glm: false, flash_next: true, qwen4_moe: false, glm_nextn: false, deepseek41: false, deepseek41_trellis: false, bailing: false, inkling2: false, ernie55: false, nemochonk: false, nemochonk_flash_422b: false, max_position_embeddings: None };
    const DENSE: Checkpoint = Checkpoint { glm: false, flash_next: false, qwen4_moe: false, glm_nextn: false, deepseek41: false, deepseek41_trellis: false, bailing: false, inkling2: false, ernie55: false, nemochonk: false, nemochonk_flash_422b: false, max_position_embeddings: None };

    fn input(entry: Entry) -> LoadPolicyInput {
        LoadPolicyInput {
            entry,
            precision: PrecisionMode::Auto,
            mtp: false,
            no_mtp: false,
            comparison: false,
        }
    }

    fn os(value: &str) -> Option<OsString> {
        Some(value.into())
    }

    #[test]
    fn fast_mode_inherits_certified_auto_defaults_while_exact_disables_them() {
        let env = EnvKnobs::default();
        for (entry, checkpoint) in [
            (Entry::Batch { streams: 4 }, GLM),
            (Entry::Batch { streams: 4 }, FLASH),
            (Entry::Batch { streams: 4 }, DENSE),
            (Entry::Prompt, GLM),
            (Entry::Serve, GLM),
        ] {
            let mut auto_in = input(entry);
            auto_in.precision = PrecisionMode::Auto;
            let mut fast_in = input(entry);
            fast_in.precision = PrecisionMode::Fast;
            let mut exact_in = input(entry);
            exact_in.precision = PrecisionMode::Exact;

            let auto_pol = resolve(&auto_in, &checkpoint, &env);
            let fast_pol = resolve(&fast_in, &checkpoint, &env);
            let exact_pol = resolve(&exact_in, &checkpoint, &env);

            assert_eq!(fast_pol, auto_pol, "fast must match auto defaults for {entry:?} / {checkpoint:?}");
            assert!(!exact_pol.auto_mtp, "exact must not enable auto_mtp for {entry:?}");
            assert!(!exact_pol.flash_mtp, "exact must not enable flash_mtp for {entry:?}");
        }
        // Spot-check that GLM batch turns on certified MTP defaults under Auto and Fast.
        let mut glm_fast = input(Entry::Batch { streams: 4 });
        glm_fast.precision = PrecisionMode::Fast;
        let pol = resolve(&glm_fast, &GLM, &env);
        assert!(pol.auto_mtp && pol.glm_mtp);
    }

    #[test]
    fn checkpoint_probe_reads_model_type_and_nextn_index() {
        let dir = std::env::temp_dir().join(format!("vf-load-policy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(Checkpoint::probe(&dir), Checkpoint::default());
        std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        assert_eq!(Checkpoint::probe(&dir), GLM_NO_NEXTN);
        for name in ["model.layers.45.eh_proj.weight", "model.language_model.layers.45.eh_proj.weight",
                     "language_model.model.layers.45.eh_proj.weight", "language_model.mtp.0.eh_proj.weight",
                     "mtp.0.eh_proj.weight"] {
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                format!(r#"{{"weight_map":{{"{name}":"a.safetensors"}}}}"#),
            )
            .unwrap();
            assert_eq!(Checkpoint::probe(&dir), GLM, "{name}");
        }
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"language_model.mtp.0.block.mlp.gate.weight":"a.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(Checkpoint::probe(&dir), GLM_NO_NEXTN);
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
        assert_eq!(Checkpoint::probe(&dir), FLASH);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batch_defaults_keep_flags_and_env_precedence() {
        let env = EnvKnobs::default();
        let quad = input(Entry::Batch { streams: 4 });
        // GLM auto: NextN MTP for one to four streams.
        let glm = resolve(&quad, &GLM, &env);
        assert!(glm.auto_mtp && glm.glm_mtp);
        assert_eq!(glm.load, ModelLoad::Mtp);
        assert_eq!(glm.wired_candidates_gib, Some(GLM_NEXTN_WIRED_GIB));
        assert_eq!(glm.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let single = resolve(&input(Entry::Batch { streams: 1 }), &GLM, &env);
        assert!(single.glm_mtp);
        // No NextN head: uses the smaller wired list.
        let plain = resolve(&quad, &GLM_NO_NEXTN, &env);
        assert!(!plain.glm_mtp);
        assert_eq!(plain.load, ModelLoad::AutoMtp { dense: true, flash: true });
        assert_eq!(plain.wired_candidates_gib, Some(GLM_WIRED_GIB));
        // Exact precision, a comparison harness or a candidate plan turn the defaults off;
        // the wired budget stays.
        for (precision, comparison, candidate_plan) in
            [(PrecisionMode::Exact, false, false), (PrecisionMode::Auto, true, false), (PrecisionMode::Auto, false, true)]
        {
            let env = EnvKnobs { candidate_plan, ..EnvKnobs::default() };
            let off = resolve(&LoadPolicyInput { precision, comparison, ..quad }, &GLM, &env);
            assert!(!off.auto_mtp && !off.glm_mtp && !off.flash_mtp);
            assert_eq!(off.load, ModelLoad::Plain);
            assert_eq!(off.wired_candidates_gib, Some(GLM_WIRED_GIB));
        }
        // Explicit flags still apply under exact.
        let explicit = resolve(
            &LoadPolicyInput { precision: PrecisionMode::Exact, mtp: true, ..quad },
            &GLM,
            &env,
        );
        assert_eq!(explicit.load, ModelLoad::Mtp);
        assert_eq!(explicit.wired_candidates_gib, Some(GLM_NEXTN_WIRED_GIB));
        // Environment switches win over defaults.
        let env_off = EnvKnobs { glm_mtp: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &GLM, &env_off).load, ModelLoad::AutoMtp { dense: true, flash: true });
        let mtp_off = EnvKnobs { mtp: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &GLM, &mtp_off).load, ModelLoad::Plain);
        let forced = EnvKnobs { glm_mtp: os("1"), ..EnvKnobs::default() };
        assert_eq!(resolve(&quad, &DENSE, &forced).load, ModelLoad::Mtp);
    }

    #[test]
    fn batch_flash_and_dense_load_their_heads_opportunistically() {
        let env = EnvKnobs::default();
        for streams in [1, 2, 4] {
            let flash = resolve(&input(Entry::Batch { streams }), &FLASH, &env);
            assert_eq!(flash.load, ModelLoad::AutoMtp { dense: true, flash: true });
            assert_eq!(flash.wired_candidates_gib, Some(FLASH_NEXT_WIRED_GIB));
            assert_eq!(flash.cache_limit_bytes, Some(TEXT_CACHE_LIMIT_BYTES));
        }
        let flash_off = EnvKnobs { flash_mtp: os("0"), ..EnvKnobs::default() };
        assert_eq!(
            resolve(&input(Entry::Batch { streams: 2 }), &FLASH, &flash_off).load,
            ModelLoad::AutoMtp { dense: true, flash: false },
        );
        let exact = LoadPolicyInput { precision: PrecisionMode::Exact, ..input(Entry::Batch { streams: 2 }) };
        let flash_on = EnvKnobs { flash_mtp: os("1"), ..EnvKnobs::default() };
        assert_eq!(resolve(&exact, &FLASH, &flash_on).load, ModelLoad::AutoMtp { dense: false, flash: true });
        let dense = resolve(&input(Entry::Batch { streams: 4 }), &DENSE, &env);
        assert!(dense.wired_candidates_gib.is_none());
        assert_eq!(resolve(&LoadPolicyInput { mtp: true, ..exact }, &DENSE, &env).load, ModelLoad::Mtp);
    }

    #[test]
    fn prompt_defaults_apply_under_auto_and_fast() {
        let env = EnvKnobs::default();
        let auto = resolve(&input(Entry::Prompt), &GLM, &env);
        assert_eq!(auto.load, ModelLoad::Plain);
        assert_eq!(auto.wired_candidates_gib, Some(GLM_WIRED_GIB));
        assert_eq!(auto.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let draft = resolve(&LoadPolicyInput { mtp: true, ..input(Entry::Prompt) }, &GLM, &env);
        assert_eq!(draft.load, ModelLoad::Mtp);
        assert_eq!(draft.wired_candidates_gib, Some(GLM_NEXTN_WIRED_GIB));
        let exact = resolve(&LoadPolicyInput { precision: PrecisionMode::Exact, ..input(Entry::Prompt) }, &GLM, &env);
        assert_eq!(exact.load, ModelLoad::Plain);
        assert!(exact.wired_candidates_gib.is_none());
        assert_eq!(exact.cache_limit_bytes, None);
        // Flash also caps the MLX cache for prompt runs.
        let flash = resolve(&input(Entry::Prompt), &FLASH, &env);
        assert_eq!(flash.load, ModelLoad::Plain);
        assert_eq!(flash.cache_limit_bytes, Some(TEXT_CACHE_LIMIT_BYTES));
        assert_eq!(flash.wired_candidates_gib, Some(FLASH_NEXT_WIRED_GIB));
        let exact_flash = resolve(&LoadPolicyInput { precision: PrecisionMode::Exact, ..input(Entry::Prompt) }, &FLASH, &env);
        assert_eq!(exact_flash.wired_candidates_gib, Some(FLASH_NEXT_WIRED_GIB));
        let mtp = resolve(&LoadPolicyInput { mtp: true, ..input(Entry::Prompt) }, &DENSE, &env);
        assert_eq!(mtp.load, ModelLoad::Mtp);
    }

    #[test]
    fn qwen4_moe_probe_selects_dynamic_wired_for_safetensors_and_gguf() {
        let fixture = crate::gguf::mtp_tests::Fixture::new();
        std::fs::write(fixture.dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
        for (path, candidates) in [
            (fixture.dir.clone(), Some(&[][..])),
            (fixture.write_wired_probe(2048), Some(&[][..])),
            (fixture.write_wired_probe(2560), Some(FLASH_NEXT_WIRED_GIB)),
        ] {
            let checkpoint = Checkpoint::probe(&path);
            for entry in [Entry::Prompt, Entry::Batch { streams: 4 }, Entry::Serve] {
                let policy = resolve(&input(entry), &checkpoint, &EnvKnobs::default());
                assert_eq!(policy.wired_candidates_gib, candidates, "{path:?} {entry:?}");
            }
        }
    }

    #[test]
    fn serve_defaults_follow_the_checkpoint() {
        let env = EnvKnobs::default();
        let glm = resolve(&LoadPolicyInput::serve(), &GLM, &env);
        assert_eq!(glm.load, ModelLoad::Mtp);
        assert_eq!(glm.wired_candidates_gib, Some(GLM_NEXTN_WIRED_GIB));
        assert_eq!(glm.cache_limit_bytes, Some(GLM_CACHE_LIMIT_BYTES));
        let no_head = resolve(&LoadPolicyInput::serve(), &GLM_NO_NEXTN, &env);
        assert_eq!(no_head.load, ModelLoad::Plain);
        let off = EnvKnobs { glm_mtp: os("0"), ..EnvKnobs::default() };
        assert_eq!(resolve(&LoadPolicyInput::serve(), &GLM, &off).load, ModelLoad::Plain);
        let flash = resolve(&LoadPolicyInput::serve(), &FLASH, &env);
        assert_eq!(flash.load, ModelLoad::Mtp);
        assert_eq!(flash.cache_limit_bytes, Some(TEXT_CACHE_LIMIT_BYTES));
        assert_eq!(flash.wired_candidates_gib, Some(FLASH_NEXT_WIRED_GIB));
        let dense = resolve(&LoadPolicyInput::serve(), &DENSE, &env);
        assert_eq!(dense.load, ModelLoad::Mtp);
        assert!(dense.wired_candidates_gib.is_none());
        assert_eq!(resolve_serve_cache_limit(&GLM, None, &glm), Some(GLM_CACHE_LIMIT_BYTES));
        assert_eq!(resolve_serve_cache_limit(&GLM, Some(8 * GIB), &glm), Some(GLM_MAX_CACHE_LIMIT_BYTES));
        assert_eq!(resolve_serve_cache_limit(&GLM, Some(1 * GIB), &glm), Some(1 * GIB));
        assert_eq!(resolve_serve_cache_limit(&DENSE, Some(8 * GIB), &dense), Some(8 * GIB));
    }

    #[test]
    fn loaders_degrade_to_plain() {
        assert_eq!(ModelLoad::Mtp.degrade(), Some(ModelLoad::Plain));
        assert_eq!(ModelLoad::Plain.degrade(), None);
    }

    #[test]
    fn wired_selection_takes_the_best_admitted_candidate() {
        let raised = 240_000 << 20;
        let roomy = [raised, 230 * GIB, 1, raised];
        assert_eq!(select_wired_bytes(GLM_NEXTN_WIRED_GIB, roomy, 150 * GIB), Some(192 * GIB));
        // 200 GiB reclaimable admits 184 GiB only (budget plus the 16 GiB reserve).
        assert_eq!(select_wired_bytes(GLM_NEXTN_WIRED_GIB, [raised, 200 * GIB, 1, raised], 150 * GIB), Some(184 * GIB));
        // Stock Metal limit, pressure or a checkpoint larger than every budget: none.
        assert_eq!(select_wired_bytes(GLM_WIRED_GIB, [184 * GIB, 230 * GIB, 1, 0], 150 * GIB), None);
        assert_eq!(select_wired_bytes(GLM_WIRED_GIB, [raised, 230 * GIB, 2, raised], 150 * GIB), None);
        assert_eq!(select_wired_bytes(GLM_WIRED_GIB, roomy, 190 * GIB), None);
        assert!(wired_admits(192 * GIB, [raised, 192 * GIB + HOST_RESERVE_BYTES, 1, raised]));
    }

    #[test]
    fn deepseek41_resident_engram_scales_require_permission_and_host_headroom() {
        let fp8 = EngramFormat::Fp8;
        let affine = EngramFormat::Affine { bits: 4, group_size: 32 };
        let needed = 48 * GIB;
        for (format, mode, host, limits, expected) in [
            (fp8, None, 64, [56 * GIB, 52 * GIB, 1, 0], false),
            (fp8, Some("1"), 64, [56 * GIB, 52 * GIB, 1, 0], true),
            (fp8, Some("0"), 256, [192 * GIB, 128 * GIB, 1, 0], false),
            (fp8, Some("1"), 256, [192 * GIB, 128 * GIB, 0, 0], false),
            (fp8, Some("1"), 256, [192 * GIB, 128 * GIB, 2, 0], false),
            (fp8, Some("1"), 256, [192 * GIB, 128 * GIB, 4, 0], false),
            (fp8, None, 256, [192 * GIB, 128 * GIB, 0, 0], false),
            (fp8, None, 256, [192 * GIB, 128 * GIB, 2, 0], false),
            (fp8, Some("auto"), 256, [192 * GIB, 128 * GIB, 2, 0], false),
            (fp8, Some("1"), 32, [56 * GIB, 52 * GIB, 1, 0], false),
            (fp8, None, 256, [192 * GIB, needed - 1, 1, 0], false),
            (fp8, None, 256, [needed - 1, 128 * GIB, 1, 0], false),
            (fp8, None, 256, [192 * GIB, 128 * GIB, 1, needed - 1], false),
            (fp8, Some("1"), 256, [needed - 1, 128 * GIB, 1, 0], true),
            (fp8, None, 256, [needed, needed, 1, 0], true),
            (fp8, Some("auto"), 256, [needed + GIB, needed + GIB, 1, 0], true),
            (affine, Some("1"), 256, [192 * GIB, 128 * GIB, 1, 0], false),
        ] {
            assert_eq!(
                deepseek41_engram_scales_fit(format, mode.map(OsStr::new), host * GIB, limits, needed),
                expected,
                "{format:?} with mode {mode:?}, host {host} GiB and limits {limits:?}",
            );
        }

        let prod_cfg = deepseek41_test_config(40);
        let scales = crate::deepseek41_engram::TABLE_ROWS.into_iter().sum::<u64>() * 8;
        let resident_weights = 204 * GIB + (62 * GIB / 10);
        let low_watermark = 20 * GIB;

        // 256 GiB host with large checkpoint + DSpark: auto rejects W=1 and W=4 under wired cap.
        let limits_256 = [240_000 << 20, 238 * GIB, 1, 0];
        let limits_256_high_reclaim = [240_000 << 20, 246 * GIB, 1, 0];
        let limits_512 = [400 * GIB, 460 * GIB, 1, 0];
        for (streams, chunk_rows) in [(1, 4096), (4, 1024)] {
            let lane = deepseek41_lane_memory_with_chunk(
                &prod_cfg,
                true,
                true,
                streams,
                Some(chunk_rows),
                fp8,
            );
            let wired_floor = resident_weights + lane.batch_base_bytes(streams);
            let prefill_lanes = streams.min(crate::scheduler::MAX_PREFILL_LANES) as u64;
            let forward_workspace = lane
                .forward_workspace_peak_bytes(u64::MAX)
                .saturating_mul(prefill_lanes);
            let cache_256 = deepseek41_default_engram_cache_bytes(resident_weights, limits_256[0]);
            let reserve_256 = scaled_host_reserve(limits_256[0]).max(low_watermark);
            let needed_256 = deepseek41_resident_engram_scales_needed(
                wired_floor,
                lane,
                streams,
                cache_256,
                deepseek41_prefill_cache_limit_for_host(256 * GIB),
                scales,
                limits_256[0],
                low_watermark,
            );
            assert_eq!(
                needed_256,
                wired_floor
                    + DEEPSEEK41_PREFILL_CACHE_BYTES
                    + forward_workspace
                    + cache_256
                    + scales
                    + reserve_256,
            );
            assert!(needed_256 > static_wired_cap(limits_256));
            assert!(!deepseek41_engram_scales_fit(fp8, None, 256 * GIB, limits_256, needed_256));
            assert!(!deepseek41_engram_scales_fit(fp8, Some(OsStr::new("auto")), 256 * GIB, limits_256, needed_256));
            assert!(!deepseek41_engram_scales_fit(fp8, None, 256 * GIB, limits_256_high_reclaim, needed_256));
            assert!(!deepseek41_engram_scales_fit(fp8, Some(OsStr::new("0")), 256 * GIB, limits_256_high_reclaim, needed_256));
            assert!(deepseek41_engram_scales_fit(fp8, Some(OsStr::new("1")), 256 * GIB, limits_256_high_reclaim, needed_256));

            let cache_512 = deepseek41_default_engram_cache_bytes(resident_weights, limits_512[0]);
            let needed_512 = deepseek41_resident_engram_scales_needed(
                wired_floor,
                lane,
                streams,
                cache_512,
                deepseek41_prefill_cache_limit_for_host(512 * GIB),
                scales,
                limits_512[0],
                low_watermark,
            );
            assert!(deepseek41_engram_scales_fit(fp8, None, 512 * GIB, limits_512, needed_512));
            assert!(deepseek41_engram_scales_fit(fp8, Some(OsStr::new("auto")), 512 * GIB, limits_512, needed_512));
            assert!(!deepseek41_engram_scales_fit(fp8, Some(OsStr::new("0")), 512 * GIB, limits_512, needed_512));
            assert!(deepseek41_engram_scales_fit(fp8, Some(OsStr::new("1")), 512 * GIB, limits_512, needed_512));
        }
    }

    #[test]
    fn deepseek41_load_defaults_and_engram_headroom() {
        let checkpoint = Checkpoint { deepseek41: true, ..Checkpoint::default() };
        for entry in [Entry::Prompt, Entry::Batch { streams: 4 }, Entry::Serve] {
            let policy = resolve(&input(entry), &checkpoint, &EnvKnobs::default());
            assert_eq!(policy.cache_limit_bytes, Some(1536 << 20));
        }
        assert_eq!(deepseek41_default_engram_cache_bytes(200 * GIB, 240_000 << 20), GIB);
        assert_eq!(deepseek41_default_engram_cache_bytes(240 * GIB, 256 * GIB), GIB);
        assert_eq!(deepseek41_default_engram_cache_bytes(240 * GIB + 1, 256 * GIB), 256 << 20);
        assert_eq!(deepseek41_default_engram_cache_bytes(200 * GIB, 0), GIB);
        // Zero-swap DSpark admission: working_set - (trunk + mtp + 2 GiB) >= 16 GiB.
        assert!(deepseek41_dspark_admitted(195 * GIB, 8 * GIB, 240 * GIB));
        assert!(!deepseek41_dspark_admitted(195 * GIB, 8 * GIB, 218 * GIB));
        assert!(!deepseek41_dspark_admitted(195 * GIB, 0, 240 * GIB));
        assert!(deepseek41_dspark_admitted(16 << 20, 4 << 20, 10 * GIB));
    }

    #[test]
    fn deepseek41_dspark_batch_k_and_streams_policy() {
        if let Some(expected_k) = std::env::var("VF_TEST_EXPECT_DSPARK_BATCH_K").ok() {
            let expected_k: usize = expected_k.parse().unwrap();
            assert_eq!(deepseek41_dspark_batch_k(4, false), expected_k);
            assert!(deepseek41_dspark_supports_streams(1, false));
            assert_eq!(deepseek41_dspark_supports_streams(2, false), expected_k > 0);
            assert_eq!(deepseek41_dspark_supports_streams(4, false), expected_k > 0);
            return;
        }
        // Default without env override: batch_k = 0, supporting W = 1 only.
        if std::env::var_os("VESPERFORGE_DSV41_DSPARK_BATCH_K").is_none() {
            assert_eq!(deepseek41_dspark_batch_k(4, false), 0);
            assert!(deepseek41_dspark_supports_streams(1, false));
            assert!(!deepseek41_dspark_supports_streams(2, false));
            assert!(!deepseek41_dspark_supports_streams(4, false));
        }
        let exe = std::env::current_exe().unwrap();
        for (raw, expected) in [
            (None, "0"),
            (Some("0"), "0"),
            (Some("1"), "1"),
            (Some("3"), "3"),
            (Some("5"), "5"),
            (Some("9"), "5"),
            (Some("invalid"), "0"),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", "load_policy::tests::deepseek41_dspark_batch_k_and_streams_policy"])
                .env("VF_TEST_EXPECT_DSPARK_BATCH_K", expected);
            match raw {
                Some(v) => cmd.env("VESPERFORGE_DSV41_DSPARK_BATCH_K", v),
                None => cmd.env_remove("VESPERFORGE_DSV41_DSPARK_BATCH_K"),
            };
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "raw={raw:?} expected={expected}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    fn deepseek41_test_config(layers: usize) -> DeepSeek41Config {
        serde_json::from_value(serde_json::json!({
            "model_type": "deepseek_v4_1",
            "num_hidden_layers": layers,
            "vocab_size": if layers == 4 { 256 } else { 129280 },
            "max_position_embeddings": if layers == 4 { 2048 } else { 1048576 },
            "index_n_heads": if layers == 4 { 4 } else { 32 },
            "engram_vocab_size": if layers == 4 { 256 } else { 16_000_000 },
            "engram_compressed_vocab_size": if layers == 4 { 64 } else { 129280 },
            "engram_num_embeddings": [64, 64],
            "engram_layer_ids": if layers == 4 { serde_json::json!([0, 1]) } else { serde_json::json!([1, 14]) },
            "engram_head_dim": 256,
            "engram_n_heads": 8,
            "engram_max_ngram_size": 4,
            "engram_pad_token_id": 2,
            "compress_ratios": if layers == 4 { vec![0, 2, 1, 1] } else { vec![0; 40] },
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": if layers == 4 { 4.0 } else { 16.0 },
                "original_max_position_embeddings": if layers == 4 { 64 } else { 65536 },
                "beta_fast": 32,
                "beta_slow": 1
            }
        })).unwrap()
    }

    #[test]
    fn deepseek41_lane_memory_matches_execution_geometry() {
        let mini_cfg = deepseek41_test_config(4);
        let mini = deepseek41_lane_memory(&mini_cfg, false, 1);
        assert_eq!(mini.per_token, 105);
        assert_eq!(mini.forward_workspace_peak_bytes(1), 6_280);
        let prod_cfg = deepseek41_test_config(40);
        let fp8 = EngramFormat::Fp8;
        let prod = deepseek41_lane_memory_with_chunk(&prod_cfg, false, true, 1, Some(2048), fp8);
        assert_eq!(prod.per_token, 890);
        assert_eq!(prod.forward_workspace_peak_bytes(1), 579_584);
        assert_eq!(prod.forward_workspace_peak_bytes(1024), 1024 * 579_584);
        assert_eq!(prod.forward_workspace_peak_bytes(2048), 2048 * 579_584);
        assert_eq!(prod.forward_workspace_peak_bytes(4096), 2048 * 579_584);
        let cone = deepseek41_lane_memory_with_chunk(&prod_cfg, true, true, 1, Some(2048), fp8);
        assert_eq!(cone.base - prod.base, 193_242_816);
        assert_eq!(deepseek41_lane_memory(&mini_cfg, true, 4).base - mini.base, 146_784);
        for tokens in [17, 512, 1024, 2048, 2541, 2668, 8192] {
            assert_eq!(cone.forward_workspace_peak_bytes(tokens), tokens.min(2048) * 579_584);
            assert_eq!(cone.forward_workspace_peak_bytes(tokens), prod.forward_workspace_peak_bytes(tokens));
        }
        for (format, row_bytes) in [
            (fp8, 264),
            (EngramFormat::Affine { bits: 4, group_size: 32 }, 160),
            (EngramFormat::Affine { bits: 8, group_size: 32 }, 288),
            (EngramFormat::Affine { bits: 8, group_size: 64 }, 272),
        ] {
            let memory = deepseek41_lane_memory_with_chunk(&prod_cfg, true, true, 4, Some(2048), format);
            for tokens in [0, 1, 1024, 2048, 4096] {
                assert_eq!(
                    memory.cold_read_peak_bytes(tokens),
                    tokens.min(2048) * 24 * row_bytes * 4,
                    "{format:?}"
                );
            }
        }
        // Cover explicit 1024 / 2048 / 4096 chunk widths independent of host environment.
        for (override_chunk, expected_chunk, expected_cone_bytes) in [
            (Some(1024u64), 1024u64, 151_283_392u64),
            (Some(2048), 2048, 193_242_816),
            (Some(4096), 4096, 277_161_664),
        ] {
            let plain = deepseek41_lane_memory_with_chunk(&prod_cfg, false, true, 4, override_chunk, fp8);
            let with_cone = deepseek41_lane_memory_with_chunk(&prod_cfg, true, true, 4, override_chunk, fp8);
            assert_eq!(with_cone.base - plain.base, expected_cone_bytes);
            for tokens in [512, 1024, 2048, 4096, 8192] {
                assert_eq!(plain.forward_workspace_peak_bytes(tokens), tokens.min(expected_chunk) * 579_584);
                assert_eq!(with_cone.forward_workspace_peak_bytes(tokens), tokens.min(expected_chunk) * 579_584);
            }
            for streams in [1, 2, 3, 4, 8, 16, 32] {
                assert_eq!(with_cone.batch_base_bytes(streams),
                    streams as u64 * plain.base + streams.min(4) as u64 * expected_cone_bytes);
                assert_eq!(plain.batch_base_bytes(streams), streams as u64 * plain.base);
            }
        }
        assert_eq!(scaled_host_reserve(240 * GIB), HOST_RESERVE_BYTES);
        assert_eq!(scaled_host_reserve(64 * GIB), 8 * GIB);
        assert_eq!(scaled_host_reserve(48 * GIB), 8 * GIB);
        assert_eq!(scaled_host_reserve(8 * GIB), 2 * GIB);
        let no_copy = deepseek41_lane_memory_with_copy(&prod_cfg, false, false, 4);
        let with_copy = deepseek41_lane_memory_with_copy(&prod_cfg, false, true, 4);
        assert_eq!(no_copy.base, with_copy.base);
        assert_eq!(no_copy.copy_history_host_bytes(), 0);
        assert_eq!(with_copy.copy_history_host_bytes(), 4_194_304);
    }

    #[test]
    fn deepseek41_wide_step_surplus_covers_every_active_lane_count_once() {
        if std::env::var_os("VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS").is_some() {
            return;
        }
        let config = deepseek41_test_config(40);
        // Forward workspace and FP8 Engram bytes for one row.
        let row = 579_584 + 24 * 264 * 4;
        for (streams, surplus_rows) in [(1, 0), (2, 2048), (3, 3072), (4, 3072), (16, 3072), (32, 3072)] {
            let memory = deepseek41_lane_memory(&config, true, streams);
            let surplus = memory.wide_step_surplus_bytes();
            assert_eq!(surplus, surplus_rows * row, "streams {streams}");
            assert_eq!(memory.prefill_cone_bytes(1), 277_161_664, "streams {streams}");
            let lane = memory.forward_workspace_peak_bytes(u64::MAX) + memory.cold_read_peak_bytes(u64::MAX);
            let chunk = |lanes: usize| {
                let rows = crate::deepseek41_loader::deepseek41_prefill_chunk_for_streams;
                rows(lanes).max(rows(streams)) as u64
            };
            for active in 1..=streams.min(crate::scheduler::MAX_PREFILL_LANES) {
                let step = active as u64 * chunk(active) * row;
                let charged = active as u64 * lane + surplus;
                assert!(step <= charged, "streams {streams} active {active}: {step} above {charged}");
                assert_eq!(step == charged, active == 1, "streams {streams} active {active}");
            }
            assert_eq!(memory.step_workspace_bytes(streams), 4096 * 579_584, "streams {streams}");
        }
    }

    /// The peak cap covers the weights, the host cache and the step surplus. One byte less drops
    /// the draft weights, and the trunk then fits below the same cap.
    #[test]
    fn deepseek41_peak_cap_counts_the_step_surplus_before_it_keeps_dspark() {
        if std::env::var_os("VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS").is_some() {
            return;
        }
        let (fixture, _) = crate::text::deepseek41_fixture::Fixture::new();
        fixture.add_dspark(false);
        let inspect = || {
            let mut manifest = DeepSeek41Manifest::inspect(&fixture.0, true).unwrap();
            // The small checkpoint runs one chunk width. Take the widths of the 40-layer geometry.
            manifest.config.num_hidden_layers = 40;
            manifest
        };
        let row = 579_584 + 24 * 264 * 4;
        for (streams, surplus_rows) in [(1, 0), (2, 2048), (3, 3072), (4, 3072), (32, 3072)] {
            for vision in [0, 1 << 20] {
                let peak = |manifest: &DeepSeek41Manifest| {
                    manifest.device_projection_bytes(false, false, 0)
                        + vision + deepseek41_engram_cache_bytes(manifest) + surplus_rows * row
                };
                let needed = peak(&inspect());
                for (cap, keeps) in [(needed, true), (needed - 1, false)] {
                    let mut selected = inspect();
                    select_deepseek41_dspark_with_vision(&mut selected, vision, None, streams, Some(cap), None);
                    assert_eq!(selected.has_dspark_weights(), keeps, "streams {streams} vision {vision} cap {cap}");
                    assert!(peak(&selected) <= cap, "streams {streams} vision {vision} cap {cap}");
                }
            }
        }
    }

    #[test]
    fn deepseek41_prefill_policy_selects_chunk_and_memory_budget() {
        const ROWS: &str = "VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS";
        const EXPECTED: &str = "VF_TEST_DSV41_EXPECTED_PREFILL_ROWS";

        if let Ok(expected) = std::env::var(EXPECTED) {
            let expected = expected.parse::<u64>().unwrap();
            let config = deepseek41_test_config(40);
            let mini = deepseek41_test_config(4);
            for (streams, default_rows) in [
                (1, 4096), (2, 2048), (3, 1024), (4, 1024), (16, 1024), (32, 1024),
            ] {
                let rows = if expected == 0 { default_rows } else { expected };
                assert_eq!(
                    crate::deepseek41_loader::deepseek41_prefill_chunk_for_streams(streams) as u64,
                    rows,
                    "streams={streams}",
                );
                let actual = deepseek41_lane_memory(&config, true, streams);
                assert_eq!(actual.prefill_rows, rows);
                assert_eq!(actual.forward_workspace_peak_bytes(8192), rows * 579_584);
                assert_eq!(actual.chunk_rows, if expected == 0 { 4096 } else { expected });
                let narrow = deepseek41_lane_memory(&mini, true, streams);
                assert_eq!((narrow.prefill_rows, narrow.wide_step_surplus_bytes()), (256, 0));
                if expected == 0 && streams >= 3 {
                    let baseline = deepseek41_lane_memory_with_chunk(
                        &config, true, true, streams, Some(2048), EngramFormat::Fp8,
                    );
                    let cohort = streams.min(crate::scheduler::MAX_PREFILL_LANES) as u64;
                    // Every midpoint ring holds a 4096-row chunk, whatever the stream count.
                    assert_eq!(
                        actual.batch_base_bytes(streams) - baseline.batch_base_bytes(streams),
                        cohort * (277_161_664 - 193_242_816),
                    );
                    assert_eq!(
                        baseline.forward_workspace_peak_bytes(8192) - actual.forward_workspace_peak_bytes(8192),
                        1024 * 579_584,
                    );
                }
            }
            return;
        }

        // Isolate environment overrides from other tests running in parallel.
        for (rows, expected) in [
            (None, "0"),
            (Some("1024"), "1024"),
            (Some("2048"), "2048"),
            (Some("4096"), "4096"),
            (Some("512"), "0"),
            (Some(""), "0"),
            (Some(" 1024"), "0"),
        ] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args([
                "--exact",
                "load_policy::tests::deepseek41_prefill_policy_selects_chunk_and_memory_budget",
            ]).env(EXPECTED, expected);
            if let Some(rows) = rows {
                command.env(ROWS, rows);
            } else {
                command.env_remove(ROWS);
            }
            let output = command.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("running 1 test"),
                "rows={rows:?}: {stdout}{}",
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }

    #[test]
    fn ple_cache_default_leaves_room_outside_the_wired_pool_and_backbone() {
        for (host, wired, backbone, expected) in [
            (64, 38, 32, 256),
            (96, 72, 68, 1024),
            (128, 104, 82, 1024),
            (128, 105, 82, 256),
            (128, 95, 105, 256),
            (256, 188, 160, 1024),
        ] {
            assert_eq!(default_ple_cache_mib(host * GIB, wired * GIB, backbone * GIB), expected);
        }
    }

    #[test]
    fn flash_wired_ladder_streams_a_checkpoint_above_the_top_rung() {
        let limits = [224 * GIB, 232 * GIB, 1, 0];
        let host = 256 * GIB;
        let ceiling = planning_wired_ceiling(FLASH_NEXT_WIRED_GIB, limits, host);
        assert_eq!(ceiling, 188 * GIB);
        for (total, expected) in [(188, 188), (195, 165)] {
            let floor = resident_after_streaming(
                total * GIB, 30 * GIB, crate::engram_stream::StreamMode::Auto,
                1, Some(limits), ceiling,
            );
            assert_eq!(floor, expected * GIB);
            assert_eq!(plan_wired_bytes(FLASH_NEXT_WIRED_GIB, limits, host, floor), Some(188 * GIB));
        }
    }

    #[test]
    fn automatic_wired_admission_distinguishes_skips_from_insufficient_memory() {
        let host = 128 * GIB;
        let limits = [120 * GIB, 72 * GIB, 1, 0];
        let unused = || -> Result<_, TextError> {
            panic!("skipping wired admission must not read checkpoint weights");
        };
        let no_wait = || -> Option<[u64; 4]> { panic!("this wired plan must not wait") };
        assert!(wait_for_default_wired(None, Some(limits), host, 1, 0, unused, no_wait).unwrap().is_none());
        assert!(wait_for_default_wired(Some(FLASH_NEXT_WIRED_GIB), None, host, 1, 0, unused, no_wait).unwrap().is_none());

        let trunk = 82 * GIB + 7 * GIB / 100;
        let table = 29 * GIB;
        let weights = || Ok((trunk + table, table, crate::engram_stream::StreamMode::Auto));
        let err = wait_for_default_wired(Some(FLASH_NEXT_WIRED_GIB), Some(limits), host, 1, 0, weights, || Some(limits))
            .unwrap_err().to_string();
        assert!(err.contains("82.07 GiB"), "{err}");
        assert!(err.contains("62.00 GiB"), "{err}");

        let recovered = [120 * GIB, 103 * GIB, 1, 0];
        assert_eq!(
            wait_for_default_wired(Some(FLASH_NEXT_WIRED_GIB), Some(limits), host, 1, 0, weights, || Some(recovered))
                .unwrap().unwrap().selected(),
            (92 * GIB, trunk),
        );
    }

    #[test]
    fn automatic_wired_plan_recomputes_the_streamed_floor_and_never_grows() {
        let weights = || Ok((104 * GIB, 20 * GIB, crate::engram_stream::StreamMode::Auto));
        let roomy = [192 * GIB, 132 * GIB, 1, 0];
        let tight = [192 * GIB, 108 * GIB + 62 * GIB / 100, 1, 0];
        let no_wait = || panic!("both samples can immediately cover the selected rung");
        let candidates = &[104, 88];
        let initial = wait_for_default_wired(Some(candidates), Some(roomy), 128 * GIB, 1, 0, weights, no_wait)
            .unwrap().unwrap();
        assert_eq!(initial.selected(), (104 * GIB, 104 * GIB));
        assert_eq!(initial.reselect(tight).unwrap(), (88 * GIB, 84 * GIB));

        let tight = [tight[0], tight[1], tight[2], 100 * GIB];
        let smaller = wait_for_default_wired(Some(candidates), Some(tight), 128 * GIB, 1, 0, weights, no_wait)
            .unwrap().unwrap();
        assert_eq!(smaller.selected(), (88 * GIB, 84 * GIB));
        assert_eq!(smaller.reselect(roomy).unwrap(), smaller.selected());
    }

    #[test]
    fn qwen4_moe_wired_uses_dynamic_capacity_and_preserves_headroom() {
        let checkpoint = Checkpoint { qwen4_moe: true, ..DENSE };
        let no_wait = || panic!("the initial sample can admit the checkpoint");
        // The total includes the loaded native head. The optional external draft is a
        // separate reserve like a draft attached after loading the target.
        let weights = || Ok((89 * GIB, 21 * GIB, crate::engram_stream::StreamMode::Auto));
        for (entry, streams, host, limits, draft, expected_pool, expected_floor) in [
            (Entry::Prompt, 1, 128, [120 * GIB, 103 * GIB, 1, 120 * GIB], 3, 92, 71),
            (Entry::Batch { streams: 1 }, 1, 128, [120 * GIB, 119 * GIB, 1, 120 * GIB], 0, 104, 89),
            (Entry::Batch { streams: 4 }, 4, 128, [120 * GIB, 119 * GIB, 1, 120 * GIB], 0, 104, 68),
            (Entry::Serve, 1, 256, [224 * GIB, 232 * GIB, 1, 0], 0, 208, 89),
        ] {
            let policy = resolve(&input(entry), &checkpoint, &EnvKnobs::default());
            assert_eq!(policy.wired_candidates_gib, Some(&[][..]));
            let plan = wait_for_default_wired(
                policy.wired_candidates_gib, Some(limits), host * GIB, streams, draft * GIB, weights, no_wait,
            ).unwrap().unwrap();
            assert_eq!(plan.selected(), (expected_pool * GIB, expected_floor * GIB));
            assert_eq!(default_ple_cache_mib(host * GIB, plan.selected().0, 68 * GIB), 1024);
            assert!(wired_admits(plan.selected().0, limits));
            if host == 128 {
                let tight = [120 * GIB, 100 * GIB, 1, 120 * GIB];
                assert_eq!(plan.reselect(tight).unwrap(), (89 * GIB, (68 + draft) * GIB));
                assert_eq!(plan.reselect([120 * GIB, 127 * GIB, 1, 120 * GIB]).unwrap().0, plan.selected().0);
                assert!(plan.reselect([120 * GIB, 77 * GIB, 1, 120 * GIB]).is_err());
            }
        }
    }

    #[test]
    fn qwen4_moe_draft_reserve_survives_memory_recovery_at_both_samples() {
        use crate::{dflash2, engram_stream::StreamMode};
        let fixture = crate::gguf::mtp_tests::Fixture::new();
        let checkpoint = Checkpoint::probe(&fixture.write_wired_probe(2048));
        let policy = resolve(&input(Entry::Prompt), &checkpoint, &EnvKnobs::default());
        assert_eq!(policy.wired_candidates_gib, Some(&[][..]));
        let draft = dflash2::DFlash2Config::from_json(&dflash2::tests::qwen4_sample_config_json()).unwrap();
        let estimated = dflash2_wired_reserve(&draft, dflash2::DraftQuant::Q4, 1).unwrap();
        assert!(estimated > 0 && estimated <= 3 * GIB);

        let tight = [120 * GIB, 100 * GIB, 1, 120 * GIB];
        let improved = [120 * GIB, 104 * GIB, 1, 120 * GIB];
        let weights = || Ok((89 * GIB, 21 * GIB, StreamMode::Auto));
        for reserve in [estimated, 3 * GIB] {
            let plan = wait_for_default_wired(
                policy.wired_candidates_gib, Some(tight), 128 * GIB, 1, reserve, weights,
                || panic!("the initial sample can admit the streamed checkpoint"),
            ).unwrap().unwrap();
            assert_eq!(plan.selected(), (89 * GIB, 68 * GIB + reserve));
            // Recover at admission, or first recover while placing the loaded target.
            for admission_sample in [improved, tight] {
                let (pool, floor) = plan.reselect(admission_sample).unwrap();
                let model_limit = plan.reserved_model_limit(pool).unwrap();
                assert_eq!(model_limit, 89 * GIB - reserve);
                let placed = resident_after_streaming(
                    89 * GIB, 21 * GIB, StreamMode::Auto, 1, Some(improved), model_limit,
                );
                assert_eq!(placed, 68 * GIB);
                assert_eq!(placed + reserve, floor);
                assert!(placed + reserve <= pool);
            }
        }
    }

    #[test]
    fn wired_jitter_buffer_respects_static_rungs_and_the_resident_floor() {
        let limits = [120 * GIB, 114 * GIB + GIB / 2, 1, 0];
        let candidates = &[188, 104];
        let host = 160 * GIB;
        assert_eq!(plan_wired_bytes(candidates, limits, host, 98 * GIB), Some(104 * GIB));

        let limits = [120 * GIB, 108 * GIB + 62 * GIB / 100, 1, 0];
        let available = limits[1] - 10 * GIB;
        for (floor, expected) in [
            (96 * GIB, Some(available - GIB)),
            (available - GIB / 4, Some(available - GIB / 4)),
            (available, Some(available)),
            (available + 1, None),
        ] {
            let budget = plan_wired_bytes(candidates, limits, host, floor);
            assert_eq!(budget, expected);
            assert!(budget.is_none_or(|requested| requested >= floor && wired_admits(requested, limits)));
        }
        let nearly_empty = [120 * GIB, 10 * GIB + 512, 1, 0];
        assert_eq!(plan_wired_bytes(candidates, nearly_empty, host, 0), Some(1));
    }

    #[test]
    fn automatic_wired_error_reports_the_largest_admissible_pool() {
        let cases = [
            (192, [184 * GIB, 190 * GIB, 1, 0], 160, 156, &[192, 144][..]),
            (256, [224 * GIB, 208 * GIB, 1, 0], 193, 192, &[200, 184][..]),
            (256, [224 * GIB, 230 * GIB, 2, 0], 165, 0, GLM_NEXTN_WIRED_GIB),
        ];
        for (host, limits, minimum, available, candidates) in cases {
            let err = default_wired_admission_error(candidates, limits, host * GIB, minimum * GIB, u64::MAX).to_string();
            assert!(available < minimum);
            assert!(err.contains(&format!("needs {minimum}.00 GiB")), "{err}");
            assert!(err.contains(&format!("Only {available}.00 GiB is admissible")), "{err}");
            assert_eq!(plan_wired_bytes(candidates, limits, host * GIB, minimum * GIB), None);
            assert_eq!(plan_wired_bytes(candidates, limits, host * GIB, available * GIB + 1), None);
            if available > 0 {
                assert_eq!(plan_wired_bytes(candidates, limits, host * GIB, available * GIB), Some(available * GIB));
            }
        }
    }

    #[test]
    fn wired_budget_preserves_the_large_host_ladder_and_scales_smaller_hosts() {
        let cases = [
            (64, 48, 58, 36, 8, 48 * GIB - 1),
            (128, 96, 102, 82, 8, 93 * GIB),
            (128, 120, 103, 82, 10, 92 * GIB),
            (128, 120, 118, 82, 10, 104 * GIB),
            (256, 224, 232, 165, 16, 188 * GIB),
            (256, 224, 195, 165, 16, 176 * GIB),
        ];
        for (host, recommended, reclaimable, floor, reserve, wired) in cases {
            let limits = [recommended * GIB, reclaimable * GIB, 1, 0];
            assert_eq!(scaled_host_reserve(limits[0]), reserve * GIB);
            assert_eq!(plan_wired_bytes(FLASH_NEXT_WIRED_GIB, limits, host * GIB, floor * GIB), Some(wired));
        }
        let unknown_host = [120 * GIB, 113 * GIB, 1, 120 * GIB];
        assert_eq!(plan_wired_bytes(FLASH_NEXT_WIRED_GIB, unknown_host, 0, 82 * GIB), Some(102 * GIB));
        let roomy = [224 * GIB, 235 * GIB, 1, 0];
        assert_eq!(plan_wired_bytes(GLM_NEXTN_WIRED_GIB, roomy, 256 * GIB, 165 * GIB), Some(192 * GIB));
        let tight = [224 * GIB, 201 * GIB, 1, 0];
        assert_eq!(plan_wired_bytes(GLM_NEXTN_WIRED_GIB, tight, 256 * GIB, 165 * GIB), Some(184 * GIB));
        assert_eq!(scaled_host_reserve(0), 16 * GIB);
        assert_eq!(scaled_host_reserve(21 * GIB), 21 * GIB / 4);
        assert_eq!(scaled_host_reserve(24 * GIB), 6 * GIB);
        let limits = [120 * GIB, 103 * GIB, 1, 120 * GIB];
        for (mode, expected) in [
            (crate::engram_stream::StreamMode::Auto, 70),
            (crate::engram_stream::StreamMode::Always, 70),
            (crate::engram_stream::StreamMode::Never, 165),
        ] {
            let floor = resident_after_streaming(165 * GIB, 95 * GIB, mode, 1, Some(limits), 0);
            assert_eq!(floor, expected * GIB);
            assert_eq!(plan_wired_bytes(FLASH_NEXT_WIRED_GIB, limits, 128 * GIB, floor),
                (expected == 70).then_some(92 * GIB));
        }
    }

    #[test]
    fn batch_no_mtp_disables_mtp_across_all_families() {
        let env = EnvKnobs {
            flash_mtp: os("1"),
            glm_mtp: os("1"),
            ..EnvKnobs::default()
        };
        let bailing = Checkpoint { bailing: true, ..Checkpoint::default() };
        let inkling2 = Checkpoint { inkling2: true, ..Checkpoint::default() };
        let ernie55 = Checkpoint { ernie55: true, ..Checkpoint::default() };
        let deepseek41 = Checkpoint { deepseek41: true, ..Checkpoint::default() };
        for streams in [1, 2, 4] {
            let off = LoadPolicyInput {
                mtp: true,
                no_mtp: true,
                ..input(Entry::Batch { streams })
            };
            for (name, checkpoint, expected_load) in [
                ("flash_next", FLASH, ModelLoad::Plain),
                ("qwen27", DENSE, ModelLoad::Plain),
                ("glm", GLM, ModelLoad::Plain),
                ("bailing", bailing, ModelLoad::Plain),
                ("inkling2", inkling2, ModelLoad::Plain),
                ("ernie55", ernie55, ModelLoad::Plain),
                ("deepseek41", deepseek41, ModelLoad::Plain),
            ] {
                let resolved = resolve(&off, &checkpoint, &env);
                assert!(!resolved.auto_mtp, "{name} streams={streams} kept auto_mtp");
                assert!(!resolved.flash_mtp, "{name} streams={streams} kept flash_mtp");
                assert!(!resolved.glm_mtp, "{name} streams={streams} kept glm_mtp");
                assert_eq!(resolved.load, expected_load, "{name} streams={streams} load mismatch");
            }
        }
    }

    #[test]
    fn cli_flags_override_environment_knobs_across_families() {
        let env_off = EnvKnobs {
            mtp: os("0"),
            flash_mtp: os("0"),
            glm_mtp: os("0"),
            dsv41_dspark: os("0"),
            ..EnvKnobs::default()
        };
        let bailing = Checkpoint { bailing: true, ..Checkpoint::default() };
        let inkling2 = Checkpoint { inkling2: true, ..Checkpoint::default() };
        let ernie55 = Checkpoint { ernie55: true, ..Checkpoint::default() };
        let deepseek41 = Checkpoint { deepseek41: true, ..Checkpoint::default() };

        // Explicit --mtp overrides VESPERFORGE_MTP=0, VESPERFORGE_FLASH_MTP=0 and VESPERFORGE_GLM_MTP=0.
        for entry in [Entry::Prompt, Entry::Batch { streams: 4 }] {
            let cli_mtp = LoadPolicyInput { mtp: true, ..input(entry) };
            for (name, checkpoint) in [
                ("ernie55", ernie55),
                ("inkling2", inkling2),
                ("bailing", bailing),
                ("deepseek41", deepseek41),
                ("flash_next", FLASH),
                ("dense", DENSE),
            ] {
                assert_eq!(
                    resolve(&cli_mtp, &checkpoint, &env_off).load,
                    ModelLoad::Mtp,
                    "{name} {entry:?} failed to honor explicit --mtp over env=0"
                );
            }
        }

        let glm_cli = LoadPolicyInput {
            mtp: true,
            ..input(Entry::Batch { streams: 4 })
        };
        let resolved_glm = resolve(&glm_cli, &GLM, &env_off);
        assert_eq!(resolved_glm.load, ModelLoad::Mtp);
        assert!(resolved_glm.glm_mtp);

        // DeepSeek-V4.1 tri-state want_dspark check.
        assert!(!deepseek41_want_dspark(Some(false), 1, false, &EnvKnobs::default()));
        assert!(deepseek41_want_dspark(Some(true), 1, false, &env_off));
        assert!(deepseek41_want_dspark(None, 1, false, &EnvKnobs::default()));
        assert!(!deepseek41_want_dspark(None, 1, false, &env_off));

        // Thread-local CLI override forces *_mtp_enabled() helpers to agree with CLI precedence.
        with_cli_mtp_override(Some(true), || {
            assert!(ernie55_mtp_enabled());
            assert!(inkling2_mtp_enabled());
            assert!(bailing_mtp_enabled());
        });
        with_cli_mtp_override(Some(false), || {
            assert!(!ernie55_mtp_enabled());
            assert!(!inkling2_mtp_enabled());
            assert!(!bailing_mtp_enabled());
        });

        // VESPERFORGE_MTP=probe enables MTP on Entry::Prompt for dense, flash, and GLM checkpoints.
        let env_probe = EnvKnobs {
            mtp: os("probe"),
            ..EnvKnobs::default()
        };
        for checkpoint in [DENSE, FLASH, ernie55, inkling2, bailing] {
            assert_eq!(
                resolve(&input(Entry::Prompt), &checkpoint, &env_probe).load,
                ModelLoad::Mtp
            );
        }
        assert_eq!(
            resolve(
                &LoadPolicyInput {
                    precision: PrecisionMode::Exact,
                    ..input(Entry::Prompt)
                },
                &GLM,
                &env_probe
            )
            .load,
            ModelLoad::Mtp
        );
        let glm_probe = resolve(&input(Entry::Prompt), &GLM, &env_probe);
        assert_eq!(glm_probe.load, ModelLoad::Mtp);
    }

    #[test]
    fn flash_mtp_draft_head_gate_respects_headroom_and_concurrency() {
        let head_bytes = flash_mtp_draft_head_bytes(248_320, 2048, 3);
        assert_eq!(head_bytes, 248_320 * 896);
        // 64G host with 29 GiB model loaded, 20 GiB reclaimable, 48 GiB recommended admits W=1 only.
        let limits_64g = [48 * GIB, 20 * GIB, 1, 0];
        let used_64g = (29 * GIB, 48 * GIB);
        assert!(flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some(limits_64g), Some(used_64g), None, false));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 0, Some(limits_64g), Some(used_64g), None, false));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 2, Some(limits_64g), Some(used_64g), None, false));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 4, Some(limits_64g), Some(used_64g), None, false));
        // Ultra GPUs skip the default 3-bit draft head copy regardless of host headroom.
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some(limits_64g), Some(used_64g), None, true));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, None, None, Some(32 * GIB), true));
        // Tight host headroom or elevated VM pressure or high concurrency falls back to 0 B shared lm_head.
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some([48 * GIB, 4 * GIB, 1, 0]), Some(used_64g), None, false));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some([48 * GIB, 20 * GIB, 2, 0]), Some(used_64g), None, false));
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 20, Some(limits_64g), Some(used_64g), None, false));
        // Explicit server cap tighter than host wired headroom rejects optional DraftHead, roomy cap admits.
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some(limits_64g), Some(used_64g), Some(30 * GIB), false));
        assert!(flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, Some(limits_64g), Some(used_64g), Some(32 * GIB), false));
        // Tight server cap still rejects even when host limits are omitted.
        assert!(!flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, None, None, Some(30 * GIB), false));
        assert!(flash_mtp_draft_head_admitted(29 * GIB, head_bytes, 1, None, None, Some(32 * GIB), false));
    }

    #[test]
    fn text_cache_limit_scales_for_small_hosts_and_preserves_64g_plus() {
        let env = EnvKnobs::default();
        let deepseek = Checkpoint { deepseek41: true, ..DENSE };
        let host_cases = [
            (0, TEXT_CACHE_LIMIT_BYTES, GLM_CACHE_LIMIT_BYTES, DEEPSEEK41_PREFILL_CACHE_BYTES),
            (7 * GIB, 512 << 20, 256 << 20, 192 << 20),
            (16 * GIB, 512 << 20, 256 << 20, 192 << 20),
            (24 * GIB, GIB, 512 << 20, 384 << 20),
            (32 * GIB, GIB, 512 << 20, 384 << 20),
            (64 * GIB, TEXT_CACHE_LIMIT_BYTES, GIB, 768 << 20),
            (128 * GIB, TEXT_CACHE_LIMIT_BYTES, GLM_CACHE_LIMIT_BYTES, DEEPSEEK41_PREFILL_CACHE_BYTES),
            (256 * GIB, TEXT_CACHE_LIMIT_BYTES, GLM_CACHE_LIMIT_BYTES, DEEPSEEK41_PREFILL_CACHE_BYTES),
        ];
        for (host, expected_text, expected_glm, expected_deepseek) in host_cases {
            assert_eq!(text_cache_limit_for_host(host), expected_text, "host={host}");
            assert_eq!(glm_cache_limit_for_host(host), expected_glm, "host={host}");
            assert_eq!(deepseek41_prefill_cache_limit_for_host(host), expected_deepseek, "host={host}");
            let dense = resolve_for_host(&LoadPolicyInput::serve(), &DENSE, &env, host);
            assert_eq!(dense.cache_limit_bytes, Some(expected_text), "host={host}");
            let flash = resolve_for_host(&input(Entry::Prompt), &FLASH, &env, host);
            assert_eq!(flash.cache_limit_bytes, Some(expected_text), "host={host}");
            let glm = resolve_for_host(&LoadPolicyInput::serve(), &GLM, &env, host);
            assert_eq!(glm.cache_limit_bytes, Some(expected_glm), "host={host}");
            let ds = resolve_for_host(&LoadPolicyInput::serve(), &deepseek, &env, host);
            assert_eq!(ds.cache_limit_bytes, Some(expected_deepseek), "host={host}");
        }
    }

    #[test]
    fn inkling2_readout_reserves_casts_only_past_the_exact_kernel_limits() {
        let manifest = Inkling2Manifest::synthetic_for_budget_test(18_889_358_496, 635_795_744);
        let cfg = &manifest.config.text_config;
        let vocab = cfg.unpadded_vocab_size as u64;
        let hidden = cfg.hidden_size as u64;
        let cache = 512 << 20;
        let chunk = crate::text::inkling2_prefill_chunk() as u64;
        let cases = (1..=8)
            .map(|w| (w, false, w as u64, 0))
            .chain((1..=4).map(|w| (w, true, 8 * w as u64, 0)))
            .chain([
                (9, false, 9, 4),
                (32, false, 32, 4),
                (33, false, 33, 6),
                (5, true, 40, 6),
            ]);
        for (streams, mtp, readout_rows, cast_size) in cases {
            let empty = manifest
                .memory_budget(0, 1, mtp, Inkling2Scratch::default())
                .unwrap();
            let savepoints = (empty.kv_bytes + empty.sconv_bytes) * streams as u64 * 2;
            let prefill_rows = (chunk * streams.min(4) as u64).min(4096);
            let experts = prefill_rows * cfg.num_experts_per_tok as u64 * hidden * 4;
            let scratch = inkling2_scratch(&manifest, streams, mtp, false, cache).unwrap();
            assert_eq!(
                scratch.inference_bytes - experts - savepoints - cache,
                vocab * (readout_rows * 8 + hidden * cast_size),
                "streams={streams}, mtp={mtp}",
            );
            let external = inkling2_scratch(&manifest, streams, mtp, true, cache).unwrap();
            assert_eq!(
                external.inference_bytes - experts - savepoints - cache,
                vocab * (readout_rows.max(16) * 8 + hidden * 6),
                "external draft with streams={streams}, mtp={mtp}",
            );
        }
    }

    #[test]
    fn inkling2_24g_host_admits_one_plain_stream_with_streamed_embedding() {
        use crate::engram_stream::{EMBEDDING_TEST_POLICY, StreamMode};
        let manifest = Inkling2Manifest::synthetic_for_budget_test(18_889_358_496, 635_795_744);
        let limits = [24 * GIB, 24 * GIB, 1, 0];
        EMBEDDING_TEST_POLICY.set(Some((StreamMode::Auto, 64 << 20)));
        let result = plan_inkling2_wired(&manifest, limits, 1, false, 0, None, 512 << 20);
        EMBEDDING_TEST_POLICY.set(None);
        let (wired, budget) = result.unwrap();
        assert!(!budget.with_mtp);
        assert!(budget.streamed_embedding);
        assert!(budget.peak_bytes <= wired);
        assert!(budget.peak_bytes <= 18 * GIB, "{budget:?}");
    }

    #[test]
    fn inkling2_forced_stream_checks_its_own_peak() {
        use crate::engram_stream::{EMBEDDING_TEST_POLICY, StreamMode};
        let manifest = Inkling2Manifest::synthetic_for_budget_test(24 * GIB, 0);
        let limits = [64 * GIB, 64 * GIB, 1, 0];
        let plan = |cap, force| plan_inkling2_wired_with_extras(
            &manifest, 0, 0, 0, limits, 1, false, 0, cap, GIB, force,
        );
        EMBEDDING_TEST_POLICY.set(Some((StreamMode::Auto, (2 * GIB) as usize)));
        let peak = plan(None, false).unwrap().1.peak_bytes;
        assert!(!plan(Some(peak), false).unwrap().1.streamed_embedding);
        assert!(plan(Some(peak), true).is_err());
        let streamed_peak = peak - manifest.embed_table_bytes() + 2 * GIB;
        assert!(plan(Some(streamed_peak - 1), true).is_err());
        assert!(plan(Some(streamed_peak), true).unwrap().1.streamed_embedding);
        EMBEDDING_TEST_POLICY.set(Some((StreamMode::Never, 0)));
        assert!(plan(None, true).is_err());
        EMBEDDING_TEST_POLICY.set(None);
    }

    #[test]
    fn embedding_admission_respects_cache_and_never_mode_at_the_boundary() {
        use crate::engram_stream::{EMBEDDING_TEST_POLICY, StreamMode};
        let limits = [64 * GIB, 64 * GIB, 1, 0];
        let (floor, table, cache) = (32 * GIB, GIB, 64u64 << 20);
        let boundary = floor - table + cache;
        for mode in [StreamMode::Never, StreamMode::Auto, StreamMode::Always] {
            EMBEDDING_TEST_POLICY.set(Some((mode, cache as usize)));
            assert_eq!(eligible_embed_bytes(table), if mode == StreamMode::Never { 0 } else { table });
            assert_eq!(embedding_wired_plan(floor, table, limits, Some(boundary), false),
                (mode != StreamMode::Never).then_some((boundary, true)));
            assert_eq!(embedding_wired_plan(floor, table, limits, Some(boundary - 1), false), None);
            assert_eq!(embedding_wired_plan(floor, table, limits, Some(floor), false),
                Some((floor, mode == StreamMode::Always)));
            assert_eq!(embedding_wired_plan(floor, table, limits, Some(floor), true),
                (mode != StreamMode::Never).then_some((floor, true)));
        }
        EMBEDDING_TEST_POLICY.set(None);
    }

    #[test]
    fn inkling2_wired_budget_accounts_for_external_dflash2_reserve() {
        use crate::dflash2::{DraftQuant, estimate_memory_budget};
        use crate::engram_stream::{EMBEDDING_TEST_POLICY, StreamMode};

        let manifest = Inkling2Manifest::synthetic_for_budget_test(18 * GIB, 0);
        let draft_json: serde_json::Value = serde_json::from_str(r#"{
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "block_size": 8,
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_attention_heads": 18,
            "num_key_value_heads": 6,
            "head_dim": 128,
            "sliding_window": 2048,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "vocab_size": 201024,
            "valid_vocab_size": 200058,
            "mask_token_id": 200056,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1048576,
            "is_causal": false,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
            "target_layer_ids": [5, 23, 41, 48]
        }"#).unwrap();
        let mut draft_cfg = crate::dflash2::DFlash2Config::from_json(&draft_json).unwrap();
        let limits = [64 * GIB, 64 * GIB, 1, 0];
        let cache = text_cache_limit_for_host(64 * GIB);
        let streams = 4;
        let cfg = &manifest.config.text_config;
        let vocab = cfg.unpadded_vocab_size as u64;
        let readout_cast = vocab * cfg.hidden_size as u64 * 6;
        let extra_logits = (16 - streams as u64) * vocab * 8;
        EMBEDDING_TEST_POLICY.set(Some((StreamMode::Never, 0)));
        let (_, plain_budget) = plan_inkling2_wired_with_draft(
            &manifest, 0, limits, streams, false, 0, None, cache,
        )
        .unwrap();

        // These block sizes produce 32, 36 and 60 proposal rows but share the same
        // draft byte estimate. Both admission entry points must reserve the wide head.
        for block_size in [9, 10, 16] {
            draft_cfg.block_size = block_size;
            let draft = estimate_memory_budget(&draft_cfg, DraftQuant::Bf16).unwrap();
            let lane_bytes = draft.ring_kv_bytes_per_stream + draft.tap_buf_bytes;
            let draft_reserve = dflash2_wired_reserve(&draft_cfg, DraftQuant::Bf16, streams).unwrap();
            let tight_cap = plain_budget.peak_bytes + draft_reserve;
            let required = tight_cap + readout_cast + extra_logits;
            let cli = |cap| plan_inkling2_wired_with_draft(
                &manifest, draft_reserve, limits, streams, false, 0, Some(cap), cache,
            ).map(|(_, budget)| budget);
            let preflight = |cap| inkling2_preflight_with_extras(
                &manifest, 0, draft.weights_bytes, lane_bytes, streams, false, limits, Some(cap), cache,
            );
            let live = |cap| plan_inkling2_wired_with_extras(
                &manifest, 0, draft.weights_bytes, lane_bytes, limits, streams, false, 0, Some(cap), cache, false,
            ).map(|(_, budget)| budget);
            for cap in [tight_cap, required - 1] {
                assert!(cli(cap).is_err());
                assert!(preflight(cap).is_err());
                assert!(live(cap).is_err());
            }
            let cli = cli(required).unwrap();
            let preflight = preflight(required).unwrap();
            let live = live(required).unwrap();
            assert_eq!(cli.peak_bytes, required);
            assert_eq!(cli.resident_bytes, plain_budget.resident_bytes + draft_reserve);
            assert_eq!(live, preflight);
            assert_eq!(preflight.peak_bytes, required);
            assert_eq!(preflight.resident_bytes, plain_budget.resident_bytes + draft.weights_bytes);
        }
        EMBEDDING_TEST_POLICY.set(None);
    }

    #[test]
    fn inkling2_chunked_mtp_fold_keeps_load_reserve_bounded() {
        let manifest = Inkling2Manifest::synthetic_for_budget_test(18_889_358_496, 635_795_744);
        let expected_fold_load =
            (8192 * 2304 + 2304 * 257 + 8192 * 256) * 4 + 8192 * 2304 * 2 + 8192 * (256 * 2 + 4);
        assert_eq!(manifest.mtp_fold_load_bytes(), expected_fold_load);
        assert!(expected_fold_load < 130 * (1 << 20));

        // 32 GiB host (24 GiB wired cap): startup admits MTP, while 200K remains inference-bounded.
        let limits_32g = [32 * GIB, 32 * GIB, 1, 0];
        let cache_32g = text_cache_limit_for_host(32 * GIB);
        let (wired_32g, budget_0) = plan_inkling2_wired(
            &manifest, limits_32g, 1, true, 0, None, cache_32g,
        )
        .unwrap();
        assert!(budget_0.with_mtp);
        assert!(budget_0.peak_bytes <= wired_32g);
        assert!(plan_inkling2_wired(
            &manifest, limits_32g, 1, true, 200_000, None, cache_32g,
        )
        .is_err());

        // 48 GiB host at 200K context admits MTP cleanly.
        let limits_48g = [48 * GIB, 48 * GIB, 1, 0];
        let cache_48g = text_cache_limit_for_host(48 * GIB);
        let (wired_48g, budget_200k) = plan_inkling2_wired(
            &manifest, limits_48g, 1, true, 200_000, None, cache_48g,
        )
        .unwrap();
        assert!(budget_200k.with_mtp);
        assert!(budget_200k.peak_bytes <= wired_48g);

        // At zero context with zero scratch, chunked fold load no longer spikes peak above KV rings.
        let zero_ctx = manifest
            .memory_budget(0, 1, true, Inkling2Scratch::default())
            .unwrap();
        assert_eq!(
            zero_ctx.peak_bytes,
            zero_ctx.resident_bytes + zero_ctx.kv_bytes + zero_ctx.sconv_bytes
        );
    }

    #[test]
    fn qwen4_qsa_paged_lane_memory_geometry_and_family_filter() {
        use QsaF32MirrorMode::{CappedShortPrefix, Disabled, Linear};

        let layers: Vec<&str> = (0..40)
            .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let make_cfg = |model_type: &str, text_type: &str, dtype: &str| {
            serde_json::json!({
                "model_type": model_type,
                "text_config": {
                    "model_type": text_type,
                    "dtype": dtype,
                    "num_hidden_layers": 40,
                    "layer_types": layers,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "indexer_kv_heads": 4,
                    "indexer_head_dim": 128,
                    "indexer_compress_ratio": 16,
                    "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4
                }
            })
        };

        for (mt, tt) in [
            ("qwen4_moe", "qwen4_moe_text"),
            ("qwen4_exp", "qwen4_exp_text"),
        ] {
            let cfg = make_cfg(mt, tt, "bfloat16");
            let with_mirror =
                qwen4_qsa_paged_lane_memory_with_policy(&cfg, true, false, Linear).unwrap();
            assert_eq!(with_mirror.full_layers, 10);
            assert_eq!(with_mirror.kv_per_layer_per_token, 2048);
            assert_eq!(with_mirror.index_per_layer_per_token, 64 + 128);
            assert!(with_mirror.with_mtp);

            let no_mirror =
                qwen4_qsa_paged_lane_memory_with_policy(&cfg, false, false, Disabled).unwrap();
            assert_eq!(no_mirror.full_layers, 10);
            assert_eq!(no_mirror.kv_per_layer_per_token, 2048);
            assert_eq!(no_mirror.index_per_layer_per_token, 64);
            assert!(!no_mirror.with_mtp);
            assert!(with_mirror.base > no_mirror.base);

            let (mono_base, mono_per_token) =
                qwen4_qsa_lane_memory_with_policy(&cfg, true, false, Linear).unwrap();
            assert_eq!(mono_base, with_mirror.base);
            assert_eq!(mono_per_token, (10 + 1) * (2048 + 192));

            let mut cfg = cfg;
            cfg["text_config"]["indexer_kv_heads"] = 1.into();
            cfg["text_config"]["indexer_compress_ratio"] = 4.into();
            cfg["text_config"]["max_position_embeddings"] = 1_048_576.into();
            let mode = qsa_index_f32_mirror_mode_with_env(&cfg, true, true, true, true, true);
            assert_eq!(mode, CappedShortPrefix);
            let capped = qwen4_qsa_paged_lane_memory_with_policy(&cfg, true, false, mode).unwrap();
            assert_eq!(capped.index_per_layer_per_token, 64);
            assert_eq!(capped.base, with_mirror.base + 11 * 512 * 128 * 4);
        }

        // Non-QSA family or non-BF16 dtype must return None.
        assert!(qwen4_qsa_paged_lane_memory_with_policy(
            &make_cfg("qwen3_5", "qwen3_5_text", "bfloat16"),
            true,
            false,
            Linear,
        )
        .is_none());
        assert!(qwen4_qsa_paged_lane_memory_with_policy(
            &make_cfg("qwen4_moe", "qwen4_moe_text", "float16"),
            true,
            false,
            Linear,
        )
        .is_none());
    }
    #[test]
    fn qsa_index_f32_mirror_mode_env_and_context_boundaries() {
        use QsaF32MirrorMode::{CappedShortPrefix, Disabled, Linear};

        let mut cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text", "dtype": "bfloat16",
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
                "max_position_embeddings": 2_097_152
            }
        });
        let mode = |cfg: &Value| qsa_index_f32_mirror_mode_with_env(cfg, true, true, true, true, true);
        for (f32_bank, index_bank, fused_keys, singleton, qualified, expected) in [
            (true, true, true, true, true, CappedShortPrefix),
            (false, true, true, true, true, Disabled),
            (true, false, true, true, false, Disabled),
            (true, true, false, true, true, Linear),
            (true, true, true, false, true, Linear),
            (true, true, true, true, false, Linear),
        ] {
            assert_eq!(
                qsa_index_f32_mirror_mode_with_env(&cfg, f32_bank, index_bank, fused_keys, singleton, qualified),
                expected,
            );
        }
        for (key, value) in [
            ("max_position_embeddings", 2_097_153),
            ("max_position_embeddings", 0),
            ("indexer_kv_heads", 2),
            ("indexer_head_dim", 64),
            ("indexer_compress_ratio", 8),
        ] {
            let mut invalid = cfg.clone();
            invalid["text_config"][key] = value.into();
            assert_eq!(mode(&invalid), Linear, "{key} = {value}");
        }
        let mut unsupported = cfg.clone();
        unsupported["model_type"] = "unknown".into();
        assert_eq!(mode(&unsupported), Disabled);
        unsupported["model_type"] = "qwen4_moe".into();
        unsupported["text_config"]["dtype"] = "float32".into();
        assert_eq!(mode(&unsupported), Disabled);
        cfg["text_config"]["max_position_embeddings"] = 1.into();
        assert_eq!(mode(&cfg), CappedShortPrefix);
        cfg["text_config"].as_object_mut().unwrap().remove("max_position_embeddings");
        assert_eq!(mode(&cfg), Linear);
    }

    #[test]
    fn inkling2_lane_memory_for_plan_bills_turn1_bf16_and_restored_decode_rot4() {
        let manifest = Inkling2Manifest::synthetic_for_budget_test(18_889_358_496, 635_795_744);
        let (bf16_base, bf16_per_tok) =
            inkling2_lane_memory_for_plan(&manifest, true, false, 1_048_576, Plan::EXACT).unwrap();
        assert_eq!(bf16_per_tok, 8 * INKLING2_BF16_KV_BYTES_PER_SLOT_TOKEN);

        let rot4 = Plan::K_INKLING2_ROT4_KV;
        let prompt_1m = 1_048_576usize;
        let gen_4k = 4_096u64;

        // Cold Turn-1 bills every unrestored prompt token at 100% BF16.
        let (cold_base, rot4_per_tok) =
            inkling2_lane_memory_for_plan(&manifest, true, false, prompt_1m, rot4).unwrap();
        assert_eq!(rot4_per_tok, 8 * INKLING2_ROT4_KV_BYTES_PER_SLOT_TOKEN);
        let cold_at_1m = cold_base + (prompt_1m as u64) * rot4_per_tok;
        let bf16_at_1m = bf16_base + (prompt_1m as u64) * bf16_per_tok;
        assert!(cold_at_1m >= bf16_at_1m);
        let cold_after_4k = cold_base + (prompt_1m as u64 + gen_4k) * rot4_per_tok;
        assert_eq!(cold_after_4k - cold_at_1m, gen_4k * 8_448);

        // Restored v2 snapshot (1M restored, +512 follow-up, 4K gen) bills restored + decode at rot4.
        let (restored_base, restored_per_tok) =
            inkling2_lane_memory_for_plan(&manifest, true, false, 512, rot4).unwrap();
        assert_eq!(restored_per_tok, 8_448);
        let restored_total = restored_base + (prompt_1m as u64 + 512 + gen_4k) * restored_per_tok;
        assert!(restored_total + (22u64 << 30) < bf16_at_1m);

        // Strictly monotonic in total tokens and unrestored prompt tokens.
        let mut prev = restored_base;
        for step in [1u64, 4096, 8192, 16384, 65536] {
            let next = restored_base + step * restored_per_tok;
            assert!(next > prev);
            prev = next;
        }
        let (zero_unrestored, _) =
            inkling2_lane_memory_for_plan(&manifest, true, false, 0, rot4).unwrap();
        assert_eq!(restored_base - zero_unrestored, 512 * (bf16_per_tok - rot4_per_tok));
    }
}
